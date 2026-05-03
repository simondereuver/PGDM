from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from src.data.hc_dataloader import build_cond_from_params
from src.diffusion.VAE import VAE3D
from src.diffusion.model_unet import Unet
from src.diffusion.conditioning import HCCondAdapter
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.diffusion import edm_heun_sampler


def _first_present(d: dict, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def karras_sigmas(
    sigma_min: float,
    sigma_max: float,
    steps: int,
    rho: float,
    device: torch.device,
) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be > 0")
    ramp = torch.linspace(0, 1, steps, device=device)
    inv_rho = 1.0 / rho
    sig = (sigma_max ** inv_rho + ramp * (sigma_min ** inv_rho - sigma_max ** inv_rho)) ** rho
    return torch.cat([sig, sig.new_zeros(1)], dim=0)


def make_latent_norm_fns(dm: dict, device: torch.device):
    ln = dm.get("latent_norm", None)
    if ln is None:
        raise KeyError("DM checkpoint missing latent_norm")

    mode = ln.get("mode", "global")
    if mode == "per_channel":
        mean_c = torch.as_tensor(ln["per_channel"]["mean_c"], dtype=torch.float32, device=device)
        std_c = torch.as_tensor(ln["per_channel"]["std_c"], dtype=torch.float32, device=device).clamp_min(1e-6)

        def norm(z_raw: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_raw.ndim - 2)
            return (z_raw - mean_c.view(view)) / std_c.view(view)

        def unnorm(z_n: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_n.ndim - 2)
            return z_n * std_c.view(view) + mean_c.view(view)

        return norm, unnorm, "per_channel"

    g = ln["global"]
    mean = float(g["mean"])
    std = max(float(g["std"]), 1e-6)

    def norm(z_raw: torch.Tensor) -> torch.Tensor:
        return (z_raw - mean) / std

    def unnorm(z_n: torch.Tensor) -> torch.Tensor:
        return z_n * std + mean

    return norm, unnorm, "global"


def inverse_transform_tensor(
    x_trans: torch.Tensor,
    *,
    mode: str,
    scale_t: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    scale_t = scale_t.to(device=x_trans.device, dtype=x_trans.dtype)

    if scale_t.ndim == 0:
        denom = scale_t + float(eps)
    else:
        denom = scale_t.view(1, x_trans.shape[1], 1, 1, 1) + float(eps)

    if mode in {"linear", "std"}:
        return x_trans * denom
    if mode == "asinh":
        return torch.sinh(x_trans) * denom

    raise ValueError(f"Unknown scaler mode: {mode}")


@dataclass
class HeatDMBundle:
    device: torch.device
    dm_ckpt_path: str
    scaler_meta: dict
    scale_t: torch.Tensor
    vae: VAE3D
    model: EDMPrecond
    norm_lat: Any
    unnorm_lat: Any
    H: int
    W: int
    T: int
    sigma_min: float
    sigma_max: float
    split_path: str | None


def load_heat_dm_bundle(dm_ckpt_path: str, device: torch.device) -> HeatDMBundle:
    dm = torch.load(dm_ckpt_path, map_location="cpu", weights_only=False)
    vae_ckpt_path = dm["vae_ckpt"]
    vae_raw = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)

    scaler_meta = dm.get("flux_scaler", None)
    if scaler_meta is None:
        raise KeyError("Heat DM checkpoint missing 'flux_scaler'")

    scaler_meta = {
        "mode": str(scaler_meta["flux_transform_mode"]).lower(),
        "scale": np.asarray(scaler_meta["flux_scale"], dtype=np.float32),
        "eps": float(scaler_meta["flux_scaler_eps"]),
        "scale_est_mode": str(scaler_meta.get("scale_est_mode", "unknown")),
    }

    H = int(dm.get("H", vae_raw.get("H", 128)))
    W = int(dm.get("W", vae_raw.get("W", 128)))
    T = int(dm.get("T", vae_raw.get("T", 32)))

    vae = VAE3D(
        latent_dim=64,
        in_ch=4,
        out_ch=4,
        base_ch=32,
        num_downsamples=2,
    ).to(device)
    vae.load_state_dict(vae_raw["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    H_lat = H // 4
    W_lat = W // 4
    temb_ch = 512
    sig_embed = SigmaEmbedderSinCos(temb_ch)

    unet = Unet(
        in_dim=H_lat,
        in_ch=64,
        out_ch=64,
        seq_len=T,
        temb_ch=temb_ch,
        sig_embed=sig_embed,
        channels=[64, 128, 128, 128],
        attn_resolutions=[16, 8],
        num_res_blocks=2,
        dropout=0.1,
        cond_map_channels=8,
        cond_vec_dim=8,
        cond_adapter_cls=HCCondAdapter,
    ).to(device)

    edm_input_dims = tuple(dm.get("edm", {}).get("input_dims", (64, T, H_lat, W_lat)))
    model = EDMPrecond(net=unet, input_dims=edm_input_dims).to(device)
    model.load_state_dict(dm["state_dict"], strict=True)
    model.eval()

    norm_lat, unnorm_lat, _ = make_latent_norm_fns(dm, device)

    sigma_min = float(dm["schedule"]["sigma_min"])
    sigma_max = float(dm["schedule"]["sigma_max"])

    scale_t = torch.as_tensor(
        np.asarray(scaler_meta["scale"], dtype=np.float32),
        dtype=torch.float32,
        device=device,
    )

    split_path = dm.get("split", {}).get("path", None)

    return HeatDMBundle(
        device=device,
        dm_ckpt_path=dm_ckpt_path,
        scaler_meta=scaler_meta,
        scale_t=scale_t,
        vae=vae,
        model=model,
        norm_lat=norm_lat,
        unnorm_lat=unnorm_lat,
        H=H,
        W=W,
        T=T,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        split_path=split_path,
    )


@torch.no_grad()
def generate_synthetic_heat_flux(
    bundle: HeatDMBundle,
    *,
    params: dict,
    steps: int,
    rho: float,
    seed: int,
) -> np.ndarray:
    device = bundle.device
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    cond_np = build_cond_from_params(params, bundle.T, bundle.H, bundle.W)
    cond_dm = {
        "maps": cond_np["maps"].unsqueeze(0).to(device),
        "vec": cond_np["vec"].unsqueeze(0).to(device),
    }

    sigmas_gen = karras_sigmas(
        sigma_min=bundle.sigma_min,
        sigma_max=bundle.sigma_max,
        steps=int(steps),
        rho=float(rho),
        device=device,
    )

    z_shape = (1, 64, bundle.T, bundle.H // 4, bundle.W // 4)
    xt0 = torch.randn(z_shape, device=device) * sigmas_gen[0]

    z_gen = edm_heun_sampler(
        model=bundle.model,
        sigmas=sigmas_gen,
        xt=xt0,
        cond=cond_dm,
    )
    z_gen_raw = bundle.unnorm_lat(z_gen)
    x_gen_trans = bundle.vae.decoder(z_gen_raw).float()
    x_gen_phys = inverse_transform_tensor(
        x_gen_trans,
        mode=str(bundle.scaler_meta["mode"]).lower(),
        scale_t=bundle.scale_t,
        eps=float(bundle.scaler_meta["eps"]),
    )

    return x_gen_phys[0].detach().cpu().numpy().transpose(1, 0, 2, 3).astype(np.float32)