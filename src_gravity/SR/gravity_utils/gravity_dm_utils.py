from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch

from src_gravity.data.gravity_dataloader import build_newton_cond_from_sample
from src_gravity.data.scaling_gravity import PhiScaler
from src_gravity.diffusion.VAE import VAE3D
from src_gravity.diffusion.conditioning import GCondAdapter
from src_gravity.diffusion.diffusion import edm_heun_sampler
from src_gravity.diffusion.edm_precond import EDMPrecond
from src_gravity.diffusion.embeddings import SigmaEmbedderSinCos
from src_gravity.diffusion.model_unet import Unet


@dataclass
class AffineFieldTransform:
    mu: float
    std: float

    def forward_torch(self, x: torch.Tensor) -> torch.Tensor:
        return (x - float(self.mu)) / max(float(self.std), 1e-6)

    def inverse_torch(self, y: torch.Tensor) -> torch.Tensor:
        return y * max(float(self.std), 1e-6) + float(self.mu)


class IdentityFieldTransform:
    def forward_torch(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def inverse_torch(self, y: torch.Tensor) -> torch.Tensor:
        return y


@dataclass
class GravityDMBundle:
    device: torch.device
    dm_ckpt_path: str
    representation: str
    model: EDMPrecond
    vae: Optional[VAE3D]
    dm_ckpt: dict
    vae_ckpt: Optional[dict]
    field_tfm: Any
    field_meta: dict[str, Any]
    latent_mean_c: Optional[torch.Tensor]
    latent_std_c: Optional[torch.Tensor]
    H: int
    W: int
    T: int
    input_dims: tuple[int, ...]
    sigma_min: float
    sigma_max: float
    split_path: Optional[str]
    cond_map_channels: int
    cond_vec_dim: int
    use_cond_maps: bool
    time_aware_maps: bool


def move_cond_to_device(cond: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in cond.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def get_time_aware_maps_flag(dm_ckpt: dict) -> bool:
    model_cfg = dm_ckpt.get("model_cfg", {}) or {}
    cond_cfg = dm_ckpt.get("cond", {}) or {}
    return bool(
        model_cfg.get(
            "time_aware_map_conditioning",
            cond_cfg.get("time_aware_maps", False),
        )
    )


def karras_sigmas(sigma_min: float, sigma_max: float, steps: int, rho: float, device) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be > 0")
    ramp = torch.linspace(0, 1, steps, device=device)
    inv_rho = 1.0 / rho
    sig = (sigma_max ** inv_rho + ramp * (sigma_min ** inv_rho - sigma_max ** inv_rho)) ** rho
    return torch.cat([sig, sig.new_zeros(1)], dim=0)


def build_vae(vae_ckpt_path: str, device: torch.device) -> tuple[VAE3D, dict]:
    ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)

    data_kind = str(ckpt.get("data_kind", ""))
    if data_kind not in {"single_mass_potential", "single_mass_potential_scaled"}:
        raise AssertionError(
            f"VAE checkpoint at {vae_ckpt_path} has unsupported data_kind={data_kind!r}"
        )

    vae = VAE3D(
        latent_dim=int(ckpt["latent_dim"]),
        in_ch=int(ckpt["in_ch"]),
        out_ch=int(ckpt["out_ch"]),
        base_ch=int(ckpt["base_ch"]),
        num_downsamples=int(ckpt["num_downsamples"]),
    ).to(device)
    vae.load_state_dict(ckpt["state_dict"], strict=True)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae, ckpt


def build_field_transform(vae_ckpt: dict, dm_ckpt: dict):
    if "phi_scaler" in vae_ckpt:
        cfg = vae_ckpt["phi_scaler"]
        scaler = PhiScaler(
            mode=str(cfg["mode"]),
            scale=float(cfg["scale"]),
            eps=float(cfg.get("eps", 1e-12)),
        )
        return scaler, {
            "kind": "phi_scaler",
            "mode": str(cfg["mode"]),
            "scale": float(cfg["scale"]),
            "eps": float(cfg.get("eps", 1e-12)),
        }

    phi_norm = vae_ckpt.get("phi_norm", None)
    if phi_norm is None:
        phi_norm = dm_ckpt.get("phi_norm", None)

    if phi_norm is not None and str(phi_norm.get("mode", "")).lower() == "global_fixed":
        tfm = AffineFieldTransform(mu=float(phi_norm["mu"]), std=float(phi_norm["std"]))
        return tfm, {
            "kind": "phi_norm",
            "mode": "global_fixed",
            "mu": float(phi_norm["mu"]),
            "std": float(phi_norm["std"]),
        }

    return IdentityFieldTransform(), {"kind": "identity", "mode": "none"}


def load_latent_norm_tensors(dm: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    latent_norm = dm.get("latent_norm", None)
    if latent_norm is None:
        raise ValueError("Checkpoint is missing latent_norm")
    if str(latent_norm.get("mode", "")).lower() != "per_channel":
        raise ValueError(f"Unsupported latent_norm mode: {latent_norm.get('mode')}")

    per_channel = latent_norm.get("per_channel", None)
    if per_channel is None:
        raise ValueError("Checkpoint latent_norm missing per_channel stats")

    mean_c = torch.as_tensor(per_channel["mean_c"], device=device, dtype=torch.float32)
    std_c = torch.as_tensor(per_channel["std_c"], device=device, dtype=torch.float32).clamp_min(1e-6)
    return mean_c, std_c


def normalize_latents(z_raw: torch.Tensor, mean_c: torch.Tensor, std_c: torch.Tensor) -> torch.Tensor:
    view = (1, -1) + (1,) * (z_raw.ndim - 2)
    return (z_raw - mean_c.view(view)) / std_c.view(view)


def unnormalize_latents(z_norm: torch.Tensor, mean_c: torch.Tensor, std_c: torch.Tensor) -> torch.Tensor:
    view = (1, -1) + (1,) * (z_norm.ndim - 2)
    return z_norm * std_c.view(view) + mean_c.view(view)


@torch.no_grad()
def decode_latents_to_x0(
    *,
    vae: VAE3D,
    z_norm: torch.Tensor,
    latent_mean_c: torch.Tensor,
    latent_std_c: torch.Tensor,
) -> torch.Tensor:
    z_raw = unnormalize_latents(z_norm.float(), latent_mean_c, latent_std_c)
    if hasattr(vae, "decoder"):
        x = vae.decoder(z_raw)
    elif hasattr(vae, "decode"):
        x = vae.decode(z_raw)
    else:
        raise AttributeError("VAE has neither .decoder nor .decode")
    if isinstance(x, (tuple, list)):
        x = x[0]
    return x.float()


def transform_cond_to_model_space(*, cond_phys: dict[str, Any], use_cond_maps: bool) -> dict[str, Any]:
    cond_model = {k: v for k, v in cond_phys.items()}
    if use_cond_maps and cond_phys.get("maps", None) is not None:
        cond_model["maps"] = cond_phys["maps"].float()
    else:
        cond_model["maps"] = None
    return cond_model


def assert_dm_cond_ok(
    cond: Dict[str, Any],
    *,
    cond_map_channels: int,
    cond_vec_dim: int,
    time_aware_maps: bool,
):
    assert "vec" in cond, f"cond keys={list(cond.keys())}"
    vec = cond["vec"]
    assert torch.is_tensor(vec), f"cond['vec'] must be a tensor, got {type(vec)}"
    assert vec.ndim == 2, vec.shape
    assert vec.shape[1] == cond_vec_dim, (vec.shape, cond_vec_dim)

    if cond_map_channels > 0:
        assert "maps" in cond, f"cond keys={list(cond.keys())}"
        maps = cond["maps"]
        assert torch.is_tensor(maps), (
            f"cond['maps'] must be a tensor when cond_map_channels>0, got {type(maps)}"
        )
        if time_aware_maps:
            assert maps.ndim == 5, maps.shape
        else:
            assert maps.ndim == 4, maps.shape
        assert maps.shape[1] == cond_map_channels, (maps.shape, cond_map_channels)
    else:
        if "maps" in cond:
            maps = cond["maps"]
            assert maps is None or torch.is_tensor(maps), f"Unexpected cond['maps'] type: {type(maps)}"


def _batchify_single_sample_cond(cond: dict[str, Any]) -> dict[str, Any]:
    """
    Convert single-sample conditioning returned by build_newton_cond_from_sample(...)
    into batched conditioning expected by the DM / corrector code.

    Unbatched forms:
      vec  : (D,)
      maps : (C,H,W) or (C,T,H,W)

    Batched forms:
      vec  : (1,D)
      maps : (1,C,H,W) or (1,C,T,H,W)

    Scalar/vector metadata also get a batch dimension where appropriate.
    """
    out: dict[str, Any] = {}
    for k, v in cond.items():
        if not torch.is_tensor(v):
            out[k] = v
            continue

        if k == "maps":
            if v.ndim == 3 or v.ndim == 4:
                out[k] = v.unsqueeze(0)
            else:
                raise ValueError(f"Unexpected cond['maps'] shape before batching: {tuple(v.shape)}")
        elif k == "vec":
            if v.ndim == 1:
                out[k] = v.unsqueeze(0)
            else:
                raise ValueError(f"Unexpected cond['vec'] shape before batching: {tuple(v.shape)}")
        elif k in {"mass", "dt_saved", "softening", "phi_norm_mu", "phi_norm_std"}:
            if v.ndim == 0:
                out[k] = v.unsqueeze(0)
            else:
                out[k] = v
        elif k in {"init_pos", "final_pos", "init_vel"}:
            if v.ndim == 1:
                out[k] = v.unsqueeze(0)
            else:
                out[k] = v
        else:
            out[k] = v
    return out


def build_cond_for_sample(
    *,
    bundle: GravityDMBundle,
    phi_seq_raw: np.ndarray,
    positions_raw: np.ndarray,
    params: dict,
) -> dict[str, Any]:
    cond_phys = build_newton_cond_from_sample(
        phi_seq_raw=np.asarray(phi_seq_raw, dtype=np.float32),
        positions_raw=np.asarray(positions_raw, dtype=np.float32),
        params=params,
        H=int(bundle.H),
        W=int(bundle.W),
        normalize_mode="none",
        phi_norm_eps=1e-6,
        global_phi_mu=None,
        global_phi_std=None,
        time_aware_maps=bool(bundle.time_aware_maps),
    )
    cond_phys = _batchify_single_sample_cond(cond_phys)
    return cond_phys


def build_dm_bundle(
    dm_ckpt_path: str,
    device: torch.device,
    *,
    use_ema: bool = True,
    vae_ckpt_override: str = "",
) -> GravityDMBundle:
    dm = torch.load(dm_ckpt_path, map_location="cpu", weights_only=False)

    data_kind = str(dm.get("data_kind", ""))
    if data_kind != "single_mass_potential":
        raise ValueError(f"Unexpected data_kind={data_kind!r}")

    model_cfg = dm.get("model_cfg", None)
    if model_cfg is None:
        raise ValueError("Checkpoint is missing model_cfg; cannot reliably rebuild the network.")

    input_dims = tuple(dm["edm"]["input_dims"])
    time_aware_maps = get_time_aware_maps_flag(dm)

    sig_embed = SigmaEmbedderSinCos(int(model_cfg["temb_ch"]))
    unet = Unet(
        in_dim=int(model_cfg["in_dim"]),
        in_ch=int(model_cfg["in_ch"]),
        out_ch=int(model_cfg["out_ch"]),
        seq_len=int(model_cfg["seq_len"]),
        temb_ch=int(model_cfg["temb_ch"]),
        sig_embed=sig_embed,
        channels=list(model_cfg["channels"]),
        attn_resolutions=list(model_cfg["attn_resolutions"]),
        num_res_blocks=int(model_cfg["num_res_blocks"]),
        dropout=float(model_cfg["dropout"]),
        cond_map_channels=int(model_cfg["cond_map_channels"]),
        cond_vec_dim=int(model_cfg["cond_vec_dim"]),
        ctx_dim=int(model_cfg["ctx_dim"]),
        cond_adapter_cls=GCondAdapter,
        time_aware_map_conditioning=time_aware_maps,
    ).to(device)

    model = EDMPrecond(net=unet, input_dims=input_dims).to(device)

    state_dict = dm.get("ema_state_dict", None) if use_ema else None
    if state_dict is None:
        state_dict = dm["state_dict"]
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    representation = str(dm.get("representation", "pixel")).lower()
    H = int(dm["H"])
    W = int(dm["W"])
    T = int(dm["T"])
    cond_map_channels = int(dm["cond"]["map_channels"])
    cond_vec_dim = int(dm["cond"]["vec_dim"])
    use_cond_maps = cond_map_channels > 0

    vae: Optional[VAE3D] = None
    vae_ckpt: Optional[dict] = None
    latent_mean_c: Optional[torch.Tensor] = None
    latent_std_c: Optional[torch.Tensor] = None

    if representation == "latent":
        vae_ckpt_path = str(vae_ckpt_override).strip() or str(dm.get("vae_ckpt", "")).strip()
        if not vae_ckpt_path:
            raise ValueError("Latent DM checkpoint does not contain vae_ckpt; pass vae_ckpt_override")
        vae, vae_ckpt = build_vae(vae_ckpt_path, device=device)
        latent_mean_c, latent_std_c = load_latent_norm_tensors(dm, device=device)
    elif representation != "pixel":
        raise ValueError(f"Unsupported representation: {representation}")

    field_tfm, field_meta = build_field_transform(vae_ckpt or {}, dm)
    split_path = str(dm.get("split", {}).get("path", "")).strip() or None

    return GravityDMBundle(
        device=device,
        dm_ckpt_path=str(dm_ckpt_path),
        representation=representation,
        model=model,
        vae=vae,
        dm_ckpt=dm,
        vae_ckpt=vae_ckpt,
        field_tfm=field_tfm,
        field_meta=field_meta,
        latent_mean_c=latent_mean_c,
        latent_std_c=latent_std_c,
        H=H,
        W=W,
        T=T,
        input_dims=input_dims,
        sigma_min=float(dm["schedule"]["sigma_min"]),
        sigma_max=float(dm["schedule"]["sigma_max"]),
        split_path=split_path,
        cond_map_channels=cond_map_channels,
        cond_vec_dim=cond_vec_dim,
        use_cond_maps=use_cond_maps,
        time_aware_maps=time_aware_maps,
    )


@torch.no_grad()
def generate_synthetic_gravity_sequence(
    bundle: GravityDMBundle,
    *,
    phi_seq_raw: np.ndarray,
    positions_raw: np.ndarray,
    params: dict,
    steps: int,
    rho: float,
    seed: int,
) -> np.ndarray:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    cond_phys = build_cond_for_sample(
        bundle=bundle,
        phi_seq_raw=phi_seq_raw,
        positions_raw=positions_raw,
        params=params,
    )
    cond_phys = move_cond_to_device(cond_phys, bundle.device)
    cond_model = transform_cond_to_model_space(cond_phys=cond_phys, use_cond_maps=bundle.use_cond_maps)

    assert_dm_cond_ok(
        cond_model,
        cond_map_channels=int(bundle.cond_map_channels),
        cond_vec_dim=int(bundle.cond_vec_dim),
        time_aware_maps=bool(bundle.time_aware_maps),
    )

    sigmas = karras_sigmas(
        sigma_min=float(bundle.sigma_min),
        sigma_max=float(bundle.sigma_max),
        steps=int(steps),
        rho=float(rho),
        device=bundle.device,
    )

    if bundle.representation == "latent":
        if bundle.vae is None or bundle.latent_mean_c is None or bundle.latent_std_c is None:
            raise RuntimeError("Latent bundle is missing VAE or latent normalization tensors")

        zt0 = torch.randn((1,) + tuple(bundle.input_dims), device=bundle.device, dtype=torch.float32) * sigmas[0]
        z_gen = edm_heun_sampler(model=bundle.model, sigmas=sigmas, xt=zt0, cond=cond_model)
        x_gen_model = decode_latents_to_x0(
            vae=bundle.vae,
            z_norm=z_gen,
            latent_mean_c=bundle.latent_mean_c,
            latent_std_c=bundle.latent_std_c,
        )
        phi_pred = bundle.field_tfm.inverse_torch(x_gen_model).float()
    else:
        xt0 = torch.randn((1,) + tuple(bundle.input_dims), device=bundle.device, dtype=torch.float32) * sigmas[0]
        x_gen_model = edm_heun_sampler(model=bundle.model, sigmas=sigmas, xt=xt0, cond=cond_model)
        phi_pred = bundle.field_tfm.inverse_torch(x_gen_model.float()).float()

    return phi_pred[0, 0].detach().cpu().numpy().astype(np.float32)