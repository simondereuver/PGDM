# src/diagnose_latent_diffusion_hc.py
"""
Diagnostics for conditional latent diffusion (heat flux).

Implements:
(A) "Is conditioning used during generation?"
    - Run TWO denoisings from the SAME initial xt0 (pure noise):
        1) with real cond
        2) with zeroed cond
      Compare final latents + decoded flux, and also compare eps_cond vs eps_zero at step 0 (sigma_max).

(B) "Does eps_hat look like xt/sigma at the first step?"
    - At i=0 (sigma ≈ sigma_max), compute:
        ratio = rms(eps_hat - xt/sigma) / (rms(eps_hat)+1e-8)
      If ratio is tiny, model behaves like eps_hat≈xt/sigma -> x0_hat≈0.

(C) "Cond sensitivity at sigma=10 (sigma_max)"
    - For a batch (>=2), set sigma = sigma_max (constant), build xt = z0 + sigma*eps.
      Compare eps under:
        - true cond
        - shuffled cond across batch
        - zero cond
      Report absolute + relative deltas.

Run:
  python -u -m src.diagnose_latent_diffusion_hc \
    --dm_ckpt checkpoints/unet3d_latent_lat64_phys=none_YYYYMMDD-HHMMSS.pt \
    --steps 120 --rho 7 --idx 3478 --sens_batch 4 --seed 0

Notes:
- Loads dm_ckpt with weights_only=False (PyTorch 2.6+ default changed).
- Uses SAME dataset + collate_fn as training (collate_fn_ldm_T).
- Uses SAME VAE and latent normalization stored in dm_ckpt["latent_norm"].
"""

import argparse
import json
import os
from datetime import datetime
from typing import Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.data.hc_dataloader import load_or_generate_heat_flux, LDMDataset, collate_fn_ldm_T
from src.data.scaling import FluxScaler
from src.diffusion.VAE import VAE3D
from src.diffusion.model_unet import Unet
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos


# -----------------------------
# Helpers
# -----------------------------
def torch_load_trusted(path: str, map_location="cpu"):
    """PyTorch 2.6+ defaults weights_only=True; we want full dict (trusted ckpt)."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        # older torch
        return torch.load(path, map_location=map_location)


def karras_sigmas(
    sigma_min: float,
    sigma_max: float,
    steps: int,
    rho: float,
    device: torch.device,
) -> torch.FloatTensor:
    """
    Karras/EDM schedule in sigma-space. Returns length steps+1 and ends with 0.
    Starts at sigma_max and decreases to sigma_min, then append 0.
    """
    if steps <= 0:
        raise ValueError(f"steps must be > 0, got {steps}")
    ramp = torch.linspace(0.0, 1.0, steps, device=device)
    inv_rho = 1.0 / float(rho)
    sig = (sigma_max ** inv_rho + ramp * (sigma_min ** inv_rho - sigma_max ** inv_rho)) ** float(rho)
    sigmas = torch.cat([sig, sig.new_zeros(1)], dim=0)
    return sigmas


def broadcast_sigma(sigma_scalar: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """
    sigma_scalar: shape () or (B,)
    returns broadcasted sigma with same ndim as `like`.
    """
    if sigma_scalar.ndim == 0:
        sigma = sigma_scalar.view(1)
    else:
        sigma = sigma_scalar
    B = like.shape[0]
    if sigma.numel() == 1:
        sigma = sigma.expand(B)
    while sigma.ndim < like.ndim:
        sigma = sigma.unsqueeze(-1)
    return sigma.to(like)


def rms(x: torch.Tensor) -> torch.Tensor:
    return x.pow(2).mean().sqrt()


def fix_cond_shapes(cond: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Your UNet expects spatial maps in N,C,H,W for interpolate(mode="area").
    Training collate may yield:
      - k:    (B,H,W) -> need (B,1,H,W)
      - blob: (B,H,W) -> need (B,1,H,W)
      - spower: (B,) is fine
    """
    out = {}
    for k, v in cond.items():
        if not torch.is_tensor(v):
            continue
        # Force float32 for conditioning
        if v.dtype not in (torch.float16, torch.float32, torch.float64):
            v = v.float()
        else:
            v = v.float()

        if v.ndim == 3:
            # (B,H,W) -> (B,1,H,W)
            v = v.unsqueeze(1)
        out[k] = v
    return out


def zero_cond(cond: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: torch.zeros_like(v) for k, v in cond.items()}


def shuffle_cond(cond: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    bsz = next(iter(cond.values())).shape[0]
    perm = torch.randperm(bsz, device=next(iter(cond.values())).device)
    return {k: v[perm] for k, v in cond.items()}


def load_dm_state_dict(model: torch.nn.Module, unet: torch.nn.Module, state_dict: dict):
    """
        Backward-compatible checkpoint loading:
            1) old checkpoints saved as unet.state_dict() (raw keys)
            2) wrapper checkpoints saved as model.state_dict() (keys prefixed with net.)
    """
    try:
                unet.load_state_dict(state_dict, strict=True)
                print("[load_state_dict] loaded raw UNet keys")
        return
    except RuntimeError:
        pass

        model.load_state_dict(state_dict, strict=True)
        print("[load_state_dict] loaded wrapped EDM model keys")


# -----------------------------
# Latent normalization
# -----------------------------
def build_latent_norm(dm: dict, device: torch.device):
    """
    Returns:
      norm_lat(z_raw)->z_norm
      unnorm_lat(z_norm)->z_raw
      info dict
    """
    lat = dm.get("latent_norm", None)
    if lat is None:
        # fallback
        mean = 0.0
        std = 1.0
        mean_t = torch.tensor(mean, device=device)
        std_t = torch.tensor(std, device=device)

        def norm_lat(z): return (z - mean_t) / std_t
        def unnorm_lat(z): return z * std_t + mean_t

        return norm_lat, unnorm_lat, {"mode": "global", "mean": mean, "std": std}

    mode = str(lat.get("mode", "global")).lower()
    if mode == "per_channel":
        pc = lat.get("per_channel", {})
        mean_c = pc.get("mean_c", None)
        std_c = pc.get("std_c", None)
        if mean_c is None or std_c is None:
            raise KeyError("latent_norm.mode=per_channel but mean_c/std_c missing in checkpoint")

        mean_c = np.array(mean_c, dtype=np.float32)
        std_c = np.array(std_c, dtype=np.float32)
        mean_c_t = torch.from_numpy(mean_c).to(device)
        std_c_t = torch.from_numpy(std_c).to(device).clamp_min(1e-6)

        def norm_lat(z_raw: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_raw.ndim - 2)
            return (z_raw - mean_c_t.view(view)) / std_c_t.view(view)

        def unnorm_lat(z_norm: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_norm.ndim - 2)
            return z_norm * std_c_t.view(view) + mean_c_t.view(view)

        info = {
            "mode": "per_channel",
            "std_min": float(std_c.min()),
            "std_med": float(np.median(std_c)),
            "std_max": float(std_c.max()),
        }
        return norm_lat, unnorm_lat, info

    # global
    g = lat.get("global", {})
    mean = float(g.get("mean", 0.0))
    std = float(g.get("std", 1.0))
    std = max(std, 1e-6)
    mean_t = torch.tensor(mean, device=device)
    std_t = torch.tensor(std, device=device)

    def norm_lat(z): return (z - mean_t) / std_t
    def unnorm_lat(z): return z * std_t + mean_t

    return norm_lat, unnorm_lat, {"mode": "global", "mean": mean, "std": std}


# -----------------------------
# EDM Heun sampler (final only)
# -----------------------------
@torch.no_grad()
def edm_heun_sampler_final(
    model: torch.nn.Module,
    sigmas: torch.FloatTensor,
    xt: torch.FloatTensor,
    cond: Optional[Dict[str, torch.Tensor]] = None,
    cfg_scale: float = 1.0,
    cond_zero: Optional[Dict[str, torch.Tensor]] = None,
    debug: bool = False,
) -> Tuple[torch.FloatTensor, Dict[str, float], Dict[str, torch.Tensor]]:
    """
    Deterministic EDM Heun (no churn) in sigma-space.
    Assumes xt = x0 + sigma * eps and model predicts eps.

    If cfg_scale != 1:
      eps = eps_uncond + cfg_scale * (eps_cond - eps_uncond)
    where "uncond" is produced by cond_zero (default: zeroed cond).
    """
    model.eval()
    device = xt.device

    if cond is not None:
        cond = {k: v.to(device) for k, v in cond.items()}
    if cond_zero is not None:
        cond_zero = {k: v.to(device) for k, v in cond_zero.items()}

    B = xt.shape[0]

    # debug tensors at step 0
    step0 = {}

    def predict_eps_cfg(x: torch.Tensor, sigma_in: torch.Tensor) -> torch.Tensor:
        if cond is None or cfg_scale == 1.0:
            return model.predict_eps(x, sigma_in, cond=cond)

        cz = cond_zero
        if cz is None:
            cz = zero_cond(cond)

        eps_u = model.predict_eps(x, sigma_in, cond=cz)
        eps_c = model.predict_eps(x, sigma_in, cond=cond)
        return eps_u + float(cfg_scale) * (eps_c - eps_u)

    # main loop
    for i in range(len(sigmas) - 1):
        sigma = sigmas[i].to(device)
        sigma_next = sigmas[i + 1].to(device)

        sigma_in = broadcast_sigma(sigma, xt)  # (B,1,1,1,1)
        eps_hat = predict_eps_cfg(xt, sigma_in)

        # capture step0 diagnostics
        if i == 0:
            step0["sigma0"] = sigma.detach().float().cpu()
            step0["xt0"] = xt.detach().float().cpu()
            step0["eps_hat0"] = eps_hat.detach().float().cpu()

            if cond is not None:
                cz = cond_zero if cond_zero is not None else zero_cond(cond)
                eps_u0 = model.predict_eps(xt, sigma_in, cond=cz).detach().float().cpu()
                eps_c0 = model.predict_eps(xt, sigma_in, cond=cond).detach().float().cpu()
                step0["eps_uncond0"] = eps_u0
                step0["eps_cond0"] = eps_c0

        # Euler step: x_{next} = x + (sigma_next - sigma) * eps_hat
        dt = sigma_next - sigma
        x_euler = xt + dt * eps_hat

        # Heun correction (skip when sigma_next == 0)
        if float(sigma_next) == 0.0:
            xt = x_euler
        else:
            sigma_next_in = broadcast_sigma(sigma_next, x_euler)
            eps_hat_2 = predict_eps_cfg(x_euler, sigma_next_in)
            xt = xt + dt * 0.5 * (eps_hat + eps_hat_2)

        if debug and i in (0, 1, 2, 5, 10, 20, len(sigmas) - 3):
            print(f"[sampler] i={i:03d} sig={float(sigma):.4f} -> {float(sigma_next):.4f} xt std={xt.std().item():.3e}")

    # simple stats
    stats = {
        "xt_mean": float(xt.mean().detach().cpu()),
        "xt_std": float(xt.std().detach().cpu()),
        "xt_maxabs": float(xt.abs().max().detach().cpu()),
    }
    return xt, stats, step0


# -----------------------------
# Diagnostics C (cond sensitivity at sigma_max)
# -----------------------------
@torch.no_grad()
def cond_sensitivity_at_sigma(
    model: torch.nn.Module,
    z0: torch.Tensor,
    cond: Dict[str, torch.Tensor],
    sigma_scalar: float,
) -> Dict[str, float]:
    """
    Build xt = z0 + sigma*eps and compare eps predictions under:
      - true cond
      - shuffled cond
      - zero cond
    Returns mse + relative deltas (sqrt(mse)/rms(base)).
    """
    model.eval()
    device = z0.device

    sigma = torch.tensor(float(sigma_scalar), device=device)
    sigma_in = broadcast_sigma(sigma, z0)

    eps = torch.randn_like(z0)
    xt = z0 + sigma_in * eps

    eps_base = model.predict_eps(xt, sigma_in, cond=cond)
    eps_shuf = model.predict_eps(xt, sigma_in, cond=shuffle_cond(cond))
    eps_zero = model.predict_eps(xt, sigma_in, cond=zero_cond(cond))

    base_rms = rms(eps_base).clamp_min(1e-12)
    mse_shuf = (eps_base - eps_shuf).pow(2).mean()
    mse_zero = (eps_base - eps_zero).pow(2).mean()

    return {
        "sigma": float(sigma_scalar),
        "base_rms": float(base_rms.detach().cpu()),
        "mse_shuf": float(mse_shuf.detach().cpu()),
        "mse_zero": float(mse_zero.detach().cpu()),
        "rel_shuf": float((mse_shuf.sqrt() / base_rms).detach().cpu()),
        "rel_zero": float((mse_zero.sqrt() / base_rms).detach().cpu()),
    }


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dm_ckpt", type=str, required=True)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--rho", type=float, default=7.0)
    ap.add_argument("--cfg", type=float, default=1.0, help="CFG scale (for sampler). Use 1.0 for clean diagnostics.")
    ap.add_argument("--idx", type=int, default=0, help="Dataset index to use for A/B (single sample).")
    ap.add_argument("--sens_batch", type=int, default=4, help="Batch size for C (>=2 recommended).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", type=str, default="", help="If set, save a few npz files for inspection.")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # perf knobs
    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print("TF32 enabled")
        except Exception:
            pass

    # -------------------
    # Load DM checkpoint
    # -------------------
    dm = torch_load_trusted(args.dm_ckpt, map_location="cpu")

    H = int(dm["H"])
    W = int(dm["W"])
    T = int(dm["T"])
    schedule = dm.get("schedule", {})
    sigma_min = float(schedule.get("sigma_min", 0.02))
    sigma_max = float(schedule.get("sigma_max", 10.0))
    print(f"[dm] H={H} W={W} T={T} sigma_min={sigma_min} sigma_max={sigma_max}")

    # latent norm
    norm_lat, unnorm_lat, norm_info = build_latent_norm(dm, device=device)
    print("[latent_norm]", norm_info)

    # scaler
    fs = dm.get("flux_scaler", None)
    if fs is None:
        raise KeyError("dm checkpoint missing flux_scaler meta")
    scaler = FluxScaler(mode=str(fs["flux_transform_mode"]), scale=float(fs["flux_scale"]), eps=float(fs["flux_scaler_eps"]))
    print(f"[scaler] mode={scaler.mode} scale={scaler.scale:.6e} eps={scaler.eps:.1e}")

    # VAE ckpt
    vae_ckpt_path = dm.get("vae_ckpt", None)
    if vae_ckpt_path is None:
        raise KeyError("dm checkpoint missing vae_ckpt path")
    if not os.path.exists(vae_ckpt_path):
        raise FileNotFoundError(f"VAE ckpt not found: {vae_ckpt_path}")
    vae_ckpt = torch_load_trusted(vae_ckpt_path, map_location="cpu")

    vae = VAE3D(latent_dim=64, in_ch=2, out_ch=2, base_ch=32, num_downsamples=2).to(device)
    vae.load_state_dict(vae_ckpt["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    # UNet
    temb_ch = 512
    sig_embed = SigmaEmbedderSinCos(temb_ch)
    unet = Unet(
        in_dim=H // 4,
        in_ch=64,
        out_ch=64,
        seq_len=T,
        temb_ch=temb_ch,
        sig_embed=sig_embed,
        channels=[64, 128, 128, 128],
        attn_resolutions=[16, 8],
        num_res_blocks=2,
        dropout=0.1,
        cond_map_channels=3,
    ).to(device)
    edm_input_dims = tuple(dm.get("edm", {}).get("input_dims", (64, T, H // 4, W // 4)))
    model = EDMPrecond(net=unet, input_dims=edm_input_dims).to(device)
    load_dm_state_dict(model=model, unet=unet, state_dict=dm["state_dict"])

    model.eval()

    # -------------------
    # Load data (cached memmap)
    # -------------------
    # Use split.n if present, else fall back to something reasonable
    train_B = int(dm.get("split", {}).get("n", 4096))
    raw_flux, params_list = load_or_generate_heat_flux(
        H=H, W=W, T=T, B=train_B,
        include_T=False,
        save_every=128,
        seed=0,
    )
    raw_flux = raw_flux[:train_B]
    params_list = params_list[:train_B]
    dt_saved = float(params_list[0].get("dt_saved", 1.0))
    print("[data] B=", train_B, "dt_saved=", dt_saved)

    base_ds = LDMDataset(
        raw_flux=raw_flux,
        raw_T=None,
        params_list=params_list,
        scaler=scaler,
        T=T,
        H=H,
        W=W,
    )

    # ------------------------------------------
    # Get A/B single-sample tensors (idx)
    # ------------------------------------------
    idx = int(args.idx) % int(train_B)
    dl1 = DataLoader(Subset(base_ds, [idx]), batch_size=1, shuffle=False, collate_fn=collate_fn_ldm_T)
    x0_flux_trans, cond = next(iter(dl1))
    x0_flux_trans = x0_flux_trans.to(device)
    cond = {k: v.to(device) for k, v in cond.items()}
    cond = fix_cond_shapes(cond)

    with torch.no_grad():
        mu, _logvar = vae.encoder(x0_flux_trans)
        z0_raw = mu.float()
    z0 = norm_lat(z0_raw)  # what UNet was trained on (normalized)

    print(f"[sample idx={idx}] x0_flux_trans std={x0_flux_trans.std().item():.3e} | "
          f"z0_raw std={z0_raw.std().item():.3e} | z0_norm std={z0.std().item():.3e}")
    print("[cond keys]", list(cond.keys()))
    for k, v in cond.items():
        print(f"  cond[{k}] shape={tuple(v.shape)} dtype={v.dtype}")

    # Sigmas for generation
    sigmas_gen = karras_sigmas(
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        steps=int(args.steps),
        rho=float(args.rho),
        device=device,
    )

    # ------------------------------------------
    # (A) Cond used during generation?
    # ------------------------------------------
    print("\n================ (A) Cond used during generation? ================")
    xt0 = torch.randn_like(z0) * sigmas_gen[0]  # pure noise in *normalized latent space*

    # run with real cond (no CFG)
    z_c, st_c, step0_c = edm_heun_sampler_final(
        model=model,
        sigmas=sigmas_gen,
        xt=xt0.clone(),
        cond=cond,
        cfg_scale=1.0,
        cond_zero=None,
        debug=bool(args.debug),
    )

    # run with zero cond (no CFG)
    cond0 = zero_cond(cond)
    z_u, st_u, step0_u = edm_heun_sampler_final(
        model=model,
        sigmas=sigmas_gen,
        xt=xt0.clone(),
        cond=cond0,
        cfg_scale=1.0,
        cond_zero=None,
        debug=bool(args.debug),
    )

    diff_rms_lat = float(rms(z_c - z_u).detach().cpu())
    print(f"[A] z_cond   std={z_c.std().item():.3e} mean={z_c.mean().item():+.3e} maxabs={z_c.abs().max().item():.3e}")
    print(f"[A] z_zero   std={z_u.std().item():.3e} mean={z_u.mean().item():+.3e} maxabs={z_u.abs().max().item():.3e}")
    print(f"[A] diff(latent_norm) rms={diff_rms_lat:.3e} | rel={diff_rms_lat / (z_c.std().item()+1e-8):.3e}")

    # decode both to transformed flux for a more intuitive diff
    with torch.no_grad():
        zc_raw = unnorm_lat(z_c)
        zu_raw = unnorm_lat(z_u)
        flux_c = vae.decoder(zc_raw).float()
        flux_u = vae.decoder(zu_raw).float()

    diff_rms_flux = float(rms(flux_c - flux_u).detach().cpu())
    print(f"[A] flux_cond std={flux_c.std().item():.3e} mean={flux_c.mean().item():+.3e}")
    print(f"[A] flux_zero std={flux_u.std().item():.3e} mean={flux_u.mean().item():+.3e}")
    print(f"[A] diff(flux_trans) rms={diff_rms_flux:.3e} | rel={diff_rms_flux / (flux_c.std().item()+1e-8):.3e}")

    # also compare eps_cond vs eps_zero at step 0 (sigma_max)
    sigma0 = float(sigmas_gen[0].item())
    sigma0_in = broadcast_sigma(sigmas_gen[0], xt0)
    with torch.no_grad():
        eps_c0 = model.predict_eps(xt0, sigma0_in, cond=cond)
        eps_u0 = model.predict_eps(xt0, sigma0_in, cond=cond0)
    eps_delta = float(rms(eps_c0 - eps_u0).detach().cpu())
    print(f"[A-step0] sigma0={sigma0:.4f} rms(eps_cond - eps_zero)={eps_delta:.3e} | rel={eps_delta / (eps_c0.std().item()+1e-8):.3e}")

    # ------------------------------------------
    # (B) Does eps_hat look like xt/sigma at i=0?
    # ------------------------------------------
    print("\n================ (B) eps_hat ~ xt/sigma at step0? ================")
    xt_over_sigma = xt0 / sigma0_in

    with torch.no_grad():
        eps_hat_cond = model.predict_eps(xt0, sigma0_in, cond=cond)
        eps_hat_zero = model.predict_eps(xt0, sigma0_in, cond=cond0)

    ratio_cond = float((rms(eps_hat_cond - xt_over_sigma) / (rms(eps_hat_cond) + 1e-8)).detach().cpu())
    ratio_zero = float((rms(eps_hat_zero - xt_over_sigma) / (rms(eps_hat_zero) + 1e-8)).detach().cpu())

    print(f"[B] sigma0={sigma0:.4f}")
    print(f"[B] ratio_cond = rms(eps - xt/sigma)/rms(eps) = {ratio_cond:.3e}")
    print(f"[B] ratio_zero = rms(eps - xt/sigma)/rms(eps) = {ratio_zero:.3e}")
    print("    (Tiny ratio => eps≈xt/sigma => x0_hat≈0 behavior.)")

    # ------------------------------------------
    # (C) Cond sensitivity at sigma_max using xt=z0+sigma*eps
    # ------------------------------------------
    print("\n================ (C) Cond sensitivity at sigma_max ================")
    sens_B = max(int(args.sens_batch), 2)
    rng = np.random.default_rng(int(args.seed))
    # pick a few indices including idx, but make sure we have enough
    picks = [idx] + [int(x) for x in rng.integers(0, train_B, size=sens_B - 1)]
    dlb = DataLoader(Subset(base_ds, picks), batch_size=sens_B, shuffle=False, collate_fn=collate_fn_ldm_T)
    xb, cb = next(iter(dlb))
    xb = xb.to(device)
    cb = {k: v.to(device) for k, v in cb.items()}
    cb = fix_cond_shapes(cb)

    with torch.no_grad():
        mu_b, _ = vae.encoder(xb)
        z0b_raw = mu_b.float()
    z0b = norm_lat(z0b_raw)
    for s in [10.0, 7.0, 5.0, 3.0, 2.0, 1.0, 0.5, 0.2]:
        m = cond_sensitivity_at_sigma(model, z0b, cb, sigma_scalar=s)
        print(f"sigma={s:>4} rel_zero={m['rel_zero']:.3e} rel_shuf={m['rel_shuf']:.3e}")
    metrics_C = cond_sensitivity_at_sigma(
        model=model,
        z0=z0b,
        cond=cb,
        sigma_scalar=sigma_max,
    )
    print(
        f"[C] sigma={metrics_C['sigma']:.4f} base_rms={metrics_C['base_rms']:.3e} "
        f"mse_shuf={metrics_C['mse_shuf']:.3e} rel_shuf={metrics_C['rel_shuf']:.3e} "
        f"mse_zero={metrics_C['mse_zero']:.3e} rel_zero={metrics_C['rel_zero']:.3e}"
    )
    print("    (If rel_* ~ 0, conditioning has little effect at sigma_max.)")

    # ------------------------------------------
    # Optional: save a couple npz for your plot script
    # ------------------------------------------
    if str(args.out_dir).strip():
        out_dir = args.out_dir
    else:
        out_dir = os.path.join("outputs", "dm_diag", datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)

    # Save GT vs gen_cond and GT vs gen_zero for quick visualization
    flux_gt_np = x0_flux_trans[0].permute(1, 0, 2, 3).detach().cpu().numpy().astype(np.float32)

    flux_c_np = flux_c[0].permute(1, 0, 2, 3).detach().cpu().numpy().astype(np.float32)
    flux_u_np = flux_u[0].permute(1, 0, 2, 3).detach().cpu().numpy().astype(np.float32)

    f_cond = f"gen_cond_idx{idx:05d}.npz"
    f_zero = f"gen_zero_idx{idx:05d}.npz"

    np.savez_compressed(
        os.path.join(out_dir, f_cond),
        flux_gt=flux_gt_np,
        flux_pred=flux_c_np,
        real_index=int(idx),
        dt_saved=float(dt_saved),
        mode="gen_cond",
        sigma_max=float(sigma_max),
        steps=int(args.steps),
        rho=float(args.rho),
        cfg=1.0,
    )
    np.savez_compressed(
        os.path.join(out_dir, f_zero),
        flux_gt=flux_gt_np,
        flux_pred=flux_u_np,
        real_index=int(idx),
        dt_saved=float(dt_saved),
        mode="gen_zero",
        sigma_max=float(sigma_max),
        steps=int(args.steps),
        rho=float(args.rho),
        cfg=1.0,
    )

    manifest = {
        "items": [
            {"npz": f_cond, "real_index": int(idx), "mode": "gen_cond", "dt_saved": float(dt_saved)},
            {"npz": f_zero, "real_index": int(idx), "mode": "gen_zero", "dt_saved": float(dt_saved)},
        ],
        "notes": {
            "dm_ckpt": args.dm_ckpt,
            "sigma_min": float(sigma_min),
            "sigma_max": float(sigma_max),
            "latent_norm": norm_info,
            "A_diff_lat_rms": float(diff_rms_lat),
            "A_diff_flux_rms": float(diff_rms_flux),
            "A_step0_eps_delta_rms": float(eps_delta),
            "B_ratio_cond": float(ratio_cond),
            "B_ratio_zero": float(ratio_zero),
            "C_metrics": metrics_C,
        },
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n[saved]", out_dir)
    print("Now you can run e.g.:")
    print(f"  python -m src.plot_preds --in_dir {out_dir} --mode side_by_side")


if __name__ == "__main__":
    main()