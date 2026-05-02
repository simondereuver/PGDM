
from __future__ import annotations

import argparse
import itertools
import json
import os
from dataclasses import asdict
from datetime import datetime
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from src.corrector.potential_corrector import PotentialCorrector3D, PotentialCorrectorConfig
from src.data.gravity_dataloader import (
    GravityLDMDataset,
    collate_fn_gravity,
    load_or_generate_gravity_potential,
)
from src.data.gravity_scaling import PotentialScaler
from src.diffusion.VAE import VAE3D
from src.diffusion.diffusion import edm_heun_sampler
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.model_unet import Unet
from src.equations.gravity.solver import evaluate_newtonian_potential_grid


def parse_int_list(text: str | None, default: Sequence[int]) -> list[int]:
    if text is None or str(text).strip() == "":
        return [int(x) for x in default]
    out: list[int] = []
    for item in str(text).split(","):
        s = item.strip()
        if s:
            out.append(int(float(s)))
    return out


def parse_float_list(text: str | None, default: Sequence[float]) -> list[float]:
    if text is None or str(text).strip() == "":
        return [float(x) for x in default]
    out: list[float] = []
    for item in str(text).split(","):
        s = item.strip()
        if s:
            out.append(float(s))
    return out


def load_potential_scaler_from_ckpt(ckpt: dict) -> tuple[PotentialScaler, dict]:
    try:
        scaler = PotentialScaler.from_state_dict(ckpt)
        meta = scaler.state_dict() if hasattr(scaler, "state_dict") else {}
        return scaler, meta
    except Exception:
        if "potential_scaler" not in ckpt:
            raise
        scaler = PotentialScaler.from_state_dict(ckpt["potential_scaler"])
        meta = ckpt["potential_scaler"]
        return scaler, meta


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

    mean = float(ln["global"]["mean"])
    std = max(float(ln["global"]["std"]), 1e-6)

    def norm(z_raw: torch.Tensor) -> torch.Tensor:
        return (z_raw - mean) / std

    def unnorm(z_n: torch.Tensor) -> torch.Tensor:
        return z_n * std + mean

    return norm, unnorm, "global"


def load_dm_state_dict(model: torch.nn.Module, state_dict: dict) -> None:
    model.load_state_dict(state_dict, strict=True)


def karras_sigmas(sigma_min: float, sigma_max: float, steps: int, rho: float, device) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be > 0")
    ramp = torch.linspace(0, 1, steps, device=device)
    inv_rho = 1.0 / rho
    sig = (sigma_max ** inv_rho + ramp * (sigma_min ** inv_rho - sigma_max ** inv_rho)) ** rho
    return torch.cat([sig, sig.new_zeros(1)], dim=0)


def assert_cond_ok(cond: Dict[str, torch.Tensor], *, cond_map_channels: int, cond_vec_dim: int) -> None:
    if "maps" not in cond or "vec" not in cond:
        raise KeyError(f"cond keys={list(cond.keys())}")
    maps = cond["maps"]
    vec = cond["vec"]
    if maps.ndim != 4:
        raise ValueError(f"cond['maps'] shape {tuple(maps.shape)}")
    if vec.ndim != 2:
        raise ValueError(f"cond['vec'] shape {tuple(vec.shape)}")
    if maps.shape[1] != cond_map_channels:
        raise ValueError(f"cond['maps'] channels {maps.shape[1]} != {cond_map_channels}")
    if vec.shape[1] != cond_vec_dim:
        raise ValueError(f"cond['vec'] dim {vec.shape[1]} != {cond_vec_dim}")


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).ravel()
    bb = np.asarray(b, dtype=np.float64).ravel()
    mask = np.isfinite(aa) & np.isfinite(bb)
    aa = aa[mask]
    bb = bb[mask]
    if aa.size < 2:
        return float("nan")
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    sa = float(np.sqrt(np.mean(aa * aa)))
    sb = float(np.sqrt(np.mean(bb * bb)))
    if sa < 1e-12 or sb < 1e-12:
        return float("nan")
    return float(np.mean((aa / sa) * (bb / sb)))


def mse(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    return float(np.mean((aa - bb) ** 2))


def maybe_crop_tc(x_thwc: np.ndarray, h0: int, h1: int, w0: int, w1: int) -> np.ndarray:
    if h0 < 0 or h1 <= h0 or w0 < 0 or w1 <= w0:
        return x_thwc
    return x_thwc[:, :, h0:h1, w0:w1]


def maybe_crop_t_hw(x_thw: np.ndarray, h0: int, h1: int, w0: int, w1: int) -> np.ndarray:
    if h0 < 0 or h1 <= h0 or w0 < 0 or w1 <= w0:
        return x_thw
    return x_thw[:, h0:h1, w0:w1]


def apply_physical_corrector(
    corrector: PotentialCorrector3D | None,
    phi_phys_np: np.ndarray,  # (T,1,H,W)
    cond: dict,
    device: torch.device,
) -> np.ndarray:
    if corrector is None:
        return phi_phys_np

    phi_t = torch.from_numpy(phi_phys_np).permute(1, 0, 2, 3).unsqueeze(0).to(device)
    cond_corr = {"maps": cond["maps"], "vec": cond["vec"]}

    with torch.no_grad():
        phi_corr_t = corrector(phi_t, cond_corr)

    return (
        phi_corr_t[0]
        .permute(1, 0, 2, 3)
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )


def build_true_potential_from_positions(
    positions_gt: np.ndarray,  # (T,2,2)
    masses: np.ndarray,        # (2,)
    *,
    H: int,
    W: int,
    dx: float,
    G: float,
) -> np.ndarray:
    out = np.zeros((positions_gt.shape[0], H, W), dtype=np.float32)
    for t in range(positions_gt.shape[0]):
        out[t] = evaluate_newtonian_potential_grid(
            positions_xy=positions_gt[t],
            masses=masses,
            Nx=W,
            Ny=H,
            dx=dx,
            G=G,
            potential_softening=0.0,
        ).astype(np.float32)
    return out


def extract_two_minima_positions(
    phi_t_hw: np.ndarray,  # (T,H,W)
    *,
    dx: float,
    exclusion_radius_pix: int = 4,
) -> np.ndarray:
    T, H, W = phi_t_hw.shape
    out = np.zeros((T, 2, 2), dtype=np.float32)

    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")

    for t in range(T):
        frame = np.asarray(phi_t_hw[t], dtype=np.float64).copy()

        idx1 = int(np.argmin(frame))
        y1, x1 = np.unravel_index(idx1, frame.shape)
        out[t, 0] = np.array([x1 * dx, y1 * dx], dtype=np.float32)

        rr2 = (ys - y1) ** 2 + (xs - x1) ** 2
        frame[rr2 <= exclusion_radius_pix ** 2] = np.inf

        idx2 = int(np.argmin(frame))
        y2, x2 = np.unravel_index(idx2, frame.shape)
        out[t, 1] = np.array([x2 * dx, y2 * dx], dtype=np.float32)

    return out


def two_body_position_mae(pred_pos: np.ndarray, gt_pos: np.ndarray) -> float:
    pred_pos = np.asarray(pred_pos, dtype=np.float64)
    gt_pos = np.asarray(gt_pos, dtype=np.float64)

    d00 = np.linalg.norm(pred_pos[:, 0] - gt_pos[:, 0], axis=-1)
    d01 = np.linalg.norm(pred_pos[:, 0] - gt_pos[:, 1], axis=-1)
    d10 = np.linalg.norm(pred_pos[:, 1] - gt_pos[:, 0], axis=-1)
    d11 = np.linalg.norm(pred_pos[:, 1] - gt_pos[:, 1], axis=-1)

    assign_a = 0.5 * (d00 + d11)
    assign_b = 0.5 * (d01 + d10)
    best = np.minimum(assign_a, assign_b)
    return float(np.mean(best))


def to_np_sequence(x0_phi_trans: torch.Tensor) -> np.ndarray:
    return (
        x0_phi_trans[0]
        .permute(1, 0, 2, 3)
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )  # (T,1,H,W)


def build_dm(dm_ckpt: dict, device: torch.device) -> EDMPrecond:
    H = int(dm_ckpt["H"])
    W = int(dm_ckpt["W"])
    T = int(dm_ckpt["T"])

    sig_embed = SigmaEmbedderSinCos(512)
    unet = Unet(
        in_dim=H // 4,
        in_ch=64,
        out_ch=64,
        seq_len=T,
        temb_ch=512,
        sig_embed=sig_embed,
        channels=[64, 128, 128, 128],
        attn_resolutions=[16, 8],
        num_res_blocks=2,
        dropout=0.1,
        cond_map_channels=8,
        cond_vec_dim=10,
    ).to(device)

    input_dims = tuple(dm_ckpt.get("edm", {}).get("input_dims", (64, T, H // 4, W // 4)))
    model = EDMPrecond(net=unet, input_dims=input_dims).to(device)
    load_dm_state_dict(model, dm_ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def build_vae(vae_ckpt_path: str, device: torch.device) -> VAE3D:
    ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)
    vae = VAE3D(latent_dim=64, in_ch=1, out_ch=1, base_ch=32, num_downsamples=2).to(device)
    vae.load_state_dict(ckpt["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


def build_corrector(corrector_ckpt: str | None, device: torch.device) -> PotentialCorrector3D | None:
    if not corrector_ckpt:
        return None
    ckp = torch.load(corrector_ckpt, map_location="cpu", weights_only=False)
    cfg = PotentialCorrectorConfig(**ckp["model_cfg"])
    model = PotentialCorrector3D(cfg).to(device)
    model.load_state_dict(ckp["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def get_one_sample(base_ds: GravityLDMDataset, idx: int, device: torch.device):
    dl = DataLoader(Subset(base_ds, [idx]), batch_size=1, shuffle=False, collate_fn=collate_fn_gravity)
    x0_phi_trans, cond, positions_gt = next(iter(dl))
    x0_phi_trans = x0_phi_trans.to(device)
    positions_gt = positions_gt.to(device)
    cond = {k: v.to(device) for k, v in cond.items()}
    assert_cond_ok(cond, cond_map_channels=8, cond_vec_dim=10)
    return x0_phi_trans, cond, positions_gt


@torch.no_grad()
def encode_gt_latent(vae: VAE3D, x0_phi_trans: torch.Tensor, norm_lat):
    mu, _ = vae.encoder(x0_phi_trans)
    z_raw = mu.float()
    z = norm_lat(z_raw)
    return z, z_raw


@torch.no_grad()
def sample_generation(
    *,
    model: EDMPrecond,
    vae: VAE3D,
    scaler: PotentialScaler,
    unnorm_lat,
    cond: dict,
    T: int,
    H: int,
    W: int,
    steps: int,
    rho: float,
    sigma_min: float,
    sigma_max: float,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    sigmas = karras_sigmas(sigma_min=sigma_min, sigma_max=sigma_max, steps=steps, rho=rho, device=device)
    xt0 = torch.randn((1, 64, T, H // 4, W // 4), device=device) * sigmas[0]
    z_gen = edm_heun_sampler(model=model, sigmas=sigmas, xt=xt0, cond=cond)
    z_raw = unnorm_lat(z_gen)
    phi_trans = vae.decoder(z_raw).float()
    phi_trans_np = (
        phi_trans[0].permute(1, 0, 2, 3).detach().cpu().numpy().astype(np.float32)
    )
    return scaler.inverse_np(phi_trans_np)  # (T,1,H,W)


@torch.no_grad()
def sample_reconstruction(
    *,
    model: EDMPrecond,
    vae: VAE3D,
    scaler: PotentialScaler,
    norm_lat,
    unnorm_lat,
    x0_phi_trans: torch.Tensor,
    steps: int,
    rho: float,
    sigma_min: float,
    sigma_recon: float,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    z0, _ = encode_gt_latent(vae, x0_phi_trans, norm_lat)
    sigmas = karras_sigmas(sigma_min=sigma_min, sigma_max=sigma_recon, steps=steps, rho=rho, device=device)
    eps = torch.randn_like(z0)
    xt0 = z0 + sigmas[0] * eps
    dummy_cond = None
    return_xt = edm_heun_sampler  # keep line readable
    # cond is passed by caller through closure below not here

    raise RuntimeError("sample_reconstruction should be called via sample_reconstruction_with_cond")


@torch.no_grad()
def sample_reconstruction_with_cond(
    *,
    model: EDMPrecond,
    vae: VAE3D,
    scaler: PotentialScaler,
    norm_lat,
    unnorm_lat,
    x0_phi_trans: torch.Tensor,
    cond: dict,
    steps: int,
    rho: float,
    sigma_min: float,
    sigma_recon: float,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    z0, _ = encode_gt_latent(vae, x0_phi_trans, norm_lat)
    sigmas = karras_sigmas(sigma_min=sigma_min, sigma_max=sigma_recon, steps=steps, rho=rho, device=device)
    eps = torch.randn_like(z0)
    xt0 = z0 + sigmas[0] * eps
    z_rec = edm_heun_sampler(model=model, sigmas=sigmas, xt=xt0, cond=cond)
    z_raw = unnorm_lat(z_rec)
    phi_trans = vae.decoder(z_raw).float()
    phi_trans_np = (
        phi_trans[0].permute(1, 0, 2, 3).detach().cpu().numpy().astype(np.float32)
    )
    return scaler.inverse_np(phi_trans_np)  # (T,1,H,W)


def compute_metrics(
    *,
    phi_pred_phys: np.ndarray,     # (T,1,H,W)
    phi_gt_phys: np.ndarray,       # (T,1,H,W)
    phi_true_phys: np.ndarray,     # (T,H,W)
    positions_gt: np.ndarray,      # (T,2,2)
    dx: float,
    exclusion_radius_pix: int,
    h0: int,
    h1: int,
    w0: int,
    w1: int,
    label: str,
) -> dict:
    phi_pred_hw = maybe_crop_t_hw(phi_pred_phys[:, 0], h0, h1, w0, w1)
    phi_gt_hw = maybe_crop_t_hw(phi_gt_phys[:, 0], h0, h1, w0, w1)
    phi_true_hw = maybe_crop_t_hw(phi_true_phys, h0, h1, w0, w1)

    pred_pos = extract_two_minima_positions(phi_pred_hw, dx=dx, exclusion_radius_pix=exclusion_radius_pix)
    gt_from_phi_pos = extract_two_minima_positions(phi_gt_hw, dx=dx, exclusion_radius_pix=exclusion_radius_pix)
    true_from_formula_pos = extract_two_minima_positions(phi_true_hw, dx=dx, exclusion_radius_pix=exclusion_radius_pix)

    # Shift GT positions if crop is active, because cropped coordinates should be in cropped frame.
    pos_ref = np.asarray(positions_gt, dtype=np.float32).copy()
    if h0 >= 0 and h1 > h0 and w0 >= 0 and w1 > w0:
        pos_ref[:, :, 0] -= float(w0) * float(dx)
        pos_ref[:, :, 1] -= float(h0) * float(dx)

    return {
        f"{label}_corr_vs_gt": pearson_corr(phi_pred_hw, phi_gt_hw),
        f"{label}_corr_vs_true_newton": pearson_corr(phi_pred_hw, phi_true_hw),
        f"{label}_mse_vs_gt": mse(phi_pred_hw, phi_gt_hw),
        f"{label}_mse_vs_true_newton": mse(phi_pred_hw, phi_true_hw),
        f"{label}_minima_mae_vs_positions": two_body_position_mae(pred_pos, pos_ref),
        f"{label}_gt_minima_mae_vs_positions": two_body_position_mae(gt_from_phi_pos, pos_ref),
        f"{label}_true_minima_mae_vs_positions": two_body_position_mae(true_from_formula_pos, pos_ref),
    }


def compare_same_vs_diff_condition(
    *,
    model: EDMPrecond,
    vae: VAE3D,
    scaler: PotentialScaler,
    unnorm_lat,
    cond_a: dict,
    cond_b: dict,
    T: int,
    H: int,
    W: int,
    sigma_min: float,
    sigma_max: float,
    steps: int,
    rho: float,
    same_cond_seeds: Sequence[int],
    corrector: PotentialCorrector3D | None,
    device: torch.device,
    h0: int,
    h1: int,
    w0: int,
    w1: int,
) -> dict:
    same_samples_raw: list[np.ndarray] = []
    same_samples_corr: list[np.ndarray] = []

    for sd in same_cond_seeds:
        raw = sample_generation(
            model=model,
            vae=vae,
            scaler=scaler,
            unnorm_lat=unnorm_lat,
            cond=cond_a,
            T=T,
            H=H,
            W=W,
            steps=steps,
            rho=rho,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            seed=int(sd),
            device=device,
        )
        cor = apply_physical_corrector(corrector, raw, cond_a, device)
        same_samples_raw.append(maybe_crop_t_hw(raw[:, 0], h0, h1, w0, w1))
        same_samples_corr.append(maybe_crop_t_hw(cor[:, 0], h0, h1, w0, w1))

    pair_corr_same_raw: list[float] = []
    pair_corr_same_corr: list[float] = []
    for i, j in itertools.combinations(range(len(same_samples_raw)), 2):
        pair_corr_same_raw.append(pearson_corr(same_samples_raw[i], same_samples_raw[j]))
        pair_corr_same_corr.append(pearson_corr(same_samples_corr[i], same_samples_corr[j]))

    seed0 = int(same_cond_seeds[0]) if len(same_cond_seeds) > 0 else 0
    diff_a_raw = sample_generation(
        model=model,
        vae=vae,
        scaler=scaler,
        unnorm_lat=unnorm_lat,
        cond=cond_a,
        T=T,
        H=H,
        W=W,
        steps=steps,
        rho=rho,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        seed=seed0,
        device=device,
    )
    diff_b_raw = sample_generation(
        model=model,
        vae=vae,
        scaler=scaler,
        unnorm_lat=unnorm_lat,
        cond=cond_b,
        T=T,
        H=H,
        W=W,
        steps=steps,
        rho=rho,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        seed=seed0,
        device=device,
    )

    diff_a_corr = apply_physical_corrector(corrector, diff_a_raw, cond_a, device)
    diff_b_corr = apply_physical_corrector(corrector, diff_b_raw, cond_b, device)

    diff_raw = pearson_corr(
        maybe_crop_t_hw(diff_a_raw[:, 0], h0, h1, w0, w1),
        maybe_crop_t_hw(diff_b_raw[:, 0], h0, h1, w0, w1),
    )
    diff_corr = pearson_corr(
        maybe_crop_t_hw(diff_a_corr[:, 0], h0, h1, w0, w1),
        maybe_crop_t_hw(diff_b_corr[:, 0], h0, h1, w0, w1),
    )

    return {
        "same_cond_pairwise_corr_raw_mean": float(np.nanmean(pair_corr_same_raw)) if pair_corr_same_raw else float("nan"),
        "same_cond_pairwise_corr_corr_mean": float(np.nanmean(pair_corr_same_corr)) if pair_corr_same_corr else float("nan"),
        "different_cond_same_seed_corr_raw": diff_raw,
        "different_cond_same_seed_corr_corr": diff_corr,
    }


def main():
    ap = argparse.ArgumentParser(
        description="Diagnostics for gravity DM failure modes: recon basin, generation quality, condition usage, corrector harm, and minima tracking."
    )
    ap.add_argument("--dm_ckpt", type=str, required=True)
    ap.add_argument("--corrector_ckpt", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--split_npz", type=str, default="")
    ap.add_argument("--split_name", type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument("--B", type=int, default=4096)
    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps_gen_list", type=str, default="20,40,80,120")
    ap.add_argument("--sigma_recon_list", type=str, default="0.1,0.5,1.0,2.0,4.0")
    ap.add_argument("--same_cond_seeds", type=str, default="0,1,2")
    ap.add_argument("--rho", type=float, default=7.0)
    ap.add_argument("--G", type=float, default=1.0)
    ap.add_argument("--h0", type=int, default=-1)
    ap.add_argument("--h1", type=int, default=-1)
    ap.add_argument("--w0", type=int, default=-1)
    ap.add_argument("--w1", type=int, default=-1)
    ap.add_argument("--exclusion_radius_pix", type=int, default=4)
    args = ap.parse_args()

    rng = np.random.default_rng(int(args.seed))
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dm = torch.load(args.dm_ckpt, map_location="cpu", weights_only=False)

    H = int(dm["H"])
    W = int(dm["W"])
    T = int(dm["T"])
    sigma_min = float(dm["schedule"]["sigma_min"])
    sigma_max = float(dm["schedule"]["sigma_max"])

    if not args.out_dir:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.out_dir = os.path.join("outputs", "gravity_dm_diagnostics", run_id)
    os.makedirs(args.out_dir, exist_ok=True)

    split_npz = str(args.split_npz).strip() or str(dm.get("split", {}).get("path", "")).strip()
    if split_npz:
        B_source = int(dm.get("split", {}).get("n", args.B))
    else:
        B_source = int(args.B)

    vae_ckpt_path = dm["vae_ckpt"]
    vae_raw = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)
    scaler_meta = dm.get("potential_scaler", None)
    if scaler_meta is None:
        scaler, scaler_meta = load_potential_scaler_from_ckpt(vae_raw)
    else:
        scaler, scaler_meta = load_potential_scaler_from_ckpt(dm)

    model = build_dm(dm, device=device)
    vae = build_vae(vae_ckpt_path, device=device)
    corrector = build_corrector(args.corrector_ckpt.strip() or None, device=device)
    norm_lat, unnorm_lat, norm_mode = make_latent_norm_fns(dm, device)

    raw_phi, raw_positions, params_list = load_or_generate_gravity_potential(
        H=H,
        W=W,
        T=T,
        B=B_source,
        include_positions=True,
        seed=0,
        generation_chunk_size=32,
    )

    base_ds = GravityLDMDataset(
        raw_phi=raw_phi[:B_source],
        raw_positions=raw_positions[:B_source],
        params_list=params_list[:B_source],
        scaler=scaler,
        T=T,
        H=H,
        W=W,
    )

    if split_npz:
        if not os.path.exists(split_npz):
            raise FileNotFoundError(f"Split file not found: {split_npz}")
        zsplit = np.load(split_npz)
        split_indices = np.asarray(zsplit[args.split_name], dtype=np.int64)
        if split_indices.size == 0:
            raise RuntimeError(f"Split '{args.split_name}' is empty.")
        if int(args.n_samples) > len(split_indices):
            raise ValueError(f"n_samples={args.n_samples} exceeds split size {len(split_indices)}")
        picked = rng.choice(split_indices, size=int(args.n_samples), replace=False).tolist()
    else:
        all_idx = np.arange(len(base_ds))
        picked = rng.choice(all_idx, size=int(args.n_samples), replace=False).tolist()

    steps_gen_list = parse_int_list(args.steps_gen_list, default=[20, 40, 80, 120])
    sigma_recon_list = parse_float_list(args.sigma_recon_list, default=[0.1, 0.5, 1.0, 2.0, 4.0])
    same_cond_seeds = parse_int_list(args.same_cond_seeds, default=[0, 1, 2])

    recon_rows: list[dict] = []
    gen_rows: list[dict] = []
    condition_rows: list[dict] = []

    print(f"[device] {device}")
    print(f"[latent_norm] {norm_mode}")
    print(f"[picked] {picked}")

    all_samples = []
    for idx in picked:
        x0_phi_trans, cond, positions_gt_t = get_one_sample(base_ds, idx, device)
        phi_gt_trans_np = to_np_sequence(x0_phi_trans)
        phi_gt_phys_np = scaler.inverse_np(phi_gt_trans_np)  # (T,1,H,W)

        positions_gt_np = np.asarray(params_list[idx]["_positions"], dtype=np.float32)
        masses_np = np.asarray(cond["masses"][0].detach().cpu().numpy(), dtype=np.float32)
        dx = float(params_list[idx]["dx"])
        phi_true_np = build_true_potential_from_positions(
            positions_gt_np,
            masses_np,
            H=H,
            W=W,
            dx=dx,
            G=float(args.G),
        )

        all_samples.append((idx, x0_phi_trans, cond, positions_gt_np, phi_gt_phys_np, phi_true_np, dx))

    # Recon sigma sweep
    for idx, x0_phi_trans, cond, positions_gt_np, phi_gt_phys_np, phi_true_np, dx in all_samples:
        for sigma_recon in sigma_recon_list:
            raw = sample_reconstruction_with_cond(
                model=model,
                vae=vae,
                scaler=scaler,
                norm_lat=norm_lat,
                unnorm_lat=unnorm_lat,
                x0_phi_trans=x0_phi_trans,
                cond=cond,
                steps=max(steps_gen_list),
                rho=float(args.rho),
                sigma_min=sigma_min,
                sigma_recon=float(sigma_recon),
                seed=int(args.seed),
                device=device,
            )
            cor = apply_physical_corrector(corrector, raw, cond, device)

            row = {
                "index": int(idx),
                "test": "recon_sigma_sweep",
                "sigma_recon": float(sigma_recon),
                "steps": int(max(steps_gen_list)),
                "dx": float(dx),
                "G": float(args.G),
            }
            row.update(
                compute_metrics(
                    phi_pred_phys=raw,
                    phi_gt_phys=phi_gt_phys_np,
                    phi_true_phys=phi_true_np,
                    positions_gt=positions_gt_np,
                    dx=dx,
                    exclusion_radius_pix=int(args.exclusion_radius_pix),
                    h0=int(args.h0),
                    h1=int(args.h1),
                    w0=int(args.w0),
                    w1=int(args.w1),
                    label="raw",
                )
            )
            row.update(
                compute_metrics(
                    phi_pred_phys=cor,
                    phi_gt_phys=phi_gt_phys_np,
                    phi_true_phys=phi_true_np,
                    positions_gt=positions_gt_np,
                    dx=dx,
                    exclusion_radius_pix=int(args.exclusion_radius_pix),
                    h0=int(args.h0),
                    h1=int(args.h1),
                    w0=int(args.w0),
                    w1=int(args.w1),
                    label="corr",
                )
            )
            row["delta_corr_vs_gt"] = row["corr_corr_vs_gt"] - row["raw_corr_vs_gt"]
            row["delta_corr_vs_true_newton"] = row["corr_corr_vs_true_newton"] - row["raw_corr_vs_true_newton"]
            recon_rows.append(row)
            print(
                f"[recon idx={idx} sigma={sigma_recon}] "
                f"raw↔gt={row['raw_corr_vs_gt']:.4f} corr↔gt={row['corr_corr_vs_gt']:.4f} "
                f"raw_min_mae={row['raw_minima_mae_vs_positions']:.3f} corr_min_mae={row['corr_minima_mae_vs_positions']:.3f}"
            )

    # Generation step sweep
    for idx, x0_phi_trans, cond, positions_gt_np, phi_gt_phys_np, phi_true_np, dx in all_samples:
        for steps in steps_gen_list:
            raw = sample_generation(
                model=model,
                vae=vae,
                scaler=scaler,
                unnorm_lat=unnorm_lat,
                cond=cond,
                T=T,
                H=H,
                W=W,
                steps=int(steps),
                rho=float(args.rho),
                sigma_min=sigma_min,
                sigma_max=sigma_max,
                seed=int(args.seed),
                device=device,
            )
            cor = apply_physical_corrector(corrector, raw, cond, device)

            row = {
                "index": int(idx),
                "test": "gen_step_sweep",
                "steps": int(steps),
                "rho": float(args.rho),
                "dx": float(dx),
                "G": float(args.G),
            }
            row.update(
                compute_metrics(
                    phi_pred_phys=raw,
                    phi_gt_phys=phi_gt_phys_np,
                    phi_true_phys=phi_true_np,
                    positions_gt=positions_gt_np,
                    dx=dx,
                    exclusion_radius_pix=int(args.exclusion_radius_pix),
                    h0=int(args.h0),
                    h1=int(args.h1),
                    w0=int(args.w0),
                    w1=int(args.w1),
                    label="raw",
                )
            )
            row.update(
                compute_metrics(
                    phi_pred_phys=cor,
                    phi_gt_phys=phi_gt_phys_np,
                    phi_true_phys=phi_true_np,
                    positions_gt=positions_gt_np,
                    dx=dx,
                    exclusion_radius_pix=int(args.exclusion_radius_pix),
                    h0=int(args.h0),
                    h1=int(args.h1),
                    w0=int(args.w0),
                    w1=int(args.w1),
                    label="corr",
                )
            )
            row["delta_corr_vs_gt"] = row["corr_corr_vs_gt"] - row["raw_corr_vs_gt"]
            row["delta_corr_vs_true_newton"] = row["corr_corr_vs_true_newton"] - row["raw_corr_vs_true_newton"]
            gen_rows.append(row)
            print(
                f"[gen idx={idx} steps={steps}] "
                f"raw↔gt={row['raw_corr_vs_gt']:.4f} corr↔gt={row['corr_corr_vs_gt']:.4f} "
                f"raw_min_mae={row['raw_minima_mae_vs_positions']:.3f} corr_min_mae={row['corr_minima_mae_vs_positions']:.3f}"
            )

    # Condition-use test: compare same-condition different seeds vs different-condition same seed
    if len(all_samples) >= 2:
        cond_a_idx, _, cond_a, *_ = all_samples[0]
        cond_b_idx, _, cond_b, *_ = all_samples[1]
        cond_test = compare_same_vs_diff_condition(
            model=model,
            vae=vae,
            scaler=scaler,
            unnorm_lat=unnorm_lat,
            cond_a=cond_a,
            cond_b=cond_b,
            T=T,
            H=H,
            W=W,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            steps=max(steps_gen_list),
            rho=float(args.rho),
            same_cond_seeds=same_cond_seeds,
            corrector=corrector,
            device=device,
            h0=int(args.h0),
            h1=int(args.h1),
            w0=int(args.w0),
            w1=int(args.w1),
        )
        cond_test["test"] = "condition_use"
        cond_test["cond_a_index"] = int(cond_a_idx)
        cond_test["cond_b_index"] = int(cond_b_idx)
        cond_test["same_cond_seeds"] = ",".join(str(x) for x in same_cond_seeds)
        cond_test["steps"] = int(max(steps_gen_list))
        condition_rows.append(cond_test)

        print(
            "[condition_use] "
            f"same-cond raw={cond_test['same_cond_pairwise_corr_raw_mean']:.4f} "
            f"diff-cond raw={cond_test['different_cond_same_seed_corr_raw']:.4f} | "
            f"same-cond corr={cond_test['same_cond_pairwise_corr_corr_mean']:.4f} "
            f"diff-cond corr={cond_test['different_cond_same_seed_corr_corr']:.4f}"
        )

    # Save outputs
    recon_df = pd.DataFrame(recon_rows)
    gen_df = pd.DataFrame(gen_rows)
    cond_df = pd.DataFrame(condition_rows)

    recon_csv = os.path.join(args.out_dir, "recon_sigma_sweep.csv")
    gen_csv = os.path.join(args.out_dir, "gen_step_sweep.csv")
    cond_csv = os.path.join(args.out_dir, "condition_use.csv")

    recon_df.to_csv(recon_csv, index=False)
    gen_df.to_csv(gen_csv, index=False)
    cond_df.to_csv(cond_csv, index=False)

    summary = {
        "dm_ckpt": args.dm_ckpt,
        "corrector_ckpt": args.corrector_ckpt,
        "device": str(device),
        "latent_norm_mode": norm_mode,
        "picked_indices": [int(x) for x in picked],
        "steps_gen_list": [int(x) for x in steps_gen_list],
        "sigma_recon_list": [float(x) for x in sigma_recon_list],
        "same_cond_seeds": [int(x) for x in same_cond_seeds],
        "crop": {"h0": int(args.h0), "h1": int(args.h1), "w0": int(args.w0), "w1": int(args.w1)},
        "exclusion_radius_pix": int(args.exclusion_radius_pix),
        "means": {
            "recon": recon_df.mean(numeric_only=True).to_dict() if len(recon_df) else {},
            "generation": gen_df.mean(numeric_only=True).to_dict() if len(gen_df) else {},
            "condition_use": cond_df.mean(numeric_only=True).to_dict() if len(cond_df) else {},
        },
    }

    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[saved] {recon_csv}")
    print(f"[saved] {gen_csv}")
    print(f"[saved] {cond_csv}")
    print(f"[saved] {os.path.join(args.out_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
