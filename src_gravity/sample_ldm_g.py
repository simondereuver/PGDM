from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data.gravity_dataloader import (
    GravityLDMDataset,
    collate_fn_gravity,
    load_or_generate_gravity_potential,
)
from src.diffusion.VAE import VAE3D
from src.diffusion.model_unet import Unet
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.diffusion import edm_heun_sampler
from src.corrector.trajectory_corrector import (
    TrajectoryCorrector1D,
    TrajectoryCorrectorConfig,
)


def assert_cond_ok(cond: Dict[str, torch.Tensor], *, cond_map_channels: int, cond_vec_dim: int):
    assert "maps" in cond and "vec" in cond, f"cond keys={list(cond.keys())}"
    maps = cond["maps"]
    vec = cond["vec"]
    assert maps.ndim == 4, maps.shape
    assert vec.ndim == 2, vec.shape
    assert maps.shape[1] == cond_map_channels, (maps.shape, cond_map_channels)
    assert vec.shape[1] == cond_vec_dim, (vec.shape, cond_vec_dim)


def make_latent_norm_fns(dm: dict, device: torch.device):
    ln = dm.get("latent_norm", None)
    if ln is None:
        raise KeyError("DM checkpoint missing latent_norm")

    mode = str(ln.get("mode", "global")).lower()
    if mode == "per_channel":
        mean_c = ln["per_channel"]["mean_c"]
        std_c = ln["per_channel"]["std_c"]

        mean_c_t = torch.as_tensor(mean_c, dtype=torch.float32, device=device)
        std_c_t = torch.as_tensor(std_c, dtype=torch.float32, device=device).clamp_min(1e-6)

        def norm(z_raw: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_raw.ndim - 2)
            return (z_raw - mean_c_t.view(view)) / std_c_t.view(view)

        def unnorm(z_n: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_n.ndim - 2)
            return z_n * std_c_t.view(view) + mean_c_t.view(view)

        return norm, unnorm, "per_channel"

    g = ln["global"]
    mean = float(g["mean"])
    std = max(float(g["std"]), 1e-6)

    def norm(z_raw: torch.Tensor) -> torch.Tensor:
        return (z_raw - mean) / std

    def unnorm(z_n: torch.Tensor) -> torch.Tensor:
        return z_n * std + mean

    return norm, unnorm, "global"


def karras_sigmas(sigma_min: float, sigma_max: float, steps: int, rho: float, device) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be > 0")
    ramp = torch.linspace(0, 1, steps, device=device)
    inv_rho = 1.0 / rho
    sig = (sigma_max**inv_rho + ramp * (sigma_min**inv_rho - sigma_max**inv_rho)) ** rho
    return torch.cat([sig, sig.new_zeros(1)], dim=0)


def body_maps_to_positions_torch(body_maps: torch.Tensor, dx: float, eps: float = 1e-8) -> torch.Tensor:
    """
    body_maps: (B,2,T,H,W)
    returns:   (B,T,2,2) with xy ordering

    This matches the centroid extraction used for the trajectory-cache / trajectory-corrector path.
    """
    assert body_maps.ndim == 5 and body_maps.shape[1] == 2, tuple(body_maps.shape)
    B, C, T, H, W = body_maps.shape

    weights = body_maps - body_maps.amin(dim=(-1, -2), keepdim=True)
    weights = weights.clamp_min(0).pow(2) + eps
    weights = weights / weights.sum(dim=(-1, -2), keepdim=True).clamp_min(eps)

    ys = torch.arange(H, device=body_maps.device, dtype=body_maps.dtype) * float(dx)
    xs = torch.arange(W, device=body_maps.device, dtype=body_maps.dtype) * float(dx)
    y_grid = ys.view(1, 1, 1, H, 1)
    x_grid = xs.view(1, 1, 1, 1, W)

    x_cm = (weights * x_grid).sum(dim=(-1, -2))
    y_cm = (weights * y_grid).sum(dim=(-1, -2))

    pos = torch.stack([x_cm, y_cm], dim=-1)      # (B,2,T,2)
    return pos.permute(0, 2, 1, 3).contiguous()  # (B,T,2,2)


def build_dm(dm_ckpt_path: str, device: torch.device):
    dm = torch.load(dm_ckpt_path, map_location="cpu", weights_only=False)
    assert dm.get("data_kind") == "newton_body_maps", "DM checkpoint is not a Newtonian body-map model"

    H = int(dm["H"])
    W = int(dm["W"])
    T = int(dm["T"])
    latent_dim = int(dm["edm"]["input_dims"][0])
    cond_map_channels = int(dm["cond"]["map_channels"])
    cond_vec_dim = int(dm["cond"]["vec_dim"])

    sig_embed = SigmaEmbedderSinCos(512)
    unet = Unet(
        in_dim=H // 4,
        in_ch=latent_dim,
        out_ch=latent_dim,
        seq_len=T,
        temb_ch=512,
        sig_embed=sig_embed,
        channels=[64, 128, 128, 128],
        attn_resolutions=[16, 8],
        num_res_blocks=2,
        dropout=0.1,
        cond_map_channels=cond_map_channels,
        cond_vec_dim=cond_vec_dim,
    ).to(device)

    model = EDMPrecond(net=unet, input_dims=tuple(dm["edm"]["input_dims"])).to(device)
    model.load_state_dict(dm["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return model, dm


def build_vae(vae_ckpt_path: str, device: torch.device):
    ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt.get("data_kind") == "newton_body_maps", "VAE checkpoint is not a Newtonian body-map model"

    vae = VAE3D(
        latent_dim=int(ckpt["latent_dim"]),
        in_ch=int(ckpt["in_ch"]),
        out_ch=int(ckpt["out_ch"]),
        base_ch=int(ckpt["base_ch"]),
        num_downsamples=int(ckpt["num_downsamples"]),
    ).to(device)
    vae.load_state_dict(ckpt["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae, ckpt


def build_trajectory_corrector(corrector_ckpt_path: str, device: torch.device):
    ckpt = torch.load(corrector_ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt.get("data_kind") == "newton_trajectory_corrector", (
        "Corrector checkpoint is not a Newtonian trajectory corrector"
    )
    model = TrajectoryCorrector1D(TrajectoryCorrectorConfig(**ckpt["model_cfg"])).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dm_ckpt", type=str, required=True)
    ap.add_argument("--corrector_ckpt", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--B", type=int, default=4096)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split_npz", type=str, default="")
    ap.add_argument("--split_name", type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--rho", type=float, default=7.0)
    ap.add_argument("--sigma_recon", type=float, default=1.0)
    ap.add_argument("--save_recon", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    model, dm = build_dm(args.dm_ckpt, device)
    vae, _vae_ckpt = build_vae(dm["vae_ckpt"], device)

    trajectory_corrector = None
    if args.corrector_ckpt:
        trajectory_corrector, _corr_ckpt = build_trajectory_corrector(args.corrector_ckpt, device)
        print("[trajectory_corrector] loaded:", args.corrector_ckpt)

    H = int(dm["H"])
    W = int(dm["W"])
    T = int(dm["T"])
    cond_map_channels = int(dm["cond"]["map_channels"])
    cond_vec_dim = int(dm["cond"]["vec_dim"])

    if not args.out_dir:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.out_dir = os.path.join("outputs", "dm_gravity_newton_trajectory_corrected", run_id)
    os.makedirs(args.out_dir, exist_ok=True)

    split_npz = args.split_npz.strip()
    if not split_npz:
        split_npz = str(dm.get("split", {}).get("path", "")).strip()
        if split_npz and os.path.exists(split_npz):
            print("[split] using split path from DM ckpt:", split_npz)

    if split_npz:
        B_source = int(dm.get("split", {}).get("n", args.B))
    else:
        B_source = int(args.B)

    raw_maps, raw_positions, params_list = load_or_generate_gravity_potential(
        H=H,
        W=W,
        T=T,
        B=B_source,
        include_positions=True,
        seed=0,
        generation_chunk_size=32,
    )

    base_ds = GravityLDMDataset(
        raw_maps=raw_maps[:B_source],
        raw_positions=raw_positions[:B_source],
        params_list=params_list[:B_source],
        T=T,
        H=H,
        W=W,
    )

    rng = np.random.default_rng(int(args.seed))
    if split_npz:
        if not os.path.exists(split_npz):
            raise FileNotFoundError(f"Split file not found: {split_npz}")
        zsplit = np.load(split_npz)
        split_indices = np.asarray(zsplit[args.split_name], dtype=np.int64)
        if len(split_indices) == 0:
            raise ValueError(f"Split '{args.split_name}' is empty in {split_npz}")
        if int(args.n) > len(split_indices):
            raise ValueError(
                f"Requested n={args.n}, but split '{args.split_name}' only has {len(split_indices)} samples"
            )
        pick = rng.choice(split_indices, size=int(args.n), replace=False).tolist()
    else:
        all_idx = np.arange(len(base_ds))
        pick = rng.choice(all_idx, size=int(args.n), replace=False).tolist()

    sample_ds = Subset(base_ds, pick)
    dl = DataLoader(
        sample_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=True,
        persistent_workers=(int(args.num_workers) > 0),
        prefetch_factor=4 if int(args.num_workers) > 0 else None,
        collate_fn=collate_fn_gravity,
    )

    norm_lat, unnorm_lat, norm_mode = make_latent_norm_fns(dm, device)
    print("[latent_norm] mode:", norm_mode)

    sigma_min = float(dm["schedule"]["sigma_min"])
    sigma_max = float(dm["schedule"]["sigma_max"])
    sigmas_gen = karras_sigmas(
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        steps=int(args.steps),
        rho=float(args.rho),
        device=device,
    )

    manifest = {"items": []}
    cursor = 0

    with torch.no_grad():
        for batch in dl:
            x0_maps, cond, positions_gt = batch
            bsz = x0_maps.shape[0]

            x0_maps = x0_maps.to(device, non_blocking=True)
            positions_gt = positions_gt.to(device, non_blocking=True)
            cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}
            assert_cond_ok(cond, cond_map_channels=cond_map_channels, cond_vec_dim=cond_vec_dim)

            mu, _ = vae.encoder(x0_maps)
            z0_raw = mu.float()
            z0 = norm_lat(z0_raw)

            # generation
            xt0 = torch.randn_like(z0) * sigmas_gen[0]
            z_gen = edm_heun_sampler(model=model, sigmas=sigmas_gen, xt=xt0, cond=cond)
            z_gen_raw = unnorm_lat(z_gen)
            maps_gen = vae.decoder(z_gen_raw).float()  # (B,2,T,H,W)
            positions_gen = body_maps_to_positions_torch(maps_gen, dx=float(params_list[pick[cursor]]["dx"]))

            if trajectory_corrector is not None:
                positions_gen_corr = trajectory_corrector(
                    positions_gen,
                    {"maps": cond["maps"], "vec": cond["vec"]},
                ).float()
            else:
                positions_gen_corr = positions_gen

            # optional recon
            maps_rec = None
            positions_rec = None
            positions_rec_corr = None
            if args.save_recon:
                sigmas_recon = karras_sigmas(
                    sigma_min=sigma_min,
                    sigma_max=float(args.sigma_recon),
                    steps=int(args.steps),
                    rho=float(args.rho),
                    device=device,
                )
                eps = torch.randn_like(z0)
                xt_recon0 = z0 + sigmas_recon[0] * eps
                z_rec = edm_heun_sampler(model=model, sigmas=sigmas_recon, xt=xt_recon0, cond=cond)
                z_rec_raw = unnorm_lat(z_rec)
                maps_rec = vae.decoder(z_rec_raw).float()
                positions_rec = body_maps_to_positions_torch(maps_rec, dx=float(params_list[pick[cursor]]["dx"]))

                if trajectory_corrector is not None:
                    positions_rec_corr = trajectory_corrector(
                        positions_rec,
                        {"maps": cond["maps"], "vec": cond["vec"]},
                    ).float()
                else:
                    positions_rec_corr = positions_rec

            for i in range(bsz):
                real_idx = int(pick[cursor + i])
                p = params_list[real_idx]

                maps_gt_np = x0_maps[i].permute(1, 0, 2, 3).detach().cpu().numpy().astype(np.float32)
                maps_gen_np = maps_gen[i].permute(1, 0, 2, 3).detach().cpu().numpy().astype(np.float32)

                positions_gt_np = np.asarray(p["_positions"], dtype=np.float32)
                velocities_gt_np = np.asarray(p["_velocities"], dtype=np.float32)
                accelerations_gt_np = np.asarray(p["_accelerations"], dtype=np.float32)

                positions_gen_np = positions_gen[i].detach().cpu().numpy().astype(np.float32)
                positions_gen_corr_np = positions_gen_corr[i].detach().cpu().numpy().astype(np.float32)

                out = {
                    "maps_gt": maps_gt_np,
                    "maps_pred": maps_gen_np,
                    "cond_maps": cond["maps"][i].detach().cpu().numpy().astype(np.float32),
                    "cond_vec": cond["vec"][i].detach().cpu().numpy().astype(np.float32),
                    "masses": cond["masses"][i].detach().cpu().numpy().astype(np.float32),
                    "init_pos": cond["init_pos"][i].detach().cpu().numpy().astype(np.float32),
                    "init_vel": cond["init_vel"][i].detach().cpu().numpy().astype(np.float32),
                    "positions_gt": positions_gt_np,
                    "positions_pred": positions_gen_np,
                    "positions_pred_corrected": positions_gen_corr_np,
                    "velocities_gt": velocities_gt_np,
                    "accelerations_gt": accelerations_gt_np,
                    "real_index": real_idx,
                    "mode": "gen",
                    "sigma_max": float(sigma_max),
                    "steps": int(args.steps),
                    "rho": float(args.rho),
                    "H": int(H),
                    "W": int(W),
                    "T": int(T),
                    "dx": float(p["dx"]),
                    "dt_saved": float(p["dt_saved"]),
                    "G": float(p.get("G", 1.0)),
                    "softening": float(p.get("softening", 0.0)),
                }

                if maps_rec is not None and positions_rec is not None and positions_rec_corr is not None:
                    out["maps_recon"] = maps_rec[i].permute(1, 0, 2, 3).detach().cpu().numpy().astype(np.float32)
                    out["positions_recon"] = positions_rec[i].detach().cpu().numpy().astype(np.float32)
                    out["positions_recon_corrected"] = positions_rec_corr[i].detach().cpu().numpy().astype(np.float32)
                    out["sigma_recon"] = float(args.sigma_recon)

                fname = f"sample_idx{real_idx:05d}_{cursor+i:03d}.npz"
                np.savez_compressed(os.path.join(args.out_dir, fname), **out)
                print("[save]", os.path.join(args.out_dir, fname))

                manifest["items"].append(
                    {
                        "npz": fname,
                        "real_index": real_idx,
                        "mode": "gen",
                        "has_corrector": bool(trajectory_corrector is not None),
                        "corrector_kind": "trajectory" if trajectory_corrector is not None else "none",
                        "has_recon": bool(maps_rec is not None),
                        "steps": int(args.steps),
                        "rho": float(args.rho),
                    }
                )

            cursor += bsz

    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("[done] wrote", os.path.join(args.out_dir, "manifest.json"))


if __name__ == "__main__":
    main()