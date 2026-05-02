from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.corrector.trajectory_corrector import (
    PotentialSequenceCorrector,
    PotentialSequenceCorrectorConfig,
)
from src.data.gravity_dataloader import (
    GravityLDMDataset,
    collate_fn_gravity,
    load_or_generate_gravity_potential,
)
from src.diffusion.diffusion import ScheduleLogLinear, edm_heun_sampler
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.model_unet import Unet


def move_cond_to_device(cond: dict, device: torch.device) -> dict:
    out = {}
    for k, v in cond.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def maybe_unnorm_phi(phi_seq: torch.Tensor, cond: dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Converts normalized model-space phi back to physical-space phi
    using per-sample/global stats already stored in cond.
    Input/output shape: (B,1,T,H,W)
    """
    if "phi_norm_mu" not in cond or "phi_norm_std" not in cond:
        return phi_seq
    mu = cond["phi_norm_mu"].float().view(-1, 1, 1, 1, 1)
    std = cond["phi_norm_std"].float().view(-1, 1, 1, 1, 1).clamp_min(1e-6)
    return phi_seq * std + mu


def cond_for_corrector(cond: dict[str, torch.Tensor]) -> dict[str, torch.Tensor | None]:
    maps = cond.get("maps", None)
    vec = cond.get("vec", None)

    if maps is not None and maps.ndim >= 2 and maps.shape[1] == 0:
        maps = None
    if vec is not None and vec.ndim >= 2 and vec.shape[1] == 0:
        vec = None

    return {"maps": maps, "vec": vec}


def build_dm_from_ckpt(
    dm_ckpt_path: str,
    device: torch.device,
    *,
    use_ema: bool = True,
) -> tuple[EDMPrecond, dict]:
    ckpt = torch.load(dm_ckpt_path, map_location="cpu", weights_only=False)

    if str(ckpt.get("data_kind", "")) != "single_mass_potential_pixel":
        raise ValueError(
            f"Expected pixel DM checkpoint with data_kind='single_mass_potential_pixel', "
            f"got {ckpt.get('data_kind')!r}"
        )

    H = int(ckpt["H"])
    T = int(ckpt["T"])
    cond_map_channels = int(ckpt["cond"]["map_channels"])
    cond_vec_dim = int(ckpt["cond"]["vec_dim"])

    sig_embed = SigmaEmbedderSinCos(512)
    unet = Unet(
        in_dim=H,
        in_ch=1,
        out_ch=1,
        seq_len=T,
        temb_ch=512,
        sig_embed=sig_embed,
        channels=[32, 64, 96, 128],
        attn_resolutions=[32, 16],
        num_res_blocks=1,
        dropout=0.0,
        cond_map_channels=cond_map_channels,
        cond_vec_dim=cond_vec_dim,
        ctx_dim=128,
    ).to(device)

    model = EDMPrecond(
        net=unet,
        input_dims=tuple(ckpt["edm"]["input_dims"]),
    ).to(device)

    if use_ema and ckpt.get("ema_state_dict", None) is not None:
        state_dict = ckpt["ema_state_dict"]
        print("[DM] using EMA weights")
    else:
        state_dict = ckpt["state_dict"]
        print("[DM] using raw weights")

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return model, ckpt


def build_corrector_from_ckpt(
    corrector_ckpt_path: str,
    device: torch.device,
) -> tuple[PotentialSequenceCorrector, dict]:
    ckpt = torch.load(corrector_ckpt_path, map_location="cpu", weights_only=False)

    model_cfg = PotentialSequenceCorrectorConfig(**ckpt["model_cfg"])
    model = PotentialSequenceCorrector(model_cfg).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return model, ckpt


def load_split_indices(split_path: str, split_name: str) -> np.ndarray:
    z = np.load(split_path)
    if split_name not in z:
        raise KeyError(f"Split '{split_name}' not found in {split_path}. Available: {list(z.keys())}")
    return np.asarray(z[split_name], dtype=np.int64)


def save_sample_npz(
    *,
    out_path: Path,
    phi_gt: np.ndarray,
    phi_pred: np.ndarray,
    phi_pred_corrected: np.ndarray,
    cond_maps: np.ndarray | None,
    cond_vec: np.ndarray | None,
    positions_gt: np.ndarray,
    real_index: int,
    split_name: str,
    steps: int,
    rho: float,
    H: int,
    W: int,
    T: int,
    dx: float,
    G: float,
    mass: float,
    init_pos: np.ndarray,
    init_vel: np.ndarray,
    dt_saved: float,
    softening: float,
):
    save_dict = {
        "phi_gt": phi_gt.astype(np.float32),
        "phi_pred": phi_pred.astype(np.float32),
        "phi_pred_corrected": phi_pred_corrected.astype(np.float32),
        "positions_gt": positions_gt.astype(np.float32),
        "real_index": np.array(real_index, dtype=np.int64),
        "split_name": np.array(split_name),
        "mode": np.array("dm_plus_corrector"),
        "steps": np.array(steps, dtype=np.int32),
        "rho": np.array(rho, dtype=np.float32),
        "H": np.array(H, dtype=np.int32),
        "W": np.array(W, dtype=np.int32),
        "T": np.array(T, dtype=np.int32),
        "dx": np.array(dx, dtype=np.float32),
        "G": np.array(G, dtype=np.float32),
        "mass_gt": np.array(mass, dtype=np.float32),
        "init_pos_gt": init_pos.astype(np.float32),
        "init_vel_gt": init_vel.astype(np.float32),
        "dt_saved": np.array(dt_saved, dtype=np.float32),
        "softening": np.array(softening, dtype=np.float32),
    }

    if cond_maps is not None:
        save_dict["cond_maps"] = cond_maps.astype(np.float32)
    if cond_vec is not None:
        save_dict["cond_vec"] = cond_vec.astype(np.float32)

    np.savez_compressed(out_path, **save_dict)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dm_ckpt", type=str, required=True)
    ap.add_argument("--corrector_ckpt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)

    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument("--max_samples", type=int, default=32)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=0)

    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--rho", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--use_ema", action="store_true", default=False)

    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    dm_model, dm_ckpt = build_dm_from_ckpt(
        args.dm_ckpt,
        device=device,
        use_ema=bool(args.use_ema),
    )
    corrector_model, corrector_ckpt = build_corrector_from_ckpt(
        args.corrector_ckpt,
        device=device,
    )

    H = int(dm_ckpt["H"])
    W = int(dm_ckpt["W"])
    T = int(dm_ckpt["T"])

    split_path = str(dm_ckpt["split"]["path"])
    real_indices = load_split_indices(split_path, args.split)

    if args.max_samples is not None and int(args.max_samples) > 0:
        real_indices = real_indices[: int(args.max_samples)]

    raw_maps, raw_positions, params_list = load_or_generate_gravity_potential(
        H=H,
        W=W,
        T=T,
        B=int(dm_ckpt["split"]["n"]),
        include_positions=True,
        seed=0,
        generation_chunk_size=32,
    )

    phi_norm = dm_ckpt["phi_norm"]
    base_ds = GravityLDMDataset(
        raw_maps=raw_maps,
        raw_positions=raw_positions,
        params_list=params_list,
        T=T,
        H=H,
        W=W,
        normalize_mode=str(phi_norm["mode"]),
        phi_norm_eps=1e-6,
        global_phi_mu=float(phi_norm["mu"]),
        global_phi_std=float(phi_norm["std"]),
    )

    ds = Subset(base_ds, real_indices.tolist())
    dl = DataLoader(
        ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=True,
        persistent_workers=(int(args.num_workers) > 0),
        prefetch_factor=4 if int(args.num_workers) > 0 else None,
        collate_fn=collate_fn_gravity,
    )

    schedule = ScheduleLogLinear(
        N=int(dm_ckpt["schedule"]["N"]),
        sigma_min=float(dm_ckpt["schedule"]["sigma_min"]),
        sigma_max=float(dm_ckpt["schedule"]["sigma_max"]),
    )

    if hasattr(schedule, "sample_sigmas_karras"):
        sigmas = schedule.sample_sigmas_karras(int(args.steps), rho=float(args.rho)).to(device)
    else:
        sigmas = schedule.sample_sigmas(int(args.steps)).to(device)

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_items: list[dict] = []

    cursor = 0
    with torch.no_grad():
        for batch in dl:
            x0_norm, cond, positions_gt = batch
            bsz = int(x0_norm.shape[0])

            x0_norm = x0_norm.to(device, non_blocking=True)
            positions_gt = positions_gt.to(device, non_blocking=True)
            cond = move_cond_to_device(cond, device)

            x_init = torch.randn_like(x0_norm) * sigmas[0]

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                x0_pred_norm = edm_heun_sampler(
                    model=dm_model,
                    sigmas=sigmas,
                    xt=x_init,
                    cond=cond,
                    s_churn=0.0,
                )

            phi_gt = maybe_unnorm_phi(x0_norm, cond).float()
            phi_pred = maybe_unnorm_phi(x0_pred_norm, cond).float()

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                phi_pred_corrected = corrector_model(
                    phi_pred,
                    cond_for_corrector(cond),
                )

            phi_gt_np = phi_gt.detach().cpu().numpy()
            phi_pred_np = phi_pred.detach().cpu().numpy()
            phi_corr_np = phi_pred_corrected.detach().cpu().numpy()
            pos_gt_np = positions_gt.detach().cpu().numpy()

            cond_maps_np = None
            if cond.get("maps", None) is not None:
                cond_maps_np = cond["maps"].detach().cpu().numpy()

            cond_vec_np = None
            if cond.get("vec", None) is not None:
                cond_vec_np = cond["vec"].detach().cpu().numpy()

            mass_np = cond["mass"].detach().cpu().numpy()
            init_pos_np = cond["init_pos"].detach().cpu().numpy()
            init_vel_np = cond["init_vel"].detach().cpu().numpy()
            dt_saved_np = cond["dt_saved"].detach().cpu().numpy()
            softening_np = cond["softening"].detach().cpu().numpy()

            for i in range(bsz):
                real_idx = int(real_indices[cursor + i])
                fname = f"sample_{cursor + i:04d}_idx{real_idx}.npz"
                out_path = out_dir / fname

                save_sample_npz(
                    out_path=out_path,
                    phi_gt=phi_gt_np[i],
                    phi_pred=phi_pred_np[i],
                    phi_pred_corrected=phi_corr_np[i],
                    cond_maps=(None if cond_maps_np is None else cond_maps_np[i]),
                    cond_vec=(None if cond_vec_np is None else cond_vec_np[i]),
                    positions_gt=pos_gt_np[i],
                    real_index=real_idx,
                    split_name=args.split,
                    steps=int(args.steps),
                    rho=float(args.rho),
                    H=H,
                    W=W,
                    T=T,
                    dx=float(params_list[real_idx].get("dx", 1.0)),
                    G=float(params_list[real_idx].get("G", 1.0)),
                    mass=float(mass_np[i]),
                    init_pos=init_pos_np[i],
                    init_vel=init_vel_np[i],
                    dt_saved=float(dt_saved_np[i]),
                    softening=float(softening_np[i]),
                )

                manifest_items.append(
                    {
                        "ordinal": int(cursor + i),
                        "real_index": real_idx,
                        "split": args.split,
                        "npz": fname,
                    }
                )

            cursor += bsz
            print(f"[sample] {cursor}/{len(real_indices)}")

    manifest = {
        "data_kind": "single_mass_potential_samples_with_corrector",
        "dm_ckpt": str(Path(args.dm_ckpt).resolve()),
        "corrector_ckpt": str(Path(args.corrector_ckpt).resolve()),
        "split": args.split,
        "steps": int(args.steps),
        "rho": float(args.rho),
        "use_ema": bool(args.use_ema),
        "items": manifest_items,
        "corrector_model_cfg": corrector_ckpt.get("model_cfg", None),
    }

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("[done] wrote samples to", out_dir)


if __name__ == "__main__":
    main()