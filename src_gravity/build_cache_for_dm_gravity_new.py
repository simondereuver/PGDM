from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data.gravity_dataloader import (
    GravityLDMDataset,
    collate_fn_gravity,
    load_or_generate_gravity_potential,
)
from src.diffusion.diffusion import edm_heun_sampler
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.model_unet import Unet


def maybe_unnorm_phi(
    phi_seq: torch.Tensor,
    cond: dict[str, torch.Tensor] | None = None,
    phi_norm_cfg: dict | None = None,
) -> torch.Tensor:
    """
    phi_seq: (B,1,T,H,W) in model space
    returns: (B,1,T,H,W) in physical-space potential units
    """
    if cond is not None:
        mu_t = cond.get("phi_norm_mu", None)
        std_t = cond.get("phi_norm_std", None)
        if torch.is_tensor(mu_t) and torch.is_tensor(std_t):
            mu = mu_t.float().view(-1, 1, 1, 1, 1)
            std = std_t.float().view(-1, 1, 1, 1, 1).clamp_min(1e-6)
            return phi_seq * std + mu

    if phi_norm_cfg is not None and str(phi_norm_cfg.get("mode", "none")).lower() == "global_fixed":
        mu = float(phi_norm_cfg["mu"])
        std = max(float(phi_norm_cfg["std"]), 1e-6)
        return phi_seq * std + mu

    return phi_seq


def karras_sigmas(sigma_min: float, sigma_max: float, steps: int, rho: float, device) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be > 0")
    ramp = torch.linspace(0, 1, steps, device=device)
    inv_rho = 1.0 / rho
    sig = (sigma_max**inv_rho + ramp * (sigma_min**inv_rho - sigma_max**inv_rho)) ** rho
    return torch.cat([sig, sig.new_zeros(1)], dim=0)


def move_cond_to_device(cond: dict, device: torch.device) -> dict:
    out = {}
    for k, v in cond.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def build_pixel_dm(dm_ckpt_path: str, device: torch.device, use_ema: bool = True):
    dm = torch.load(dm_ckpt_path, map_location="cpu", weights_only=False)

    assert dm.get("data_kind") == "single_mass_potential_pixel", (
        f"Checkpoint is not a pixel gravity DM. "
        f"Expected data_kind='single_mass_potential_pixel', got {dm.get('data_kind')!r}"
    )

    H = int(dm["H"])
    T = int(dm["T"])
    input_dims = tuple(dm["edm"]["input_dims"])

    cond_cfg = dm.get("cond", {})
    cond_map_channels = int(cond_cfg.get("map_channels", 0))
    cond_vec_dim = int(cond_cfg.get("vec_dim", 0))

    sig_embed = SigmaEmbedderSinCos(512)
    unet = Unet(
        in_dim=H,
        in_ch=int(input_dims[0]),
        out_ch=int(input_dims[0]),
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
        input_dims=input_dims,
    ).to(device)

    state_dict = None
    if use_ema and dm.get("ema_state_dict") is not None:
        state_dict = dm["ema_state_dict"]
        print("[build_pixel_dm] loading EMA weights")
    else:
        state_dict = dm["state_dict"]
        print("[build_pixel_dm] loading raw model weights")

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return model, dm


def make_base_dataset(
    *,
    raw_maps: np.ndarray,
    raw_positions: np.ndarray,
    params_list: list,
    dm: dict,
):
    H = int(dm["H"])
    W = int(dm["W"])
    T = int(dm["T"])

    phi_norm_cfg = dm.get("phi_norm", {"mode": "none"})
    phi_norm_mode = str(phi_norm_cfg.get("mode", "none")).lower()
    phi_norm_eps = float(phi_norm_cfg.get("eps", 1e-6))
    phi_mu = float(phi_norm_cfg["mu"]) if "mu" in phi_norm_cfg else None
    phi_std = float(phi_norm_cfg["std"]) if "std" in phi_norm_cfg else None

    cond_cfg = dm.get("cond", {})
    frame_idxs = tuple(cond_cfg.get("frame_idxs", []))

    ds_kwargs = dict(
        raw_maps=raw_maps,
        raw_positions=raw_positions,
        params_list=params_list,
        T=T,
        H=H,
        W=W,
        normalize_mode=phi_norm_mode,
        phi_norm_eps=phi_norm_eps,
        global_phi_mu=phi_mu,
        global_phi_std=phi_std,
    )

    try:
        base_ds = GravityLDMDataset(
            **ds_kwargs,
            cond_frame_idxs=frame_idxs,
        )
    except TypeError:
        base_ds = GravityLDMDataset(**ds_kwargs)

    return base_ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dm_ckpt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--B", type=int, default=4096)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--rho", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--no_ema", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running:", __file__)
    print("Using device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    dm_model, dm = build_pixel_dm(
        args.dm_ckpt,
        device=device,
        use_ema=(not args.no_ema),
    )

    H = int(dm["H"])
    W = int(dm["W"])
    T = int(dm["T"])
    input_dims = tuple(dm["edm"]["input_dims"])
    phi_norm_cfg = dm.get("phi_norm", {"mode": "none"})

    cond_cfg = dm.get("cond", {})
    cond_map_channels_ckpt = int(cond_cfg.get("map_channels", 0))
    cond_vec_dim_ckpt = int(cond_cfg.get("vec_dim", 0))

    split_path = str(dm["split"]["path"])
    zsplit = np.load(split_path)
    split_source = {
        "train": np.asarray(zsplit["train"], dtype=np.int64),
        "val": np.asarray(zsplit["val"], dtype=np.int64),
        "test": np.asarray(zsplit["test"], dtype=np.int64),
    }

    B_source = int(dm["split"]["n"])
    if int(args.B) != B_source:
        print(f"[warn] Ignoring --B={args.B}; using checkpoint source size B={B_source}")

    raw_maps, raw_positions, params_list = load_or_generate_gravity_potential(
        H=H,
        W=W,
        T=T,
        B=B_source,
        include_positions=True,
        seed=0,
        generation_chunk_size=32,
    )

    raw_maps = raw_maps[:B_source]
    raw_positions = raw_positions[:B_source]
    params_list = params_list[:B_source]

    base_ds = make_base_dataset(
        raw_maps=raw_maps,
        raw_positions=raw_positions,
        params_list=params_list,
        dm=dm,
    )

    ordered_source_idx = np.concatenate(
        [split_source["train"], split_source["val"], split_source["test"]],
        axis=0,
    )
    cache_ds = Subset(base_ds, ordered_source_idx.tolist())

    dl = DataLoader(
        cache_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=True,
        persistent_workers=(int(args.num_workers) > 0),
        prefetch_factor=4 if int(args.num_workers) > 0 else None,
        collate_fn=collate_fn_gravity,
    )

    # Peek one batch so cache shapes match the latest conditioning exactly.
    x0_probe, cond_probe, pos_probe = next(iter(dl))
    cond_map_channels = int(cond_probe["maps"].shape[1]) if cond_probe.get("maps") is not None else 0
    cond_vec_dim = int(cond_probe["vec"].shape[1]) if cond_probe.get("vec") is not None else 0

    print("[sanity] x0:", tuple(x0_probe.shape))
    print("[sanity] cond maps:", tuple(cond_probe["maps"].shape) if cond_probe.get("maps") is not None else None)
    print("[sanity] cond vec:", tuple(cond_probe["vec"].shape) if cond_probe.get("vec") is not None else None)
    print("[sanity] positions:", tuple(pos_probe.shape))
    print(f"[ckpt cond] map_channels={cond_map_channels_ckpt} vec_dim={cond_vec_dim_ckpt}")
    print(f"[data cond] map_channels={cond_map_channels} vec_dim={cond_vec_dim}")

    if cond_map_channels != cond_map_channels_ckpt:
        raise ValueError(
            f"Conditioning map channel mismatch: dataset gives {cond_map_channels}, "
            f"checkpoint expects {cond_map_channels_ckpt}"
        )
    if cond_vec_dim != cond_vec_dim_ckpt:
        raise ValueError(
            f"Conditioning vec dim mismatch: dataset gives {cond_vec_dim}, "
            f"checkpoint expects {cond_vec_dim_ckpt}"
        )

    n_train = len(split_source["train"])
    n_val = len(split_source["val"])
    n_test = len(split_source["test"])
    B_data = n_train + n_val + n_test

    split_local = {
        "train": np.arange(0, n_train, dtype=np.int64),
        "val": np.arange(n_train, n_train + n_val, dtype=np.int64),
        "test": np.arange(n_train + n_val, B_data, dtype=np.int64),
    }

    os.makedirs(args.out_dir, exist_ok=True)
    np.savez(
        os.path.join(args.out_dir, "splits.npz"),
        train=split_local["train"],
        val=split_local["val"],
        test=split_local["test"],
    )
    np.savez(
        os.path.join(args.out_dir, "source_indices.npz"),
        train=split_source["train"],
        val=split_source["val"],
        test=split_source["test"],
    )
    np.save(os.path.join(args.out_dir, "ordered_source_indices.npy"), ordered_source_idx)

    phi_pred_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "phi_pred.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 1, T, H, W),
    )
    phi_gt_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "phi_gt.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 1, T, H, W),
    )
    positions_gt_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "positions_gt.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, T, 2),
    )
    cond_maps_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "cond_maps.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, cond_map_channels, H, W),
    )
    cond_vec_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "cond_vec.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, cond_vec_dim),
    )
    mass_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "mass.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data,),
    )
    init_pos_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "init_pos.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 2),
    )
    init_vel_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "init_vel.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 2),
    )
    dt_saved_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "dt_saved.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data,),
    )
    softening_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "softening.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data,),
    )

    sigmas = karras_sigmas(
        sigma_min=float(dm["schedule"]["sigma_min"]),
        sigma_max=float(dm["schedule"]["sigma_max"]),
        steps=int(args.steps),
        rho=float(args.rho),
        device=device,
    )

    cursor = 0
    with torch.no_grad():
        for batch in dl:
            x0_maps, cond, positions_gt = batch
            bsz = x0_maps.shape[0]

            x0_maps = x0_maps.to(device, non_blocking=True)
            positions_gt = positions_gt.to(device, non_blocking=True)
            cond = move_cond_to_device(cond, device)

            xt0 = torch.randn((bsz,) + input_dims, device=device, dtype=x0_maps.dtype) * sigmas[0]
            x0_pred_model = edm_heun_sampler(
                model=dm_model,
                sigmas=sigmas,
                xt=xt0,
                cond=cond,
            ).float()

            phi_pred_phys = maybe_unnorm_phi(
                x0_pred_model,
                cond=cond,
                phi_norm_cfg=phi_norm_cfg,
            ).float()

            phi_gt_phys = maybe_unnorm_phi(
                x0_maps,
                cond=cond,
                phi_norm_cfg=phi_norm_cfg,
            ).float()

            sl = slice(cursor, cursor + bsz)

            phi_pred_mm[sl] = phi_pred_phys.detach().cpu().numpy().astype(np.float32)
            phi_gt_mm[sl] = phi_gt_phys.detach().cpu().numpy().astype(np.float32)
            positions_gt_mm[sl] = positions_gt.detach().cpu().numpy().astype(np.float32)
            cond_maps_mm[sl] = cond["maps"].detach().cpu().numpy().astype(np.float32)
            cond_vec_mm[sl] = cond["vec"].detach().cpu().numpy().astype(np.float32)
            mass_mm[sl] = cond["mass"].detach().cpu().numpy().reshape(-1).astype(np.float32)
            init_pos_mm[sl] = cond["init_pos"].detach().cpu().numpy().astype(np.float32)
            init_vel_mm[sl] = cond["init_vel"].detach().cpu().numpy().astype(np.float32)
            dt_saved_mm[sl] = cond["dt_saved"].detach().cpu().numpy().reshape(-1).astype(np.float32)
            softening_mm[sl] = cond["softening"].detach().cpu().numpy().reshape(-1).astype(np.float32)

            cursor += bsz
            print(f"[cache] {cursor}/{B_data}")

    phi_pred_mm.flush()
    phi_gt_mm.flush()
    positions_gt_mm.flush()
    cond_maps_mm.flush()
    cond_vec_mm.flush()
    mass_mm.flush()
    init_pos_mm.flush()
    init_vel_mm.flush()
    dt_saved_mm.flush()
    softening_mm.flush()

    with open(os.path.join(args.out_dir, "meta.pkl"), "wb") as f:
        pickle.dump(
            {
                "data_kind": "single_mass_potential_pixel_cache",
                "B": B_data,
                "B_source": B_source,
                "H": H,
                "W": W,
                "T": T,
                "steps": int(args.steps),
                "rho": float(args.rho),
                "dm_ckpt": args.dm_ckpt,
                "used_ema": bool((not args.no_ema) and dm.get("ema_state_dict") is not None),
                "split_path": split_path,
                "cache_order": ["train", "val", "test"],
                "ordered_source_indices_path": "ordered_source_indices.npy",
                "dx": float(params_list[0].get("dx", 1.0)),
                "G": float(params_list[0].get("G", 1.0)),
                "softening_default": float(params_list[0].get("softening", 1.0)),
                "mass_range": tuple(params_list[0].get("mass_range", (0.5, 4.5))),
                "speed_range": tuple(params_list[0].get("speed_range", (0.35, 2.25))),
                "dt_saved_default": float(params_list[0].get("dt_saved", 1.0)),
                "cond_map_channels": int(cond_map_channels),
                "cond_vec_dim": int(cond_vec_dim),
                "phi_norm": dm.get("phi_norm", {"mode": "none"}),
                "schedule": dm.get("schedule", {}),
            },
            f,
        )

    print("[done] cache written to", args.out_dir)


if __name__ == "__main__":
    main()