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
from src.data.gravity_scaling import PotentialScaler
from src.diffusion.VAE import VAE3D
from src.diffusion.model_unet import Unet
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.diffusion import edm_heun_sampler


def load_scaler_from_ckpt(ckpt: dict) -> tuple[PotentialScaler, dict]:
    """
    Works with either:
      - a gravity DM checkpoint that stores "potential_scaler"
      - a gravity VAE checkpoint that stores scaler info at top level
    """
    try:
        scaler = PotentialScaler.from_state_dict(ckpt)
    except Exception:
        if "potential_scaler" not in ckpt:
            raise
        scaler = PotentialScaler.from_state_dict(ckpt["potential_scaler"])

    meta = scaler.state_dict() if hasattr(scaler, "state_dict") else ckpt.get("potential_scaler", {})
    return scaler, meta


def make_latent_unnorm_fn(dm_ckpt: dict, device: torch.device):
    ln = dm_ckpt["latent_norm"]
    mode = str(ln["mode"]).lower()

    if mode == "per_channel":
        mean_c = torch.as_tensor(ln["per_channel"]["mean_c"], dtype=torch.float32, device=device)
        std_c = torch.as_tensor(ln["per_channel"]["std_c"], dtype=torch.float32, device=device).clamp_min(1e-6)

        def unnorm(z_n: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_n.ndim - 2)
            return z_n * std_c.view(view) + mean_c.view(view)

        return unnorm

    mean = float(ln["global"]["mean"])
    std = max(float(ln["global"]["std"]), 1e-6)

    def unnorm(z_n: torch.Tensor) -> torch.Tensor:
        return z_n * std + mean

    return unnorm


def karras_sigmas(sigma_min: float, sigma_max: float, steps: int, rho: float, device) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be > 0")
    ramp = torch.linspace(0, 1, steps, device=device)
    inv_rho = 1.0 / rho
    sig = (sigma_max**inv_rho + ramp * (sigma_min**inv_rho - sigma_max**inv_rho)) ** rho
    return torch.cat([sig, sig.new_zeros(1)], dim=0)


def build_dm(dm_ckpt_path: str, device: torch.device):
    dm_ckpt = torch.load(dm_ckpt_path, map_location="cpu", weights_only=False)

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

    model = EDMPrecond(
        net=unet,
        input_dims=tuple(dm_ckpt["edm"]["input_dims"]),
    ).to(device)

    model.load_state_dict(dm_ckpt["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return model, dm_ckpt


def build_vae(vae_ckpt_path: str, device: torch.device):
    vae_ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)
    vae = VAE3D(latent_dim=64, in_ch=1, out_ch=1, base_ch=32, num_downsamples=2).to(device)
    vae.load_state_dict(vae_ckpt["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae, vae_ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dm_ckpt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--B", type=int, default=4096)  # kept for CLI compatibility
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--rho", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running:", __file__)
    print("Using device:", device)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass

    model, dm_ckpt = build_dm(args.dm_ckpt, device=device)

    vae_ckpt_path = dm_ckpt["vae_ckpt"]
    vae, vae_ckpt = build_vae(vae_ckpt_path, device=device)

    scaler, scaler_meta = load_scaler_from_ckpt(dm_ckpt if "potential_scaler" in dm_ckpt else vae_ckpt)
    latent_unnorm = make_latent_unnorm_fn(dm_ckpt, device=device)

    H = int(dm_ckpt["H"])
    W = int(dm_ckpt["W"])
    T = int(dm_ckpt["T"])

    # -----------------------------
    # Load the exact split used by DM training
    # -----------------------------
    split_path = str(dm_ckpt["split"]["path"])
    if not os.path.exists(split_path):
        raise FileNotFoundError(f"Missing split file referenced by DM ckpt: {split_path}")

    zsplit = np.load(split_path)
    split_source = {
        "train": np.asarray(zsplit["train"], dtype=np.int64),
        "val":   np.asarray(zsplit["val"], dtype=np.int64),
        "test":  np.asarray(zsplit["test"], dtype=np.int64),
    }

    B_source = int(dm_ckpt["split"]["n"])
    if int(args.B) != B_source:
        print(
            f"[warn] Ignoring --B={args.B}; using full DM source size B={B_source} "
            f"so cached splits exactly match the DM training split."
        )

    raw_phi, raw_rho, params_list = load_or_generate_gravity_potential(
        H=H,
        W=W,
        T=T,
        B=B_source,
        include_rho=True,
        seed=0,  # must match DM training
        generation_chunk_size=32,
    )

    base_ds = GravityLDMDataset(
        raw_phi=raw_phi[:B_source],
        raw_rho=raw_rho[:B_source],
        params_list=params_list[:B_source],
        scaler=scaler,
        T=T,
        H=H,
        W=W,
    )

    ordered_source_idx = np.concatenate(
        [split_source["train"], split_source["val"], split_source["test"]], axis=0
    )
    cache_ds = Subset(base_ds, ordered_source_idx.tolist())

    dl = DataLoader(
        cache_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
        collate_fn=collate_fn_gravity,
    )

    # Local split indices into cached arrays
    n_train = len(split_source["train"])
    n_val = len(split_source["val"])
    n_test = len(split_source["test"])
    B_data = n_train + n_val + n_test

    split_local = {
        "train": np.arange(0, n_train, dtype=np.int64),
        "val":   np.arange(n_train, n_train + n_val, dtype=np.int64),
        "test":  np.arange(n_train + n_val, B_data, dtype=np.int64),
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

    phi_pred_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "phi_pred_phys.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 1, T, H, W),
    )
    phi_gt_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "phi_gt_phys.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 1, T, H, W),
    )
    raw_rho_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "raw_rho.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 1, T, H, W),
    )
    maps_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "cond_maps.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 8, H, W),
    )
    vec_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "cond_vec.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 10),
    )
    orig_rho0_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "orig_rho0.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 1, H, W),
    )
    orig_phi0_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "orig_phi0.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 1, H, W),
    )
    masses_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "masses.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 2),
    )
    init_pos_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "init_pos.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 2, 2),
    )
    init_vel_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "init_vel.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 2, 2),
    )

    sigmas = karras_sigmas(
        sigma_min=float(dm_ckpt["schedule"]["sigma_min"]),
        sigma_max=float(dm_ckpt["schedule"]["sigma_max"]),
        steps=int(args.steps),
        rho=float(args.rho),
        device=device,
    )

    cursor = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(dl):
            x0_phi_trans, cond, rho_gt = batch
            bsz = x0_phi_trans.shape[0]

            x0_phi_trans = x0_phi_trans.to(device, non_blocking=True)
            cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}

            xt0 = torch.randn((bsz, 64, T, H // 4, W // 4), device=device) * sigmas[0]
            z_gen = edm_heun_sampler(
                model=model,
                sigmas=sigmas,
                xt=xt0,
                cond=cond,
            )
            z_gen_raw = latent_unnorm(z_gen)

            phi_pred_trans = vae.decoder(z_gen_raw).float()      # (B,1,T,H,W)
            phi_pred_phys = scaler.inverse_torch(phi_pred_trans[:, 0]).unsqueeze(1)
            phi_gt_phys = scaler.inverse_torch(x0_phi_trans[:, 0]).unsqueeze(1)

            sl = slice(cursor, cursor + bsz)
            phi_pred_mm[sl] = phi_pred_phys.detach().cpu().numpy().astype(np.float32)
            phi_gt_mm[sl] = phi_gt_phys.detach().cpu().numpy().astype(np.float32)
            raw_rho_mm[sl] = rho_gt.detach().cpu().numpy().astype(np.float32)

            maps_mm[sl] = cond["maps"].detach().cpu().numpy().astype(np.float32)
            vec_mm[sl] = cond["vec"].detach().cpu().numpy().astype(np.float32)
            orig_rho0_mm[sl] = cond["orig_rho0"].detach().cpu().numpy().astype(np.float32)
            orig_phi0_mm[sl] = cond["orig_phi0"].detach().cpu().numpy().astype(np.float32)
            masses_mm[sl] = cond["masses"].detach().cpu().numpy().astype(np.float32)
            init_pos_mm[sl] = cond["init_pos"].detach().cpu().numpy().astype(np.float32)
            init_vel_mm[sl] = cond["init_vel"].detach().cpu().numpy().astype(np.float32)

            cursor += bsz
            print(f"[cache] {cursor}/{B_data}")

            del x0_phi_trans, cond, rho_gt, xt0, z_gen, z_gen_raw, phi_pred_trans, phi_pred_phys, phi_gt_phys
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    phi_pred_mm.flush()
    phi_gt_mm.flush()
    raw_rho_mm.flush()
    maps_mm.flush()
    vec_mm.flush()
    orig_rho0_mm.flush()
    orig_phi0_mm.flush()
    masses_mm.flush()
    init_pos_mm.flush()
    init_vel_mm.flush()

    with open(os.path.join(args.out_dir, "meta.pkl"), "wb") as f:
        pickle.dump(
            {
                "B": B_data,
                "B_source": B_source,
                "H": H,
                "W": W,
                "T": T,
                "steps": int(args.steps),
                "rho": float(args.rho),
                "dm_ckpt": args.dm_ckpt,
                "vae_ckpt": vae_ckpt_path,
                "scaler_meta": scaler_meta,
                "dx": float(params_list[0]["dx"]),
                "G": float(params_list[0].get("G", 1.0)),
                "split_path": split_path,
                "cache_order": ["train", "val", "test"],
            },
            f,
        )

    print("[done] cache written to", args.out_dir)


if __name__ == "__main__":
    main()