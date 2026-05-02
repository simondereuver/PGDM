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
from src.diffusion.VAE import VAE3D
from src.diffusion.diffusion import edm_heun_sampler
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.model_unet import Unet


def make_latent_norm_fns(dm: dict, device: torch.device):
    ln = dm.get("latent_norm", None)
    if ln is None:
        raise KeyError("DM checkpoint missing latent_norm")

    mode = str(ln.get("mode", "global")).lower()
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


def move_cond_to_device(cond: dict, device: torch.device) -> dict:
    out = {}
    for k, v in cond.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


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


def build_dm(dm_ckpt_path: str, device: torch.device):
    dm = torch.load(dm_ckpt_path, map_location="cpu", weights_only=False)
    assert dm.get("data_kind") == "single_mass_potential", "DM checkpoint is not a single-mass-potential model"

    input_dims = tuple(dm["edm"]["input_dims"])
    latent_dim = int(input_dims[0])
    T = int(dm["T"])
    H_lat = int(input_dims[2])

    cond_map_channels = int(dm["cond"]["map_channels"])
    cond_vec_dim = int(dm["cond"]["vec_dim"])

    # Match the corrected DM trainer defaults.
    sig_embed = SigmaEmbedderSinCos(512)
    unet = Unet(
        in_dim=H_lat,
        in_ch=latent_dim,
        out_ch=latent_dim,
        seq_len=T,
        temb_ch=512,
        sig_embed=sig_embed,
        channels=[64, 128, 128, 128],
        attn_resolutions=[16, 8],
        num_res_blocks=2,
        dropout=0.0,
        cond_map_channels=cond_map_channels,
        cond_vec_dim=cond_vec_dim,
        ctx_dim=128,
    ).to(device)

    model = EDMPrecond(net=unet, input_dims=input_dims).to(device)
    model.load_state_dict(dm["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, dm


def build_vae(vae_ckpt_path: str, device: torch.device):
    ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt.get("data_kind") == "single_mass_potential", "VAE checkpoint is not a single-mass-potential model"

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
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running:", __file__)
    print("Using device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    dm_model, dm = build_dm(args.dm_ckpt, device=device)
    vae, vae_ckpt = build_vae(dm["vae_ckpt"], device=device)
    _norm_lat, unnorm_lat, norm_mode = make_latent_norm_fns(dm, device)
    print("[latent_norm] mode:", norm_mode)

    phi_norm_cfg = dm.get("phi_norm", {"mode": "none"})
    phi_norm_mode = str(phi_norm_cfg.get("mode", "none")).lower()
    phi_norm_eps = float(phi_norm_cfg.get("eps", 1e-6))
    phi_mu = float(phi_norm_cfg["mu"]) if "mu" in phi_norm_cfg else None
    phi_std = float(phi_norm_cfg["std"]) if "std" in phi_norm_cfg else None

    if phi_norm_mode == "global_fixed":
        print(f"[phi_norm] mode=global_fixed mu={phi_mu:+.6e} std={phi_std:.6e}")
    else:
        print(f"[phi_norm] mode={phi_norm_mode} eps={phi_norm_eps:.1e}")

    H = int(dm["H"])
    W = int(dm["W"])
    T = int(dm["T"])
    input_dims = tuple(dm["edm"]["input_dims"])

    split_path = str(dm["split"]["path"])
    zsplit = np.load(split_path)
    split_source = {
        "train": np.asarray(zsplit["train"], dtype=np.int64),
        "val": np.asarray(zsplit["val"], dtype=np.int64),
        "test": np.asarray(zsplit["test"], dtype=np.int64),
    }

    B_source = int(dm["split"]["n"])
    if int(args.B) != B_source:
        print(f"[warn] Ignoring --B={args.B}; using DM source size B={B_source}")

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
        normalize_mode=phi_norm_mode,
        phi_norm_eps=phi_norm_eps,
        global_phi_mu=phi_mu,
        global_phi_std=phi_std,
    )

    ordered_source_idx = np.concatenate(
        [split_source["train"], split_source["val"], split_source["test"]],
        axis=0,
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
        shape=(B_data, 2, H, W),
    )
    cond_vec_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "cond_vec.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 7),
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

            xt0 = torch.randn((bsz,) + input_dims, device=device, dtype=torch.float32) * sigmas[0]
            z_gen = edm_heun_sampler(model=dm_model, sigmas=sigmas, xt=xt0, cond=cond)
            z_gen_raw = unnorm_lat(z_gen)

            phi_pred_model = vae.decoder(z_gen_raw).float()
            phi_pred_phys = maybe_unnorm_phi(phi_pred_model, cond=cond, phi_norm_cfg=phi_norm_cfg)
            phi_gt_phys = maybe_unnorm_phi(x0_maps, cond=cond, phi_norm_cfg=phi_norm_cfg)

            cond_maps_phys = torch.stack(
                [phi_gt_phys[:, 0, 0], phi_gt_phys[:, 0, 1]],
                dim=1,
            ).float()

            sl = slice(cursor, cursor + bsz)
            phi_pred_mm[sl] = phi_pred_phys.detach().cpu().numpy().astype(np.float32)
            phi_gt_mm[sl] = phi_gt_phys.detach().cpu().numpy().astype(np.float32)
            positions_gt_mm[sl] = positions_gt.detach().cpu().numpy().astype(np.float32)
            cond_maps_mm[sl] = cond_maps_phys.detach().cpu().numpy().astype(np.float32)
            cond_vec_mm[sl] = cond["vec"].detach().cpu().numpy().astype(np.float32)
            mass_mm[sl] = cond["mass"].detach().cpu().numpy().astype(np.float32)
            init_pos_mm[sl] = cond["init_pos"].detach().cpu().numpy().astype(np.float32)
            init_vel_mm[sl] = cond["init_vel"].detach().cpu().numpy().astype(np.float32)
            dt_saved_mm[sl] = cond["dt_saved"].detach().cpu().numpy().astype(np.float32)
            softening_mm[sl] = cond["softening"].detach().cpu().numpy().astype(np.float32)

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
                "data_kind": "single_mass_potential_cache",
                "B": B_data,
                "B_source": B_source,
                "H": H,
                "W": W,
                "T": T,
                "steps": int(args.steps),
                "rho": float(args.rho),
                "dm_ckpt": args.dm_ckpt,
                "vae_ckpt": dm["vae_ckpt"],
                "split_path": split_path,
                "cache_order": ["train", "val", "test"],
                "dx": float(params_list[0]["dx"]),
                "G": float(params_list[0].get("G", 1.0)),
                "softening": float(params_list[0].get("softening", 1.0)),
                "mass_range": tuple(params_list[0].get("mass_range", (0.5, 4.5))),
                "speed_range": tuple(params_list[0].get("speed_range", (0.35, 2.25))),
                "dt_saved": float(params_list[0].get("dt_saved", 1.0)),
                "phi_norm": {
                    "mode": phi_norm_mode,
                    "eps": phi_norm_eps,
                    "mu": phi_mu,
                    "std": phi_std,
                },
            },
            f,
        )

    print("[done] cache written to", args.out_dir)


if __name__ == "__main__":
    main()