from __future__ import annotations

import argparse
import glob
import json
import os
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.gravity_dataloader import load_or_generate_gravity_potential
from src.diffusion.VAE import VAE3D


def find_latest_vae_checkpoint(root: str) -> str:
    paths = sorted(glob.glob(os.path.join(root, "*", "vae_best.pt")))
    if not paths:
        raise FileNotFoundError(f"No VAE checkpoint found under {root}")
    return paths[-1]


def compute_phi_norm_stats(phi_seq: np.ndarray, eps: float = 1e-6) -> tuple[float, float]:
    """
    phi_seq: (T,1,H,W) in physical space
    """
    x = np.asarray(phi_seq, dtype=np.float32)
    mu = float(x.mean())
    std = float(x.std())
    std = max(std, eps)
    return mu, std


def normalize_phi(phi_seq: np.ndarray, mu: float, std: float) -> np.ndarray:
    return ((np.asarray(phi_seq, dtype=np.float32) - float(mu)) / float(std)).astype(np.float32)


def unnormalize_phi(phi_seq_norm: np.ndarray, mu: float, std: float) -> np.ndarray:
    return (np.asarray(phi_seq_norm, dtype=np.float32) * float(std) + float(mu)).astype(np.float32)


def load_split_indices(split_path: str, split_name: str) -> np.ndarray:
    if not os.path.exists(split_path):
        raise FileNotFoundError(f"Split file not found: {split_path}")
    z = np.load(split_path)
    if split_name not in z:
        raise KeyError(f"Split '{split_name}' not found in {split_path}")
    return np.asarray(z[split_name], dtype=np.int64)


def save_triptych_plot(
    *,
    gt: np.ndarray,         # (T,H,W)
    recon: np.ndarray,      # (T,H,W)
    title: str,
    out_path: str,
    symmetric: bool = False,
):
    T = gt.shape[0]
    frame_ids = [0, T // 3, (2 * T) // 3, T - 1]
    frame_ids = sorted(set(int(i) for i in frame_ids))

    ncols = len(frame_ids)
    fig, axes = plt.subplots(3, ncols, figsize=(4 * ncols, 9), squeeze=False)

    if symmetric:
        vmax = max(float(np.abs(gt).max()), float(np.abs(recon).max()), 1e-8)
        vmin = -vmax
    else:
        vmin = min(float(gt.min()), float(recon.min()))
        vmax = max(float(gt.max()), float(recon.max()))
        if abs(vmax - vmin) < 1e-8:
            vmax = vmin + 1e-8

    err = np.abs(gt - recon)
    err_vmax = max(float(err.max()), 1e-8)

    for c, t in enumerate(frame_ids):
        im0 = axes[0, c].imshow(gt[t], vmin=vmin, vmax=vmax)
        axes[0, c].set_title(f"GT t={t}")
        axes[0, c].axis("off")

        im1 = axes[1, c].imshow(recon[t], vmin=vmin, vmax=vmax)
        axes[1, c].set_title(f"Recon t={t}")
        axes[1, c].axis("off")

        im2 = axes[2, c].imshow(err[t], vmin=0.0, vmax=err_vmax)
        axes[2, c].set_title(f"|Err| t={t}")
        axes[2, c].axis("off")

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()

    cbar0 = fig.colorbar(im0, ax=axes[0, :].ravel().tolist(), shrink=0.7)
    cbar0.set_label("value")
    cbar1 = fig.colorbar(im2, ax=axes[2, :].ravel().tolist(), shrink=0.7)
    cbar1.set_label("abs error")

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_prior_plot(
    *,
    samples_norm: np.ndarray,   # (N,T,H,W)
    out_path: str,
):
    N, T, _, _ = samples_norm.shape
    frame_ids = [0, T // 3, (2 * T) // 3, T - 1]
    frame_ids = sorted(set(int(i) for i in frame_ids))
    ncols = len(frame_ids)
    nrows = N

    vmax = max(float(np.abs(samples_norm).max()), 1e-8)
    vmin = -vmax

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)

    for r in range(nrows):
        for c, t in enumerate(frame_ids):
            ax = axes[r, c]
            im = ax.imshow(samples_norm[r, t], vmin=vmin, vmax=vmax)
            ax.set_title(f"sample {r} t={t}")
            ax.axis("off")

    fig.suptitle("VAE prior samples (normalized space)", fontsize=14)
    fig.tight_layout()
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae_ckpt", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--B", type=int, default=4096)
    ap.add_argument("--split_name", type=str, default="val", choices=["train", "val", "test"])
    ap.add_argument("--n_recon", type=int, default=8)
    ap.add_argument("--n_prior", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_root", type=str, default="data/gravity_newton")
    ap.add_argument("--generation_chunk_size", type=int, default=32)
    args = ap.parse_args()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    if not args.vae_ckpt:
        args.vae_ckpt = find_latest_vae_checkpoint("checkpoints/vae_gravity_single_mass_potential")

    ckpt = torch.load(args.vae_ckpt, map_location="cpu")
    assert ckpt.get("data_kind") == "single_mass_potential", "Checkpoint is not a gravity VAE"

    H = int(ckpt["H"])
    W = int(ckpt["W"])
    T = int(ckpt["T"])
    latent_dim = int(ckpt["latent_dim"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("Using VAE checkpoint:", args.vae_ckpt)

    vae = VAE3D(
        latent_dim=latent_dim,
        in_ch=int(ckpt["in_ch"]),
        out_ch=int(ckpt["out_ch"]),
        base_ch=int(ckpt["base_ch"]),
        num_downsamples=int(ckpt["num_downsamples"]),
    ).to(device)
    vae.load_state_dict(ckpt["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    if not args.out_dir:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.out_dir = os.path.join("outputs", "vae_gravity_samples", run_id)
    os.makedirs(args.out_dir, exist_ok=True)

    raw_maps, params_list = load_or_generate_gravity_potential(
        H=H,
        W=W,
        T=T,
        B=int(args.B),
        include_positions=False,
        seed=0,
        generation_chunk_size=int(args.generation_chunk_size),
        data_root=args.data_root,
    )

    split_path = str(ckpt["split"]["path"])
    split_indices = load_split_indices(split_path, args.split_name)

    rng = np.random.default_rng(int(args.seed))
    if int(args.n_recon) > len(split_indices):
        raise ValueError(f"Requested n_recon={args.n_recon} but split has only {len(split_indices)} samples")
    chosen = rng.choice(split_indices, size=int(args.n_recon), replace=False)

    results = {
        "vae_ckpt": args.vae_ckpt,
        "split_path": split_path,
        "split_name": args.split_name,
        "items": [],
    }

    first_mu_shape = None

    with torch.no_grad():
        for j, idx in enumerate(chosen):
            phi_phys = np.array(raw_maps[int(idx)], dtype=np.float32, copy=True)   # (T,1,H,W)
            mu_phi, std_phi = compute_phi_norm_stats(phi_phys)
            phi_norm = normalize_phi(phi_phys, mu_phi, std_phi)                    # (T,1,H,W)

            x = torch.from_numpy(phi_norm).permute(1, 0, 2, 3).unsqueeze(0).to(device)  # (1,1,T,H,W)

            mu_lat, logvar_lat = vae.encoder(x)
            recon_mu = vae.decoder(mu_lat).float()   # deterministic reconstruction

            if first_mu_shape is None:
                first_mu_shape = tuple(mu_lat.shape)
                print("[latent shape]", first_mu_shape)

            x_np = x[0, 0].detach().cpu().numpy().astype(np.float32)               # (T,H,W)
            recon_np = recon_mu[0, 0].detach().cpu().numpy().astype(np.float32)    # (T,H,W)

            phi_phys_ch_first = np.transpose(phi_phys, (1, 0, 2, 3))[0]            # (T,H,W)
            recon_phys = unnormalize_phi(recon_np[:, None, :, :], mu_phi, std_phi)[:, 0]  # (T,H,W)

            mse_norm = float(np.mean((recon_np - x_np) ** 2))
            mae_norm = float(np.mean(np.abs(recon_np - x_np)))
            mse_phys = float(np.mean((recon_phys - phi_phys_ch_first) ** 2))
            mae_phys = float(np.mean(np.abs(recon_phys - phi_phys_ch_first)))

            npz_path = os.path.join(args.out_dir, f"recon_idx{int(idx):05d}.npz")
            np.savez_compressed(
                npz_path,
                phi_gt_norm=x_np[None, ...].astype(np.float32),
                phi_recon_norm=recon_np[None, ...].astype(np.float32),
                phi_gt_phys=phi_phys_ch_first[None, ...].astype(np.float32),
                phi_recon_phys=recon_phys[None, ...].astype(np.float32),
                mu_phi=np.asarray(mu_phi, dtype=np.float32),
                std_phi=np.asarray(std_phi, dtype=np.float32),
                mu_lat_mean=np.asarray(float(mu_lat.mean().item()), dtype=np.float32),
                mu_lat_std=np.asarray(float(mu_lat.std().item()), dtype=np.float32),
                logvar_lat_mean=np.asarray(float(logvar_lat.mean().item()), dtype=np.float32),
                logvar_lat_std=np.asarray(float(logvar_lat.std().item()), dtype=np.float32),
                mse_norm=np.asarray(mse_norm, dtype=np.float32),
                mae_norm=np.asarray(mae_norm, dtype=np.float32),
                mse_phys=np.asarray(mse_phys, dtype=np.float32),
                mae_phys=np.asarray(mae_phys, dtype=np.float32),
            )

            save_triptych_plot(
                gt=x_np,
                recon=recon_np,
                title=f"Normalized reconstruction | idx={int(idx)} | mse={mse_norm:.3e}",
                out_path=os.path.join(args.out_dir, f"recon_norm_idx{int(idx):05d}.png"),
                symmetric=True,
            )

            save_triptych_plot(
                gt=phi_phys_ch_first,
                recon=recon_phys,
                title=f"Physical reconstruction | idx={int(idx)} | mse={mse_phys:.3e}",
                out_path=os.path.join(args.out_dir, f"recon_phys_idx{int(idx):05d}.png"),
                symmetric=True,
            )

            print(
                f"[recon {j+1}/{len(chosen)}] idx={int(idx)} "
                f"mse_norm={mse_norm:.6e} mae_norm={mae_norm:.6e} "
                f"| mse_phys={mse_phys:.6e} mae_phys={mae_phys:.6e}"
            )

            results["items"].append(
                {
                    "idx": int(idx),
                    "mse_norm": mse_norm,
                    "mae_norm": mae_norm,
                    "mse_phys": mse_phys,
                    "mae_phys": mae_phys,
                    "mu_phi": mu_phi,
                    "std_phi": std_phi,
                }
            )

        if first_mu_shape is None:
            raise RuntimeError("No reconstructions were processed")

        # Prior samples in normalized space
        if int(args.n_prior) > 0:
            prior_shape = (int(args.n_prior),) + first_mu_shape[1:]
            z_prior = torch.randn(prior_shape, device=device)
            phi_prior = vae.decoder(z_prior).float()      # (N,1,T,H,W)
            phi_prior_np = phi_prior[:, 0].detach().cpu().numpy().astype(np.float32)  # (N,T,H,W)

            np.savez_compressed(
                os.path.join(args.out_dir, "prior_samples_norm.npz"),
                phi_prior_norm=phi_prior_np.astype(np.float32),
            )

            save_prior_plot(
                samples_norm=phi_prior_np,
                out_path=os.path.join(args.out_dir, "prior_samples_norm.png"),
            )

            print(f"[prior] saved {args.n_prior} prior samples in normalized space")

    if results["items"]:
        mean_mse_norm = float(np.mean([x["mse_norm"] for x in results["items"]]))
        mean_mae_norm = float(np.mean([x["mae_norm"] for x in results["items"]]))
        mean_mse_phys = float(np.mean([x["mse_phys"] for x in results["items"]]))
        mean_mae_phys = float(np.mean([x["mae_phys"] for x in results["items"]]))
        results["summary"] = {
            "mean_mse_norm": mean_mse_norm,
            "mean_mae_norm": mean_mae_norm,
            "mean_mse_phys": mean_mse_phys,
            "mean_mae_phys": mean_mae_phys,
        }
        print(
            "[summary] "
            f"mean_mse_norm={mean_mse_norm:.6e} mean_mae_norm={mean_mae_norm:.6e} "
            f"| mean_mse_phys={mean_mse_phys:.6e} mean_mae_phys={mean_mae_phys:.6e}"
        )

    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("[done] wrote outputs to:", args.out_dir)


if __name__ == "__main__":
    main()