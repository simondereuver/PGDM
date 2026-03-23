from __future__ import annotations

import os
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from src.data.gravity_dataloader import GravityVAEDataset, load_or_generate_gravity_potential
from src.data.gravity_scaling import estimate_potential_scaler_from_array
from src.diffusion.VAE import VAE3D, vae_loss


def make_or_load_split_indices(
    *,
    n: int,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    seed: int = 42,
    save_path: str | None = None,
):
    assert 0 < train_frac < 1
    assert 0 < val_frac < 1
    assert train_frac + val_frac < 1

    if save_path is not None and os.path.exists(save_path):
        z = np.load(save_path)
        return z["train"], z["val"], z["test"]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    idx_train = perm[:n_train]
    idx_val = perm[n_train:n_train + n_val]
    idx_test = perm[n_train + n_val:]

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savez(save_path, train=idx_train, val=idx_val, test=idx_test)

    return idx_train, idx_val, idx_test


def main():
    # ---------------------------
    # Data config
    # ---------------------------
    H = W = 128
    T = 32
    B = 4096
    batch_size = 8
    num_workers = 0 if os.name == "nt" else 8

    # ---------------------------
    # Training config
    # ---------------------------
    latent_dim = 64
    base_ch = 32
    num_downsamples = 2
    epochs = 100
    lr = 1e-4
    beta = 1e-4

    TRAIN_FRAC = 0.8
    VAL_FRAC = 0.1
    SPLIT_SEED = 42

    raw_phi, _raw_rho, _params_list = load_or_generate_gravity_potential(
        H=H,
        W=W,
        T=T,
        B=B,
        include_rho=True,
        seed=0,
        generation_chunk_size=32,
    )

    split_path = os.path.join(
        "data",
        "gravity",
        "splits",
        f"splits_{H}x{W}_T{T}_B{B}_seed{SPLIT_SEED}.npz",
    )
    idx_train, idx_val, idx_test = make_or_load_split_indices(
        n=B,
        train_frac=TRAIN_FRAC,
        val_frac=VAL_FRAC,
        seed=SPLIT_SEED,
        save_path=split_path,
    )
    print(f"[Split] train={len(idx_train)} val={len(idx_val)} test={len(idx_test)}")

    # Scaler is estimated from physical phi only (channel 0).
    rng = np.random.default_rng(SPLIT_SEED)
    scaler_sample_n = min(256, len(idx_train))
    scaler_idx = rng.choice(idx_train, size=scaler_sample_n, replace=False)
    train_phi_view = np.asarray(raw_phi[scaler_idx, :, 0:1], dtype=np.float32)
    scaler, scaler_meta = estimate_potential_scaler_from_array(
        train_phi_view,
        mode="asinh",
        estimator="p99",
        eps=1e-12,
    )
    print(
        "[Scaler] "
        f"mode={scaler_meta.mode} estimator={scaler_meta.estimator} "
        f"scale={scaler_meta.scale:.6e} shift={scaler_meta.shift:+.6e}"
    )

    base_ds = GravityVAEDataset(raw_phi=raw_phi, scaler=scaler, T=T, H=H, W=W)
    train_ds = Subset(base_ds, idx_train.tolist())
    val_ds = Subset(base_ds, idx_val.tolist())

    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    vae = VAE3D(
        latent_dim=latent_dim,
        in_ch=1,
        out_ch=1,
        base_ch=base_ch,
        num_downsamples=num_downsamples,
    ).to(device)
    optimizer = torch.optim.AdamW(vae.parameters(), lr=lr)

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join("runs", "vae_gravity", run_id)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    best_val = float("inf")
    ckpt_dir = os.path.join("checkpoints", "vae_gravity", run_id)
    os.makedirs(ckpt_dir, exist_ok=True)

    for epoch in range(1, epochs + 1):
        vae.train()
        train_total = 0.0
        train_recon = 0.0
        train_kl = 0.0
        n_train = 0

        for x in train_dl:
            x = x.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            recon, mu, logvar = vae(x)
            loss, recon_loss, kl = vae_loss(recon, x, mu, logvar, beta=beta)
            loss.backward()
            optimizer.step()

            bs = x.shape[0]
            train_total += float(loss.item()) * bs
            train_recon += float(recon_loss.item()) * bs
            train_kl += float(kl.item()) * bs
            n_train += bs

        vae.eval()
        val_total = 0.0
        val_recon = 0.0
        val_kl = 0.0
        n_val = 0
        with torch.no_grad():
            for x in val_dl:
                x = x.to(device, non_blocking=True)
                recon, mu, logvar = vae(x)
                loss, recon_loss, kl = vae_loss(recon, x, mu, logvar, beta=beta)
                bs = x.shape[0]
                val_total += float(loss.item()) * bs
                val_recon += float(recon_loss.item()) * bs
                val_kl += float(kl.item()) * bs
                n_val += bs

        train_total /= max(n_train, 1)
        train_recon /= max(n_train, 1)
        train_kl /= max(n_train, 1)
        val_total /= max(n_val, 1)
        val_recon /= max(n_val, 1)
        val_kl /= max(n_val, 1)

        writer.add_scalar("train/loss_total", train_total, epoch)
        writer.add_scalar("train/loss_recon", train_recon, epoch)
        writer.add_scalar("train/loss_kl", train_kl, epoch)
        writer.add_scalar("val/loss_total", val_total, epoch)
        writer.add_scalar("val/loss_recon", val_recon, epoch)
        writer.add_scalar("val/loss_kl", val_kl, epoch)

        print(
            f"[epoch {epoch:03d}] "
            f"train_total={train_total:.6f} train_recon={train_recon:.6f} train_kl={train_kl:.6f} | "
            f"val_total={val_total:.6f} val_recon={val_recon:.6f} val_kl={val_kl:.6f}"
        )

        ckpt = {
            "state_dict": vae.state_dict(),
            "latent_dim": latent_dim,
            "in_ch": 1,
            "out_ch": 1,
            "base_ch": base_ch,
            "num_downsamples": num_downsamples,
            **scaler.state_dict(),
            "split": {
                "path": split_path,
                "seed": SPLIT_SEED,
                "train_frac": TRAIN_FRAC,
                "val_frac": VAL_FRAC,
                "n": B,
            },
            "H": int(H),
            "W": int(W),
            "T": int(T),
        }

        torch.save(ckpt, os.path.join(ckpt_dir, "vae_last.pt"))
        if val_total < best_val:
            best_val = val_total
            torch.save(ckpt, os.path.join(ckpt_dir, "vae_best.pt"))

    writer.close()
    print("Saved checkpoints to:", ckpt_dir)


if __name__ == "__main__":
    main()
