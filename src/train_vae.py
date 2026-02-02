"""
train_vae_fast.py — fixed AMP/autocast + safer DataLoader + correct loss tracking.

Key fixes:
- Use torch.amp autocast/GradScaler correctly (no device_type kwarg).
- Create GradScaler once (not every epoch).
- Actually accumulate epoch_loss.
- Make DataLoader robust: persistent_workers only if num_workers>0, and safe fallback values.
- Use autocast only on CUDA; CPU path runs in fp32.
"""

import os
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.equations.heat_conduction.params import generate_new_heat_data
from src.train_latent_diffusion import HeatCondVideoDataset
from src.diffusion.VAE import VAE3D, vae_loss

from torch.amp import autocast, GradScaler

# Performance knobs
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")


def print_flux_stats(
    name: str,
    x: np.ndarray,
    clip: float | None = None,
    sample_n: int = 2_000_000,
    seed: int = 0,
):
    """
    x: (B,T,2,H,W) float32
    Prints robust tail stats using random sampling + optional clipping diagnostics.
    """
    assert x.ndim == 5, f"expected (B,T,2,H,W), got {x.shape}"
    B, T, C, H, W = x.shape
    rng = np.random.default_rng(seed)

    n_total = B * T * C * H * W
    n = int(min(sample_n, n_total))
    flat_idx = rng.integers(0, n_total, size=n, dtype=np.int64)

    w = flat_idx % W
    tmp = flat_idx // W
    h = tmp % H
    tmp = tmp // H
    c = tmp % C
    tmp = tmp // C
    t = tmp % T
    b = tmp // T

    sample = x[b, t, c, h, w].astype(np.float64)
    abs_sample = np.abs(sample)

    def pct(v):
        return float(np.percentile(abs_sample, v))

    print(f"\n[{name}] sample_n={n:,} shape={x.shape}")
    print(f"  mean={float(sample.mean()):.4g} std={float(sample.std()):.4g}")
    print(
        f"  |x| p90={pct(90):.4g} p99={pct(99):.4g} p99.9={pct(99.9):.4g} "
        f"p99.99={pct(99.99):.4g} max(sample)={float(abs_sample.max()):.4g}"
    )

    if clip is not None:
        frac_hi = float((x > clip).mean())
        frac_lo = float((x < -clip).mean())
        frac = frac_hi + frac_lo

        clipped_t = (np.abs(x) > clip).mean(axis=(0, 2, 3, 4))
        top_t = np.argsort(clipped_t)[-5:][::-1]

        print(f"  clip=±{clip}: frac_clipped={frac:.6%} (hi={frac_hi:.6%}, lo={frac_lo:.6%})")
        print("  worst timesteps by clipping rate:")
        for tt in top_t:
            print(f"    t={int(tt):2d}: {float(clipped_t[tt]):.6%}")


def compute_flux_scale(raw_flux: np.ndarray, mode: str = "std") -> float:
    if raw_flux.size == 0:
        return 1.0

    if mode == "std":
        s = float(np.std(raw_flux, dtype=np.float64))
    elif mode == "p99":
        s = float(np.percentile(np.abs(raw_flux), 99.0))
    else:
        raise ValueError(f"Unknown scale mode: {mode}")

    return max(s, 1e-8)


def apply_flux_scaling(raw_flux: np.ndarray, scale: float) -> np.ndarray:
    return (raw_flux / scale).astype(np.float32)


def invert_flux_scaling(flux_norm: np.ndarray, scale: float) -> np.ndarray:
    return (flux_norm * scale).astype(np.float32)


def main():
    # -----------------------
    # Config
    # -----------------------
    H = W = 128
    T = 32
    B = 4096

    FLUX_SCALE_MODE = "std"  # "std" | "p99"
    CLIP = 10.0

    data_dir = os.path.join("data", "heat_conduction", f"vae_cache_{H}x{W}_T{T}_B{B}")
    os.makedirs(data_dir, exist_ok=True)
    flux_path = os.path.join(data_dir, "raw_flux.npy")
    params_path = os.path.join(data_dir, "params_list.pkl")

    # -----------------------
    # Load or generate data
    # -----------------------
    if os.path.exists(flux_path) and os.path.exists(params_path):
        print("Loading cached heat data...")
        raw_flux = np.load(flux_path)  # (B,T,2,H,W)
        with open(params_path, "rb") as f:
            params_list = pickle.load(f)
    else:
        print("Generating heat conduction data...")
        _raw_obs, raw_flux, params_list = generate_new_heat_data(
            Nx=W,
            Ny=H,
            max_samples=B,
            return_params=True,
            return_flux=True,
        )
        np.save(flux_path, raw_flux)
        with open(params_path, "wb") as f:
            pickle.dump(params_list, f)
        print("Data generation done.")

    # -----------------------
    # Scaling (forward)
    # -----------------------
    flux_scale = compute_flux_scale(raw_flux, mode=FLUX_SCALE_MODE)
    raw_flux_norm = apply_flux_scaling(raw_flux, flux_scale)
    raw_flux_norm = np.clip(raw_flux_norm, -CLIP, CLIP)

    # VAE expects (B, C, T, H, W)
    x = torch.from_numpy(raw_flux_norm).permute(0, 2, 1, 3, 4).float()

    # -----------------------
    # Dataset / DataLoader
    # -----------------------
    ds = HeatCondVideoDataset(x, params_list)

    # You can tweak these:
    batch_size = 96
    num_workers = 4

    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
        drop_last=True,
    )

    # -----------------------
    # Model
    # -----------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = VAE3D(latent_dim=64, in_ch=2, out_ch=2, base_ch=32, num_downsamples=2).to(device)
    optimizer = torch.optim.AdamW(vae.parameters(), lr=1e-4)

    # AMP setup (only meaningful on CUDA)
    use_cuda_amp = (device.type == "cuda")
    scaler = GradScaler("cuda", enabled=use_cuda_amp)

    # -----------------------
    # Train
    # -----------------------
    epochs = 200
    vae.train()

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        pbar = tqdm(dl, desc=f"Epoch {epoch}", dynamic_ncols=True, mininterval=0.5)

        for x0, _cond in pbar:
            x0 = x0.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if use_cuda_amp:
                with autocast("cuda", dtype=torch.float16):
                    recon, mu, logvar = vae(x0)
                    loss, recon_loss, kl = vae_loss(recon, x0, mu, logvar, beta=1e-4)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                recon, mu, logvar = vae(x0)
                loss, recon_loss, kl = vae_loss(recon, x0, mu, logvar, beta=1e-4)
                loss.backward()
                optimizer.step()

            loss_val = float(loss.detach().cpu())
            epoch_loss += loss_val

            pbar.set_postfix(
                loss=loss_val,
                recon=float(recon_loss.detach().cpu()),
                kl=float(kl.detach().cpu()),
            )

        avg = epoch_loss / max(1, len(dl))
        print(f"Epoch {epoch}: loss = {avg:.6f}")

    # -----------------------
    # Save checkpoint (store scale + mode)
    # -----------------------
    os.makedirs("checkpoints", exist_ok=True)
    ckpt = "checkpoints/vae3d_heat_flux_lat64.pt"
    torch.save(
        {
            "state_dict": vae.state_dict(),
            "flux_scale": float(flux_scale),
            "flux_scale_mode": FLUX_SCALE_MODE,
            "H": H,
            "W": W,
            "T": T,
            "clip": float(CLIP),
        },
        ckpt,
    )
    print("Saved:", ckpt)

    # -----------------------
    # Demo: invert scaling on one sample
    # -----------------------
    vae.eval()
    with torch.no_grad():
        xb = x[:1].to(device)  # normalized input
        recon_b, _, _ = vae(xb)
        recon_b_np = recon_b.cpu().permute(0, 2, 1, 3, 4).numpy()  # (B,T,2,H,W)

    recon_phys = invert_flux_scaling(recon_b_np, flux_scale)
    gt_phys = raw_flux[:1]

    mse_phys = float(np.mean((recon_phys - gt_phys) ** 2))
    print(f"[Demo] physical-unit recon MSE (1 sample): {mse_phys:.6e}")
    print(f"[Demo] recon_phys min/max: {recon_phys.min():.3e} {recon_phys.max():.3e}")


if __name__ == "__main__":
    main()
