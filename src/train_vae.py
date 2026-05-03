"""
src/train_vae.py (FULL FILE)

Updated to work with:
- src/data/hc_dataloader.py (new API: VAEDataset + load_or_generate_heat_flux)
- src/data/scaling.py (FluxScaler(mode, scale), supports "asinh" and "linear"/"std")

Key fixes:
1) Separate "how to estimate scale" from "how to transform":
   - SCALE_EST_MODE: "std" | "p99"
   - FLUX_TRANSFORM_MODE: "asinh" | "linear" | "std"

2) Stats printing supports asinh correctly (reports transformed-space distribution).
3) Demo reconstruction in physical units uses scaler.inverse_np (critical for asinh).
4) Uses Subset indices to avoid copying huge raw_flux arrays.
5) Windows-safe: num_workers=0 by default on Windows.
"""

import os
import numpy as np
import torch
from datetime import datetime
from tqdm import tqdm

from torch.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, Subset

from src.data.hc_dataloader import load_or_generate_heat_flux, VAEDataset
from src.data.scaling import FluxScaler
from src.diffusion.VAE import VAE3D, vae_loss

from src.scripts.post_scaler_stats import sample_post_scaler_stats

# Performance knobs
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")


def compute_flux_scale(raw_flux: np.ndarray, mode: str = "std") -> float:
    """
    Returns a single global scale factor.
    mode:
      - "std": global standard deviation of raw_flux
      - "p99": 99th percentile of |raw_flux|
    """
    if raw_flux.size == 0:
        return 1.0

    mode = str(mode).lower()
    if mode == "std":
        s = float(np.std(raw_flux, dtype=np.float64))
    elif mode == "p99":
        s = float(np.percentile(np.abs(raw_flux), 99.0))
    else:
        raise ValueError(f"Unknown scale estimator mode: {mode} (use 'std' or 'p99')")

    return max(s, 1e-8)


def sample_flux_stats(
    name: str,
    x: np.ndarray,
    transform_mode: str = "linear",
    scale: float = 1.0,
    sample_n: int = 2_000_000,
    seed: int = 0,
    clip: float | None = None,  # diagnostics in transformed space
):
    """
    Sample-based robust stats for HUGE arrays.

    x: (B,T,2,H,W) float32
    transform_mode:
      - "linear"/"std": reports x/scale
      - "asinh":        reports asinh(x/scale)
    clip: if provided, reports approx frac(|transformed| > clip) over sampled points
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

    mode = str(transform_mode).lower()
    s = float(scale)
    denom = max(s, 1e-12)

    if mode in {"linear", "std"}:
        sample = sample / denom
    elif mode == "asinh":
        sample = np.arcsinh(sample / denom)
    else:
        raise ValueError(f"Unknown transform_mode: {transform_mode} (use 'linear'|'std'|'asinh')")

    abs_sample = np.abs(sample)

    def pct(v):
        return float(np.percentile(abs_sample, v))

    print(f"\n[{name}] sample_n={n:,} shape={x.shape} mode={mode} scale={s:.6g}")
    print(f"  mean={float(sample.mean()):.6g} std={float(sample.std()):.6g}")
    print(
        f"  |x| p90={pct(90):.6g} p99={pct(99):.6g} p99.9={pct(99.9):.6g} "
        f"p99.99={pct(99.99):.6g} max(sample)={float(abs_sample.max()):.6g}"
    )

    if clip is not None:
        frac_clip = float(np.mean(abs_sample > clip))
        print(f"  approx frac(|transformed| > {clip}) in sample = {frac_clip:.6%}")

from src.data.scaling import FluxScaler

def sample_flux_stats_transformed(
    name: str,
    x: np.ndarray,
    scaler: FluxScaler,
    sample_n: int = 2_000_000,
    seed: int = 0,
    clip: float | None = None,  # diagnostic only
):
    """
    Sample-based robust stats in the *exact* space produced by scaler.forward_np().
    x: (B,T,2,H,W) float32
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

    sample = x[b, t, c, h, w].astype(np.float64)  # physical units sample

    # Apply the *exact* transform to the sample (no giant allocations)
    s = float(scaler.scale)
    eps = float(getattr(scaler, "eps", 1e-12))
    denom = s + eps

    if scaler.mode in {"linear", "std"}:
        y = sample / denom
    elif scaler.mode == "asinh":
        y = np.arcsinh(sample / denom)
    else:
        raise ValueError(f"Unknown scaler.mode: {scaler.mode}")

    abs_y = np.abs(y)

    def pct(v): return float(np.percentile(abs_y, v))

    print(f"\n[{name}] sample_n={n:,} shape={x.shape} mode={scaler.mode} scale={s:.6g}")
    print(f"  mean={float(y.mean()):.6g} std={float(y.std()):.6g}")
    print(
        f"  |y| p90={pct(90):.6g} p99={pct(99):.6g} p99.9={pct(99.9):.6g} "
        f"p99.99={pct(99.99):.6g} max(sample)={float(abs_y.max()):.6g}"
    )
    if clip is not None:
        frac_clip = float(np.mean(abs_y > clip))
        print(f"  approx frac(|y| > {clip}) in sample = {frac_clip:.6%}")


def make_loader_from_indices(
    base_dataset,
    indices: np.ndarray,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    drop_last: bool,
):
    """
    Use Subset to avoid copying raw_flux subsets (critical for huge datasets).
    """
    subset = Subset(base_dataset, indices.tolist())

    dl = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )
    return subset, dl


def main():
    # -------------------
    # Config
    # -------------------
    H = W = 128
    T = 32
    B = 4096

    TRAIN_FRAC = 0.8
    VAL_FRAC = 0.1
    SPLIT_SEED = 42

    # Separate knobs:
    SCALE_EST_MODE = "std"          # "std" | "p99"
    FLUX_TRANSFORM_MODE = "asinh"   # "asinh" | "linear" | "std"

    SAMPLE_STATS_N = 2_000_000
    SAMPLE_STATS_CLIP_DIAG = 10.0   # only diagnostics in transformed space (no clipping in dataset)

    # Training
    batch_size = 64
    num_workers = 0 if os.name == "nt" else 2
    epochs = 100
    beta = 1e-4
    lr = 1e-4

    # -------------------
    # Load / generate data
    # -------------------
    raw_flux, _params_list = load_or_generate_heat_flux(H=H, W=W, T=T, B=B, save_every=128, include_T=True)

    assert raw_flux.shape == (B, T, 4, H, W), f"unexpected raw_flux shape: {raw_flux.shape}"
    assert raw_flux.dtype == np.float32, f"expected float32, got {raw_flux.dtype}"

    # -------------------
    # Scaling config (global)
    # -------------------
    flux_scale = compute_flux_scale(raw_flux, mode=SCALE_EST_MODE)
    scaler = FluxScaler(mode=FLUX_TRANSFORM_MODE, scale=flux_scale)


    # What the VAE will actually see (post-scaler) — no big allocations
    sample_post_scaler_stats(
        raw_flux,
        scaler,
        name="flux_transformed (what VAE sees)",
        sample_n=2_000_000,
        seed=1,
        clip_diag=10.0,
    )

    # Optional: physical-units baseline (identity transform)
    identity = FluxScaler(mode="linear", scale=1.0)
    sample_post_scaler_stats(
        raw_flux,
        identity,
        name="flux_raw (physical units)",
        sample_n=2_000_000,
        seed=0,
        clip_diag=None,
    )


    # raw stats in physical units (identity scaler)
    print("\n=== Data stats from flux scaler ===")
    identity = FluxScaler(mode="linear", scale=1.0)
    sample_flux_stats_transformed("raw_flux (physical units)", raw_flux, scaler=identity, seed=0)

    # stats in the exact space your VAE sees
    sample_flux_stats_transformed("flux_transformed (what VAE sees)", raw_flux, scaler=scaler, seed=1, clip=10.0)

    print("\n=== Flux scaling ===")
    print(f"scale_est={SCALE_EST_MODE}  transform_mode={FLUX_TRANSFORM_MODE}  flux_scale={flux_scale:.6g}")

    # Diagnostics: raw vs what VAE sees (transformed space)
    sample_flux_stats(
        "raw_flux (physical units)",
        raw_flux,
        transform_mode="linear",
        scale=1.0,
        sample_n=SAMPLE_STATS_N,
        seed=0,
        clip=None,
    )
    sample_flux_stats(
        "flux_transformed (what VAE sees)",
        raw_flux,
        transform_mode=FLUX_TRANSFORM_MODE,
        scale=flux_scale,
        sample_n=SAMPLE_STATS_N,
        seed=1,
        clip=SAMPLE_STATS_CLIP_DIAG,
    )

    # -------------------
    # Deterministic split (indices only, no copying)
    # -------------------
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(B)
    n_train = int(B * TRAIN_FRAC)
    n_val = int(B * VAL_FRAC)
    n_test = B - n_train - n_val

    idx_train = perm[:n_train]
    idx_val = perm[n_train: n_train + n_val]
    idx_test = perm[n_train + n_val:]

    print("\n=== Split ===")
    print(f"train={len(idx_train)} val={len(idx_val)} test={len(idx_test)}")

    # -------------------
    # Dataset / DataLoader
    # -------------------
    base_ds = VAEDataset(raw_flux=raw_flux, scaler=scaler, T=T, H=H, W=W)

    train_ds, train_dl = make_loader_from_indices(
        base_dataset=base_ds,
        indices=idx_train,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        drop_last=True,
    )
    val_ds, val_dl = make_loader_from_indices(
        base_dataset=base_ds,
        indices=idx_val,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        drop_last=False,
    )
    test_ds, test_dl = make_loader_from_indices(
        base_dataset=base_ds,
        indices=idx_test,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        drop_last=False,
    )

    # -------------------
    # Model / optimizer
    # -------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = VAE3D(latent_dim=64, in_ch=4, out_ch=4, base_ch=32, num_downsamples=2).to(device)
    optimizer = torch.optim.AdamW(vae.parameters(), lr=lr)

    use_cuda_amp = (device.type == "cuda")
    grad_scaler = GradScaler("cuda", enabled=use_cuda_amp)

    # -------------------
    # Logging / checkpoints
    # -------------------
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join("runs", "vae", run_id)
    ckpt_dir = os.path.join("checkpoints", "vae", run_id)
    os.makedirs(ckpt_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=log_dir)
    global_step = 0

    writer.add_text(
        "hparams",
        (
            f"H={H}, W={W}, T={T}, B={B}, split=({len(idx_train)}/{len(idx_val)}/{len(idx_test)}), "
            f"batch_size={batch_size}, num_workers={num_workers}, "
            f"scale_est={SCALE_EST_MODE}, transform_mode={FLUX_TRANSFORM_MODE}, flux_scale={flux_scale:.6g}, "
            f"beta={beta}, lr={lr}, epochs={epochs}"
        ),
    )

    # -------------------
    # Train / Val / Test
    # -------------------
    try:
        for epoch in range(1, epochs + 1):
            vae.train()
            epoch_loss = 0.0

            pbar = tqdm(train_dl, desc=f"Epoch {epoch}", dynamic_ncols=True, mininterval=0.5)
            for x0 in pbar:
                # x0: (B,2,T,H,W) already transformed by FluxScaler
                x0 = x0.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                if use_cuda_amp:
                    with autocast("cuda", dtype=torch.float16):
                        recon, mu, logvar = vae(x0)
                        loss, recon_loss, kl = vae_loss(recon, x0, mu, logvar, beta=beta)

                    grad_scaler.scale(loss).backward()
                    grad_scaler.step(optimizer)
                    grad_scaler.update()
                else:
                    recon, mu, logvar = vae(x0)
                    loss, recon_loss, kl = vae_loss(recon, x0, mu, logvar, beta=beta)
                    loss.backward()
                    optimizer.step()

                loss_val = float(loss.detach().cpu())
                recon_val = float(recon_loss.detach().cpu())
                kl_val = float(kl.detach().cpu())

                epoch_loss += loss_val

                writer.add_scalar("train/loss", loss_val, global_step)
                writer.add_scalar("train/recon_loss", recon_val, global_step)
                writer.add_scalar("train/kl", kl_val, global_step)
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], global_step)
                global_step += 1

                pbar.set_postfix(loss=loss_val, recon=recon_val, kl=kl_val)

            avg_train = epoch_loss / max(1, len(train_dl))
            writer.add_scalar("train/epoch_loss", avg_train, epoch)

            # ---- Validation ----
            vae.eval()
            with torch.no_grad():
                val_loss_sum = 0.0
                val_recon_sum = 0.0
                val_kl_sum = 0.0
                val_count = 0

                for x0 in val_dl:
                    x0 = x0.to(device, non_blocking=True)
                    if use_cuda_amp:
                        with autocast("cuda", dtype=torch.float16):
                            recon, mu, logvar = vae(x0)
                            loss, recon_loss, kl = vae_loss(recon, x0, mu, logvar, beta=beta)
                    else:
                        recon, mu, logvar = vae(x0)
                        loss, recon_loss, kl = vae_loss(recon, x0, mu, logvar, beta=beta)

                    bsz = x0.size(0)
                    val_count += bsz
                    val_loss_sum += float(loss.detach().cpu()) * bsz
                    val_recon_sum += float(recon_loss.detach().cpu()) * bsz
                    val_kl_sum += float(kl.detach().cpu()) * bsz

                if val_count > 0:
                    val_loss = val_loss_sum / val_count
                    val_recon = val_recon_sum / val_count
                    val_kl = val_kl_sum / val_count

                    writer.add_scalar("val/loss", val_loss, epoch)
                    writer.add_scalar("val/recon_loss", val_recon, epoch)
                    writer.add_scalar("val/kl", val_kl, epoch)
                    print(f"Epoch {epoch}: train_loss={avg_train:.6f} | val_loss={val_loss:.6f}")
                else:
                    print(f"Epoch {epoch}: train_loss={avg_train:.6f} | val skipped")

        # ---- Final test ----
        vae.eval()
        with torch.no_grad():
            test_loss_sum = 0.0
            test_recon_sum = 0.0
            test_kl_sum = 0.0
            test_count = 0

            for x0 in test_dl:
                x0 = x0.to(device, non_blocking=True)
                if use_cuda_amp:
                    with autocast("cuda", dtype=torch.float16):
                        recon, mu, logvar = vae(x0)
                        loss, recon_loss, kl = vae_loss(recon, x0, mu, logvar, beta=beta)
                else:
                    recon, mu, logvar = vae(x0)
                    loss, recon_loss, kl = vae_loss(recon, x0, mu, logvar, beta=beta)

                bsz = x0.size(0)
                test_count += bsz
                test_loss_sum += float(loss.detach().cpu()) * bsz
                test_recon_sum += float(recon_loss.detach().cpu()) * bsz
                test_kl_sum += float(kl.detach().cpu()) * bsz

            if test_count > 0:
                test_loss = test_loss_sum / test_count
                test_recon = test_recon_sum / test_count
                test_kl = test_kl_sum / test_count

                writer.add_scalar("test/loss", test_loss)
                writer.add_scalar("test/recon_loss", test_recon)
                writer.add_scalar("test/kl", test_kl)

                print(
                    f"[Test] loss={test_loss:.6f} recon={test_recon:.6f} kl={test_kl:.6f} "
                    f"(samples={test_count})"
                )
            else:
                print("[Test] skipped (no samples)")

        # Save checkpoint
        ckpt_path = os.path.join(ckpt_dir, "vae_last.pt")
        torch.save(
            {
                "state_dict": vae.state_dict(),
                "flux_scale": float(flux_scale),
                "scale_est_mode": str(SCALE_EST_MODE),
                "flux_transform_mode": str(FLUX_TRANSFORM_MODE),
                "H": int(H),
                "W": int(W),
                "T": int(T),
                "beta": float(beta),
                "lr": float(lr),
                "epochs": int(epochs),
                "run_id": run_id,
            },
            ckpt_path,
        )
        writer.add_text("checkpoints/last", ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")

    finally:
        writer.close()

    # -------------------
    # Demo: recon in physical units (1 sample)
    # -------------------
    vae.eval()
    with torch.no_grad():
        demo_idx = int(idx_test[0]) if len(idx_test) > 0 else 0

        # GT in physical units
        f_phys = raw_flux[demo_idx].astype(np.float32)  # (T,2,H,W)

        # Transform exactly as dataset
        f_trans = scaler.forward_np(f_phys)  # (T,2,H,W)
        x0 = torch.from_numpy(f_trans).permute(1, 0, 2, 3).unsqueeze(0).float().to(device)  # (1,2,T,H,W)

        recon, _, _ = vae(x0)
        recon_trans = recon.detach().cpu().numpy()[0].transpose(1, 0, 2, 3).astype(np.float32)  # (T,2,H,W)

        # Invert transform back to physical units (CRITICAL for asinh)
        recon_phys = scaler.inverse_np(recon_trans)

        mse_trans = float(np.mean((recon_trans - f_trans) ** 2))
        mse_phys = float(np.mean((recon_phys - f_phys) ** 2))

        print(f"\n[Demo] idx={demo_idx}")
        print(f"[Demo] transformed recon MSE: {mse_trans:.6e}")
        print(f"[Demo] physical recon MSE:    {mse_phys:.6e}")
        print(f"[Demo] gt_phys     min/max: {f_phys.min():.3e} {f_phys.max():.3e}")
        print(f"[Demo] recon_phys  min/max: {recon_phys.min():.3e} {recon_phys.max():.3e}")


if __name__ == "__main__":
    main()