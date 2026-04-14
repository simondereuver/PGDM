# src/train_vae_ns.py
"""
Navier-Stokes VAE training for the active DM representation.

Expected dataset:
- src/data/ns_dataloader.py provides:
    load_or_generate_ns_data(...)
    NSVAEDataset
    FieldScaler
    compute_channel_scales

raw_x:
- uvp_obs mode:  (B,T,3,H,W) float32
- uv_faces mode: (B,T,2,Hp,Wp) float32

Key features:
1) Separate scale estimation ("std"|"p99") from transform ("asinh"|"linear"/"std")
2) Sample-based stats in physical units AND in transformed space (exactly what VAE sees)
3) Uses Subset indices (no copying huge arrays)
4) AMP + TensorBoard + checkpoint with scaler metadata
5) Demo reconstruction reported in transformed AND physical units (inverse transform)

Active-field contract:
- Default tensor is UVP (u, v, p) on (H,W).
- Optional mode uses packed MAC face velocities on a shared canvas.
- Coarse training frames are derived in the loader from solver observations
    using [:, :-1], so raw_x has exactly T frames.
"""

from __future__ import annotations

import os
import numpy as np
import torch
from datetime import datetime
from tqdm import tqdm

from torch.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, Subset

from src.data.ns_dataloader import (
    load_or_generate_ns_data,
    FieldScaler,
    compute_channel_scales,
    NSVAEDataset,
)
from src.data.ns_face_packing import (
    build_face_valid_masks,
    pack_uv_faces_p_valid_mask_from_obstacle_mask,
)

from src.diffusion.VAE import VAE3D, vae_loss, masked_vae_loss


# Performance knobs
torch.backends.cudnn.benchmark = True
if torch.cuda.is_available():
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass
torch.set_float32_matmul_precision("high")


# -------------------------
# Stats helpers (sample-based)
# -------------------------

def _sample_indices_5d(shape, sample_n: int, seed: int):
    # shape: (B,T,C,H,W)
    B, T, C, H, W = shape
    rng = np.random.default_rng(seed)
    n_total = B * T * C * H * W
    n = int(min(sample_n, n_total))
    flat = rng.integers(0, n_total, size=n, dtype=np.int64)

    w = flat % W
    tmp = flat // W
    h = tmp % H
    tmp //= H
    c = tmp % C
    tmp //= C
    t = tmp % T
    b = tmp // T
    return b, t, c, h, w, n


def sample_field_stats(
    name: str,
    x: np.ndarray,
    transform_mode: str = "linear",
    scale: np.ndarray | float = 1.0,
    sample_n: int = 2_000_000,
    seed: int = 0,
    clip: float | None = None,
):
    """
    Diagnostics sampler.
    x: (B,T,C,H,W) physical units.
    transform_mode: "linear"|"std" uses x/scale, "asinh" uses asinh(x/scale).
    """
    assert x.ndim == 5, f"expected (B,T,C,H,W), got {x.shape}"
    b, t, c, h, w, n = _sample_indices_5d(x.shape, sample_n, seed)
    sample = x[b, t, c, h, w].astype(np.float64)

    mode = str(transform_mode).lower()
    s = np.asarray(scale, dtype=np.float64)
    eps = 1e-12

    if s.ndim == 0:
        z = sample / (float(s) + eps)
    else:
        z = sample / (s[c] + eps)

    if mode in {"linear", "std"}:
        y = z
    elif mode == "asinh":
        y = np.arcsinh(z)
    else:
        raise ValueError(f"Unknown transform_mode: {transform_mode}")

    a = np.abs(y)

    def pct(p): return float(np.percentile(a, p))

    print(f"\n[{name}] sample_n={n:,} shape={x.shape} mode={mode} scale={np.asarray(scale).tolist()}")
    print(f"  mean={float(y.mean()):.6g} std={float(y.std()):.6g}")
    print(
        f"  |y| p90={pct(90):.6g} p99={pct(99):.6g} p99.9={pct(99.9):.6g} "
        f"p99.99={pct(99.99):.6g} max(sample)={float(a.max()):.6g}"
    )
    if clip is not None:
        frac = float(np.mean(a > clip))
        print(f"  approx frac(|y| > {clip}) in sample = {frac:.6%}")

def sample_field_stats_transformed(
    name: str,
    x: np.ndarray,
    scaler: FieldScaler,
    sample_n: int = 2_000_000,
    seed: int = 0,
    clip: float | None = None,
):
    """
    Sample-based robust stats in the *exact* space produced by scaler.forward_np(),
    but without allocating scaler.forward_np(x) for the full array.
    """
    assert x.ndim == 5, f"expected (B,T,C,H,W), got {x.shape}"
    b, t, c, h, w, n = _sample_indices_5d(x.shape, sample_n, seed)
    sample = x[b, t, c, h, w].astype(np.float64)

    mode = str(scaler.mode).lower()
    s = np.asarray(scaler.scale, dtype=np.float64)
    eps = float(getattr(scaler, "eps", 1e-12))

    if s.ndim == 0:
        z = sample / (float(s) + eps)
    else:
        z = sample / (s[c] + eps)

    if mode in {"linear", "std"}:
        y = z
    elif mode == "asinh":
        y = np.arcsinh(z)
    else:
        raise ValueError(f"Unknown scaler.mode: {mode}")

    a = np.abs(y)

    def pct(p): return float(np.percentile(a, p))

    print(f"\n[{name}] sample_n={n:,} shape={x.shape} mode={mode} scale={np.asarray(scaler.scale).tolist()}")
    print(f"  mean={float(y.mean()):.6g} std={float(y.std()):.6g}")
    print(
        f"  |y| p90={pct(90):.6g} p99={pct(99):.6g} p99.9={pct(99.9):.6g} "
        f"p99.99={pct(99.99):.6g} max(sample)={float(a.max()):.6g}"
    )
    if clip is not None:
        frac = float(np.mean(a > clip))
        print(f"  approx frac(|y| > {clip}) in sample = {frac:.6%}")

def sample_channel_stats_transformed(
    name: str,
    x: np.ndarray,           # (B,T,C,H,W)
    scaler: FieldScaler,
    channel_names: list[str],
    sample_n_per_channel: int = 300_000,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    B, T, C, H, W = x.shape
    print(f"\n[{name}] per-channel transformed stats")

    for c in range(C):
        n_total = B * T * H * W
        n = min(sample_n_per_channel, n_total)
        flat = rng.integers(0, n_total, size=n, dtype=np.int64)

        w = flat % W
        tmp = flat // W
        h = tmp % H
        tmp //= H
        t = tmp % T
        b = tmp // T

        vals = x[b, t, c, h, w].astype(np.float64)

        s = np.asarray(scaler.scale, dtype=np.float64)
        eps = float(scaler.eps)
        z = vals / (float(s[c]) + eps)

        if scaler.mode in {"linear", "std"}:
            y = z
        else:
            y = np.arcsinh(z)

        a = np.abs(y)
        print(
            f"  {channel_names[c]:>12s} | "
            f"mean={y.mean():+.3e} std={y.std():.3e} "
            f"|abs| p90={np.percentile(a,90):.3e} "
            f"p99={np.percentile(a,99):.3e} "
            f"p99.9={np.percentile(a,99.9):.3e} "
            f"max(sample)={a.max():.3e}"
        )

def make_loader_from_indices(
    base_dataset,
    indices: np.ndarray,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    drop_last: bool,
):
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
    B = 4096  # increase as you can generate/store

    TRAIN_FRAC = 0.8
    VAL_FRAC = 0.1
    SPLIT_SEED = 42

    SCALE_EST_MODE = "p99"          # "std" | "p99"
    FIELD_TRANSFORM_MODE = "asinh"  # "asinh" | "linear" | "std"

    SAMPLE_STATS_N = 2_000_000
    SAMPLE_STATS_CLIP_DIAG = 10.0

    batch_size = 32
    num_workers = 0 if os.name == "nt" else 4
    epochs = 150
    beta = 1e-4
    lr = 1e-4

    FIELD_KIND = "uv_faces_p"  # default path stays current
    FACE_PACK_PAD_TO_HW = (160, 160)
    FACE_PACK_PAD_MULTIPLE = None

    cache_name = "ns_uv_faces_p_pad160_varnu_re080_250_u055_090_r075_105_ss1"
    if FIELD_KIND == "uvp_obs":
        CHANNEL_NAMES = ["u", "v", "p"]
        expected_C = 3
        data_tag = "uvp"
    elif FIELD_KIND == "uv_faces":
        CHANNEL_NAMES = ["u_face", "v_face"]
        expected_C = 2
        data_tag = "uv_faces_packed"
    elif FIELD_KIND == "uv_faces_p":
        CHANNEL_NAMES = ["u_face", "v_face", "p_center"]
        expected_C = 3
        data_tag = "uv_faces_p_packed"
    else:
        raise ValueError(f"Unknown FIELD_KIND='{FIELD_KIND}', expected 'uvp_obs' or 'uv_faces' or 'uv_faces_p'")

    # -------------------
    # Load / generate data
    # -------------------
    raw_x, raw_mask, raw_sdf, params_list = load_or_generate_ns_data(
        B=B, T=T, H=H, W=W,
        cache_name=cache_name,
        field_kind=FIELD_KIND,
        face_pack_pad_to_hw=FACE_PACK_PAD_TO_HW,
        face_pack_pad_multiple=FACE_PACK_PAD_MULTIPLE,
        generation_chunk_size=16,
        seed=0,
        use_multiprocessing=True,
        mp_workers=4,
    )

    assert raw_x.ndim == 5, f"unexpected raw_x ndim: {raw_x.ndim}, shape={raw_x.shape}"
    assert raw_x.shape[0] == B and raw_x.shape[1] == T and raw_x.shape[2] == expected_C, (
        f"unexpected raw_x shape: got {raw_x.shape}, expected (B,T,C,*,*) with B={B}, T={T}, C={expected_C}"
    )

    if FIELD_KIND == "uvp_obs":
        assert raw_x.shape == (B, T, 3, H, W), f"unexpected uvp raw_x shape: {raw_x.shape}"
    elif FIELD_KIND == "uv_faces":
        assert raw_x.shape[2] == 2, f"unexpected uv_faces channel count: {raw_x.shape}"
    elif FIELD_KIND == "uv_faces_p":
        assert raw_x.shape[2] == 3, f"unexpected uv_faces_p channel count: {raw_x.shape}"
    else:
        raise ValueError(f"Unknown FIELD_KIND: {FIELD_KIND}")

    assert raw_x.dtype == np.float32, f"expected float32, got {raw_x.dtype}"

    # -------------------
    # Scaling config (per-channel)
    # -------------------
    if FIELD_KIND == "uv_faces_p":
        scales = compute_channel_scales(raw_x, mode=SCALE_EST_MODE).astype(np.float32)

        # recompute pressure scale using fluid-only values from the native center patch
        p_native = raw_x[:, :, 2, :H, :W]   # (B,T,H,W)
        fluid = (~raw_mask[:, 0].astype(bool))[:, None, :, :]  # (B,1,H,W), broadcast over T
        p_fluid = p_native[fluid.repeat(T, axis=1)]

        if p_fluid.size == 0:
            raise ValueError("No fluid pressure values found for pressure scaling")

        if SCALE_EST_MODE == "std":
            p_scale = float(np.std(p_fluid.astype(np.float64)))
        elif SCALE_EST_MODE == "p99":
            p_scale = float(np.percentile(np.abs(p_fluid.astype(np.float64)), 99.0))
        else:
            raise ValueError(f"Unknown SCALE_EST_MODE: {SCALE_EST_MODE}")

        scales[2] = max(p_scale, 1e-8)
    else:
        scales = compute_channel_scales(raw_x, mode=SCALE_EST_MODE)
    scaler = FieldScaler(mode=FIELD_TRANSFORM_MODE, scale=scales, eps=1e-12)

    # -------------------
    # Stats (raw + transformed)
    # -------------------
    print("\n=== Data stats (physical units) ===")
    sample_field_stats(
        f"raw_{data_tag} (physical units)",
        raw_x,
        transform_mode="linear",
        scale=1.0,
        sample_n=SAMPLE_STATS_N,
        seed=0,
        clip=None,
    )

    print("\n=== Data stats (what VAE sees: transformed) ===")
    sample_field_stats_transformed(
        f"{data_tag}_transformed (what VAE sees)",
        raw_x,
        scaler=scaler,
        sample_n=SAMPLE_STATS_N,
        seed=1,
        clip=SAMPLE_STATS_CLIP_DIAG,
    )

    print("\n=== Per-channel transformed stats ===")
    sample_channel_stats_transformed(
        f"{data_tag}_transformed",
        raw_x,
        scaler=scaler,
        channel_names=CHANNEL_NAMES,
        sample_n_per_channel=300_000,
        seed=2,
    )

    # -------------------
    # Deterministic split (indices only)
    # -------------------
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(B)
    n_train = int(B * TRAIN_FRAC)
    n_val = int(B * VAL_FRAC)

    idx_train = perm[:n_train]
    idx_val = perm[n_train: n_train + n_val]
    idx_test = perm[n_train + n_val:]

    print("\n=== Split ===")
    print(f"train={len(idx_train)} val={len(idx_val)} test={len(idx_test)}")

    # -------------------
    # Dataset / DataLoader (VAE-only!)
    # -------------------
    base_ds = NSVAEDataset(
        raw_x=raw_x,
        scaler=scaler,
        field_kind=FIELD_KIND,
        raw_mask=raw_mask if FIELD_KIND in {"uv_faces", "uv_faces_p"} else None,
        face_pack_pad_to_hw=FACE_PACK_PAD_TO_HW,
        face_pack_pad_multiple=FACE_PACK_PAD_MULTIPLE,
        use_valid_mask=(FIELD_KIND in {"uv_faces", "uv_faces_p"}),
    )

    train_ds, train_dl = make_loader_from_indices(base_ds, idx_train, batch_size, num_workers, True, True)
    val_ds, val_dl = make_loader_from_indices(base_ds, idx_val, batch_size, num_workers, False, False)
    test_ds, test_dl = make_loader_from_indices(base_ds, idx_test, batch_size, num_workers, False, False)

    # -------------------
    # Model / optimizer
    # -------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = VAE3D(latent_dim=64, in_ch=expected_C, out_ch=expected_C, base_ch=32, num_downsamples=2).to(device)
    optimizer = torch.optim.AdamW(vae.parameters(), lr=lr)
    if FIELD_KIND == "uv_faces_p":
        vae_ch_weights = torch.tensor([1.0, 1.0, 2.0], dtype=torch.float32, device=device)
    else:
        vae_ch_weights = None
    use_cuda_amp = (device.type == "cuda")
    grad_scaler = GradScaler("cuda", enabled=use_cuda_amp)

    # -------------------
    # Logging / checkpoints
    # -------------------
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join("runs", "vae_ns", run_id)
    ckpt_dir = os.path.join("checkpoints", "vae_ns", run_id)
    os.makedirs(ckpt_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=log_dir)
    global_step = 0

    writer.add_text(
        "hparams",
        (
            f"H={H},W={W},T={T},B={B},split=({len(idx_train)}/{len(idx_val)}/{len(idx_test)}), "
            f"batch_size={batch_size},num_workers={num_workers},epochs={epochs},beta={beta},lr={lr}, "
            f"scale_est={SCALE_EST_MODE},transform={FIELD_TRANSFORM_MODE},scales={scales.tolist()},eps={scaler.eps:.1e}, "
            f"cache={cache_name}"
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
            for batch in pbar:
                if FIELD_KIND in {"uv_faces", "uv_faces_p"}:
                    x0, valid_mask = batch
                    x0 = x0.to(device, non_blocking=True)
                    valid_mask = valid_mask.to(device, non_blocking=True)
                else:
                    x0 = batch
                    x0 = x0.to(device, non_blocking=True)
                    valid_mask = None

                optimizer.zero_grad(set_to_none=True)

                if use_cuda_amp:
                    with autocast("cuda", dtype=torch.float16):
                        recon, mu, logvar = vae(x0)
                        if FIELD_KIND in {"uv_faces", "uv_faces_p"}:
                            loss, recon_loss, kl = masked_vae_loss(
                                recon, x0, valid_mask, mu, logvar, beta=beta, ch_weights=vae_ch_weights
                            )
                        else:
                            loss, recon_loss, kl = vae_loss(recon, x0, mu, logvar, beta=beta)
                    grad_scaler.scale(loss).backward()
                    grad_scaler.step(optimizer)
                    grad_scaler.update()
                else:
                    recon, mu, logvar = vae(x0)
                    if FIELD_KIND in {"uv_faces", "uv_faces_p"}:
                        loss, recon_loss, kl = masked_vae_loss(
                            recon, x0, valid_mask, mu, logvar, beta=beta, ch_weights=vae_ch_weights
                        )
                    else:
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

                for batch in val_dl:
                    if FIELD_KIND in {"uv_faces", "uv_faces_p"}:
                        x0, valid_mask = batch
                        x0 = x0.to(device, non_blocking=True)
                        valid_mask = valid_mask.to(device, non_blocking=True)
                    else:
                        x0 = batch
                        x0 = x0.to(device, non_blocking=True)
                        valid_mask = None
                    if use_cuda_amp:
                        with autocast("cuda", dtype=torch.float16):
                            recon, mu, logvar = vae(x0)
                            if FIELD_KIND in {"uv_faces", "uv_faces_p"}:
                                loss, recon_loss, kl = masked_vae_loss(
                                recon, x0, valid_mask, mu, logvar, beta=beta, ch_weights=vae_ch_weights
                            )
                            else:
                                loss, recon_loss, kl = vae_loss(recon, x0, mu, logvar, beta=beta)
                    else:
                        recon, mu, logvar = vae(x0)
                        if FIELD_KIND in {"uv_faces", "uv_faces_p"}:
                            loss, recon_loss, kl = masked_vae_loss(
                                recon, x0, valid_mask, mu, logvar, beta=beta, ch_weights=vae_ch_weights
                            )
                        else:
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

            for batch in test_dl:
                if FIELD_KIND in {"uv_faces", "uv_faces_p"}:
                    x0, valid_mask = batch
                    x0 = x0.to(device, non_blocking=True)
                    valid_mask = valid_mask.to(device, non_blocking=True)
                else:
                    x0 = batch
                    x0 = x0.to(device, non_blocking=True)
                    valid_mask = None

                if use_cuda_amp:
                    with autocast("cuda", dtype=torch.float16):
                        recon, mu, logvar = vae(x0)
                        if FIELD_KIND in {"uv_faces", "uv_faces_p"}:
                            loss, recon_loss, kl = masked_vae_loss(
                                recon, x0, valid_mask, mu, logvar, beta=beta, ch_weights=vae_ch_weights
                            )
                        else:
                            loss, recon_loss, kl = vae_loss(recon, x0, mu, logvar, beta=beta)
                else:
                    recon, mu, logvar = vae(x0)
                    if FIELD_KIND in {"uv_faces", "uv_faces_p"}:
                        loss, recon_loss, kl = masked_vae_loss(
                            recon, x0, valid_mask, mu, logvar, beta=beta, ch_weights=vae_ch_weights
                        )
                    else:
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

                print(f"[Test] loss={test_loss:.6f} recon={test_recon:.6f} kl={test_kl:.6f} (samples={test_count})")
            else:
                print("[Test] skipped (no samples)")

        # Save checkpoint
        ckpt_path = os.path.join(ckpt_dir, "vae_ns_last.pt")
        torch.save(
            {
                "state_dict": vae.state_dict(),
                "field_scales": scales.astype(np.float32),
                "scale_est_mode": str(SCALE_EST_MODE),
                "field_transform_mode": str(FIELD_TRANSFORM_MODE),
                "field_scaler_eps": float(scaler.eps),
                "H": int(H),
                "W": int(W),
                "T": int(T),
                "beta": float(beta),
                "lr": float(lr),
                "epochs": int(epochs),
                "run_id": run_id,
                "cache_name": cache_name,
                "field_channel_names": CHANNEL_NAMES,
                "field_kind": FIELD_KIND,
                "face_pack_pad_to_hw": (
                    [int(FACE_PACK_PAD_TO_HW[0]), int(FACE_PACK_PAD_TO_HW[1])]
                    if FACE_PACK_PAD_TO_HW is not None else None
                ),
                "face_pack_pad_multiple": int(FACE_PACK_PAD_MULTIPLE) if FACE_PACK_PAD_MULTIPLE is not None else None,
                "grid_contract": (
                    "UVP observations on the cell grid"
                    if FIELD_KIND == "uvp_obs"
                    else (
                        "Packed MAC face-velocity channels on a shared canvas"
                        if FIELD_KIND == "uv_faces"
                        else "Packed MAC u-face, v-face, and cell-centered pressure on a shared canvas"
                    )
                ),
            },
            ckpt_path,
        )
        writer.add_text("checkpoints/last", ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")

    finally:
        writer.close()

    # -------------------
    # Demo reconstruction (1 sample): report transformed + physical
    # -------------------
    vae.eval()
    with torch.no_grad():
        demo_idx = int(idx_test[0]) if len(idx_test) > 0 else 0

        # GT representation in physical units: (T,C,Hc,Wc)
        f_phys = raw_x[demo_idx].astype(np.float32)

        # Transform exactly as dataset
        f_trans = scaler.forward_np(f_phys)  # (T,C,Hc,Wc)
        x0 = torch.from_numpy(f_trans).permute(1, 0, 2, 3).unsqueeze(0).float().to(device)  # (1,C,T,Hc,Wc)

        recon, _, _ = vae(x0)
        recon_trans = recon.detach().cpu().numpy()[0].transpose(1, 0, 2, 3).astype(np.float32)  # (T,C,Hc,Wc)

        # Invert transform to physical units
        recon_phys = scaler.inverse_np(recon_trans)

        print(f"\n[Demo] idx={demo_idx}")
        if FIELD_KIND == "uv_faces":
            demo_mask = build_face_valid_masks(
                H,
                W,
                pad_to_hw=FACE_PACK_PAD_TO_HW,
                pad_multiple=FACE_PACK_PAD_MULTIPLE,
                dtype=np.float32,
            ).astype(bool)

            se_trans = (recon_trans - f_trans) ** 2
            se_phys = (recon_phys - f_phys) ** 2

            valid_count = int(demo_mask.sum()) * int(f_trans.shape[0])
            if valid_count <= 0:
                raise ValueError("Face+pressure demo mask has zero valid entries")

            mse_trans = float(se_trans[:, demo_mask].sum() / valid_count)
            mse_phys = float(se_phys[:, demo_mask].sum() / valid_count)

            print(f"[Demo] packed masked transformed recon MSE: {mse_trans:.6e}")
            print(f"[Demo] packed masked physical recon MSE:    {mse_phys:.6e}")

            # per-channel demo metrics
            for ci, cname in enumerate(CHANNEL_NAMES):
                ch_mask = demo_mask[ci]  # (Hc, Wc)
                ch_valid_count = int(ch_mask.sum()) * int(f_trans.shape[0])
                if ch_valid_count <= 0:
                    print(f"[Demo] {cname:>12s} | no valid entries")
                    continue

                ch_mse_trans = float(se_trans[:, ci][:, ch_mask].sum() / ch_valid_count)
                ch_mse_phys = float(se_phys[:, ci][:, ch_mask].sum() / ch_valid_count)

                print(
                    f"[Demo] {cname:>12s} | "
                    f"trans MSE: {ch_mse_trans:.6e} | "
                    f"phys MSE: {ch_mse_phys:.6e}"
                )

        elif FIELD_KIND == "uv_faces_p":
            obstacle_mask = raw_mask[demo_idx, 0].astype(bool)
            demo_mask = pack_uv_faces_p_valid_mask_from_obstacle_mask(
                obstacle_mask,
                pad_to_hw=FACE_PACK_PAD_TO_HW,
                pad_multiple=FACE_PACK_PAD_MULTIPLE,
                dtype=np.float32,
            ).astype(bool)

            se_trans = (recon_trans - f_trans) ** 2
            se_phys = (recon_phys - f_phys) ** 2
            valid_count = int(demo_mask.sum()) * int(f_trans.shape[0])
            if valid_count <= 0:
                raise ValueError("Face+pressure demo mask has zero valid entries")
            mse_trans = float(se_trans[:, demo_mask].sum() / valid_count)
            mse_phys = float(se_phys[:, demo_mask].sum() / valid_count)
            print(f"[Demo] packed masked transformed recon MSE: {mse_trans:.6e}")
            print(f"[Demo] packed masked physical recon MSE:    {mse_phys:.6e}")

        else:
            mse_trans = float(np.mean((recon_trans - f_trans) ** 2))
            mse_phys = float(np.mean((recon_phys - f_phys) ** 2))
            print(f"[Demo] transformed recon MSE: {mse_trans:.6e}")
            print(f"[Demo] physical recon MSE:    {mse_phys:.6e}")
        print(f"[Demo] gt_phys     min/max: {f_phys.min():.3e} {f_phys.max():.3e}")
        print(f"[Demo] recon_phys  min/max: {recon_phys.min():.3e} {recon_phys.max():.3e}")


if __name__ == "__main__":
    main()