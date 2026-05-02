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

import argparse
import json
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


def _expand_valid_mask_like(
    x: torch.Tensor,
    valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    """
    x: (B,C,T,H,W)
    valid_mask: (C,H,W), (B,C,1,H,W), or None
    returns mask broadcasted to (B,C,T,H,W)
    """
    if valid_mask is None:
        return torch.ones_like(x)

    if valid_mask.ndim == 3:
        mask = valid_mask.unsqueeze(0).unsqueeze(2)
    elif valid_mask.ndim == 5:
        mask = valid_mask
    else:
        raise ValueError(f"Unsupported valid_mask shape: {tuple(valid_mask.shape)}")

    mask = mask.to(device=x.device, dtype=x.dtype)
    return mask.expand_as(x)


def masked_derivative_losses(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None,
    *,
    ch_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns:
      grad_loss, lap_loss, grad_c, lap_c
      grad_c/lap_c are (C,) channel-wise losses.
    """
    mask = _expand_valid_mask_like(pred, valid_mask)
    m = mask[..., 1:-1, 1:-1]

    denom_c = m.sum(dim=(0, 2, 3, 4)).clamp_min(1.0)

    gx_p = 0.5 * (pred[..., 1:-1, 2:] - pred[..., 1:-1, :-2])
    gx_t = 0.5 * (target[..., 1:-1, 2:] - target[..., 1:-1, :-2])
    gy_p = 0.5 * (pred[..., 2:, 1:-1] - pred[..., :-2, 1:-1])
    gy_t = 0.5 * (target[..., 2:, 1:-1] - target[..., :-2, 1:-1])
    grad_se = (gx_p - gx_t).pow(2) + (gy_p - gy_t).pow(2)
    grad_c = (grad_se * m).sum(dim=(0, 2, 3, 4)) / denom_c

    c_p = pred[..., 1:-1, 1:-1]
    c_t = target[..., 1:-1, 1:-1]
    lap_p = pred[..., 1:-1, 2:] + pred[..., 1:-1, :-2] + pred[..., 2:, 1:-1] + pred[..., :-2, 1:-1] - 4.0 * c_p
    lap_t = target[..., 1:-1, 2:] + target[..., 1:-1, :-2] + target[..., 2:, 1:-1] + target[..., :-2, 1:-1] - 4.0 * c_t
    lap_c = (((lap_p - lap_t).pow(2)) * m).sum(dim=(0, 2, 3, 4)) / denom_c

    if ch_weights is None:
        grad_loss = grad_c.mean()
        lap_loss = lap_c.mean()
    else:
        w = ch_weights.to(device=pred.device, dtype=pred.dtype)
        grad_loss = (w * grad_c).sum() / w.sum().clamp_min(1e-12)
        lap_loss = (w * lap_c).sum() / w.sum().clamp_min(1e-12)

    return grad_loss, lap_loss, grad_c, lap_c


def inverse_batch_to_physical(
    x_cthw: torch.Tensor,
    scaler: FieldScaler,
) -> torch.Tensor:
    """
    x_cthw: (B,C,T,H,W) in transformed space.
    returns: (B,C,T,H,W) in physical units.
    """
    x_tchw = x_cthw.permute(0, 2, 1, 3, 4).detach().cpu().numpy()
    out = [scaler.inverse_np(x_tchw[i]) for i in range(x_tchw.shape[0])]
    arr = np.stack(out, axis=0)  # (B,T,C,H,W)
    return torch.from_numpy(arr).permute(0, 2, 1, 3, 4).to(device=x_cthw.device, dtype=x_cthw.dtype)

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


def stage_print(message: str):
    print(message, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train NS VAE with optional derivative/laplacian losses and test audit output.")
    parser.add_argument("--H", type=int, default=128)
    parser.add_argument("--W", type=int, default=128)
    parser.add_argument("--T", type=int, default=32)
    parser.add_argument("--B", type=int, default=4096)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)

    parser.add_argument("--scale-est-mode", type=str, default="p99", choices=["std", "p99"])
    parser.add_argument("--field-transform-mode", type=str, default="asinh", choices=["asinh", "linear", "std"])
    parser.add_argument("--sample-stats-n", type=int, default=2_000_000)
    parser.add_argument("--sample-stats-clip-diag", type=float, default=10.0)

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--beta", type=float, default=1e-4)
    parser.add_argument("--lr", type=float, default=1e-4)

    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--base-ch", type=int, default=32)
    parser.add_argument("--num-downsamples", type=int, default=2)

    parser.add_argument("--w-deriv", type=float, default=0.0, help="Weight for gradient-matching loss in transformed space")
    parser.add_argument("--w-lap", type=float, default=0.0, help="Weight for Laplacian-matching loss in transformed space")
    parser.add_argument("--deriv-ch-w-u", type=float, default=1.5)
    parser.add_argument("--deriv-ch-w-v", type=float, default=1.0)
    parser.add_argument("--deriv-ch-w-p", type=float, default=2.0)
    parser.add_argument("--run-id", type=str, default="", help="Optional explicit run id for runs/ and checkpoints/")

    parser.add_argument("--field-kind", type=str, default="uv_faces_p", choices=["uvp_obs", "uv_faces", "uv_faces_p"])
    parser.add_argument("--cache-name", type=str, default="ns_uv_faces_p_pad160_varnu_re080_250_u055_090_r075_105_ss1")
    parser.add_argument("--face-pack-pad-to-h", type=int, default=160)
    parser.add_argument("--face-pack-pad-to-w", type=int, default=160)
    parser.add_argument("--face-pack-pad-multiple", type=int, default=0)

    parser.add_argument("--generation-chunk-size", type=int, default=16)
    parser.add_argument("--generation-seed", type=int, default=0)
    parser.add_argument("--use-multiprocessing", action="store_true", default=True)
    parser.add_argument("--mp-workers", type=int, default=4)

    args = parser.parse_args()

    stage_print("[Start] VAE training script starting")

    # -------------------
    # Config
    # -------------------
    H = int(args.H)
    W = int(args.W)
    T = int(args.T)
    B = int(args.B)

    TRAIN_FRAC = float(args.train_frac)
    VAL_FRAC = float(args.val_frac)
    SPLIT_SEED = int(args.split_seed)

    SCALE_EST_MODE = str(args.scale_est_mode)
    FIELD_TRANSFORM_MODE = str(args.field_transform_mode)

    SAMPLE_STATS_N = int(args.sample_stats_n)
    SAMPLE_STATS_CLIP_DIAG = float(args.sample_stats_clip_diag)

    batch_size = int(args.batch_size)
    if int(args.num_workers) >= 0:
        num_workers = int(args.num_workers)
    else:
        num_workers = 0 if os.name == "nt" else 4
    epochs = int(args.epochs)
    beta = float(args.beta)
    lr = float(args.lr)

    latent_dim = int(args.latent_dim)
    base_ch = int(args.base_ch)
    num_downsamples = int(args.num_downsamples)

    w_deriv = float(args.w_deriv)
    w_lap = float(args.w_lap)

    FIELD_KIND = str(args.field_kind)
    FACE_PACK_PAD_TO_HW = (int(args.face_pack_pad_to_h), int(args.face_pack_pad_to_w))
    FACE_PACK_PAD_MULTIPLE = int(args.face_pack_pad_multiple) if int(args.face_pack_pad_multiple) > 0 else None

    cache_name = str(args.cache_name)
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
    stage_print("[Stage] Loading or generating data")
    raw_x, raw_mask, raw_sdf, params_list = load_or_generate_ns_data(
        B=B, T=T, H=H, W=W,
        cache_name=cache_name,
        field_kind=FIELD_KIND,
        face_pack_pad_to_hw=FACE_PACK_PAD_TO_HW,
        face_pack_pad_multiple=FACE_PACK_PAD_MULTIPLE,
        generation_chunk_size=int(args.generation_chunk_size),
        seed=int(args.generation_seed),
        use_multiprocessing=bool(args.use_multiprocessing),
        mp_workers=int(args.mp_workers),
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
    stage_print(f"[Stage] Data ready: raw_x shape={raw_x.shape}, dtype={raw_x.dtype}")

    # -------------------
    # Scaling config (per-channel)
    # -------------------
    stage_print("[Stage] Computing scaling statistics")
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
    stage_print("[Stage] Printing data stats in physical units")
    sample_field_stats(
        f"raw_{data_tag} (physical units)",
        raw_x,
        transform_mode="linear",
        scale=1.0,
        sample_n=SAMPLE_STATS_N,
        seed=0,
        clip=None,
    )

    stage_print("[Stage] Printing data stats in transformed space")
    sample_field_stats_transformed(
        f"{data_tag}_transformed (what VAE sees)",
        raw_x,
        scaler=scaler,
        sample_n=SAMPLE_STATS_N,
        seed=1,
        clip=SAMPLE_STATS_CLIP_DIAG,
    )

    stage_print("[Stage] Printing per-channel transformed stats")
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

    stage_print(f"[Stage] Split complete: train={len(idx_train)} val={len(idx_val)} test={len(idx_test)}")

    # -------------------
    # Dataset / DataLoader (VAE-only!)
    # -------------------
    stage_print("[Stage] Building dataset and dataloaders")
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
    stage_print("[Stage] Initializing model and optimizer")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = VAE3D(
        latent_dim=latent_dim,
        in_ch=expected_C,
        out_ch=expected_C,
        base_ch=base_ch,
        num_downsamples=num_downsamples,
    ).to(device)
    optimizer = torch.optim.AdamW(vae.parameters(), lr=lr)
    if FIELD_KIND == "uv_faces_p":
        vae_ch_weights = torch.tensor([1.0, 1.0, 2.0], dtype=torch.float32, device=device)
        deriv_ch_weights = torch.tensor(
            [float(args.deriv_ch_w_u), float(args.deriv_ch_w_v), float(args.deriv_ch_w_p)],
            dtype=torch.float32,
            device=device,
        )
    else:
        vae_ch_weights = None
        deriv_ch_weights = None
    use_cuda_amp = (device.type == "cuda")
    grad_scaler = GradScaler("cuda", enabled=use_cuda_amp)

    # -------------------
    # Logging / checkpoints
    # -------------------
    stage_print("[Stage] Setting up logging and checkpoint directories")
    run_id = str(args.run_id).strip() if str(args.run_id).strip() else datetime.now().strftime("%Y%m%d-%H%M%S")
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
            f"latent_dim={latent_dim},base_ch={base_ch},num_downsamples={num_downsamples}, "
            f"w_deriv={w_deriv},w_lap={w_lap}, "
            f"scale_est={SCALE_EST_MODE},transform={FIELD_TRANSFORM_MODE},scales={scales.tolist()},eps={scaler.eps:.1e}, "
            f"cache={cache_name}"
        ),
    )

    # -------------------
    # Train / Val / Test
    # -------------------
    try:
        stage_print("[Stage] Starting training loop")
        for epoch in range(1, epochs + 1):
            stage_print(f"[Epoch {epoch}] Training started")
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
                            base_loss, recon_loss, kl = masked_vae_loss(
                                recon, x0, valid_mask, mu, logvar, beta=beta, ch_weights=vae_ch_weights
                            )
                        else:
                            base_loss, recon_loss, kl = vae_loss(recon, x0, mu, logvar, beta=beta)

                        grad_loss = recon.new_zeros(())
                        lap_loss = recon.new_zeros(())
                        if (w_deriv != 0.0) or (w_lap != 0.0):
                            grad_loss, lap_loss, _, _ = masked_derivative_losses(
                                recon,
                                x0,
                                valid_mask,
                                ch_weights=deriv_ch_weights,
                            )
                        loss = base_loss + float(w_deriv) * grad_loss + float(w_lap) * lap_loss
                    grad_scaler.scale(loss).backward()
                    grad_scaler.step(optimizer)
                    grad_scaler.update()
                else:
                    recon, mu, logvar = vae(x0)
                    if FIELD_KIND in {"uv_faces", "uv_faces_p"}:
                        base_loss, recon_loss, kl = masked_vae_loss(
                            recon, x0, valid_mask, mu, logvar, beta=beta, ch_weights=vae_ch_weights
                        )
                    else:
                        base_loss, recon_loss, kl = vae_loss(recon, x0, mu, logvar, beta=beta)

                    grad_loss = recon.new_zeros(())
                    lap_loss = recon.new_zeros(())
                    if (w_deriv != 0.0) or (w_lap != 0.0):
                        grad_loss, lap_loss, _, _ = masked_derivative_losses(
                            recon,
                            x0,
                            valid_mask,
                            ch_weights=deriv_ch_weights,
                        )
                    loss = base_loss + float(w_deriv) * grad_loss + float(w_lap) * lap_loss
                    loss.backward()
                    optimizer.step()

                loss_val = float(loss.detach().cpu())
                recon_val = float(recon_loss.detach().cpu())
                kl_val = float(kl.detach().cpu())
                epoch_loss += loss_val

                writer.add_scalar("train/loss", loss_val, global_step)
                writer.add_scalar("train/recon_loss", recon_val, global_step)
                writer.add_scalar("train/kl", kl_val, global_step)
                writer.add_scalar("train/grad_loss", float(grad_loss.detach().cpu()), global_step)
                writer.add_scalar("train/lap_loss", float(lap_loss.detach().cpu()), global_step)
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], global_step)
                global_step += 1

                pbar.set_postfix(loss=loss_val, recon=recon_val, kl=kl_val)

            avg_train = epoch_loss / max(1, len(train_dl))
            writer.add_scalar("train/epoch_loss", avg_train, epoch)

            # ---- Validation ----
            stage_print(f"[Epoch {epoch}] Validation started")
            vae.eval()
            with torch.no_grad():
                val_loss_sum = 0.0
                val_recon_sum = 0.0
                val_kl_sum = 0.0
                val_grad_sum = 0.0
                val_lap_sum = 0.0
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
                                base_loss, recon_loss, kl = masked_vae_loss(
                                    recon, x0, valid_mask, mu, logvar, beta=beta, ch_weights=vae_ch_weights
                                )
                            else:
                                base_loss, recon_loss, kl = vae_loss(recon, x0, mu, logvar, beta=beta)

                            grad_loss = recon.new_zeros(())
                            lap_loss = recon.new_zeros(())
                            if (w_deriv != 0.0) or (w_lap != 0.0):
                                grad_loss, lap_loss, _, _ = masked_derivative_losses(
                                    recon,
                                    x0,
                                    valid_mask,
                                    ch_weights=deriv_ch_weights,
                                )
                            loss = base_loss + float(w_deriv) * grad_loss + float(w_lap) * lap_loss
                    else:
                        recon, mu, logvar = vae(x0)
                        if FIELD_KIND in {"uv_faces", "uv_faces_p"}:
                            base_loss, recon_loss, kl = masked_vae_loss(
                                recon, x0, valid_mask, mu, logvar, beta=beta, ch_weights=vae_ch_weights
                            )
                        else:
                            base_loss, recon_loss, kl = vae_loss(recon, x0, mu, logvar, beta=beta)

                        grad_loss = recon.new_zeros(())
                        lap_loss = recon.new_zeros(())
                        if (w_deriv != 0.0) or (w_lap != 0.0):
                            grad_loss, lap_loss, _, _ = masked_derivative_losses(
                                recon,
                                x0,
                                valid_mask,
                                ch_weights=deriv_ch_weights,
                            )
                        loss = base_loss + float(w_deriv) * grad_loss + float(w_lap) * lap_loss
                    bsz = x0.size(0)
                    val_count += bsz
                    val_loss_sum += float(loss.detach().cpu()) * bsz
                    val_recon_sum += float(recon_loss.detach().cpu()) * bsz
                    val_kl_sum += float(kl.detach().cpu()) * bsz
                    val_grad_sum += float(grad_loss.detach().cpu()) * bsz
                    val_lap_sum += float(lap_loss.detach().cpu()) * bsz

                if val_count > 0:
                    val_loss = val_loss_sum / val_count
                    val_recon = val_recon_sum / val_count
                    val_kl = val_kl_sum / val_count
                    val_grad = val_grad_sum / val_count
                    val_lap = val_lap_sum / val_count

                    writer.add_scalar("val/loss", val_loss, epoch)
                    writer.add_scalar("val/recon_loss", val_recon, epoch)
                    writer.add_scalar("val/kl", val_kl, epoch)
                    writer.add_scalar("val/grad_loss", val_grad, epoch)
                    writer.add_scalar("val/lap_loss", val_lap, epoch)
                    print(f"Epoch {epoch}: train_loss={avg_train:.6f} | val_loss={val_loss:.6f}")
                else:
                    print(f"Epoch {epoch}: train_loss={avg_train:.6f} | val skipped")

        # ---- Final test ----
            stage_print("[Stage] Running final test evaluation")
        vae.eval()
        with torch.no_grad():
            test_loss_sum = 0.0
            test_recon_sum = 0.0
            test_kl_sum = 0.0
            test_grad_sum = 0.0
            test_lap_sum = 0.0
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
                            base_loss, recon_loss, kl = masked_vae_loss(
                                recon, x0, valid_mask, mu, logvar, beta=beta, ch_weights=vae_ch_weights
                            )
                        else:
                            base_loss, recon_loss, kl = vae_loss(recon, x0, mu, logvar, beta=beta)

                        grad_loss = recon.new_zeros(())
                        lap_loss = recon.new_zeros(())
                        if (w_deriv != 0.0) or (w_lap != 0.0):
                            grad_loss, lap_loss, _, _ = masked_derivative_losses(
                                recon,
                                x0,
                                valid_mask,
                                ch_weights=deriv_ch_weights,
                            )
                        loss = base_loss + float(w_deriv) * grad_loss + float(w_lap) * lap_loss
                else:
                    recon, mu, logvar = vae(x0)
                    if FIELD_KIND in {"uv_faces", "uv_faces_p"}:
                        base_loss, recon_loss, kl = masked_vae_loss(
                            recon, x0, valid_mask, mu, logvar, beta=beta, ch_weights=vae_ch_weights
                        )
                    else:
                        base_loss, recon_loss, kl = vae_loss(recon, x0, mu, logvar, beta=beta)

                    grad_loss = recon.new_zeros(())
                    lap_loss = recon.new_zeros(())
                    if (w_deriv != 0.0) or (w_lap != 0.0):
                        grad_loss, lap_loss, _, _ = masked_derivative_losses(
                            recon,
                            x0,
                            valid_mask,
                            ch_weights=deriv_ch_weights,
                        )
                    loss = base_loss + float(w_deriv) * grad_loss + float(w_lap) * lap_loss

                bsz = x0.size(0)
                test_count += bsz
                test_loss_sum += float(loss.detach().cpu()) * bsz
                test_recon_sum += float(recon_loss.detach().cpu()) * bsz
                test_kl_sum += float(kl.detach().cpu()) * bsz
                test_grad_sum += float(grad_loss.detach().cpu()) * bsz
                test_lap_sum += float(lap_loss.detach().cpu()) * bsz

            if test_count > 0:
                test_loss = test_loss_sum / test_count
                test_recon = test_recon_sum / test_count
                test_kl = test_kl_sum / test_count
                test_grad = test_grad_sum / test_count
                test_lap = test_lap_sum / test_count

                writer.add_scalar("test/loss", test_loss)
                writer.add_scalar("test/recon_loss", test_recon)
                writer.add_scalar("test/kl", test_kl)
                writer.add_scalar("test/grad_loss", test_grad)
                writer.add_scalar("test/lap_loss", test_lap)

                print(
                    f"[Test] loss={test_loss:.6f} recon={test_recon:.6f} kl={test_kl:.6f} "
                    f"grad={test_grad:.6f} lap={test_lap:.6f} (samples={test_count})"
                )
            else:
                print("[Test] skipped (no samples)")

        # ---- Test audit report (transformed + physical units) ----
        stage_print("[Stage] Running test audit metrics")
        audit = {
            "checkpoint": ckpt_path if "ckpt_path" in locals() else "",
            "field_kind": FIELD_KIND,
            "channel_names": CHANNEL_NAMES,
            "test_samples": int(len(test_ds)),
            "metrics": {},
        }

        with torch.no_grad():
            n_batches = 0
            sum_recon_t = np.zeros((expected_C,), dtype=np.float64)
            sum_grad_t = np.zeros((expected_C,), dtype=np.float64)
            sum_lap_t = np.zeros((expected_C,), dtype=np.float64)

            sum_recon_p = np.zeros((expected_C,), dtype=np.float64)
            sum_grad_p = np.zeros((expected_C,), dtype=np.float64)
            sum_lap_p = np.zeros((expected_C,), dtype=np.float64)

            var_num = np.zeros((expected_C,), dtype=np.float64)
            var_den = np.zeros((expected_C,), dtype=np.float64)
            gen_num = np.zeros((expected_C,), dtype=np.float64)
            gen_den = np.zeros((expected_C,), dtype=np.float64)

            mu_mean_sum = 0.0
            mu_std_sum = 0.0
            logvar_mean_sum = 0.0

            for batch in test_dl:
                if FIELD_KIND in {"uv_faces", "uv_faces_p"}:
                    x0, valid_mask = batch
                    x0 = x0.to(device, non_blocking=True)
                    valid_mask = valid_mask.to(device, non_blocking=True)
                else:
                    x0 = batch
                    x0 = x0.to(device, non_blocking=True)
                    valid_mask = None

                recon, mu, logvar = vae(x0)
                mu_mean_sum += float(mu.mean().detach().cpu())
                mu_std_sum += float(mu.std().detach().cpu())
                logvar_mean_sum += float(logvar.mean().detach().cpu())

                mask_t = _expand_valid_mask_like(x0, valid_mask)
                denom_t = mask_t.sum(dim=(0, 2, 3, 4)).clamp_min(1.0)

                # transformed-space per-channel reconstruction MSE
                mse_t = (((recon - x0).pow(2)) * mask_t).sum(dim=(0, 2, 3, 4)) / denom_t
                sum_recon_t += mse_t.detach().cpu().numpy()

                grad_loss_t, lap_loss_t, grad_c_t, lap_c_t = masked_derivative_losses(
                    recon,
                    x0,
                    valid_mask,
                    ch_weights=None,
                )
                _ = grad_loss_t, lap_loss_t
                sum_grad_t += grad_c_t.detach().cpu().numpy()
                sum_lap_t += lap_c_t.detach().cpu().numpy()

                # physical-space metrics
                x0_p = inverse_batch_to_physical(x0, scaler)
                recon_p = inverse_batch_to_physical(recon, scaler)

                mse_p = (((recon_p - x0_p).pow(2)) * mask_t).sum(dim=(0, 2, 3, 4)) / denom_t
                sum_recon_p += mse_p.detach().cpu().numpy()

                grad_loss_p, lap_loss_p, grad_c_p, lap_c_p = masked_derivative_losses(
                    recon_p,
                    x0_p,
                    valid_mask,
                    ch_weights=None,
                )
                _ = grad_loss_p, lap_loss_p
                sum_grad_p += grad_c_p.detach().cpu().numpy()
                sum_lap_p += lap_c_p.detach().cpu().numpy()

                # variance retention and gradient-energy retention in physical units
                m = mask_t
                mu_x = (x0_p * m).sum(dim=(0, 2, 3, 4)) / m.sum(dim=(0, 2, 3, 4)).clamp_min(1.0)
                var_x = (((x0_p - mu_x[None, :, None, None, None]).pow(2)) * m).sum(dim=(0, 2, 3, 4)) / m.sum(dim=(0, 2, 3, 4)).clamp_min(1.0)
                var_r = (((recon_p - mu_x[None, :, None, None, None]).pow(2)) * m).sum(dim=(0, 2, 3, 4)) / m.sum(dim=(0, 2, 3, 4)).clamp_min(1.0)
                var_num += var_r.detach().cpu().numpy()
                var_den += var_x.detach().cpu().numpy()

                mi = m[..., 1:-1, 1:-1]
                gx_t = 0.5 * (x0_p[..., 1:-1, 2:] - x0_p[..., 1:-1, :-2])
                gy_t = 0.5 * (x0_p[..., 2:, 1:-1] - x0_p[..., :-2, 1:-1])
                gx_r = 0.5 * (recon_p[..., 1:-1, 2:] - recon_p[..., 1:-1, :-2])
                gy_r = 0.5 * (recon_p[..., 2:, 1:-1] - recon_p[..., :-2, 1:-1])
                et = (((gx_t.pow(2) + gy_t.pow(2)) * mi).sum(dim=(0, 2, 3, 4)) / mi.sum(dim=(0, 2, 3, 4)).clamp_min(1.0))
                er = (((gx_r.pow(2) + gy_r.pow(2)) * mi).sum(dim=(0, 2, 3, 4)) / mi.sum(dim=(0, 2, 3, 4)).clamp_min(1.0))
                gen_num += er.detach().cpu().numpy()
                gen_den += et.detach().cpu().numpy()

                n_batches += 1

            if n_batches > 0:
                recon_t_avg = (sum_recon_t / n_batches).tolist()
                grad_t_avg = (sum_grad_t / n_batches).tolist()
                lap_t_avg = (sum_lap_t / n_batches).tolist()

                recon_p_avg = (sum_recon_p / n_batches).tolist()
                grad_p_avg = (sum_grad_p / n_batches).tolist()
                lap_p_avg = (sum_lap_p / n_batches).tolist()

                var_ret = (var_num / np.maximum(var_den, 1e-12)).tolist()
                grad_energy_ret = (gen_num / np.maximum(gen_den, 1e-12)).tolist()

                audit["metrics"] = {
                    "latent": {
                        "mu_mean": mu_mean_sum / n_batches,
                        "mu_std": mu_std_sum / n_batches,
                        "logvar_mean": logvar_mean_sum / n_batches,
                    },
                    "per_channel": {
                        CHANNEL_NAMES[i]: {
                            "recon_mse_trans": recon_t_avg[i],
                            "grad_mse_trans": grad_t_avg[i],
                            "lap_mse_trans": lap_t_avg[i],
                            "recon_mse_phys": recon_p_avg[i],
                            "grad_mse_phys": grad_p_avg[i],
                            "lap_mse_phys": lap_p_avg[i],
                            "variance_retention": var_ret[i],
                            "grad_energy_retention": grad_energy_ret[i],
                        }
                        for i in range(expected_C)
                    },
                }

                for i, cname in enumerate(CHANNEL_NAMES):
                    writer.add_scalar(f"audit/recon_mse_trans/{cname}", recon_t_avg[i])
                    writer.add_scalar(f"audit/grad_mse_trans/{cname}", grad_t_avg[i])
                    writer.add_scalar(f"audit/lap_mse_trans/{cname}", lap_t_avg[i])
                    writer.add_scalar(f"audit/recon_mse_phys/{cname}", recon_p_avg[i])
                    writer.add_scalar(f"audit/grad_mse_phys/{cname}", grad_p_avg[i])
                    writer.add_scalar(f"audit/lap_mse_phys/{cname}", lap_p_avg[i])
                    writer.add_scalar(f"audit/variance_retention/{cname}", var_ret[i])
                    writer.add_scalar(f"audit/grad_energy_retention/{cname}", grad_energy_ret[i])

                stage_print("[Audit] Per-channel physical grad/lap metrics:")
                for i, cname in enumerate(CHANNEL_NAMES):
                    print(
                        f"  [{cname}] recon_mse_phys={recon_p_avg[i]:.6e} "
                        f"grad_mse_phys={grad_p_avg[i]:.6e} lap_mse_phys={lap_p_avg[i]:.6e} "
                        f"var_ret={var_ret[i]:.4f} grad_energy_ret={grad_energy_ret[i]:.4f}",
                        flush=True,
                    )

        audit_path = os.path.join(ckpt_dir, "vae_test_audit.json")
        with open(audit_path, "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2)
        stage_print(f"[Audit] saved: {audit_path}")

        # Save checkpoint
        stage_print("[Stage] Saving checkpoint")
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
                "latent_dim": int(latent_dim),
                "base_ch": int(base_ch),
                "num_downsamples": int(num_downsamples),
                "w_deriv": float(w_deriv),
                "w_lap": float(w_lap),
                "deriv_channel_weights": (
                    [float(args.deriv_ch_w_u), float(args.deriv_ch_w_v), float(args.deriv_ch_w_p)]
                    if FIELD_KIND == "uv_faces_p" else None
                ),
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
    stage_print("[Stage] Running demo reconstruction")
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

    stage_print("[Done] Training script finished")


if __name__ == "__main__":
    main()