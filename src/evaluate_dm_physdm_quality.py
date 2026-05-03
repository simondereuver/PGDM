from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np


PREFERRED_KEYS = {
    "gt": [
        "phi_gt",
        "gt_phi",
        "phi_true",
    ],
    "sample": [
        "phi_pred",
        "phi_dm",
        "phi_raw",
        "pred_phi",
        "sample_phi",
    ],
    "corrected": [
        "phi_corr",
        "phi_pred_corrected",
        "phi_corrected",
        "phydm_phi",
        "phi_corrector",
        "phi_corrected_pred",
        "phi_after_corrector",
    ],
}


def _find_optional_key(z: np.lib.npyio.NpzFile, candidates: Sequence[str]) -> str | None:
    for key in candidates:
        if key in z:
            return key
    return None


def _canon_phi(arr: np.ndarray) -> np.ndarray:
    """
    Convert stored potential array to (T, H, W).
    Accepts:
      (T,H,W), (1,T,H,W), (T,1,H,W), (1,1,T,H,W)
    """
    x = np.asarray(arr)

    while x.ndim > 3 and x.shape[0] == 1:
        x = x[0]

    if x.ndim == 4:
        if x.shape[0] == 1:
            x = x[0]
        elif x.shape[1] == 1:
            x = x[:, 0]
        elif x.shape[-1] == 1:
            x = x[..., 0]

    if x.ndim != 3:
        raise ValueError(f"Expected potential with 3 dims after canonicalization, got shape={x.shape}")

    return np.asarray(x, dtype=np.float32)


def _canon_positions(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr)
    while x.ndim > 2 and x.shape[0] == 1:
        x = x[0]
    if x.ndim != 2 or x.shape[-1] != 2:
        raise ValueError(f"Expected positions with shape (T,2), got {x.shape}")
    return np.asarray(x, dtype=np.float32)


def _load_manifest(sample_dir: Path) -> dict | None:
    manifest_path = sample_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    with manifest_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_npz_paths(sample_dir: Path) -> list[Path]:
    manifest = _load_manifest(sample_dir)
    if manifest is not None and "items" in manifest:
        paths = [sample_dir / item["npz"] for item in manifest["items"]]
        return [p for p in paths if p.exists()]

    files = sorted(p for p in sample_dir.glob("sample_*.npz"))
    if not files:
        files = sorted(p for p in sample_dir.glob("*.npz") if p.name != "metrics.npz")
    return files


def safe_float(x: Any) -> float:
    arr = np.asarray(x)
    if arr.size != 1:
        raise ValueError(f"Expected scalar-like value, got shape {arr.shape}")
    return float(arr.reshape(-1)[0])


def pearson_corr(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)

    if a.size != b.size:
        raise ValueError(f"pearson_corr size mismatch: {a.size} vs {b.size}")

    a_mean = a.mean()
    b_mean = b.mean()

    a_ctr = a - a_mean
    b_ctr = b - b_mean

    denom = np.sqrt(np.sum(a_ctr * a_ctr) * np.sum(b_ctr * b_ctr))
    if denom < eps:
        return float("nan")
    return float(np.sum(a_ctr * b_ctr) / denom)


def mse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.mean((a - b) ** 2))


def mae(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.mean(np.abs(a - b)))


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(mse(a, b)))


def r2_score(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    """
    R^2 of prediction a against target b.
    """
    pred = np.asarray(a, dtype=np.float64).reshape(-1)
    target = np.asarray(b, dtype=np.float64).reshape(-1)
    ss_res = np.sum((pred - target) ** 2)
    ss_tot = np.sum((target - target.mean()) ** 2)
    if ss_tot < eps:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def mean_frame_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(f"Expected matching (T,H,W) arrays, got {a.shape} vs {b.shape}")

    vals = [pearson_corr(a[t], b[t]) for t in range(a.shape[0])]
    vals = np.asarray(vals, dtype=np.float64)
    if np.all(np.isnan(vals)):
        return float("nan")
    return float(np.nanmean(vals))


def make_xy_grid(Nx: int, Ny: int, dx: float) -> tuple[np.ndarray, np.ndarray]:
    xs = np.arange(Nx, dtype=np.float32) * float(dx)
    ys = np.arange(Ny, dtype=np.float32) * float(dx)
    xg, yg = np.meshgrid(xs, ys, indexing="xy")
    return xg.astype(np.float32), yg.astype(np.float32)


def render_single_mass_potential_sequence_from_positions(
    positions_xy: np.ndarray,
    *,
    mass: float,
    Nx: int,
    Ny: int,
    dx: float,
    G: float = 1.0,
    softening: float = 2.0,
) -> np.ndarray:
    pos = np.asarray(positions_xy, dtype=np.float32)
    T = int(pos.shape[0])
    xg, yg = make_xy_grid(int(Nx), int(Ny), float(dx))
    eps2 = float(softening) ** 2

    phi_seq = np.zeros((T, Ny, Nx), dtype=np.float32)
    for t in range(T):
        px = float(pos[t, 0])
        py = float(pos[t, 1])
        r2 = (xg - px) ** 2 + (yg - py) ** 2 + eps2
        phi_seq[t] = -float(G) * float(mass) / np.sqrt(np.maximum(r2, 1e-12))
    return phi_seq.astype(np.float32)


def softargmin_positions_from_phi_numpy(
    phi_seq: np.ndarray,
    *,
    dx: float,
    beta: float = 12.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    phi_seq: (T,H,W)
    returns positions: (T,2)
    """
    phi = np.asarray(phi_seq, dtype=np.float32)
    if phi.ndim != 3:
        raise ValueError(f"phi_seq must be (T,H,W), got {phi.shape}")

    T, H, W = phi.shape
    xg, yg = make_xy_grid(W, H, float(dx))

    scale = np.std(phi, axis=(1, 2), keepdims=True)
    scale = np.maximum(scale, float(eps))

    phi_min = np.min(phi, axis=(1, 2), keepdims=True)
    logits = -float(beta) * (phi - phi_min) / scale
    logits = logits - np.max(logits, axis=(1, 2), keepdims=True)

    weights = np.exp(logits)
    weights_sum = np.sum(weights, axis=(1, 2), keepdims=True)
    weights = weights / np.maximum(weights_sum, float(eps))

    x_pos = np.sum(weights * xg[None, :, :], axis=(1, 2))
    y_pos = np.sum(weights * yg[None, :, :], axis=(1, 2))
    return np.stack([x_pos, y_pos], axis=-1).astype(np.float32)


def fit_constant_velocity_numpy(
    positions_xy: np.ndarray,
    dt_saved: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    positions_xy: (T,2)

    Returns:
      init_pos: (2,)
      velocity: (2,)
      positions_fit: (T,2)
      residual_mse: float
    """
    pos = np.asarray(positions_xy, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[-1] != 2:
        raise ValueError(f"positions_xy must be (T,2), got {pos.shape}")

    T = pos.shape[0]
    t = (np.arange(T, dtype=np.float64) * float(dt_saved)).reshape(T, 1)

    t_mean = t.mean(axis=0, keepdims=True)
    p_mean = pos.mean(axis=0, keepdims=True)

    t_ctr = t - t_mean
    p_ctr = pos - p_mean

    denom = float(np.sum(t_ctr[:, 0] ** 2))
    denom = max(denom, 1e-12)

    vel_x = float(np.sum(t_ctr[:, 0] * p_ctr[:, 0]) / denom)
    vel_y = float(np.sum(t_ctr[:, 0] * p_ctr[:, 1]) / denom)
    velocity = np.array([vel_x, vel_y], dtype=np.float64)

    init_pos = (p_mean[0] - velocity * t_mean[0, 0]).astype(np.float64)
    positions_fit = init_pos[None, :] + t * velocity[None, :]
    residual = float(np.mean((pos - positions_fit) ** 2))
    return init_pos.astype(np.float32), velocity.astype(np.float32), positions_fit.astype(np.float32), residual


def estimate_mass_from_phi_numpy(
    phi_seq: np.ndarray,
    positions_xy: np.ndarray,
    *,
    dx: float,
    G: float,
    softening: float,
) -> float:
    """
    Least-squares estimate of mass for a given trajectory.
    """
    phi = np.asarray(phi_seq, dtype=np.float64)
    pos = np.asarray(positions_xy, dtype=np.float64)

    if phi.ndim != 3:
        raise ValueError(f"phi_seq must be (T,H,W), got {phi.shape}")
    if pos.ndim != 2 or pos.shape[-1] != 2:
        raise ValueError(f"positions_xy must be (T,2), got {pos.shape}")

    T, H, W = phi.shape
    xg, yg = make_xy_grid(W, H, float(dx))
    xg = xg.astype(np.float64)
    yg = yg.astype(np.float64)
    eps2 = float(softening) ** 2

    numer = 0.0
    denom = 0.0
    for t in range(T):
        px = float(pos[t, 0])
        py = float(pos[t, 1])
        basis = 1.0 / np.sqrt((xg - px) ** 2 + (yg - py) ** 2 + eps2)
        numer += -np.sum(basis * phi[t])
        denom += float(G) * np.sum(basis ** 2)

    denom = max(denom, 1e-12)
    mass = numer / denom
    return float(max(mass, 0.0))


def inverse_fit_single_mass_from_phi_numpy(
    phi_seq: np.ndarray,
    *,
    dt_saved: float,
    softening: float,
    dx: float,
    G: float,
    beta: float = 12.0,
    known_mass: float | None = None,
) -> dict[str, Any]:
    """
    Numpy analogue of the inverse fit used in the corrector code.
    """
    positions_raw = softargmin_positions_from_phi_numpy(
        phi_seq,
        dx=float(dx),
        beta=float(beta),
    )
    init_pos, velocity, positions_fit, cv_residual = fit_constant_velocity_numpy(
        positions_raw,
        dt_saved=float(dt_saved),
    )

    if known_mass is None:
        mass = estimate_mass_from_phi_numpy(
            phi_seq,
            positions_fit,
            dx=float(dx),
            G=float(G),
            softening=float(softening),
        )
    else:
        mass = float(known_mass)

    phi_fit = render_single_mass_potential_sequence_from_positions(
        positions_fit,
        mass=float(mass),
        Nx=int(phi_seq.shape[2]),
        Ny=int(phi_seq.shape[1]),
        dx=float(dx),
        G=float(G),
        softening=float(softening),
    )

    return {
        "positions_raw": positions_raw,
        "init_pos": init_pos,
        "velocity": velocity,
        "positions_fit": positions_fit,
        "mass": float(mass),
        "phi_fit": phi_fit,
        "cv_residual": float(cv_residual),
    }


def radial_power_spectrum_mean(phi_seq: np.ndarray) -> np.ndarray:
    """
    phi_seq: (T,H,W)
    Returns mean radially averaged spatial power spectrum: (R,)
    """
    x = np.asarray(phi_seq, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"Expected (T,H,W), got {x.shape}")

    T, H, W = x.shape
    yy, xx = np.indices((H, W))
    cy = (H - 1) / 2.0
    cx = (W - 1) / 2.0
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rbin = np.floor(rr).astype(np.int32)
    max_r = int(min(H, W) // 2)

    valid = rbin < max_r
    r_valid = rbin[valid].ravel()
    count = np.bincount(r_valid, minlength=max_r).astype(np.float64)
    count = np.maximum(count, 1.0)

    out = np.zeros((max_r,), dtype=np.float64)

    for t in range(T):
        frame = x[t] - x[t].mean()
        F = np.fft.fftshift(np.fft.fft2(frame))
        P = np.abs(F) ** 2
        power = np.bincount(r_valid, weights=P[valid].ravel(), minlength=max_r).astype(np.float64)
        out += power / count

    out /= max(T, 1)
    return out.astype(np.float64)


def trajectory_temporal_spectrum(positions_xy: np.ndarray) -> np.ndarray:
    """
    positions_xy: (T,2)
    Returns average temporal power spectrum of x(t) and y(t).
    """
    pos = np.asarray(positions_xy, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[-1] != 2:
        raise ValueError(f"Expected (T,2), got {pos.shape}")

    x = pos[:, 0] - pos[:, 0].mean()
    y = pos[:, 1] - pos[:, 1].mean()

    sx = np.abs(np.fft.rfft(x)) ** 2
    sy = np.abs(np.fft.rfft(y)) ** 2
    return (0.5 * (sx + sy)).astype(np.float64)


def spectrum_comparison(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """
    Returns:
      corr(log1p(a), log1p(b)),
      mse(log1p(a), log1p(b))
    """
    la = np.log1p(np.asarray(a, dtype=np.float64))
    lb = np.log1p(np.asarray(b, dtype=np.float64))
    return pearson_corr(la, lb), mse(la, lb)


def sequence_features(phi_seq: np.ndarray) -> dict[str, float]:
    x = np.asarray(phi_seq, dtype=np.float64).reshape(-1)
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "p01": float(np.quantile(x, 0.01)),
        "p99": float(np.quantile(x, 0.99)),
        "positive_fraction": float(np.mean(x > 0.0)),
        "negative_fraction": float(np.mean(x < 0.0)),
        "energy": float(np.mean(x ** 2)),
    }


def js_divergence_from_counts(ca: np.ndarray, cb: np.ndarray, eps: float = 1e-12) -> float:
    pa = np.asarray(ca, dtype=np.float64)
    pb = np.asarray(cb, dtype=np.float64)

    pa = pa / max(pa.sum(), eps)
    pb = pb / max(pb.sum(), eps)
    m = 0.5 * (pa + pb)

    kl_a = np.sum(pa * np.log((pa + eps) / (m + eps)))
    kl_b = np.sum(pb * np.log((pb + eps) / (m + eps)))
    return float(0.5 * (kl_a + kl_b))


def histogram_counts(a: np.ndarray, bins: int, value_range: tuple[float, float]) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    hist, _ = np.histogram(a, bins=int(bins), range=value_range)
    return hist.astype(np.float64)


def value_range_from_arrays(arrays: Sequence[np.ndarray], eps: float = 1e-12) -> tuple[float, float]:
    mins = []
    maxs = []
    for arr in arrays:
        x = np.asarray(arr, dtype=np.float64)
        x = x[np.isfinite(x)]
        if x.size == 0:
            continue
        mins.append(float(x.min()))
        maxs.append(float(x.max()))
    if not mins or not maxs:
        return (0.0, 1.0)
    lo = min(mins)
    hi = max(maxs)
    if hi <= lo:
        hi = lo + eps
    return (lo, hi)


def summarize(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "count": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Evaluate DM and DM+Corrector samples against GT and the Newtonian single-mass equation. "
            "Computes physical validity, fidelity, statistical, distributional, and spectral checks."
        )
    )
    ap.add_argument("--samples_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--beta", type=float, default=12.0, help="Softargmin beta for trajectory extraction")
    ap.add_argument("--pixel_hist_bins", type=int, default=256)
    ap.add_argument("--feature_hist_bins", type=int, default=64)
    args = ap.parse_args()

    samples_dir = Path(args.samples_dir).expanduser().resolve()
    if not samples_dir.exists():
        raise FileNotFoundError(samples_dir)

    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (samples_dir / "quality_eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_paths = _resolve_npz_paths(samples_dir)
    if not npz_paths:
        raise RuntimeError(f"No sample npz files found in {samples_dir}")

    rows: list[dict[str, Any]] = []

    dm_metric_store: dict[str, list[float]] = {}
    physdm_metric_store: dict[str, list[float]] = {}

    gt_feature_store: dict[str, list[float]] = {}
    dm_feature_store: dict[str, list[float]] = {}
    physdm_feature_store: dict[str, list[float]] = {}

    gt_mass_vals: list[float] = []
    gt_speed_vals: list[float] = []
    dm_mass_fit_vals: list[float] = []
    physdm_mass_fit_vals: list[float] = []
    dm_speed_fit_vals: list[float] = []
    physdm_speed_fit_vals: list[float] = []

    radial_gt_sum = None
    radial_dm_sum = None
    radial_physdm_sum = None

    trajspec_gt_sum = None
    trajspec_dm_sum = None
    trajspec_physdm_sum = None

    n_radial = 0
    n_trajspec = 0

    global_min = float("inf")
    global_max = float("-inf")

    print(f"[info] evaluating {len(npz_paths)} sample(s) from {samples_dir}")

    for idx, path in enumerate(npz_paths, start=1):
        with np.load(path, allow_pickle=False) as z:
            gt_key = _find_optional_key(z, PREFERRED_KEYS["gt"])
            sample_key = _find_optional_key(z, PREFERRED_KEYS["sample"])
            corrected_key = _find_optional_key(z, PREFERRED_KEYS["corrected"])

            if gt_key is None or sample_key is None or corrected_key is None:
                raise KeyError(
                    f"{path.name} must contain GT, DM, and Corrected arrays. "
                    f"Available keys: {list(z.keys())}"
                )

            phi_gt = _canon_phi(z[gt_key])
            phi_dm = _canon_phi(z[sample_key])
            phi_physdm = _canon_phi(z[corrected_key])

            if phi_gt.shape != phi_dm.shape or phi_gt.shape != phi_physdm.shape:
                raise ValueError(
                    f"Shape mismatch in {path.name}: gt={phi_gt.shape}, dm={phi_dm.shape}, physdm={phi_physdm.shape}"
                )

            positions_gt = _canon_positions(z["positions_gt"]) if "positions_gt" in z else None
            if positions_gt is None:
                raise KeyError(f"{path.name} is missing positions_gt")

            mass_gt = safe_float(z["mass_gt"])
            dx = safe_float(z["dx"])
            dt_saved = safe_float(z["dt_saved"])
            G = safe_float(z["G"])
            softening = safe_float(z["softening"])

            init_vel_gt = (
                np.asarray(z["init_vel_gt"], dtype=np.float32).reshape(2)
                if "init_vel_gt" in z
                else None
            )
            if init_vel_gt is None:
                _, init_vel_gt, _, _ = fit_constant_velocity_numpy(positions_gt, dt_saved=dt_saved)

            phi_eq = render_single_mass_potential_sequence_from_positions(
                positions_gt,
                mass=mass_gt,
                Nx=phi_gt.shape[2],
                Ny=phi_gt.shape[1],
                dx=dx,
                G=G,
                softening=softening,
            )

            gt_feat = sequence_features(phi_gt)
            dm_feat = sequence_features(phi_dm)
            physdm_feat = sequence_features(phi_physdm)

            for k, v in gt_feat.items():
                gt_feature_store.setdefault(k, []).append(v)
            for k, v in dm_feat.items():
                dm_feature_store.setdefault(k, []).append(v)
            for k, v in physdm_feat.items():
                physdm_feature_store.setdefault(k, []).append(v)

            global_min = min(global_min, float(phi_gt.min()), float(phi_dm.min()), float(phi_physdm.min()))
            global_max = max(global_max, float(phi_gt.max()), float(phi_dm.max()), float(phi_physdm.max()))

            gt_eq_corr_global = pearson_corr(phi_gt, phi_eq)
            gt_eq_corr_frame = mean_frame_corr(phi_gt, phi_eq)

            dm_fit = inverse_fit_single_mass_from_phi_numpy(
                phi_dm,
                dt_saved=dt_saved,
                softening=softening,
                dx=dx,
                G=G,
                beta=float(args.beta),
                known_mass=None,
            )
            physdm_fit = inverse_fit_single_mass_from_phi_numpy(
                phi_physdm,
                dt_saved=dt_saved,
                softening=softening,
                dx=dx,
                G=G,
                beta=float(args.beta),
                known_mass=None,
            )

            gt_speed = float(np.linalg.norm(init_vel_gt))
            dm_speed_fit = float(np.linalg.norm(dm_fit["velocity"]))
            physdm_speed_fit = float(np.linalg.norm(physdm_fit["velocity"]))

            gt_mass_vals.append(float(mass_gt))
            gt_speed_vals.append(float(gt_speed))
            dm_mass_fit_vals.append(float(dm_fit["mass"]))
            physdm_mass_fit_vals.append(float(physdm_fit["mass"]))
            dm_speed_fit_vals.append(float(dm_speed_fit))
            physdm_speed_fit_vals.append(float(physdm_speed_fit))

            radial_gt = radial_power_spectrum_mean(phi_gt)
            radial_dm = radial_power_spectrum_mean(phi_dm)
            radial_physdm = radial_power_spectrum_mean(phi_physdm)

            trajspec_gt = trajectory_temporal_spectrum(positions_gt)
            trajspec_dm = trajectory_temporal_spectrum(dm_fit["positions_fit"])
            trajspec_physdm = trajectory_temporal_spectrum(physdm_fit["positions_fit"])

            if radial_gt_sum is None:
                radial_gt_sum = np.zeros_like(radial_gt, dtype=np.float64)
                radial_dm_sum = np.zeros_like(radial_dm, dtype=np.float64)
                radial_physdm_sum = np.zeros_like(radial_physdm, dtype=np.float64)
            radial_gt_sum += radial_gt
            radial_dm_sum += radial_dm
            radial_physdm_sum += radial_physdm
            n_radial += 1

            if trajspec_gt_sum is None:
                trajspec_gt_sum = np.zeros_like(trajspec_gt, dtype=np.float64)
                trajspec_dm_sum = np.zeros_like(trajspec_dm, dtype=np.float64)
                trajspec_physdm_sum = np.zeros_like(trajspec_physdm, dtype=np.float64)
            trajspec_gt_sum += trajspec_gt
            trajspec_dm_sum += trajspec_dm
            trajspec_physdm_sum += trajspec_physdm
            n_trajspec += 1

            dm_spec_corr, dm_spec_logmse = spectrum_comparison(radial_dm, radial_gt)
            physdm_spec_corr, physdm_spec_logmse = spectrum_comparison(radial_physdm, radial_gt)

            dm_trajspec_corr, dm_trajspec_logmse = spectrum_comparison(trajspec_dm, trajspec_gt)
            physdm_trajspec_corr, physdm_trajspec_logmse = spectrum_comparison(trajspec_physdm, trajspec_gt)

            dm_metrics = {
                "mse_to_gt": mse(phi_dm, phi_gt),
                "mae_to_gt": mae(phi_dm, phi_gt),
                "rmse_to_gt": rmse(phi_dm, phi_gt),
                "r2_to_gt": r2_score(phi_dm, phi_gt),
                "corr_to_gt_global": pearson_corr(phi_dm, phi_gt),
                "corr_to_gt_frame": mean_frame_corr(phi_dm, phi_gt),
                "corr_to_eq_global": pearson_corr(phi_dm, phi_eq),
                "corr_to_eq_frame": mean_frame_corr(phi_dm, phi_eq),
                "eq_mse": mse(phi_dm, phi_eq),
                "positive_fraction": dm_feat["positive_fraction"],
                "traj_rmse": rmse(dm_fit["positions_fit"], positions_gt),
                "vel_rmse": rmse(dm_fit["velocity"], init_vel_gt),
                "cv_residual": float(dm_fit["cv_residual"]),
                "fit_self_mse": mse(dm_fit["phi_fit"], phi_dm),
                "fit_to_gt_mse": mse(dm_fit["phi_fit"], phi_gt),
                "spectral_corr_to_gt": float(dm_spec_corr),
                "spectral_logmse_to_gt": float(dm_spec_logmse),
                "trajspec_corr_to_gt": float(dm_trajspec_corr),
                "trajspec_logmse_to_gt": float(dm_trajspec_logmse),
                "mass_fit": float(dm_fit["mass"]),
                "speed_fit": float(dm_speed_fit),
            }

            physdm_metrics = {
                "mse_to_gt": mse(phi_physdm, phi_gt),
                "mae_to_gt": mae(phi_physdm, phi_gt),
                "rmse_to_gt": rmse(phi_physdm, phi_gt),
                "r2_to_gt": r2_score(phi_physdm, phi_gt),
                "corr_to_gt_global": pearson_corr(phi_physdm, phi_gt),
                "corr_to_gt_frame": mean_frame_corr(phi_physdm, phi_gt),
                "corr_to_eq_global": pearson_corr(phi_physdm, phi_eq),
                "corr_to_eq_frame": mean_frame_corr(phi_physdm, phi_eq),
                "eq_mse": mse(phi_physdm, phi_eq),
                "positive_fraction": physdm_feat["positive_fraction"],
                "traj_rmse": rmse(physdm_fit["positions_fit"], positions_gt),
                "vel_rmse": rmse(physdm_fit["velocity"], init_vel_gt),
                "cv_residual": float(physdm_fit["cv_residual"]),
                "fit_self_mse": mse(physdm_fit["phi_fit"], phi_physdm),
                "fit_to_gt_mse": mse(physdm_fit["phi_fit"], phi_gt),
                "spectral_corr_to_gt": float(physdm_spec_corr),
                "spectral_logmse_to_gt": float(physdm_spec_logmse),
                "trajspec_corr_to_gt": float(physdm_trajspec_corr),
                "trajspec_logmse_to_gt": float(physdm_trajspec_logmse),
                "mass_fit": float(physdm_fit["mass"]),
                "speed_fit": float(physdm_speed_fit),
            }

            for k, v in dm_metrics.items():
                dm_metric_store.setdefault(k, []).append(float(v))
            for k, v in physdm_metrics.items():
                physdm_metric_store.setdefault(k, []).append(float(v))

            row = {
                "file": path.name,
                "real_index": int(safe_float(z["real_index"])) if "real_index" in z else -1,
                "gt_corr_to_eq_global": float(gt_eq_corr_global),
                "gt_corr_to_eq_frame": float(gt_eq_corr_frame),
                "gt_mass": float(mass_gt),
                "gt_speed": float(gt_speed),
            }

            for k, v in gt_feat.items():
                row[f"gt_{k}"] = float(v)
            for k, v in dm_metrics.items():
                row[f"dm_{k}"] = float(v)
            for k, v in physdm_metrics.items():
                row[f"physdm_{k}"] = float(v)
            for k, v in dm_feat.items():
                row[f"dm_{k}"] = float(v)
            for k, v in physdm_feat.items():
                row[f"physdm_{k}"] = float(v)

            rows.append(row)
            print(f"[info] processed {idx}/{len(npz_paths)}: {path.name}")

    if not rows:
        raise RuntimeError("No rows were produced")

    csv_path = out_dir / "per_sample_metrics.csv"
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if n_radial <= 0 or n_trajspec <= 0:
        raise RuntimeError("No spectra accumulated")

    radial_gt_mean = radial_gt_sum / float(n_radial)
    radial_dm_mean = radial_dm_sum / float(n_radial)
    radial_physdm_mean = radial_physdm_sum / float(n_radial)

    trajspec_gt_mean = trajspec_gt_sum / float(n_trajspec)
    trajspec_dm_mean = trajspec_dm_sum / float(n_trajspec)
    trajspec_physdm_mean = trajspec_physdm_sum / float(n_trajspec)

    pixel_hist_range = (float(global_min), float(global_max))
    gt_hist = np.zeros((int(args.pixel_hist_bins),), dtype=np.float64)
    dm_hist = np.zeros((int(args.pixel_hist_bins),), dtype=np.float64)
    physdm_hist = np.zeros((int(args.pixel_hist_bins),), dtype=np.float64)

    for path in npz_paths:
        with np.load(path, allow_pickle=False) as z:
            phi_gt = _canon_phi(z[_find_optional_key(z, PREFERRED_KEYS["gt"])])
            phi_dm = _canon_phi(z[_find_optional_key(z, PREFERRED_KEYS["sample"])])
            phi_physdm = _canon_phi(z[_find_optional_key(z, PREFERRED_KEYS["corrected"])])

            gt_hist += histogram_counts(phi_gt.reshape(-1), bins=int(args.pixel_hist_bins), value_range=pixel_hist_range)
            dm_hist += histogram_counts(phi_dm.reshape(-1), bins=int(args.pixel_hist_bins), value_range=pixel_hist_range)
            physdm_hist += histogram_counts(phi_physdm.reshape(-1), bins=int(args.pixel_hist_bins), value_range=pixel_hist_range)

    feature_js = {}
    for feat_name in sorted(gt_feature_store.keys()):
        gt_vals = np.asarray(gt_feature_store[feat_name], dtype=np.float64)
        dm_vals = np.asarray(dm_feature_store[feat_name], dtype=np.float64)
        physdm_vals = np.asarray(physdm_feature_store[feat_name], dtype=np.float64)

        vr = value_range_from_arrays([gt_vals, dm_vals, physdm_vals])
        gt_feat_hist = histogram_counts(gt_vals, bins=int(args.feature_hist_bins), value_range=vr)
        dm_feat_hist = histogram_counts(dm_vals, bins=int(args.feature_hist_bins), value_range=vr)
        physdm_feat_hist = histogram_counts(physdm_vals, bins=int(args.feature_hist_bins), value_range=vr)

        feature_js[feat_name] = {
            "dm_vs_gt": js_divergence_from_counts(dm_feat_hist, gt_feat_hist),
            "physdm_vs_gt": js_divergence_from_counts(physdm_feat_hist, gt_feat_hist),
        }

    mass_range = value_range_from_arrays([
        np.asarray(gt_mass_vals),
        np.asarray(dm_mass_fit_vals),
        np.asarray(physdm_mass_fit_vals),
    ])
    speed_range = value_range_from_arrays([
        np.asarray(gt_speed_vals),
        np.asarray(dm_speed_fit_vals),
        np.asarray(physdm_speed_fit_vals),
    ])

    gt_mass_hist = histogram_counts(np.asarray(gt_mass_vals), bins=int(args.feature_hist_bins), value_range=mass_range)
    dm_mass_hist = histogram_counts(np.asarray(dm_mass_fit_vals), bins=int(args.feature_hist_bins), value_range=mass_range)
    physdm_mass_hist = histogram_counts(np.asarray(physdm_mass_fit_vals), bins=int(args.feature_hist_bins), value_range=mass_range)

    gt_speed_hist = histogram_counts(np.asarray(gt_speed_vals), bins=int(args.feature_hist_bins), value_range=speed_range)
    dm_speed_hist = histogram_counts(np.asarray(dm_speed_fit_vals), bins=int(args.feature_hist_bins), value_range=speed_range)
    physdm_speed_hist = histogram_counts(np.asarray(physdm_speed_fit_vals), bins=int(args.feature_hist_bins), value_range=speed_range)

    higher_better = {
        "r2_to_gt",
        "corr_to_gt_global",
        "corr_to_gt_frame",
        "corr_to_eq_global",
        "corr_to_eq_frame",
        "spectral_corr_to_gt",
        "trajspec_corr_to_gt",
    }
    lower_better = {
        "mse_to_gt",
        "mae_to_gt",
        "rmse_to_gt",
        "eq_mse",
        "positive_fraction",
        "traj_rmse",
        "vel_rmse",
        "cv_residual",
        "fit_self_mse",
        "fit_to_gt_mse",
        "spectral_logmse_to_gt",
        "trajspec_logmse_to_gt",
    }

    improvements = {}
    for metric_name in sorted(set(higher_better).union(lower_better)):
        dm_vals = np.asarray(dm_metric_store.get(metric_name, []), dtype=np.float64)
        physdm_vals = np.asarray(physdm_metric_store.get(metric_name, []), dtype=np.float64)

        if dm_vals.size == 0 or physdm_vals.size == 0:
            continue

        valid = np.isfinite(dm_vals) & np.isfinite(physdm_vals)
        dm_vals = dm_vals[valid]
        physdm_vals = physdm_vals[valid]
        if dm_vals.size == 0:
            continue

        if metric_name in higher_better:
            better = physdm_vals > dm_vals
            delta = physdm_vals - dm_vals
        else:
            better = physdm_vals < dm_vals
            delta = dm_vals - physdm_vals

        improvements[metric_name] = {
            "count_better": int(np.sum(better)),
            "fraction_better": float(np.mean(better)),
            "mean_improvement": float(np.mean(delta)),
            "median_improvement": float(np.median(delta)),
        }

    radial_summary = {
        "dm_vs_gt_corr": float(spectrum_comparison(radial_dm_mean, radial_gt_mean)[0]),
        "dm_vs_gt_logmse": float(spectrum_comparison(radial_dm_mean, radial_gt_mean)[1]),
        "physdm_vs_gt_corr": float(spectrum_comparison(radial_physdm_mean, radial_gt_mean)[0]),
        "physdm_vs_gt_logmse": float(spectrum_comparison(radial_physdm_mean, radial_gt_mean)[1]),
    }

    trajspec_summary = {
        "dm_vs_gt_corr": float(spectrum_comparison(trajspec_dm_mean, trajspec_gt_mean)[0]),
        "dm_vs_gt_logmse": float(spectrum_comparison(trajspec_dm_mean, trajspec_gt_mean)[1]),
        "physdm_vs_gt_corr": float(spectrum_comparison(trajspec_physdm_mean, trajspec_gt_mean)[0]),
        "physdm_vs_gt_logmse": float(spectrum_comparison(trajspec_physdm_mean, trajspec_gt_mean)[1]),
    }

    summary = {
        "num_samples": int(len(rows)),
        "physical_fidelity": {
            "dm": {k: summarize(v) for k, v in dm_metric_store.items()},
            "physdm": {k: summarize(v) for k, v in physdm_metric_store.items()},
            "gt_corr_to_eq_global": summarize([r["gt_corr_to_eq_global"] for r in rows]),
            "gt_corr_to_eq_frame": summarize([r["gt_corr_to_eq_frame"] for r in rows]),
            "improvements": improvements,
        },
        "distributional_similarity": {
            "pixel_hist_js": {
                "dm_vs_gt": js_divergence_from_counts(dm_hist, gt_hist),
                "physdm_vs_gt": js_divergence_from_counts(physdm_hist, gt_hist),
            },
            "feature_hist_js": feature_js,
            "mass_distribution_js": {
                "dm_fit_vs_gt": js_divergence_from_counts(dm_mass_hist, gt_mass_hist),
                "physdm_fit_vs_gt": js_divergence_from_counts(physdm_mass_hist, gt_mass_hist),
            },
            "speed_distribution_js": {
                "dm_fit_vs_gt": js_divergence_from_counts(dm_speed_hist, gt_speed_hist),
                "physdm_fit_vs_gt": js_divergence_from_counts(physdm_speed_hist, gt_speed_hist),
            },
        },
        "spectral_similarity": {
            "spatial_radial_spectrum": radial_summary,
            "trajectory_temporal_spectrum": trajspec_summary,
        },
        "statistical_similarity": {
            "gt_features": {k: summarize(v) for k, v in gt_feature_store.items()},
            "dm_features": {k: summarize(v) for k, v in dm_feature_store.items()},
            "physdm_features": {k: summarize(v) for k, v in physdm_feature_store.items()},
        },
    }

    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    pixel_edges = np.linspace(pixel_hist_range[0], pixel_hist_range[1], int(args.pixel_hist_bins) + 1, dtype=np.float64)
    radial_freq = np.arange(radial_gt_mean.shape[0], dtype=np.float64)
    traj_freq = np.arange(trajspec_gt_mean.shape[0], dtype=np.float64)

    aggregate_path = out_dir / "aggregate_curves.npz"
    np.savez(
        aggregate_path,
        radial_freq=radial_freq,
        radial_spectrum_gt=radial_gt_mean,
        radial_spectrum_dm=radial_dm_mean,
        radial_spectrum_physdm=radial_physdm_mean,
        traj_freq=traj_freq,
        traj_spectrum_gt=trajspec_gt_mean,
        traj_spectrum_dm=trajspec_dm_mean,
        traj_spectrum_physdm=trajspec_physdm_mean,
        pixel_hist_edges=pixel_edges,
        pixel_hist_gt=gt_hist,
        pixel_hist_dm=dm_hist,
        pixel_hist_physdm=physdm_hist,
        gt_mass=np.asarray(gt_mass_vals, dtype=np.float64),
        dm_mass_fit=np.asarray(dm_mass_fit_vals, dtype=np.float64),
        physdm_mass_fit=np.asarray(physdm_mass_fit_vals, dtype=np.float64),
        gt_speed=np.asarray(gt_speed_vals, dtype=np.float64),
        dm_speed_fit=np.asarray(dm_speed_fit_vals, dtype=np.float64),
        physdm_speed_fit=np.asarray(physdm_speed_fit_vals, dtype=np.float64),
    )

    print(f"[done] wrote {csv_path}")
    print(f"[done] wrote {summary_path}")
    print(f"[done] wrote {aggregate_path}")


if __name__ == "__main__":
    main()