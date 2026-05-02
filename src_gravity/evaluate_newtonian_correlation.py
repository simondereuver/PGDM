from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from typing import Any

import numpy as np


# -----------------------------------------------------------------------------
# Numeric helpers
# -----------------------------------------------------------------------------

def _ensure_t_hw(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 4 and arr.shape[0] == 1:
        return arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected (T,H,W) or (1,T,H,W), got {arr.shape}")
    return arr


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.clip(np.sum(e, axis=axis, keepdims=True), 1e-12, None)


def softargmin_positions_from_phi_np(phi_seq: np.ndarray, *, dx: float, beta: float = 12.0, eps: float = 1e-6) -> np.ndarray:
    phi = _ensure_t_hw(phi_seq)
    T, H, W = phi.shape
    scale = np.clip(phi.std(axis=(-1, -2), keepdims=True), eps, None)
    logits = -float(beta) * (phi - phi.min(axis=(-1, -2), keepdims=True)) / scale
    weights = _softmax(logits.reshape(T, H * W), axis=-1).reshape(T, H, W)

    xs = (np.arange(W, dtype=np.float64) * float(dx))[None, None, :]
    ys = (np.arange(H, dtype=np.float64) * float(dx))[None, :, None]
    x_pos = np.sum(weights * xs, axis=(-1, -2))
    y_pos = np.sum(weights * ys, axis=(-1, -2))
    return np.stack([x_pos, y_pos], axis=-1)


def fit_constant_velocity_np(positions_xy: np.ndarray, dt_saved: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positions_xy = np.asarray(positions_xy, dtype=np.float64)
    if positions_xy.ndim != 2 or positions_xy.shape[1] != 2:
        raise ValueError(f"positions_xy must be (T,2), got {positions_xy.shape}")
    T = positions_xy.shape[0]
    t = np.arange(T, dtype=np.float64)[:, None] * float(dt_saved)
    t_mean = np.mean(t, axis=0, keepdims=True)
    p_mean = np.mean(positions_xy, axis=0, keepdims=True)
    t_ctr = t - t_mean
    p_ctr = positions_xy - p_mean
    denom = np.clip(np.sum(t_ctr * t_ctr, axis=0), 1e-12, None)
    vel = np.sum(t_ctr * p_ctr, axis=0) / denom
    init_pos = p_mean[0] - vel * t_mean[0]
    positions_fit = init_pos[None, :] + vel[None, :] * t
    return init_pos, vel, positions_fit


def render_single_mass_phi_np(
    *,
    mass: float,
    init_pos: np.ndarray,
    velocity: np.ndarray,
    T: int,
    H: int,
    W: int,
    dx: float,
    dt_saved: float,
    G: float,
    softening: float,
) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(T, dtype=np.float64)[:, None] * float(dt_saved)
    positions = np.asarray(init_pos, dtype=np.float64)[None, :] + np.asarray(velocity, dtype=np.float64)[None, :] * t

    xs = np.arange(W, dtype=np.float64) * float(dx)
    ys = np.arange(H, dtype=np.float64) * float(dx)
    xg = xs[None, None, :]
    yg = ys[None, :, None]
    px = positions[:, 0][:, None, None]
    py = positions[:, 1][:, None, None]
    r2 = (xg - px) ** 2 + (yg - py) ** 2 + float(softening) ** 2
    phi = -float(G) * float(mass) / np.sqrt(np.clip(r2, 1e-12, None))
    return phi.astype(np.float64), positions.astype(np.float64)


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    a = a - np.mean(a)
    b = b - np.mean(b)
    denom = math.sqrt(max(float(np.dot(a, a) * np.dot(b, b)), 1e-24))
    return float(np.dot(a, b) / denom)


def r2_score(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    ss_res = float(np.sum((a - b) ** 2))
    ss_tot = float(np.sum((a - np.mean(a)) ** 2))
    if ss_tot <= 1e-24:
        return 1.0 if ss_res <= 1e-24 else 0.0
    return 1.0 - ss_res / ss_tot


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------

def sequence_fit_metrics_known_mass(
    phi_seq: np.ndarray,
    *,
    mass: float,
    dx: float,
    G: float,
    dt_saved: float,
    softening: float,
    beta: float,
) -> dict[str, Any]:
    phi = _ensure_t_hw(phi_seq)
    T, H, W = phi.shape

    pos_raw = softargmin_positions_from_phi_np(phi, dx=float(dx), beta=float(beta))
    init_pos, velocity, pos_fit = fit_constant_velocity_np(pos_raw, dt_saved=float(dt_saved))
    phi_fit, _ = render_single_mass_phi_np(
        mass=float(mass),
        init_pos=init_pos,
        velocity=velocity,
        T=T,
        H=H,
        W=W,
        dx=float(dx),
        dt_saved=float(dt_saved),
        G=float(G),
        softening=float(softening),
    )

    mse = float(np.mean((phi - phi_fit) ** 2))
    rmse = math.sqrt(max(mse, 0.0))
    nrmse = rmse / max(float(np.std(phi)), 1e-12)
    pearson = pearson_corr(phi, phi_fit)
    r2 = r2_score(phi, phi_fit)
    frame_pearson = [pearson_corr(phi[t], phi_fit[t]) for t in range(T)]

    return {
        "init_x_fit": float(init_pos[0]),
        "init_y_fit": float(init_pos[1]),
        "vx_fit": float(velocity[0]),
        "vy_fit": float(velocity[1]),
        "phi_mse": mse,
        "phi_rmse": rmse,
        "phi_nrmse": nrmse,
        "phi_pearson": float(pearson),
        "phi_r2": float(r2),
        "frame_pearson_mean": float(np.mean(frame_pearson)),
        "frame_pearson_min": float(np.min(frame_pearson)),
    }


def gt_formula_metrics(npz: dict[str, np.ndarray], *, dx: float, G: float) -> dict[str, Any]:
    phi_gt = _ensure_t_hw(npz["phi_gt"])
    T, H, W = phi_gt.shape
    mass_gt = float(npz["mass_gt"])
    init_pos_gt = np.asarray(npz["init_pos_gt"], dtype=np.float64)
    init_vel_gt = np.asarray(npz["init_vel_gt"], dtype=np.float64)
    dt_saved = float(npz["dt_saved"])
    softening = float(npz["softening"])

    phi_from_gt, _ = render_single_mass_phi_np(
        mass=mass_gt,
        init_pos=init_pos_gt,
        velocity=init_vel_gt,
        T=T,
        H=H,
        W=W,
        dx=float(dx),
        dt_saved=float(dt_saved),
        G=float(G),
        softening=float(softening),
    )

    return {
        "gt_phi_vs_formula_mse": float(np.mean((phi_gt - phi_from_gt) ** 2)),
        "gt_phi_vs_formula_pearson": pearson_corr(phi_gt, phi_from_gt),
        "gt_phi_vs_formula_r2": r2_score(phi_gt, phi_from_gt),
    }


def summarize(rows: list[dict[str, Any]], key_prefix: str) -> dict[str, float]:
    out: dict[str, float] = {}
    keys = [
        f"{key_prefix}_phi_mse",
        f"{key_prefix}_phi_rmse",
        f"{key_prefix}_phi_nrmse",
        f"{key_prefix}_phi_pearson",
        f"{key_prefix}_phi_r2",
        f"{key_prefix}_frame_pearson_mean",
        f"{key_prefix}_frame_pearson_min",
    ]
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and np.isfinite(float(r[k]))]
        if vals:
            out[f"mean_{k}"] = float(np.mean(vals))
            out[f"median_{k}"] = float(np.median(vals))
            out[f"min_{k}"] = float(np.min(vals))
            out[f"max_{k}"] = float(np.max(vals))
    return out


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample_dir", type=str, required=True)
    ap.add_argument("--out_csv", type=str, default="")
    ap.add_argument("--out_json", type=str, default="")
    ap.add_argument("--beta", type=float, default=12.0)
    args = ap.parse_args()

    npz_paths = sorted(glob.glob(os.path.join(args.sample_dir, "sample_idx*.npz")))
    if not npz_paths:
        raise FileNotFoundError(f"No sample_idx*.npz files found in {args.sample_dir}")

    if not args.out_csv:
        args.out_csv = os.path.join(args.sample_dir, "newtonian_correlation_metrics.csv")
    if not args.out_json:
        args.out_json = os.path.join(args.sample_dir, "newtonian_correlation_summary.json")

    rows: list[dict[str, Any]] = []
    for path in npz_paths:
        z = np.load(path)
        dx = float(z["dx"])
        G = float(z["G"])
        dt_saved = float(z["dt_saved"])
        softening = float(z["softening"])
        mass_gt = float(z["mass_gt"])

        row: dict[str, Any] = {
            "file": os.path.basename(path),
            "real_index": int(z["real_index"]),
            "split_name": str(z["split_name"]),
            "dt_saved": dt_saved,
            "softening": softening,
            "mass_gt": mass_gt,
        }
        row.update(gt_formula_metrics(z, dx=dx, G=G))

        raw_metrics = sequence_fit_metrics_known_mass(
            z["phi_pred"],
            mass=mass_gt,
            dx=dx,
            G=G,
            dt_saved=dt_saved,
            softening=softening,
            beta=float(args.beta),
        )
        row.update({f"raw_{k}": v for k, v in raw_metrics.items()})

        if "phi_pred_base" in z:
            base_metrics = sequence_fit_metrics_known_mass(
                z["phi_pred_base"],
                mass=mass_gt,
                dx=dx,
                G=G,
                dt_saved=dt_saved,
                softening=softening,
                beta=float(args.beta),
            )
            row.update({f"base_{k}": v for k, v in base_metrics.items()})

        if "phi_pred_corrected" in z:
            corr_metrics = sequence_fit_metrics_known_mass(
                z["phi_pred_corrected"],
                mass=mass_gt,
                dx=dx,
                G=G,
                dt_saved=dt_saved,
                softening=softening,
                beta=float(args.beta),
            )
            row.update({f"corr_{k}": v for k, v in corr_metrics.items()})
            row["corr_minus_raw_pearson"] = float(row["corr_phi_pearson"] - row["raw_phi_pearson"])
            row["corr_minus_raw_r2"] = float(row["corr_phi_r2"] - row["raw_phi_r2"])
            row["corr_minus_raw_mse"] = float(row["corr_phi_mse"] - row["raw_phi_mse"])
            row["corr_better_than_raw_by_r2"] = int(row["corr_phi_r2"] > row["raw_phi_r2"])

        rows.append(row)

    fieldnames = sorted({k for r in rows for k in r.keys()})
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, Any] = {
        "n_samples": len(rows),
        "gt_formula": {
            "mean_mse": float(np.mean([r["gt_phi_vs_formula_mse"] for r in rows])),
            "mean_pearson": float(np.mean([r["gt_phi_vs_formula_pearson"] for r in rows])),
            "mean_r2": float(np.mean([r["gt_phi_vs_formula_r2"] for r in rows])),
        },
        "raw": summarize(rows, "raw"),
    }
    if any("base_phi_r2" in r for r in rows):
        summary["base"] = summarize(rows, "base")
    if any("corr_phi_r2" in r for r in rows):
        summary["corrected"] = summarize(rows, "corr")
        summary["improvement"] = {
            "mean_corr_minus_raw_pearson": float(np.mean([r["corr_minus_raw_pearson"] for r in rows])),
            "mean_corr_minus_raw_r2": float(np.mean([r["corr_minus_raw_r2"] for r in rows])),
            "mean_corr_minus_raw_mse": float(np.mean([r["corr_minus_raw_mse"] for r in rows])),
            "fraction_corr_better_than_raw_by_r2": float(np.mean([r["corr_better_than_raw_by_r2"] for r in rows])),
        }

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[done] wrote", args.out_csv)
    print("[done] wrote", args.out_json)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
