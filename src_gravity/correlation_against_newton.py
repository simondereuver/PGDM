from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from typing import Any

import numpy as np


def render_single_mass_potential_numpy(
    *,
    mass: float,
    init_pos: np.ndarray,
    init_vel: np.ndarray,
    T: int,
    H: int,
    W: int,
    dx: float,
    dt_saved: float,
    G: float,
    softening: float,
) -> np.ndarray:
    """
    Returns:
      phi: (1,T,H,W)
    """
    init_pos = np.asarray(init_pos, dtype=np.float32).reshape(2)
    init_vel = np.asarray(init_vel, dtype=np.float32).reshape(2)

    ys = np.arange(H, dtype=np.float32) * float(dx)
    xs = np.arange(W, dtype=np.float32) * float(dx)
    y_grid, x_grid = np.meshgrid(ys, xs, indexing="ij")  # (H,W), (H,W)

    phi = np.zeros((T, H, W), dtype=np.float32)
    eps2 = float(max(softening, 0.0)) ** 2

    for t in range(T):
        tau = float(t) * float(dt_saved)
        pos = init_pos + tau * init_vel
        r2 = (x_grid - pos[0]) ** 2 + (y_grid - pos[1]) ** 2 + eps2
        phi[t] = -float(G) * float(mass) / np.sqrt(np.clip(r2, 1e-8, None))

    return phi[None, ...]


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


def mean_framewise_corr(a: np.ndarray, b: np.ndarray) -> float:
    """
    a, b: (1,T,H,W) or (T,H,W)
    """
    a = np.asarray(a)
    b = np.asarray(b)

    if a.ndim == 4 and a.shape[0] == 1:
        a = a[0]
    if b.ndim == 4 and b.shape[0] == 1:
        b = b[0]

    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(f"Expected matching (T,H,W) arrays, got {a.shape} vs {b.shape}")

    vals = []
    for t in range(a.shape[0]):
        vals.append(pearson_corr(a[t], b[t]))

    vals = np.asarray(vals, dtype=np.float64)
    if np.all(np.isnan(vals)):
        return float("nan")
    return float(np.nanmean(vals))


def safe_float(x: Any) -> float:
    arr = np.asarray(x)
    if arr.size != 1:
        raise ValueError(f"Expected scalar-like value, got shape {arr.shape}")
    return float(arr.reshape(-1)[0])


def load_npz_paths(samples_dir: str) -> list[str]:
    manifest_path = os.path.join(samples_dir, "manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        items = manifest.get("items", [])
        paths = [os.path.join(samples_dir, item["npz"]) for item in items]
        return [p for p in paths if os.path.exists(p)]

    paths = sorted(glob.glob(os.path.join(samples_dir, "*.npz")))
    return paths


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="")
    args = ap.parse_args()

    sample_paths = load_npz_paths(args.samples_dir)
    if not sample_paths:
        raise FileNotFoundError(f"No sample .npz files found in {args.samples_dir}")

    if not args.out_dir:
        args.out_dir = os.path.join(args.samples_dir, "correlation_report")
    os.makedirs(args.out_dir, exist_ok=True)

    rows = []

    dm_global_vals = []
    corr_global_vals = []
    gt_global_vals = []

    dm_frame_vals = []
    corr_frame_vals = []
    gt_frame_vals = []

    corrected_better_global = 0
    corrected_better_frame = 0

    for path in sample_paths:
        z = np.load(path, allow_pickle=True)

        phi_pred = np.asarray(z["phi_pred"], dtype=np.float32)
        if "phi_corr" not in z:
            raise KeyError(f"{path} does not contain 'phi_corr'")
        phi_corr = np.asarray(z["phi_corr"], dtype=np.float32)
        phi_gt = np.asarray(z["phi_gt"], dtype=np.float32) if "phi_gt" in z else None

        mass = safe_float(z["mass_gt"])
        init_pos = np.asarray(z["init_pos_gt"], dtype=np.float32)
        init_vel = np.asarray(z["init_vel_gt"], dtype=np.float32)

        T = int(safe_float(z["T"]))
        H = int(safe_float(z["H"]))
        W = int(safe_float(z["W"]))
        dx = safe_float(z["dx"])
        dt_saved = safe_float(z["dt_saved"])
        G = safe_float(z["G"])
        softening = safe_float(z["softening"])

        phi_eq = render_single_mass_potential_numpy(
            mass=mass,
            init_pos=init_pos,
            init_vel=init_vel,
            T=T,
            H=H,
            W=W,
            dx=dx,
            dt_saved=dt_saved,
            G=G,
            softening=softening,
        )

        dm_global = pearson_corr(phi_pred, phi_eq)
        corr_global = pearson_corr(phi_corr, phi_eq)
        gt_global = pearson_corr(phi_gt, phi_eq) if phi_gt is not None else float("nan")

        dm_frame = mean_framewise_corr(phi_pred, phi_eq)
        corr_frame = mean_framewise_corr(phi_corr, phi_eq)
        gt_frame = mean_framewise_corr(phi_gt, phi_eq) if phi_gt is not None else float("nan")

        dm_global_vals.append(dm_global)
        corr_global_vals.append(corr_global)
        gt_global_vals.append(gt_global)

        dm_frame_vals.append(dm_frame)
        corr_frame_vals.append(corr_frame)
        gt_frame_vals.append(gt_frame)

        if not np.isnan(dm_global) and not np.isnan(corr_global) and corr_global > dm_global:
            corrected_better_global += 1
        if not np.isnan(dm_frame) and not np.isnan(corr_frame) and corr_frame > dm_frame:
            corrected_better_frame += 1

        row = {
            "file": os.path.basename(path),
            "real_index": int(safe_float(z["real_index"])) if "real_index" in z else -1,
            "dm_global_corr": dm_global,
            "corr_global_corr": corr_global,
            "gt_global_corr": gt_global,
            "dm_mean_frame_corr": dm_frame,
            "corr_mean_frame_corr": corr_frame,
            "gt_mean_frame_corr": gt_frame,
            "improvement_global": corr_global - dm_global if not (np.isnan(corr_global) or np.isnan(dm_global)) else float("nan"),
            "improvement_frame": corr_frame - dm_frame if not (np.isnan(corr_frame) or np.isnan(dm_frame)) else float("nan"),
        }
        rows.append(row)

    csv_path = os.path.join(args.out_dir, "per_sample_correlations.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file",
                "real_index",
                "dm_global_corr",
                "corr_global_corr",
                "gt_global_corr",
                "dm_mean_frame_corr",
                "corr_mean_frame_corr",
                "gt_mean_frame_corr",
                "improvement_global",
                "improvement_frame",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "samples_dir": args.samples_dir,
        "num_samples": len(rows),
        "dm_global_corr": summarize(dm_global_vals),
        "corrector_global_corr": summarize(corr_global_vals),
        "gt_global_corr": summarize(gt_global_vals),
        "dm_mean_frame_corr": summarize(dm_frame_vals),
        "corrector_mean_frame_corr": summarize(corr_frame_vals),
        "gt_mean_frame_corr": summarize(gt_frame_vals),
        "corrector_better_than_dm_global": int(corrected_better_global),
        "corrector_better_than_dm_framewise_mean": int(corrected_better_frame),
    }

    summary_path = os.path.join(args.out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[done] wrote", csv_path)
    print("[done] wrote", summary_path)


if __name__ == "__main__":
    main()