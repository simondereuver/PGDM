from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def save_results(rows: list[dict], out_csv: str) -> None:
    ensure_parent_dir(out_csv)
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def load_npz_list(in_dir: str) -> Tuple[List[str], Dict[str, dict]]:
    manifest_path = os.path.join(in_dir, "manifest.json")
    meta_by_npz: Dict[str, dict] = {}

    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        if isinstance(manifest.get("items"), list):
            files = []
            for item in manifest["items"]:
                npz_name = str(item.get("npz", "")).strip()
                if not npz_name:
                    continue
                files.append(os.path.join(in_dir, npz_name))
                meta_by_npz[npz_name] = item
            if files:
                return files, meta_by_npz

    files = sorted(
        os.path.join(in_dir, fn)
        for fn in os.listdir(in_dir)
        if fn.endswith(".npz")
    )
    return files, meta_by_npz


def infer_mode_from_name_or_meta(npz_name: str, meta: dict) -> str:
    mode = str(meta.get("mode", "")).strip().lower()
    if mode in {"gen", "recon"}:
        return mode
    if npz_name.startswith("gen_"):
        return "gen"
    if npz_name.startswith("recon_"):
        return "recon"
    return "unknown"


def canon_phi_THW(x: np.ndarray) -> np.ndarray:
    """
    Canonicalize potential to (T,H,W).

    Accepts:
      - (T,H,W)
      - (T,1,H,W)
      - (1,T,H,W)
      - (B,T,1,H,W) -> batch 0
    """
    x = np.asarray(x, dtype=np.float32)

    if x.ndim == 5:
        x = x[0]

    if x.ndim == 4:
        if x.shape[1] == 1:
            return x[:, 0]
        if x.shape[0] == 1:
            return x[0]
        raise ValueError(f"Cannot interpret 4D phi shape {x.shape}")

    if x.ndim == 3:
        return x

    raise ValueError(f"Expected 3D/4D/5D potential array, got shape={x.shape}")


def maybe_crop_THW(x: np.ndarray, h0: int, h1: int, w0: int, w1: int) -> np.ndarray:
    if h1 <= h0 or w1 <= w0:
        raise ValueError(f"Invalid crop: h=({h0},{h1}) w=({w0},{w1})")
    return x[:, h0:h1, w0:w1]


def build_grid(H: int, W: int, dx: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(W, dtype=np.float32)[None, :] * float(dx)
    y = np.arange(H, dtype=np.float32)[:, None] * float(dx)
    return x, y


def build_pointmass_potential(
    positions_xy: np.ndarray,   # (T,2,2)
    masses: np.ndarray,         # (2,)
    *,
    H: int,
    W: int,
    dx: float,
    G: float,
    softening: float = 0.0,
) -> np.ndarray:
    """
    Returns V(t,y,x) = - sum_i G m_i / sqrt(r_i^2 + eps^2)
    """
    positions_xy = np.asarray(positions_xy, dtype=np.float32)
    masses = np.asarray(masses, dtype=np.float32)

    xs, ys = build_grid(H, W, dx)
    eps2 = float(softening) ** 2

    T = positions_xy.shape[0]
    V = np.zeros((T, H, W), dtype=np.float32)

    for t in range(T):
        phi = np.zeros((H, W), dtype=np.float32)
        for i in range(2):
            px = float(positions_xy[t, i, 0])
            py = float(positions_xy[t, i, 1])
            mi = float(masses[i])

            r = np.sqrt((xs - px) ** 2 + (ys - py) ** 2 + eps2).astype(np.float32)
            r = np.maximum(r, 1e-6)
            phi -= float(G) * mi / r

        V[t] = phi

    return V


def build_valid_mask(
    positions_xy: np.ndarray,   # (T,2,2)
    *,
    H: int,
    W: int,
    dx: float,
    min_radius: float,
    crop: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """
    Mask out pixels too close to either body.
    Returns mask with shape (T,H,W), True = valid.
    """
    xs, ys = build_grid(H, W, dx)
    T = positions_xy.shape[0]
    mask = np.ones((T, H, W), dtype=bool)

    for t in range(T):
        for i in range(2):
            px = float(positions_xy[t, i, 0])
            py = float(positions_xy[t, i, 1])
            r = np.sqrt((xs - px) ** 2 + (ys - py) ** 2)
            mask[t] &= (r >= float(min_radius))

    if crop is not None:
        h0, h1, w0, w1 = crop
        mask = mask[:, h0:h1, w0:w1]

    return mask


def flatten_masked(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return a[mask].reshape(-1)


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)

    if a.size == 0 or b.size == 0 or a.size != b.size:
        return np.nan

    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-15 or sb < 1e-15:
        return np.nan

    return float(np.corrcoef(a, b)[0, 1])


def safe_mae(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return np.nan
    return float(np.mean(np.abs(a - b)))


def safe_mse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return np.nan
    return float(np.mean((a - b) ** 2))


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Evaluate correlation between generated gravity potentials and analytic V. "
            "Computes both Newtonian and softened-potential correlations."
        )
    )
    ap.add_argument("--in_dir", type=str, required=True)
    ap.add_argument("--out_csv", type=str, required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = all files")
    ap.add_argument("--mode_filter", type=str, default="all", choices=["all", "gen", "recon"])
    ap.add_argument("--dx", type=float, default=1.0)
    ap.add_argument("--G", type=float, default=1.0)

    ap.add_argument(
        "--softening_nonnewt",
        type=float,
        default=1.5,
        help="Softening epsilon for non-Newtonian reference V = -Gm/sqrt(r^2+eps^2)",
    )
    ap.add_argument(
        "--min_radius_factor",
        type=float,
        default=2.0,
        help="Mask points with r < min_radius_factor * dx from any body",
    )

    ap.add_argument("--h0", type=int, default=-1)
    ap.add_argument("--h1", type=int, default=-1)
    ap.add_argument("--w0", type=int, default=-1)
    ap.add_argument("--w1", type=int, default=-1)

    args = ap.parse_args()

    files, meta_by_npz = load_npz_list(args.in_dir)
    if int(args.limit) > 0:
        files = files[: int(args.limit)]

    if not files:
        raise RuntimeError(f"No .npz files found in {args.in_dir}")

    use_crop = args.h0 >= 0 and args.h1 > args.h0 and args.w0 >= 0 and args.w1 > args.w0
    crop = (args.h0, args.h1, args.w0, args.w1) if use_crop else None
    spatial_crop = f"h[{args.h0}:{args.h1}],w[{args.w0}:{args.w1}]" if use_crop else "full"

    results: list[dict] = []

    for fp in files:
        npz_name = os.path.basename(fp)
        meta = meta_by_npz.get(npz_name, {})
        mode = infer_mode_from_name_or_meta(npz_name, meta)

        if args.mode_filter != "all" and mode != args.mode_filter:
            continue

        z = np.load(fp)

        required = ["phi_pred_phys", "masses", "positions_gt"]
        missing = [k for k in required if k not in z]
        if missing:
            print(f"[skip] {npz_name} missing keys: {missing}")
            continue

        phi_pred = canon_phi_THW(z["phi_pred_phys"])
        phi_corr = canon_phi_THW(z["phi_pred_phys_corrected"]) if "phi_pred_phys_corrected" in z else None
        phi_gt = canon_phi_THW(z["phi_gt_phys"]) if "phi_gt_phys" in z else None

        positions_gt = np.asarray(z["positions_gt"], dtype=np.float32)   # (T,2,2)
        masses = np.asarray(z["masses"], dtype=np.float32)               # (2,)

        T, H, W = phi_pred.shape
        min_radius = float(args.min_radius_factor) * float(args.dx)

        V_newt = build_pointmass_potential(
            positions_xy=positions_gt,
            masses=masses,
            H=H,
            W=W,
            dx=float(args.dx),
            G=float(args.G),
            softening=0.0,
        )
        V_nonnewt = build_pointmass_potential(
            positions_xy=positions_gt,
            masses=masses,
            H=H,
            W=W,
            dx=float(args.dx),
            G=float(args.G),
            softening=float(args.softening_nonnewt),
        )

        if use_crop:
            phi_pred = maybe_crop_THW(phi_pred, *crop)
            V_newt = maybe_crop_THW(V_newt, *crop)
            V_nonnewt = maybe_crop_THW(V_nonnewt, *crop)
            if phi_corr is not None:
                phi_corr = maybe_crop_THW(phi_corr, *crop)
            if phi_gt is not None:
                phi_gt = maybe_crop_THW(phi_gt, *crop)

        mask = build_valid_mask(
            positions_xy=positions_gt,
            H=H,
            W=W,
            dx=float(args.dx),
            min_radius=min_radius,
            crop=crop,
        )

        pred_flat = flatten_masked(phi_pred, mask)
        corr_flat = flatten_masked(phi_corr, mask) if phi_corr is not None else None
        gt_flat = flatten_masked(phi_gt, mask) if phi_gt is not None else None
        newt_flat = flatten_masked(V_newt, mask)
        nonnewt_flat = flatten_masked(V_nonnewt, mask)

        row = {
            "npz_name": npz_name,
            "mode": mode,
            "spatial_crop": spatial_crop,
            "dx": float(args.dx),
            "G": float(args.G),
            "softening_nonnewt": float(args.softening_nonnewt),
            "min_radius": float(min_radius),
            "n_points": int(newt_flat.size),

            "corr_pred_vs_V_newtonian": safe_corr(pred_flat, newt_flat),
            "corr_pred_vs_V_nonnewtonian": safe_corr(pred_flat, nonnewt_flat),
            "mae_pred_vs_V_newtonian": safe_mae(pred_flat, newt_flat),
            "mse_pred_vs_V_newtonian": safe_mse(pred_flat, newt_flat),

            "corr_corr_vs_V_newtonian": np.nan if corr_flat is None else safe_corr(corr_flat, newt_flat),
            "corr_corr_vs_V_nonnewtonian": np.nan if corr_flat is None else safe_corr(corr_flat, nonnewt_flat),
            "mae_corr_vs_V_newtonian": np.nan if corr_flat is None else safe_mae(corr_flat, newt_flat),
            "mse_corr_vs_V_newtonian": np.nan if corr_flat is None else safe_mse(corr_flat, newt_flat),

            "corr_gt_vs_V_newtonian": np.nan if gt_flat is None else safe_corr(gt_flat, newt_flat),
            "corr_gt_vs_V_nonnewtonian": np.nan if gt_flat is None else safe_corr(gt_flat, nonnewt_flat),
            "mae_gt_vs_V_newtonian": np.nan if gt_flat is None else safe_mae(gt_flat, newt_flat),
            "mse_gt_vs_V_newtonian": np.nan if gt_flat is None else safe_mse(gt_flat, newt_flat),

            "corr_pred_vs_gt": np.nan if gt_flat is None else safe_corr(pred_flat, gt_flat),
            "corr_corr_vs_gt": np.nan if (gt_flat is None or corr_flat is None) else safe_corr(corr_flat, gt_flat),
        }

        results.append(row)

        print(
            f"[{npz_name}] "
            f"pred↔V_newt={row['corr_pred_vs_V_newtonian']:.6f} "
            f"pred↔V_nonnewt={row['corr_pred_vs_V_nonnewtonian']:.6f} "
            f"corr↔V_newt={row['corr_corr_vs_V_newtonian']:.6f} "
            f"gt↔V_newt={row['corr_gt_vs_V_newtonian']:.6f}"
        )

    if not results:
        raise RuntimeError("No files matched the requested mode_filter.")

    save_results(results, args.out_csv)

    df = pd.DataFrame(results)
    print("\n=== Mean correlations across files ===")
    for col in [
        "corr_pred_vs_V_newtonian",
        "corr_pred_vs_V_nonnewtonian",
        "corr_corr_vs_V_newtonian",
        "corr_corr_vs_V_nonnewtonian",
        "corr_gt_vs_V_newtonian",
        "corr_gt_vs_V_nonnewtonian",
        "corr_pred_vs_gt",
        "corr_corr_vs_gt",
    ]:
        if col in df.columns:
            print(f"{col}: {df[col].mean():.6f}")

    print(f"\nDone. Wrote {len(results)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()