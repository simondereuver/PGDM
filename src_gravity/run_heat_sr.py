#import argparse
#import contextlib
#import io
#import json
#import os
#from typing import Dict, List, Tuple
#
#import numpy as np
#import pandas as pd
#
#from src.run_heat import run_heat
#
#
#def _safe_float(x, default: float) -> float:
#    try:
#        return float(x)
#    except Exception:
#        return float(default)
#
#
#def load_npz_list(in_dir: str) -> Tuple[List[str], Dict[str, dict]]:
#    manifest_path = os.path.join(in_dir, "manifest.json")
#    meta_by_npz: Dict[str, dict] = {}
#
#    if os.path.exists(manifest_path):
#        with open(manifest_path, "r", encoding="utf-8") as f:
#            manifest = json.load(f)
#
#        if isinstance(manifest.get("items", None), list):
#            files = []
#            for item in manifest["items"]:
#                npz_name = str(item.get("npz", "")).strip()
#                if not npz_name:
#                    continue
#                files.append(os.path.join(in_dir, npz_name))
#                meta_by_npz[npz_name] = item
#            if files:
#                return files, meta_by_npz
#
#        if isinstance(manifest.get("files", None), list):
#            files = []
#            for fobj in manifest["files"]:
#                npz_name = str(fobj.get("npz", "")).strip()
#                if not npz_name:
#                    continue
#                files.append(os.path.join(in_dir, npz_name))
#                meta_by_npz[npz_name] = fobj
#            if files:
#                return files, meta_by_npz
#
#    files = sorted(
#        os.path.join(in_dir, fn)
#        for fn in os.listdir(in_dir)
#        if fn.endswith(".npz")
#    )
#    return files, meta_by_npz
#
#
#def canon_flux_TC(x: np.ndarray) -> np.ndarray:
#    """
#    Canonicalize flux to shape (T, C, H, W).
#
#    Accepts either:
#      - (C, T, H, W)
#      - (T, C, H, W)
#
#    Supports C in {2, 4}
#      2: (qx, qy)
#      4: (qx_p, qx_m, qy_p, qy_m)
#    """
#    if x.ndim != 4:
#        raise ValueError(f"flux must be 4D, got {x.shape}")
#
#    valid_c = {2, 4}
#
#    if x.shape[0] in valid_c:
#        return np.transpose(x, (1, 0, 2, 3))
#
#    if x.shape[1] in valid_c:
#        return x
#
#    raise ValueError(f"Can't interpret flux shape {x.shape}; expected channel dim 2 or 4")
#
#
#def maybe_crop_flux(flux_tc: np.ndarray, h0: int, h1: int, w0: int, w1: int) -> np.ndarray:
#    if h1 <= h0 or w1 <= w0:
#        raise ValueError(f"Invalid crop: h=({h0},{h1}), w=({w0},{w1})")
#    return flux_tc[:, :, h0:h1, w0:w1]
#
#
#def maybe_crop_2d(x: np.ndarray, h0: int, h1: int, w0: int, w1: int) -> np.ndarray:
#    if x is None:
#        return None
#    if h1 <= h0 or w1 <= w0:
#        raise ValueError(f"Invalid crop: h=({h0},{h1}), w=({w0},{w1})")
#    return x[h0:h1, w0:w1]
#
#
#def build_hybrid_sequence(
#    flux_gt: np.ndarray,
#    flux_pred: np.ndarray,
#    gt_indices: np.ndarray,
#) -> tuple[np.ndarray, np.ndarray]:
#    """
#    Build one hybrid sequence:
#      start from prediction everywhere
#      then restore GT on gt_indices
#    Returns:
#      hybrid_flux, replaced_indices
#    """
#    if flux_gt.shape != flux_pred.shape:
#        raise ValueError(f"Shape mismatch: gt {flux_gt.shape} vs pred {flux_pred.shape}")
#
#    T = flux_gt.shape[0]
#    gt_indices = np.asarray(gt_indices, dtype=np.int64)
#    gt_indices = np.unique(gt_indices)
#
#    if np.any(gt_indices < 0) or np.any(gt_indices >= T):
#        raise ValueError(f"GT indices out of range for T={T}: {gt_indices}")
#
#    hybrid = flux_pred.copy()
#    hybrid[gt_indices] = flux_gt[gt_indices]
#
#    all_idx = np.arange(T, dtype=np.int64)
#    replaced = np.setdiff1d(all_idx, gt_indices)
#
#    return hybrid, replaced
#
#
#def keep_indices_every_n(T: int, keep_every: int) -> np.ndarray:
#    """
#    Keep every n-th timestep as GT: 0, n, 2n, ...
#    """
#    if keep_every < 1:
#        raise ValueError(f"keep_every must be >= 1, got {keep_every}")
#    return np.arange(0, T, keep_every, dtype=np.int64)
#
#
#def stringify_expr(x):
#    if x is None:
#        return None
#    return str(x)
#
#
#def extract_algo_block(ret: dict, key: str, prefix: str) -> dict:
#    blk = ret.get(key)
#    if blk is None:
#        return {
#            f"{prefix}_q_mse": np.nan,
#            f"{prefix}_qx_mse": np.nan,
#            f"{prefix}_qy_mse": np.nan,
#            f"{prefix}_q_mae": np.nan,
#            f"{prefix}_qx_expression": None,
#            f"{prefix}_qy_expression": None,
#            f"{prefix}_n_train_x": np.nan,
#            f"{prefix}_n_train_y": np.nan,
#        }
#
#    return {
#        f"{prefix}_q_mse": blk.get("q_mse", np.nan),
#        f"{prefix}_qx_mse": blk.get("qx_mse", np.nan),
#        f"{prefix}_qy_mse": blk.get("qy_mse", np.nan),
#        f"{prefix}_q_mae": blk.get("q_mae", np.nan),
#        f"{prefix}_qx_expression": stringify_expr(blk.get("qx_expression")),
#        f"{prefix}_qy_expression": stringify_expr(blk.get("qy_expression")),
#        f"{prefix}_n_train_x": blk.get("n_train_x", np.nan),
#        f"{prefix}_n_train_y": blk.get("n_train_y", np.nan),
#    }
#
#
#def run_heat_maybe_quiet(*, quiet: bool, **kwargs):
#    if quiet:
#        with contextlib.redirect_stdout(io.StringIO()):
#            return run_heat(**kwargs)
#    return run_heat(**kwargs)
#
#
#def make_row_base(
#    *,
#    npz_name: str,
#    real_index: int,
#    dt_saved: float,
#    total_timesteps: int,
#    total_channels: int,
#    gt_indices: np.ndarray,
#    replaced_indices: np.ndarray,
#    pred_source: str,
#    keep_every: int,
#    spatial_crop: str,
#) -> dict:
#    return {
#        "npz_name": npz_name,
#        "real_index": real_index,
#        "dt_saved": float(dt_saved),
#        "total_timesteps": int(total_timesteps),
#        "channels": int(total_channels),
#        "keep_every": int(keep_every),
#        "n_gt_timesteps": int(len(gt_indices)),
#        "n_pred_timesteps": int(len(replaced_indices)),
#        "gt_indices": json.dumps([int(i) for i in gt_indices.tolist()]),
#        "replaced_indices": json.dumps([int(i) for i in replaced_indices.tolist()]),
#        "pred_source": pred_source,  # "none", "flux_pred_phys", "flux_pred_phys_corrected"
#        "spatial_crop": spatial_crop,
#    }
#
#
#def save_results(rows: list[dict], out_csv: str):
#    df = pd.DataFrame(rows)
#    df.to_csv(out_csv, index=False)
#
#
#def main():
#    ap = argparse.ArgumentParser()
#    ap.add_argument("--in_dir", type=str, required=True)
#    ap.add_argument("--out_csv", type=str, required=True)
#    ap.add_argument("--limit", type=int, default=0, help="0 = all files")
#    ap.add_argument("--dt_default", type=float, default=0.05)
#    ap.add_argument("--dx", type=float, default=1.0)
#    ap.add_argument("--crop", type=int, default=0, help="interior crop passed into run_heat")
#    ap.add_argument("--quiet", action="store_true", help="suppress run_heat console output")
#
#    # Optional spatial crop for the arrays before SR, e.g. 32:96,32:96
#    ap.add_argument("--h0", type=int, default=-1)
#    ap.add_argument("--h1", type=int, default=-1)
#    ap.add_argument("--w0", type=int, default=-1)
#    ap.add_argument("--w1", type=int, default=-1)
#
#    args = ap.parse_args()
#
#    files, meta_by_npz = load_npz_list(args.in_dir)
#    if int(args.limit) > 0:
#        files = files[: int(args.limit)]
#    if not files:
#        raise RuntimeError(f"No .npz files found in {args.in_dir}")
#
#    results: list[dict] = []
#
#    for fp in files:
#        npz_name = os.path.basename(fp)
#        print(f"\n[processing] {npz_name}")
#
#        z = np.load(fp)
#        meta = meta_by_npz.get(npz_name, {})
#
#        if "flux_gt_phys" not in z:
#            print(f"[skip] {npz_name} missing flux_gt_phys")
#            continue
#        if "flux_pred_phys" not in z:
#            print(f"[skip] {npz_name} missing flux_pred_phys")
#            continue
#        if "flux_pred_phys_corrected" not in z:
#            print(f"[skip] {npz_name} missing flux_pred_phys_corrected")
#            continue
#        if "k" not in z:
#            print(f"[skip] {npz_name} missing k")
#            continue
#
#        flux_gt_base = canon_flux_TC(z["flux_gt_phys"].astype(np.float32))
#        flux_pred_base = canon_flux_TC(z["flux_pred_phys"].astype(np.float32))
#        flux_pred_c_base = canon_flux_TC(z["flux_pred_phys_corrected"].astype(np.float32))
#
#        if flux_gt_base.shape != flux_pred_base.shape or flux_gt_base.shape != flux_pred_c_base.shape:
#            print(
#                f"[skip] {npz_name} shape mismatch: "
#                f"gt={flux_gt_base.shape}, pred={flux_pred_base.shape}, pred_c={flux_pred_c_base.shape}"
#            )
#            continue
#
#        k_base = z["k"].astype(np.float32)
#        source_base = z["source"].astype(np.float32) if "source" in z else None
#
#        dt_saved = (
#            _safe_float(z["dt_saved"], args.dt_default)
#            if "dt_saved" in z
#            else _safe_float(meta.get("dt_saved", args.dt_default), args.dt_default)
#        )
#        real_index = int(z["real_index"]) if "real_index" in z else int(meta.get("real_index", -1))
#
#        # Optional outer spatial crop
#        if args.h0 >= 0 and args.h1 > args.h0 and args.w0 >= 0 and args.w1 > args.w0:
#            flux_gt = maybe_crop_flux(flux_gt_base, args.h0, args.h1, args.w0, args.w1)
#            flux_pred = maybe_crop_flux(flux_pred_base, args.h0, args.h1, args.w0, args.w1)
#            flux_pred_c = maybe_crop_flux(flux_pred_c_base, args.h0, args.h1, args.w0, args.w1)
#            k = maybe_crop_2d(k_base, args.h0, args.h1, args.w0, args.w1)
#            source = maybe_crop_2d(source_base, args.h0, args.h1, args.w0, args.w1)
#            spatial_crop = f"h[{args.h0}:{args.h1}],w[{args.w0}:{args.w1}]"
#        else:
#            flux_gt = flux_gt_base.copy()
#            flux_pred = flux_pred_base.copy()
#            flux_pred_c = flux_pred_c_base.copy()
#            k = k_base.copy()
#            source = None if source_base is None else source_base.copy()
#            spatial_crop = "full"
#
#        T = int(flux_gt.shape[0])
#        C = int(flux_gt.shape[1])
#
#        # ------------------------------------------------------------
#        # 1) Baseline: GT only, whole sequence
#        # ------------------------------------------------------------
#        gt_idx_full = np.arange(T, dtype=np.int64)
#        replaced_full = np.array([], dtype=np.int64)
#
#        base_row = make_row_base(
#            npz_name=npz_name,
#            real_index=real_index,
#            dt_saved=dt_saved,
#            total_timesteps=T,
#            total_channels=C,
#            gt_indices=gt_idx_full,
#            replaced_indices=replaced_full,
#            pred_source="none",
#            keep_every=1,
#            spatial_crop=spatial_crop,
#        )
#
#        try:
#            ret = run_heat_maybe_quiet(
#                quiet=bool(args.quiet),
#                args=None,
#                flux_data=flux_gt,
#                k=k,
#                source=source,
#                dt=dt_saved,
#                dx=float(args.dx),
#                crop=int(args.crop),
#            )
#
#            row = {
#                **base_row,
#                "status": "ok",
#                "error": None,
#                **extract_algo_block(ret, "gp_single", "gplearn"),
#                **extract_algo_block(ret, "deap_single", "deap"),
#                **extract_algo_block(ret, "pysr_single", "pysr"),
#            }
#        except Exception as e:
#            row = {
#                **base_row,
#                "status": "error",
#                "error": str(e),
#                **extract_algo_block({}, "gp_single", "gplearn"),
#                **extract_algo_block({}, "deap_single", "deap"),
#                **extract_algo_block({}, "pysr_single", "pysr"),
#            }
#
#        results.append(row)
#        save_results(results, args.out_csv)
#
#        # ------------------------------------------------------------
#        # 2) Hybrid sweeps:
#        #    keep every n-th GT timestep, replace the rest by:
#        #      a) flux_pred_phys
#        #      b) flux_pred_phys_corrected
#        #
#        #    n = 2, 3, ..., T
#        #    n = T gives only timestep 0 kept as GT
#        # ------------------------------------------------------------
#        for keep_every in range(2, T + 1):
#            gt_idx = keep_indices_every_n(T, keep_every)
#
#            for pred_name, pred_flux in [
#                ("flux_pred_phys", flux_pred),
#                ("flux_pred_phys_corrected", flux_pred_c),
#            ]:
#                hybrid, replaced_idx = build_hybrid_sequence(
#                    flux_gt=flux_gt,
#                    flux_pred=pred_flux,
#                    gt_indices=gt_idx,
#                )
#
#                base_row = make_row_base(
#                    npz_name=npz_name,
#                    real_index=real_index,
#                    dt_saved=dt_saved,
#                    total_timesteps=T,
#                    total_channels=C,
#                    gt_indices=gt_idx,
#                    replaced_indices=replaced_idx,
#                    pred_source=pred_name,
#                    keep_every=keep_every,
#                    spatial_crop=spatial_crop,
#                )
#
#                try:
#                    ret = run_heat_maybe_quiet(
#                        quiet=bool(args.quiet),
#                        args=None,
#                        flux_data=hybrid,
#                        k=k,
#                        source=source,
#                        dt=dt_saved,
#                        dx=float(args.dx),
#                        crop=int(args.crop),
#                    )
#
#                    row = {
#                        **base_row,
#                        "status": "ok",
#                        "error": None,
#                        **extract_algo_block(ret, "gp_single", "gplearn"),
#                        **extract_algo_block(ret, "deap_single", "deap"),
#                        **extract_algo_block(ret, "pysr_single", "pysr"),
#                    }
#                except Exception as e:
#                    row = {
#                        **base_row,
#                        "status": "error",
#                        "error": str(e),
#                        **extract_algo_block({}, "gp_single", "gplearn"),
#                        **extract_algo_block({}, "deap_single", "deap"),
#                        **extract_algo_block({}, "pysr_single", "pysr"),
#                    }
#
#                results.append(row)
#                save_results(results, args.out_csv)
#
#    print(f"\nDone. Wrote {len(results)} rows to {args.out_csv}")
#
#
#if __name__ == "__main__":
#    main()
import argparse
import contextlib
import io
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.run_heat import run_heat


def _safe_float(x, default: float) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def save_results(rows: list[dict], out_csv: str) -> None:
    ensure_parent_dir(out_csv)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)


def load_npz_list(in_dir: str) -> Tuple[List[str], Dict[str, dict]]:
    manifest_path = os.path.join(in_dir, "manifest.json")
    meta_by_npz: Dict[str, dict] = {}

    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        if isinstance(manifest.get("items", None), list):
            files = []
            for item in manifest["items"]:
                npz_name = str(item.get("npz", "")).strip()
                if not npz_name:
                    continue
                files.append(os.path.join(in_dir, npz_name))
                meta_by_npz[npz_name] = item
            if files:
                return files, meta_by_npz

        if isinstance(manifest.get("files", None), list):
            files = []
            for fobj in manifest["files"]:
                npz_name = str(fobj.get("npz", "")).strip()
                if not npz_name:
                    continue
                files.append(os.path.join(in_dir, npz_name))
                meta_by_npz[npz_name] = fobj
            if files:
                return files, meta_by_npz

    files = sorted(
        os.path.join(in_dir, fn)
        for fn in os.listdir(in_dir)
        if fn.endswith(".npz")
    )
    return files, meta_by_npz


def canon_flux_TC(x: np.ndarray) -> np.ndarray:
    """
    Canonicalize flux to shape (T, C, H, W).

    Accepts either:
      - (C, T, H, W)
      - (T, C, H, W)

    Supports C in {2, 4}
      2: (qx, qy)
      4: (qx_p, qx_m, qy_p, qy_m)
    """
    if x.ndim != 4:
        raise ValueError(f"flux must be 4D, got {x.shape}")

    valid_c = {2, 4}

    if x.shape[0] in valid_c:
        return np.transpose(x, (1, 0, 2, 3))

    if x.shape[1] in valid_c:
        return x

    raise ValueError(f"Can't interpret flux shape {x.shape}; expected channel dim 2 or 4")


def maybe_crop_flux(flux_tc: np.ndarray, h0: int, h1: int, w0: int, w1: int) -> np.ndarray:
    if h1 <= h0 or w1 <= w0:
        raise ValueError(f"Invalid crop: h=({h0},{h1}), w=({w0},{w1})")
    return flux_tc[:, :, h0:h1, w0:w1]


def maybe_crop_2d(x: np.ndarray, h0: int, h1: int, w0: int, w1: int) -> np.ndarray:
    if x is None:
        return None
    if h1 <= h0 or w1 <= w0:
        raise ValueError(f"Invalid crop: h=({h0},{h1}), w=({w0},{w1})")
    return x[h0:h1, w0:w1]


def parse_int_list(text: str | None) -> list[int]:
    if text is None or str(text).strip() == "":
        return []
    out: list[int] = []
    for item in str(text).split(","):
        s = item.strip()
        if s == "":
            continue
        out.append(int(s))
    return out


def parse_keep_n_list(text: str | None, total_t: int) -> list[int]:
    if text is None or str(text).strip() == "":
        vals = [2, 4, 8, 16]
    else:
        vals = parse_int_list(text)

    if not vals:
        raise ValueError("No valid keep_n values were parsed.")

    out: list[int] = []
    seen = set()
    for k in vals:
        if k < 2:
            raise ValueError(f"keep_n must be >= 2, got {k}")
        if k > total_t:
            raise ValueError(f"keep_n={k} exceeds total timesteps T={total_t}")
        if k not in seen:
            out.append(int(k))
            seen.add(int(k))
    return out


def get_uniform_kept_frame_indices(total_t: int, n_keep: int) -> np.ndarray:
    """
    Keep exactly n_keep frames, approximately uniformly spaced,
    always including first and last.
    """
    if n_keep < 2:
        raise ValueError(f"n_keep must be >= 2, got {n_keep}")
    if n_keep > total_t:
        raise ValueError(f"n_keep={n_keep} exceeds total_t={total_t}")

    raw = np.linspace(0, total_t - 1, num=n_keep)
    idx = np.round(raw).astype(np.int64)
    idx[0] = 0
    idx[-1] = total_t - 1
    idx = np.clip(idx, 0, total_t - 1)

    used = set()
    out: list[int] = []
    for i in idx.tolist():
        if i not in used:
            used.add(i)
            out.append(int(i))

    if len(out) < n_keep:
        for i in range(total_t):
            if i not in used:
                out.append(i)
                used.add(i)
            if len(out) == n_keep:
                break

    return np.asarray(sorted(out), dtype=np.int64)


def get_removed_from_kept(total_t: int, kept_idx: np.ndarray) -> np.ndarray:
    all_idx = np.arange(total_t, dtype=np.int64)
    return np.setdiff1d(all_idx, np.asarray(kept_idx, dtype=np.int64), assume_unique=True)


def build_hybrid_sequence(
    flux_gt: np.ndarray,
    flux_pred: np.ndarray,
    kept_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Start from prediction everywhere, then restore GT at kept_idx.
    Returns:
      hybrid_flux, removed_idx
    """
    if flux_gt.shape != flux_pred.shape:
        raise ValueError(f"Shape mismatch: gt {flux_gt.shape} vs pred {flux_pred.shape}")

    T = int(flux_gt.shape[0])
    kept_idx = np.asarray(kept_idx, dtype=np.int64)
    kept_idx = np.unique(kept_idx)

    if np.any(kept_idx < 0) or np.any(kept_idx >= T):
        raise ValueError(f"kept_idx out of range for T={T}: {kept_idx}")

    hybrid = flux_pred.copy()
    hybrid[kept_idx] = flux_gt[kept_idx]

    removed_idx = get_removed_from_kept(T, kept_idx)
    return hybrid, removed_idx


def compute_sparse_dt(dt_saved: float, kept_idx: np.ndarray) -> float:
    """
    Sparse GT-only mode keeps only selected frames and runs SR on that shorter sequence.
    Since run_heat currently accepts a scalar dt, use the mean temporal gap.
    """
    kept_idx = np.asarray(kept_idx, dtype=np.int64)
    if len(kept_idx) < 2:
        return float(dt_saved)
    gaps = np.diff(kept_idx).astype(np.float64)
    mean_gap = float(np.mean(gaps))
    return float(dt_saved) * mean_gap


def flux_mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2))


def stringify_expr(x):
    if x is None:
        return None
    return str(x)


def extract_algo_block(ret: dict, key: str, prefix: str) -> dict:
    blk = ret.get(key)
    if blk is None:
        return {
            f"{prefix}_q_mse": np.nan,
            f"{prefix}_qx_mse": np.nan,
            f"{prefix}_qy_mse": np.nan,
            f"{prefix}_q_mae": np.nan,
            f"{prefix}_qx_expression": None,
            f"{prefix}_qy_expression": None,
            f"{prefix}_n_train_x": np.nan,
            f"{prefix}_n_train_y": np.nan,
        }

    return {
        f"{prefix}_q_mse": blk.get("q_mse", np.nan),
        f"{prefix}_qx_mse": blk.get("qx_mse", np.nan),
        f"{prefix}_qy_mse": blk.get("qy_mse", np.nan),
        f"{prefix}_q_mae": blk.get("q_mae", np.nan),
        f"{prefix}_qx_expression": stringify_expr(blk.get("qx_expression")),
        f"{prefix}_qy_expression": stringify_expr(blk.get("qy_expression")),
        f"{prefix}_n_train_x": blk.get("n_train_x", np.nan),
        f"{prefix}_n_train_y": blk.get("n_train_y", np.nan),
    }


def run_heat_maybe_quiet(*, quiet: bool, **kwargs):
    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            return run_heat(**kwargs)
    return run_heat(**kwargs)


def make_row_base(
    *,
    npz_name: str,
    real_index: int,
    dt_saved: float,
    dt_used: float,
    total_timesteps: int,
    total_channels: int,
    keep_n: int,
    kept_idx: np.ndarray,
    removed_idx: np.ndarray,
    variant: str,
    pred_source: str,
    spatial_crop: str,
    fill_mse_missing: float,
    fill_mse_all: float,
) -> dict:
    return {
        "npz_name": npz_name,
        "real_index": real_index,
        "variant": variant,  # gt_sparse, dm_topup, physdm_topup
        "pred_source": pred_source,  # none, flux_pred_phys, flux_pred_phys_corrected
        "dt_saved": float(dt_saved),
        "dt_used": float(dt_used),
        "total_timesteps_original": int(total_timesteps),
        "total_timesteps_variant": int(len(kept_idx) if variant == "gt_sparse" else total_timesteps),
        "channels": int(total_channels),
        "keep_n": int(keep_n),
        "n_gt_timesteps": int(len(kept_idx)),
        "n_pred_timesteps": int(len(removed_idx) if variant != "gt_sparse" else 0),
        "kept_indices": json.dumps([int(i) for i in kept_idx.tolist()]),
        "replaced_indices": json.dumps([int(i) for i in removed_idx.tolist()]),
        "spatial_crop": spatial_crop,
        "fill_mse_missing": float(fill_mse_missing),
        "fill_mse_all": float(fill_mse_all),
    }


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Heat SR top-up experiment. "
            "For each NPZ sequence, keep only N GT frames (always including first/last), "
            "run SR on sparse GT only, then top up the removed frames with DM "
            "(flux_pred_phys) and physics-DM (flux_pred_phys_corrected)."
        )
    )
    ap.add_argument("--in_dir", type=str, required=True)
    ap.add_argument("--out_csv", type=str, required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = all files")
    ap.add_argument("--dt_default", type=float, default=0.05)
    ap.add_argument("--dx", type=float, default=1.0)
    ap.add_argument("--crop", type=int, default=0, help="interior crop passed into run_heat")
    ap.add_argument("--quiet", action="store_true", help="suppress run_heat console output")
    ap.add_argument(
        "--keep_n_list",
        type=str,
        default="2,4,8,16",
        help="Comma-separated keep counts, e.g. '2,4,8,16'",
    )

    # Optional outer spatial crop before SR, e.g. 32:96,32:96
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

    results: list[dict] = []

    for fp in files:
        npz_name = os.path.basename(fp)
        print(f"\n[processing] {npz_name}")

        z = np.load(fp)
        meta = meta_by_npz.get(npz_name, {})

        if "flux_gt_phys" not in z:
            print(f"[skip] {npz_name} missing flux_gt_phys")
            continue
        if "flux_pred_phys" not in z:
            print(f"[skip] {npz_name} missing flux_pred_phys")
            continue
        if "flux_pred_phys_corrected" not in z:
            print(f"[skip] {npz_name} missing flux_pred_phys_corrected")
            continue
        if "k" not in z:
            print(f"[skip] {npz_name} missing k")
            continue

        flux_gt_base = canon_flux_TC(z["flux_gt_phys"].astype(np.float32))
        flux_pred_base = canon_flux_TC(z["flux_pred_phys"].astype(np.float32))
        flux_pred_c_base = canon_flux_TC(z["flux_pred_phys_corrected"].astype(np.float32))

        if flux_gt_base.shape != flux_pred_base.shape or flux_gt_base.shape != flux_pred_c_base.shape:
            print(
                f"[skip] {npz_name} shape mismatch: "
                f"gt={flux_gt_base.shape}, pred={flux_pred_base.shape}, pred_c={flux_pred_c_base.shape}"
            )
            continue

        k_base = z["k"].astype(np.float32)
        source_base = z["source"].astype(np.float32) if "source" in z else None

        dt_saved = (
            _safe_float(z["dt_saved"], args.dt_default)
            if "dt_saved" in z
            else _safe_float(meta.get("dt_saved", args.dt_default), args.dt_default)
        )
        real_index = int(z["real_index"]) if "real_index" in z else int(meta.get("real_index", -1))

        # Optional outer spatial crop
        if args.h0 >= 0 and args.h1 > args.h0 and args.w0 >= 0 and args.w1 > args.w0:
            flux_gt = maybe_crop_flux(flux_gt_base, args.h0, args.h1, args.w0, args.w1)
            flux_pred = maybe_crop_flux(flux_pred_base, args.h0, args.h1, args.w0, args.w1)
            flux_pred_c = maybe_crop_flux(flux_pred_c_base, args.h0, args.h1, args.w0, args.w1)
            k = maybe_crop_2d(k_base, args.h0, args.h1, args.w0, args.w1)
            source = maybe_crop_2d(source_base, args.h0, args.h1, args.w0, args.w1)
            spatial_crop = f"h[{args.h0}:{args.h1}],w[{args.w0}:{args.w1}]"
        else:
            flux_gt = flux_gt_base.copy()
            flux_pred = flux_pred_base.copy()
            flux_pred_c = flux_pred_c_base.copy()
            k = k_base.copy()
            source = None if source_base is None else source_base.copy()
            spatial_crop = "full"

        T = int(flux_gt.shape[0])
        C = int(flux_gt.shape[1])

        keep_n_list = parse_keep_n_list(args.keep_n_list, T)

        for keep_n in keep_n_list:
            kept_idx = get_uniform_kept_frame_indices(T, int(keep_n))
            removed_idx = get_removed_from_kept(T, kept_idx)

            print(
                f"[keep_n={keep_n}] kept={kept_idx.tolist()} "
                f"removed={removed_idx.tolist()}"
            )

            # ------------------------------------------------------------
            # 1) Sparse GT only
            # ------------------------------------------------------------
            sparse_flux = flux_gt[kept_idx].copy()
            sparse_dt = compute_sparse_dt(dt_saved, kept_idx)

            base_row = make_row_base(
                npz_name=npz_name,
                real_index=real_index,
                dt_saved=dt_saved,
                dt_used=sparse_dt,
                total_timesteps=T,
                total_channels=C,
                keep_n=int(keep_n),
                kept_idx=kept_idx,
                removed_idx=removed_idx,
                variant="gt_sparse",
                pred_source="none",
                spatial_crop=spatial_crop,
                fill_mse_missing=np.nan,
                fill_mse_all=np.nan,
            )

            try:
                ret = run_heat_maybe_quiet(
                    quiet=bool(args.quiet),
                    args=None,
                    flux_data=sparse_flux,
                    k=k,
                    source=source,
                    dt=float(sparse_dt),
                    dx=float(args.dx),
                    crop=int(args.crop),
                )

                row = {
                    **base_row,
                    "status": "ok",
                    "error": None,
                    **extract_algo_block(ret, "gp_single", "gplearn"),
                    **extract_algo_block(ret, "deap_single", "deap"),
                    **extract_algo_block(ret, "pysr_single", "pysr"),
                }
            except Exception as e:
                row = {
                    **base_row,
                    "status": "error",
                    "error": str(e),
                    **extract_algo_block({}, "gp_single", "gplearn"),
                    **extract_algo_block({}, "deap_single", "deap"),
                    **extract_algo_block({}, "pysr_single", "pysr"),
                }

            results.append(row)
            save_results(results, args.out_csv)

            # ------------------------------------------------------------
            # 2) DM top-up: fill removed frames with flux_pred_phys
            # ------------------------------------------------------------
            dm_hybrid, dm_removed = build_hybrid_sequence(
                flux_gt=flux_gt,
                flux_pred=flux_pred,
                kept_idx=kept_idx,
            )

            dm_fill_mse_missing = flux_mse(dm_hybrid[dm_removed], flux_gt[dm_removed]) if len(dm_removed) > 0 else 0.0
            dm_fill_mse_all = flux_mse(dm_hybrid, flux_gt)

            base_row = make_row_base(
                npz_name=npz_name,
                real_index=real_index,
                dt_saved=dt_saved,
                dt_used=dt_saved,
                total_timesteps=T,
                total_channels=C,
                keep_n=int(keep_n),
                kept_idx=kept_idx,
                removed_idx=dm_removed,
                variant="dm_topup",
                pred_source="flux_pred_phys",
                spatial_crop=spatial_crop,
                fill_mse_missing=dm_fill_mse_missing,
                fill_mse_all=dm_fill_mse_all,
            )

            try:
                ret = run_heat_maybe_quiet(
                    quiet=bool(args.quiet),
                    args=None,
                    flux_data=dm_hybrid,
                    k=k,
                    source=source,
                    dt=float(dt_saved),
                    dx=float(args.dx),
                    crop=int(args.crop),
                )

                row = {
                    **base_row,
                    "status": "ok",
                    "error": None,
                    **extract_algo_block(ret, "gp_single", "gplearn"),
                    **extract_algo_block(ret, "deap_single", "deap"),
                    **extract_algo_block(ret, "pysr_single", "pysr"),
                }
            except Exception as e:
                row = {
                    **base_row,
                    "status": "error",
                    "error": str(e),
                    **extract_algo_block({}, "gp_single", "gplearn"),
                    **extract_algo_block({}, "deap_single", "deap"),
                    **extract_algo_block({}, "pysr_single", "pysr"),
                }

            results.append(row)
            save_results(results, args.out_csv)

            # ------------------------------------------------------------
            # 3) Physics-DM top-up: fill removed frames with flux_pred_phys_corrected
            # ------------------------------------------------------------
            phys_hybrid, phys_removed = build_hybrid_sequence(
                flux_gt=flux_gt,
                flux_pred=flux_pred_c,
                kept_idx=kept_idx,
            )

            phys_fill_mse_missing = flux_mse(phys_hybrid[phys_removed], flux_gt[phys_removed]) if len(phys_removed) > 0 else 0.0
            phys_fill_mse_all = flux_mse(phys_hybrid, flux_gt)

            base_row = make_row_base(
                npz_name=npz_name,
                real_index=real_index,
                dt_saved=dt_saved,
                dt_used=dt_saved,
                total_timesteps=T,
                total_channels=C,
                keep_n=int(keep_n),
                kept_idx=kept_idx,
                removed_idx=phys_removed,
                variant="physdm_topup",
                pred_source="flux_pred_phys_corrected",
                spatial_crop=spatial_crop,
                fill_mse_missing=phys_fill_mse_missing,
                fill_mse_all=phys_fill_mse_all,
            )

            try:
                ret = run_heat_maybe_quiet(
                    quiet=bool(args.quiet),
                    args=None,
                    flux_data=phys_hybrid,
                    k=k,
                    source=source,
                    dt=float(dt_saved),
                    dx=float(args.dx),
                    crop=int(args.crop),
                )

                row = {
                    **base_row,
                    "status": "ok",
                    "error": None,
                    **extract_algo_block(ret, "gp_single", "gplearn"),
                    **extract_algo_block(ret, "deap_single", "deap"),
                    **extract_algo_block(ret, "pysr_single", "pysr"),
                }
            except Exception as e:
                row = {
                    **base_row,
                    "status": "error",
                    "error": str(e),
                    **extract_algo_block({}, "gp_single", "gplearn"),
                    **extract_algo_block({}, "deap_single", "deap"),
                    **extract_algo_block({}, "pysr_single", "pysr"),
                }

            results.append(row)
            save_results(results, args.out_csv)

    print(f"\nDone. Wrote {len(results)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()