import argparse
import contextlib
import io
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.run_gravity import run_gravity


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


def canon_scalar_TC(x: np.ndarray) -> np.ndarray:
    """
    Canonicalize scalar sequence to (T, H, W).

    Accepts:
      - (T, H, W)
      - (T, 1, H, W)
      - (1, T, H, W)
      - (B, T, 1, H, W) -> takes batch 0
      - (H, W)
    """
    x = np.asarray(x, dtype=np.float32)

    if x.ndim == 5:
        x = x[0]

    if x.ndim == 4:
        if x.shape[1] == 1:
            return x[:, 0]
        if x.shape[0] == 1:
            return x[0]
        raise ValueError(f"Could not interpret scalar 4D shape: {x.shape}")

    if x.ndim == 3:
        return x

    if x.ndim == 2:
        return x[None, ...]

    raise ValueError(f"Unexpected scalar sequence shape: {x.shape}")


def maybe_crop_seq(x: np.ndarray, h0: int, h1: int, w0: int, w1: int) -> np.ndarray:
    if h1 <= h0 or w1 <= w0:
        raise ValueError(f"Invalid crop: h=({h0},{h1}), w=({w0},{w1})")
    return x[:, h0:h1, w0:w1]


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
    gt_seq: np.ndarray,
    pred_seq: np.ndarray,
    kept_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if gt_seq.shape != pred_seq.shape:
        raise ValueError(f"Shape mismatch: gt {gt_seq.shape} vs pred {pred_seq.shape}")

    T = int(gt_seq.shape[0])
    kept_idx = np.asarray(kept_idx, dtype=np.int64)
    kept_idx = np.unique(kept_idx)

    if np.any(kept_idx < 0) or np.any(kept_idx >= T):
        raise ValueError(f"kept_idx out of range for T={T}: {kept_idx}")

    hybrid = pred_seq.copy()
    hybrid[kept_idx] = gt_seq[kept_idx]

    removed_idx = get_removed_from_kept(T, kept_idx)
    return hybrid, removed_idx


def seq_mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2))


def stringify_expr(x):
    if x is None:
        return None
    return str(x)


def extract_algo_block_scalar(ret: dict, key: str, prefix: str) -> dict:
    blk = ret.get(key)
    if blk is None:
        return {
            f"{prefix}_mse": np.nan,
            f"{prefix}_mae": np.nan,
            f"{prefix}_expression": None,
            f"{prefix}_n_train": np.nan,
            f"{prefix}_n_eval": np.nan,
        }

    return {
        f"{prefix}_mse": blk.get("mse", np.nan),
        f"{prefix}_mae": blk.get("mae", np.nan),
        f"{prefix}_expression": stringify_expr(blk.get("expression")),
        f"{prefix}_n_train": blk.get("n_train", np.nan),
        f"{prefix}_n_eval": blk.get("n_eval", np.nan),
    }


def run_gravity_maybe_quiet(*, quiet: bool, **kwargs):
    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            return run_gravity(**kwargs)
    return run_gravity(**kwargs)


def make_row_base(
    *,
    npz_name: str,
    real_index: int,
    total_timesteps: int,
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
        "pred_source": pred_source,  # none, phi_pred_phys, phi_pred_phys_corrected
        "total_timesteps_original": int(total_timesteps),
        "total_timesteps_variant": int(len(kept_idx) if variant == "gt_sparse" else total_timesteps),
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
            "Gravity SR top-up experiment. "
            "For each NPZ sequence, keep only N GT potential frames, "
            "run SR on sparse GT only, then top up removed frames with DM "
            "(phi_pred_phys) and physics-DM (phi_pred_phys_corrected). "
            "SR target is the gravity field equation lap(phi)=f(rho-rho_mean)."
        )
    )
    ap.add_argument("--in_dir", type=str, required=True)
    ap.add_argument("--out_csv", type=str, required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = all files")
    ap.add_argument("--dx", type=float, default=1.0)
    ap.add_argument("--crop", type=int, default=2, help="interior crop passed into run_gravity")
    ap.add_argument("--quiet", action="store_true", help="suppress run_gravity console output")
    ap.add_argument(
        "--keep_n_list",
        type=str,
        default="2,4,8,16",
        help="Comma-separated keep counts, e.g. '2,4,8,16'",
    )

    # Optional outer spatial crop (use carefully; for periodic Poisson this is less exact than crop)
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

        if "phi_gt_phys" not in z:
            print(f"[skip] {npz_name} missing phi_gt_phys")
            continue
        if "phi_pred_phys" not in z:
            print(f"[skip] {npz_name} missing phi_pred_phys")
            continue
        if "phi_pred_phys_corrected" not in z:
            print(f"[skip] {npz_name} missing phi_pred_phys_corrected")
            continue
        if "rho_gt_phys" not in z:
            print(f"[skip] {npz_name} missing rho_gt_phys")
            continue

        phi_gt_base = canon_scalar_TC(z["phi_gt_phys"].astype(np.float32))
        phi_pred_base = canon_scalar_TC(z["phi_pred_phys"].astype(np.float32))
        phi_pred_c_base = canon_scalar_TC(z["phi_pred_phys_corrected"].astype(np.float32))
        rho_gt_base = canon_scalar_TC(z["rho_gt_phys"].astype(np.float32))

        if (
            phi_gt_base.shape != phi_pred_base.shape
            or phi_gt_base.shape != phi_pred_c_base.shape
            or phi_gt_base.shape != rho_gt_base.shape
        ):
            print(
                f"[skip] {npz_name} shape mismatch: "
                f"phi_gt={phi_gt_base.shape}, phi_pred={phi_pred_base.shape}, "
                f"phi_pred_c={phi_pred_c_base.shape}, rho_gt={rho_gt_base.shape}"
            )
            continue

        real_index = int(z["real_index"]) if "real_index" in z else int(meta.get("real_index", -1))

        if args.h0 >= 0 and args.h1 > args.h0 and args.w0 >= 0 and args.w1 > args.w0:
            phi_gt = maybe_crop_seq(phi_gt_base, args.h0, args.h1, args.w0, args.w1)
            phi_pred = maybe_crop_seq(phi_pred_base, args.h0, args.h1, args.w0, args.w1)
            phi_pred_c = maybe_crop_seq(phi_pred_c_base, args.h0, args.h1, args.w0, args.w1)
            rho_gt = maybe_crop_seq(rho_gt_base, args.h0, args.h1, args.w0, args.w1)
            spatial_crop = f"h[{args.h0}:{args.h1}],w[{args.w0}:{args.w1}]"
        else:
            phi_gt = phi_gt_base.copy()
            phi_pred = phi_pred_base.copy()
            phi_pred_c = phi_pred_c_base.copy()
            rho_gt = rho_gt_base.copy()
            spatial_crop = "full"

        T = int(phi_gt.shape[0])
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
            sparse_phi = phi_gt[kept_idx].copy()
            sparse_rho = rho_gt[kept_idx].copy()

            base_row = make_row_base(
                npz_name=npz_name,
                real_index=real_index,
                total_timesteps=T,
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
                ret = run_gravity_maybe_quiet(
                    quiet=bool(args.quiet),
                    args=None,
                    phi_data=sparse_phi,
                    rho_data=sparse_rho,
                    dx=float(args.dx),
                    crop=int(args.crop),
                )

                row = {
                    **base_row,
                    "status": "ok",
                    "error": None,
                    **extract_algo_block_scalar(ret, "gp_single", "gplearn"),
                    **extract_algo_block_scalar(ret, "deap_single", "deap"),
                    **extract_algo_block_scalar(ret, "pysr_single", "pysr"),
                }
            except Exception as e:
                row = {
                    **base_row,
                    "status": "error",
                    "error": str(e),
                    **extract_algo_block_scalar({}, "gp_single", "gplearn"),
                    **extract_algo_block_scalar({}, "deap_single", "deap"),
                    **extract_algo_block_scalar({}, "pysr_single", "pysr"),
                }

            results.append(row)
            save_results(results, args.out_csv)

            # ------------------------------------------------------------
            # 2) DM top-up: fill removed frames with phi_pred_phys
            # ------------------------------------------------------------
            dm_hybrid_phi, dm_removed = build_hybrid_sequence(
                gt_seq=phi_gt,
                pred_seq=phi_pred,
                kept_idx=kept_idx,
            )

            dm_fill_mse_missing = seq_mse(dm_hybrid_phi[dm_removed], phi_gt[dm_removed]) if len(dm_removed) > 0 else 0.0
            dm_fill_mse_all = seq_mse(dm_hybrid_phi, phi_gt)

            base_row = make_row_base(
                npz_name=npz_name,
                real_index=real_index,
                total_timesteps=T,
                keep_n=int(keep_n),
                kept_idx=kept_idx,
                removed_idx=dm_removed,
                variant="dm_topup",
                pred_source="phi_pred_phys",
                spatial_crop=spatial_crop,
                fill_mse_missing=dm_fill_mse_missing,
                fill_mse_all=dm_fill_mse_all,
            )

            try:
                ret = run_gravity_maybe_quiet(
                    quiet=bool(args.quiet),
                    args=None,
                    phi_data=dm_hybrid_phi,
                    rho_data=rho_gt,
                    dx=float(args.dx),
                    crop=int(args.crop),
                )

                row = {
                    **base_row,
                    "status": "ok",
                    "error": None,
                    **extract_algo_block_scalar(ret, "gp_single", "gplearn"),
                    **extract_algo_block_scalar(ret, "deap_single", "deap"),
                    **extract_algo_block_scalar(ret, "pysr_single", "pysr"),
                }
            except Exception as e:
                row = {
                    **base_row,
                    "status": "error",
                    "error": str(e),
                    **extract_algo_block_scalar({}, "gp_single", "gplearn"),
                    **extract_algo_block_scalar({}, "deap_single", "deap"),
                    **extract_algo_block_scalar({}, "pysr_single", "pysr"),
                }

            results.append(row)
            save_results(results, args.out_csv)

            # ------------------------------------------------------------
            # 3) Physics-DM top-up: fill removed frames with phi_pred_phys_corrected
            # ------------------------------------------------------------
            phys_hybrid_phi, phys_removed = build_hybrid_sequence(
                gt_seq=phi_gt,
                pred_seq=phi_pred_c,
                kept_idx=kept_idx,
            )

            phys_fill_mse_missing = seq_mse(phys_hybrid_phi[phys_removed], phi_gt[phys_removed]) if len(phys_removed) > 0 else 0.0
            phys_fill_mse_all = seq_mse(phys_hybrid_phi, phi_gt)

            base_row = make_row_base(
                npz_name=npz_name,
                real_index=real_index,
                total_timesteps=T,
                keep_n=int(keep_n),
                kept_idx=kept_idx,
                removed_idx=phys_removed,
                variant="physdm_topup",
                pred_source="phi_pred_phys_corrected",
                spatial_crop=spatial_crop,
                fill_mse_missing=phys_fill_mse_missing,
                fill_mse_all=phys_fill_mse_all,
            )

            try:
                ret = run_gravity_maybe_quiet(
                    quiet=bool(args.quiet),
                    args=None,
                    phi_data=phys_hybrid_phi,
                    rho_data=rho_gt,
                    dx=float(args.dx),
                    crop=int(args.crop),
                )

                row = {
                    **base_row,
                    "status": "ok",
                    "error": None,
                    **extract_algo_block_scalar(ret, "gp_single", "gplearn"),
                    **extract_algo_block_scalar(ret, "deap_single", "deap"),
                    **extract_algo_block_scalar(ret, "pysr_single", "pysr"),
                }
            except Exception as e:
                row = {
                    **base_row,
                    "status": "error",
                    "error": str(e),
                    **extract_algo_block_scalar({}, "gp_single", "gplearn"),
                    **extract_algo_block_scalar({}, "deap_single", "deap"),
                    **extract_algo_block_scalar({}, "pysr_single", "pysr"),
                }

            results.append(row)
            save_results(results, args.out_csv)

    print(f"\nDone. Wrote {len(results)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()