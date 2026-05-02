from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.SR.gravity_rows import canon_phi_THW, canon_positions_T22
from src.run_gravity import run_gravity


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

    files = sorted(
        os.path.join(in_dir, fn)
        for fn in os.listdir(in_dir)
        if fn.endswith(".npz")
    )
    return files, meta_by_npz


def parse_int_list(text: str | None) -> list[int]:
    if text is None or str(text).strip() == "":
        return []
    out: list[int] = []
    for item in str(text).split(","):
        s = item.strip()
        if s:
            out.append(int(s))
    return out


def parse_keep_n_list(text: str | None, total_t: int) -> list[int]:
    vals = parse_int_list(text) if text and str(text).strip() else [2, 4, 8, 16]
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
    gt: np.ndarray,
    pred: np.ndarray,
    kept_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: gt {gt.shape} vs pred {pred.shape}")

    T = int(gt.shape[0])
    kept_idx = np.asarray(kept_idx, dtype=np.int64)
    kept_idx = np.unique(kept_idx)

    if np.any(kept_idx < 0) or np.any(kept_idx >= T):
        raise ValueError(f"kept_idx out of range for T={T}: {kept_idx}")

    hybrid = pred.copy()
    hybrid[kept_idx] = gt[kept_idx]

    removed_idx = get_removed_from_kept(T, kept_idx)
    return hybrid, removed_idx


def mse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.mean((a - b) ** 2))


def flatten_algo_block(ret: dict, key: str) -> dict:
    blk = ret.get(key)
    if blk is None:
        return {
            f"{key}_mse": np.nan,
            f"{key}_mae": np.nan,
            f"{key}_expression": None,
            f"{key}_n_train": np.nan,
            f"{key}_n_eval": np.nan,
        }

    return {
        f"{key}_mse": blk.get("mse", np.nan),
        f"{key}_mae": blk.get("mae", np.nan),
        f"{key}_expression": blk.get("expression", None),
        f"{key}_n_train": blk.get("n_train", np.nan),
        f"{key}_n_eval": blk.get("n_eval", np.nan),
    }


def read_mode(z: np.lib.npyio.NpzFile, meta: dict, filename: str) -> str:
    if "mode" in z:
        try:
            return str(z["mode"].tolist())
        except Exception:
            return str(z["mode"])
    if "mode" in meta:
        return str(meta["mode"])
    if filename.startswith("gen_"):
        return "gen"
    if filename.startswith("recon_"):
        return "recon"
    return "unknown"


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Gravity SR top-up experiment for the direct Newtonian potential law. "
            "Rows are pooled across many NPZs so SR can see varying masses."
        )
    )
    ap.add_argument("--in_dir", type=str, required=True)
    ap.add_argument("--out_csv", type=str, required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = all files")
    ap.add_argument("--keep_n_list", type=str, default="2,4,8,16")
    ap.add_argument("--mode_filter", type=str, default="recon", choices=["all", "gen", "recon"])
    ap.add_argument("--feature_mode", type=str, default="inv_r", choices=["inv_r", "r"])
    ap.add_argument("--dx", type=float, default=1.0)
    ap.add_argument("--min_radius_factor", type=float, default=2.0)
    ap.add_argument("--max_rows", type=int, default=150000)
    ap.add_argument("--eval_fraction", type=float, default=0.2)
    ap.add_argument("--random_state", type=int, default=0)
    ap.add_argument("--pysr_niterations", type=int, default=100)
    ap.add_argument("--pysr_population_size", type=int, default=50)
    args = ap.parse_args()

    files, meta_by_npz = load_npz_list(args.in_dir)
    if int(args.limit) > 0:
        files = files[: int(args.limit)]
    if not files:
        raise RuntimeError(f"No .npz files found in {args.in_dir}")

    # Buckets keyed by (keep_n, variant)
    buckets: dict[tuple[int, str], list[dict]] = defaultdict(list)
    fill_stats: dict[tuple[int, str], list[tuple[float, float]]] = defaultdict(list)

    n_used_files = 0
    keep_n_ref = None

    for fp in files:
        npz_name = os.path.basename(fp)
        meta = meta_by_npz.get(npz_name, {})

        z = np.load(fp)
        mode = read_mode(z, meta, npz_name)
        if args.mode_filter != "all" and mode != args.mode_filter:
            continue

        required = ["phi_gt_phys", "phi_pred_phys", "phi_pred_phys_corrected", "positions_gt", "masses"]
        missing = [k for k in required if k not in z]
        if missing:
            print(f"[skip] {npz_name} missing keys: {missing}")
            continue

        phi_gt = canon_phi_THW(z["phi_gt_phys"].astype(np.float32))
        phi_pred = canon_phi_THW(z["phi_pred_phys"].astype(np.float32))
        phi_pred_c = canon_phi_THW(z["phi_pred_phys_corrected"].astype(np.float32))
        positions_gt = canon_positions_T22(z["positions_gt"].astype(np.float32))
        masses = np.asarray(z["masses"], dtype=np.float32).reshape(-1)

        if phi_gt.shape != phi_pred.shape or phi_gt.shape != phi_pred_c.shape:
            print(f"[skip] {npz_name} phi shape mismatch")
            continue
        if phi_gt.shape[0] != positions_gt.shape[0]:
            print(f"[skip] {npz_name} time mismatch between phi and positions")
            continue
        if masses.shape != (2,):
            print(f"[skip] {npz_name} masses shape {masses.shape} != (2,)")
            continue

        T = int(phi_gt.shape[0])
        keep_n_list = parse_keep_n_list(args.keep_n_list, T)
        keep_n_ref = keep_n_list

        for keep_n in keep_n_list:
            kept_idx = get_uniform_kept_frame_indices(T, int(keep_n))
            removed_idx = get_removed_from_kept(T, kept_idx)

            # 1) sparse GT only
            buckets[(keep_n, "gt_sparse")].append({
                "phi": phi_gt[kept_idx],
                "positions": positions_gt[kept_idx],
                "masses": masses,
            })

            # 2) DM top-up
            dm_hybrid, dm_removed = build_hybrid_sequence(phi_gt, phi_pred, kept_idx)
            buckets[(keep_n, "dm_topup")].append({
                "phi": dm_hybrid,
                "positions": positions_gt,
                "masses": masses,
            })
            if len(dm_removed) > 0:
                fill_stats[(keep_n, "dm_topup")].append((
                    mse(dm_hybrid[dm_removed], phi_gt[dm_removed]),
                    mse(dm_hybrid, phi_gt),
                ))

            # 3) corrected DM top-up
            phys_hybrid, phys_removed = build_hybrid_sequence(phi_gt, phi_pred_c, kept_idx)
            buckets[(keep_n, "physdm_topup")].append({
                "phi": phys_hybrid,
                "positions": positions_gt,
                "masses": masses,
            })
            if len(phys_removed) > 0:
                fill_stats[(keep_n, "physdm_topup")].append((
                    mse(phys_hybrid[phys_removed], phi_gt[phys_removed]),
                    mse(phys_hybrid, phi_gt),
                ))

        n_used_files += 1

    if n_used_files == 0:
        raise RuntimeError("No usable NPZ files matched the requested filter/settings.")

    results: list[dict] = []

    for keep_n in keep_n_ref:
        for variant in ["gt_sparse", "dm_topup", "physdm_topup"]:
            examples = buckets.get((keep_n, variant), [])
            if not examples:
                continue

            if variant == "gt_sparse":
                pred_source = "none"
                fill_mse_missing = np.nan
                fill_mse_all = np.nan
            elif variant == "dm_topup":
                pred_source = "phi_pred_phys"
                vals = fill_stats.get((keep_n, variant), [])
                fill_mse_missing = float(np.mean([v[0] for v in vals])) if vals else np.nan
                fill_mse_all = float(np.mean([v[1] for v in vals])) if vals else np.nan
            else:
                pred_source = "phi_pred_phys_corrected"
                vals = fill_stats.get((keep_n, variant), [])
                fill_mse_missing = float(np.mean([v[0] for v in vals])) if vals else np.nan
                fill_mse_all = float(np.mean([v[1] for v in vals])) if vals else np.nan

            base_row = {
                "variant": variant,
                "pred_source": pred_source,
                "mode_filter": args.mode_filter,
                "feature_mode": args.feature_mode,
                "n_files": int(len(examples)),
                "keep_n": int(keep_n),
                "dx": float(args.dx),
                "min_radius_factor": float(args.min_radius_factor),
                "max_rows": int(args.max_rows),
                "eval_fraction": float(args.eval_fraction),
                "fill_mse_missing": fill_mse_missing,
                "fill_mse_all": fill_mse_all,
            }

            try:
                ret = run_gravity(
                    examples=examples,
                    dx=float(args.dx),
                    feature_mode=str(args.feature_mode),
                    min_radius_factor=float(args.min_radius_factor),
                    max_rows=int(args.max_rows),
                    eval_fraction=float(args.eval_fraction),
                    random_state=int(args.random_state),
                    pysr_niterations=int(args.pysr_niterations),
                    pysr_population_size=int(args.pysr_population_size),
                )

                row = {
                    **base_row,
                    "status": "ok",
                    "error": None,
                    "n_rows_total": ret.get("n_rows_total", np.nan),
                    "n_rows_train": ret.get("n_rows_train", np.nan),
                    "n_rows_eval": ret.get("n_rows_eval", np.nan),
                    **flatten_algo_block(ret, "gplearn"),
                    **flatten_algo_block(ret, "deap"),
                    **flatten_algo_block(ret, "pysr"),
                }
                if "pysr_error" in ret:
                    row["pysr_error"] = ret["pysr_error"]

            except Exception as e:
                row = {
                    **base_row,
                    "status": "error",
                    "error": str(e),
                    "n_rows_total": np.nan,
                    "n_rows_train": np.nan,
                    "n_rows_eval": np.nan,
                    **flatten_algo_block({}, "gplearn"),
                    **flatten_algo_block({}, "deap"),
                    **flatten_algo_block({}, "pysr"),
                }

            results.append(row)
            save_results(results, args.out_csv)

    print(f"\nDone. Wrote {len(results)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()