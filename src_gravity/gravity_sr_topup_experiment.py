import argparse
import contextlib
import io
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.run_gravity_newton import run_gravity_newton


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
    vals = [2, 4, 8, 16] if text is None or str(text).strip() == "" else parse_int_list(text)
    out: list[int] = []
    seen = set()
    for k in vals:
        if k < 3:
            raise ValueError(f"keep_n must be >= 3 for second derivatives, got {k}")
        if k > total_t:
            raise ValueError(f"keep_n={k} exceeds total timesteps T={total_t}")
        if k not in seen:
            out.append(k)
            seen.add(k)
    return out


def get_uniform_kept_frame_indices(total_t: int, n_keep: int) -> np.ndarray:
    raw = np.linspace(0, total_t - 1, num=n_keep)
    idx = np.round(raw).astype(np.int64)
    idx[0] = 0
    idx[-1] = total_t - 1
    idx = np.clip(idx, 0, total_t - 1)

    used = set()
    out = []
    for i in idx.tolist():
        if i not in used:
            out.append(i)
            used.add(i)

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


def build_hybrid_positions(
    pos_gt: np.ndarray,
    pos_pred: np.ndarray,
    kept_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if pos_gt.shape != pos_pred.shape:
        raise ValueError(f"Shape mismatch: gt {pos_gt.shape} vs pred {pos_pred.shape}")

    hybrid = pos_pred.copy()
    hybrid[kept_idx] = pos_gt[kept_idx]
    removed = get_removed_from_kept(pos_gt.shape[0], kept_idx)
    return hybrid, removed


def seq_mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2))


def run_newton_maybe_quiet(*, quiet: bool, **kwargs):
    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            return run_gravity_newton(**kwargs)
    return run_gravity_newton(**kwargs)


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Newton-law SR top-up experiment on positions. "
            "Expected NPZ keys: positions_gt, positions_pred, optionally positions_pred_corrected, masses, dt_saved."
        )
    )
    ap.add_argument("--in_dir", type=str, required=True)
    ap.add_argument("--out_csv", type=str, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keep_n_list", type=str, default="4,8,16,24")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    files, meta_by_npz = load_npz_list(args.in_dir)
    if int(args.limit) > 0:
        files = files[: int(args.limit)]

    results = []

    for fp in files:
        npz_name = os.path.basename(fp)
        z = np.load(fp)
        meta = meta_by_npz.get(npz_name, {})

        if "positions_gt" not in z or "positions_pred" not in z or "masses" not in z or "dt_saved" not in z:
            print(f"[skip] {npz_name} missing required Newton keys")
            continue

        pos_gt = np.asarray(z["positions_gt"], dtype=np.float32)
        pos_pred = np.asarray(z["positions_pred"], dtype=np.float32)
        pos_pred_c = np.asarray(z["positions_pred_corrected"], dtype=np.float32) if "positions_pred_corrected" in z else None
        masses = np.asarray(z["masses"], dtype=np.float32)
        dt_saved = float(z["dt_saved"])
        real_index = int(z["real_index"]) if "real_index" in z else int(meta.get("real_index", -1))

        T = int(pos_gt.shape[0])
        keep_n_list = parse_keep_n_list(args.keep_n_list, T)

        for keep_n in keep_n_list:
            kept_idx = get_uniform_kept_frame_indices(T, int(keep_n))
            removed_idx = get_removed_from_kept(T, kept_idx)

            # GT sparse
            sparse_pos = pos_gt[kept_idx].copy()
            try:
                ret = run_newton_maybe_quiet(
                    quiet=bool(args.quiet),
                    args=None,
                    positions_data=sparse_pos,
                    masses=masses,
                    dt=dt_saved * float(np.mean(np.diff(kept_idx))),
                )
                row = {
                    "npz_name": npz_name,
                    "real_index": real_index,
                    "variant": "gt_sparse",
                    "keep_n": int(keep_n),
                    "kept_indices": json.dumps([int(i) for i in kept_idx.tolist()]),
                    "replaced_indices": json.dumps([int(i) for i in removed_idx.tolist()]),
                    "fill_mse_missing": np.nan,
                    "fill_mse_all": np.nan,
                    "status": "ok",
                    "error": None,
                    "pysr_ax_expression": ret["vector"]["ax_expression"],
                    "pysr_ay_expression": ret["vector"]["ay_expression"],
                    "pysr_force_expression": ret["force"]["force_expression"],
                    "pysr_a_mse": ret["vector"]["a_mse"],
                    "pysr_force_mse": ret["force"]["force_mse"],
                }
            except Exception as e:
                row = {
                    "npz_name": npz_name,
                    "real_index": real_index,
                    "variant": "gt_sparse",
                    "keep_n": int(keep_n),
                    "kept_indices": json.dumps([int(i) for i in kept_idx.tolist()]),
                    "replaced_indices": json.dumps([int(i) for i in removed_idx.tolist()]),
                    "fill_mse_missing": np.nan,
                    "fill_mse_all": np.nan,
                    "status": "error",
                    "error": str(e),
                    "pysr_ax_expression": None,
                    "pysr_ay_expression": None,
                    "pysr_force_expression": None,
                    "pysr_a_mse": np.nan,
                    "pysr_force_mse": np.nan,
                }
            results.append(row)
            save_results(results, args.out_csv)

            # DM top-up
            hybrid_pos, removed = build_hybrid_positions(pos_gt, pos_pred, kept_idx)
            try:
                ret = run_newton_maybe_quiet(
                    quiet=bool(args.quiet),
                    args=None,
                    positions_data=hybrid_pos,
                    masses=masses,
                    dt=dt_saved,
                )
                row = {
                    "npz_name": npz_name,
                    "real_index": real_index,
                    "variant": "dm_topup",
                    "keep_n": int(keep_n),
                    "kept_indices": json.dumps([int(i) for i in kept_idx.tolist()]),
                    "replaced_indices": json.dumps([int(i) for i in removed.tolist()]),
                    "fill_mse_missing": seq_mse(hybrid_pos[removed], pos_gt[removed]) if len(removed) > 0 else 0.0,
                    "fill_mse_all": seq_mse(hybrid_pos, pos_gt),
                    "status": "ok",
                    "error": None,
                    "pysr_ax_expression": ret["vector"]["ax_expression"],
                    "pysr_ay_expression": ret["vector"]["ay_expression"],
                    "pysr_force_expression": ret["force"]["force_expression"],
                    "pysr_a_mse": ret["vector"]["a_mse"],
                    "pysr_force_mse": ret["force"]["force_mse"],
                }
            except Exception as e:
                row = {
                    "npz_name": npz_name,
                    "real_index": real_index,
                    "variant": "dm_topup",
                    "keep_n": int(keep_n),
                    "kept_indices": json.dumps([int(i) for i in kept_idx.tolist()]),
                    "replaced_indices": json.dumps([int(i) for i in removed.tolist()]),
                    "fill_mse_missing": seq_mse(hybrid_pos[removed], pos_gt[removed]) if len(removed) > 0 else 0.0,
                    "fill_mse_all": seq_mse(hybrid_pos, pos_gt),
                    "status": "error",
                    "error": str(e),
                    "pysr_ax_expression": None,
                    "pysr_ay_expression": None,
                    "pysr_force_expression": None,
                    "pysr_a_mse": np.nan,
                    "pysr_force_mse": np.nan,
                }
            results.append(row)
            save_results(results, args.out_csv)

            # corrected top-up, if available
            if pos_pred_c is not None:
                hybrid_pos_c, removed_c = build_hybrid_positions(pos_gt, pos_pred_c, kept_idx)
                try:
                    ret = run_newton_maybe_quiet(
                        quiet=bool(args.quiet),
                        args=None,
                        positions_data=hybrid_pos_c,
                        masses=masses,
                        dt=dt_saved,
                    )
                    row = {
                        "npz_name": npz_name,
                        "real_index": real_index,
                        "variant": "physdm_topup",
                        "keep_n": int(keep_n),
                        "kept_indices": json.dumps([int(i) for i in kept_idx.tolist()]),
                        "replaced_indices": json.dumps([int(i) for i in removed_c.tolist()]),
                        "fill_mse_missing": seq_mse(hybrid_pos_c[removed_c], pos_gt[removed_c]) if len(removed_c) > 0 else 0.0,
                        "fill_mse_all": seq_mse(hybrid_pos_c, pos_gt),
                        "status": "ok",
                        "error": None,
                        "pysr_ax_expression": ret["vector"]["ax_expression"],
                        "pysr_ay_expression": ret["vector"]["ay_expression"],
                        "pysr_force_expression": ret["force"]["force_expression"],
                        "pysr_a_mse": ret["vector"]["a_mse"],
                        "pysr_force_mse": ret["force"]["force_mse"],
                    }
                except Exception as e:
                    row = {
                        "npz_name": npz_name,
                        "real_index": real_index,
                        "variant": "physdm_topup",
                        "keep_n": int(keep_n),
                        "kept_indices": json.dumps([int(i) for i in kept_idx.tolist()]),
                        "replaced_indices": json.dumps([int(i) for i in removed_c.tolist()]),
                        "fill_mse_missing": seq_mse(hybrid_pos_c[removed_c], pos_gt[removed_c]) if len(removed_c) > 0 else 0.0,
                        "fill_mse_all": seq_mse(hybrid_pos_c, pos_gt),
                        "status": "error",
                        "error": str(e),
                        "pysr_ax_expression": None,
                        "pysr_ay_expression": None,
                        "pysr_force_expression": None,
                        "pysr_a_mse": np.nan,
                        "pysr_force_mse": np.nan,
                    }
                results.append(row)
                save_results(results, args.out_csv)

    print(f"\nDone. Wrote {len(results)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()