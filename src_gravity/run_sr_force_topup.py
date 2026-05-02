from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from pysr import PySRRegressor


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
    vals = [4, 8, 16, 24] if text is None or str(text).strip() == "" else parse_int_list(text)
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


def estimate_accelerations_from_positions(positions_xy: np.ndarray, dt: float) -> np.ndarray:
    """
    positions_xy: (T,2,2)
    returns:      (T,2,2)
    """
    pos = np.asarray(positions_xy, dtype=np.float64)
    T = pos.shape[0]
    acc = np.zeros_like(pos, dtype=np.float64)
    if T < 3:
        return acc

    dt2 = float(dt) ** 2
    acc[1:-1] = (pos[2:] - 2.0 * pos[1:-1] + pos[:-2]) / dt2
    acc[0] = acc[1]
    acc[-1] = acc[-2]
    return acc


def build_force_regression_table(
    positions_xy: np.ndarray,
    masses: np.ndarray,
    dt: float,
    *,
    softening: float = 0.0,
    min_r: float = 1e-6,
) -> pd.DataFrame:
    """
    Build scalar regression data for the force law.

    Inputs:
      r, m1, m2
    Target:
      F_rad ~= G m1 m2 / r^2

    We estimate the radial force from finite-difference accelerations and average the
    two-body estimates from both masses to reduce noise.
    """
    pos = np.asarray(positions_xy, dtype=np.float64)
    masses = np.asarray(masses, dtype=np.float64)
    if pos.ndim != 3 or pos.shape[1:] != (2, 2):
        raise ValueError(f"Expected positions shape (T,2,2), got {pos.shape}")
    if masses.shape != (2,):
        raise ValueError(f"Expected masses shape (2,), got {masses.shape}")

    acc = estimate_accelerations_from_positions(pos, dt=float(dt))

    p1 = pos[:, 0, :]
    p2 = pos[:, 1, :]
    r12 = p2 - p1
    r = np.linalg.norm(r12, axis=-1)
    r_safe = np.maximum(r, float(min_r))

    rhat = r12 / r_safe[:, None]
    a1_rad = np.sum(acc[:, 0, :] * rhat, axis=-1)
    a2_rad = np.sum(acc[:, 1, :] * (-rhat), axis=-1)

    # Force magnitude estimated from both bodies, then averaged.
    f1 = masses[0] * a1_rad
    f2 = masses[1] * a2_rad
    f_rad = 0.5 * (f1 + f2)

    # Ignore first/last frames because accelerations there are copied boundary values.
    valid = np.arange(pos.shape[0])
    valid = valid[(valid >= 1) & (valid <= pos.shape[0] - 2)]

    df = pd.DataFrame(
        {
            "frame": valid.astype(np.int64),
            "r": r[valid].astype(np.float64),
            "m1": np.full(len(valid), float(masses[0]), dtype=np.float64),
            "m2": np.full(len(valid), float(masses[1]), dtype=np.float64),
            "target_F": f_rad[valid].astype(np.float64),
        }
    )

    # Conservative cleanup.
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df[df["r"] > float(min_r)].reset_index(drop=True)
    return df


def fit_force_sr(
    df: pd.DataFrame,
    *,
    niterations: int,
    populations: int,
    procs: int,
    random_state: int,
) -> tuple[str, float, PySRRegressor]:
    X = df[["r", "m1", "m2"]].to_numpy(dtype=np.float64)
    y = df["target_F"].to_numpy(dtype=np.float64)

    model = PySRRegressor(
        niterations=int(niterations),
        populations=int(populations),
        binary_operators=["+", "-", "*", "/"],
        unary_operators=[],
        model_selection="best",
        loss="loss(x, y) = (x - y)^2",
        maxsize=25,
        maxdepth=8,
        progress=False,
        random_state=int(random_state),
        deterministic=True,
        parallelism="serial",
    )

    model.fit(X, y)

    pred = model.predict(X)
    mse = float(np.mean((pred - y) ** 2))

    eq = model.get_best()
    expr = str(eq.equation) if hasattr(eq, "equation") else str(eq)
    return expr, mse, model

def compute_force_correlations(
    df: pd.DataFrame,
    *,
    G: float,
    softening: float,
) -> tuple[float, float]:
    r = df["r"].to_numpy(dtype=np.float64)
    f_est = df["target_F"].to_numpy(dtype=np.float64)
    m1 = df["m1"].to_numpy(dtype=np.float64)
    m2 = df["m2"].to_numpy(dtype=np.float64)
    eps = float(softening)

    # True softened Newtonian force magnitude:
    # F = G m1 m2 r / (r^2 + eps^2)^(3/2)
    f_true = float(G) * m1 * m2 * r / np.maximum(r * r + eps * eps, 1e-12) ** 1.5

    if len(f_est) < 2:
        return np.nan, np.nan

    force_corr = float(np.corrcoef(f_est, f_true)[0, 1])

    abs_est = np.clip(np.abs(f_est), 1e-12, None)
    abs_true = np.clip(np.abs(f_true), 1e-12, None)
    force_logcorr = float(np.corrcoef(np.log(abs_est), np.log(abs_true))[0, 1])

    return force_corr, force_logcorr
    
def main():
    ap = argparse.ArgumentParser(
        description=(
            "SR top-up experiment for recovering the Newtonian force law F(r). "
            "Expected NPZ keys: positions_gt, positions_pred, optionally positions_pred_corrected, masses, dt_saved."
        )
    )
    ap.add_argument("--in_dir", type=str, required=True)
    ap.add_argument("--out_csv", type=str, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keep_n_list", type=str, default="4,8,16,24")
    ap.add_argument("--niterations", type=int, default=400)
    ap.add_argument("--populations", type=int, default=12)
    ap.add_argument("--procs", type=int, default=0)
    ap.add_argument("--random_state", type=int, default=0)
    args = ap.parse_args()

    files, meta_by_npz = load_npz_list(args.in_dir)
    if int(args.limit) > 0:
        files = files[: int(args.limit)]

    results = []

    for fp in files:
        npz_name = os.path.basename(fp)
        z = np.load(fp)
        meta = meta_by_npz.get(npz_name, {})

        required = ["positions_gt", "positions_pred", "masses", "dt_saved"]
        if any(k not in z for k in required):
            print(f"[skip] {npz_name} missing required Newton keys")
            continue

        pos_gt = np.asarray(z["positions_gt"], dtype=np.float32)
        pos_pred = np.asarray(z["positions_pred"], dtype=np.float32)
        pos_pred_c = np.asarray(z["positions_pred_corrected"], dtype=np.float32) if "positions_pred_corrected" in z else None
        masses = np.asarray(z["masses"], dtype=np.float32)
        dt_saved = float(z["dt_saved"])
        real_index = int(z["real_index"]) if "real_index" in z else int(meta.get("real_index", -1))
        softening = float(z["softening"]) if "softening" in z else 0.0

        T = int(pos_gt.shape[0])
        keep_n_list = parse_keep_n_list(args.keep_n_list, T)

        for keep_n in keep_n_list:
            kept_idx = get_uniform_kept_frame_indices(T, int(keep_n))
            removed_idx = get_removed_from_kept(T, kept_idx)

            variants = [("gt_sparse", None), ("dm_topup", pos_pred)]
            if pos_pred_c is not None:
                variants.append(("physdm_topup", pos_pred_c))

            for variant_name, variant_pos in variants:
                if variant_name == "gt_sparse":
                    pos_use = pos_gt[kept_idx].copy()
                    dt_use = dt_saved * float(np.mean(np.diff(kept_idx)))
                    fill_mse_missing = np.nan
                    fill_mse_all = np.nan
                    replaced = removed_idx
                else:
                    pos_use, replaced = build_hybrid_positions(pos_gt, variant_pos, kept_idx)
                    dt_use = dt_saved
                    fill_mse_missing = seq_mse(pos_use[replaced], pos_gt[replaced]) if len(replaced) > 0 else 0.0
                    fill_mse_all = seq_mse(pos_use, pos_gt)

                try:
                    df = build_force_regression_table(
                        positions_xy=pos_use,
                        masses=masses,
                        dt=dt_use,
                        softening=softening,
                        min_r=1e-6,
                    )

                    expr, mse, _model = fit_force_sr(
                        df=df,
                        niterations=int(args.niterations),
                        populations=int(args.populations),
                        procs=int(args.procs),
                        random_state=int(args.random_state),
                    )

                    row = {
                        "npz_name": npz_name,
                        "real_index": real_index,
                        "variant": variant_name,
                        "keep_n": int(keep_n),
                        "kept_indices": json.dumps([int(i) for i in kept_idx.tolist()]),
                        "replaced_indices": json.dumps([int(i) for i in replaced.tolist()]),
                        "fill_mse_missing": fill_mse_missing,
                        "fill_mse_all": fill_mse_all,
                        "n_rows_sr": int(len(df)),
                        "status": "ok",
                        "error": None,
                        "force_expression": expr,
                        "force_mse": mse,
                    }
                    G = float(z["G"]) if "G" in z else 1.0
                    force_corr, force_logcorr = compute_force_correlations(
                        df,
                        G=G,
                        softening=softening,
                    )
                    print(f"[corr] {variant_name} keep_n={keep_n} corr={force_corr:.6f} logcorr={force_logcorr:.6f}")
                except Exception as e:
                    row = {
                        "npz_name": npz_name,
                        "real_index": real_index,
                        "variant": variant_name,
                        "keep_n": int(keep_n),
                        "kept_indices": json.dumps([int(i) for i in kept_idx.tolist()]),
                        "replaced_indices": json.dumps([int(i) for i in replaced.tolist()]),
                        "fill_mse_missing": fill_mse_missing,
                        "fill_mse_all": fill_mse_all,
                        "n_rows_sr": 0,
                        "status": "error",
                        "error": str(e),
                        "force_expression": None,
                        "force_mse": np.nan,
                    }

                results.append(row)
                save_results(results, args.out_csv)
                print(f"[{variant_name}] keep_n={keep_n} status={row['status']} mse={row['force_mse']}")

    print(f"Done. Wrote {len(results)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()