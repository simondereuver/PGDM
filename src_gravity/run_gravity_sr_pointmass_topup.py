from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from gplearn.genetic import SymbolicRegressor

from deap import algorithms, base, creator, gp, tools
import operator
import random

try:
    from pysr import PySRRegressor
    HAVE_PYSR = True
except Exception:
    HAVE_PYSR = False


# ---------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------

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


# ---------------------------------------------------------------------
# Canonicalization / parsing
# ---------------------------------------------------------------------

def canon_phi_THW(x: np.ndarray) -> np.ndarray:
    """
    Canonicalize scalar potential to shape (T, H, W).

    Accepts:
      - (T, H, W)
      - (T, 1, H, W)
      - (1, T, H, W)
      - (H, W)   -> becomes (1, H, W)
    """
    x = np.asarray(x, dtype=np.float32)

    if x.ndim == 2:
        return x[None, :, :]

    if x.ndim == 3:
        return x

    if x.ndim != 4:
        raise ValueError(f"Expected potential with ndim 2,3,4; got shape={x.shape}")

    if x.shape[1] == 1:      # (T,1,H,W)
        return x[:, 0]
    if x.shape[0] == 1:      # (1,T,H,W)
        return x[0]

    raise ValueError(f"Could not interpret potential shape {x.shape}")


def maybe_crop_phi(phi_thw: np.ndarray, h0: int, h1: int, w0: int, w1: int) -> np.ndarray:
    if h1 <= h0 or w1 <= w0:
        raise ValueError(f"Invalid crop: h=({h0},{h1}), w=({w0},{w1})")
    return phi_thw[:, h0:h1, w0:w1]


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
            out.append(k)
            seen.add(k)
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


def build_hybrid_sequence(
    phi_gt: np.ndarray,
    phi_pred: np.ndarray,
    kept_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if phi_gt.shape != phi_pred.shape:
        raise ValueError(f"Shape mismatch: gt {phi_gt.shape} vs pred {phi_pred.shape}")

    kept_idx = np.asarray(kept_idx, dtype=np.int64)
    kept_idx = np.unique(kept_idx)

    hybrid = phi_pred.copy()
    hybrid[kept_idx] = phi_gt[kept_idx]

    removed_idx = get_removed_from_kept(int(phi_gt.shape[0]), kept_idx)
    return hybrid, removed_idx


def scalar_mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2))


# ---------------------------------------------------------------------
# Point-mass row builder
# ---------------------------------------------------------------------

def _grid_world_coords(H: int, W: int, dx: float, h0: int = 0, w0: int = 0) -> tuple[np.ndarray, np.ndarray]:
    ys = (np.arange(h0, h0 + H, dtype=np.float32) * float(dx))[:, None]
    xs = (np.arange(w0, w0 + W, dtype=np.float32) * float(dx))[None, :]
    return ys, xs


def _distance_field(
    ys: np.ndarray,
    xs: np.ndarray,
    pos_xy: np.ndarray,
) -> np.ndarray:
    px = float(pos_xy[0])
    py = float(pos_xy[1])
    return np.sqrt((xs - px) ** 2 + (ys - py) ** 2).astype(np.float32)


def build_pointmass_rows_from_total_phi(
    phi_thw: np.ndarray,
    positions_gt: np.ndarray,   # (T,2,2)
    masses: np.ndarray,         # (2,)
    *,
    G: float,
    dx: float,
    min_radius_factor: float,
    h0: int = 0,
    w0: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build rows (G, m, x) -> V for the bare one-body law V = -Gm/x.

    Since current files store the TOTAL two-body potential,
    we isolate one body's contribution by subtracting the other body's
    analytic contribution from the total field:

        phi_body_i = phi_total - (-G m_j / r_j),  j != i

    This is useful for this experiment, but note it is not a fully blind
    discovery setup. For a fully blind bare-law experiment, use single-body data.
    """
    phi = np.asarray(phi_thw, dtype=np.float32)
    pos = np.asarray(positions_gt, dtype=np.float32)
    m = np.asarray(masses, dtype=np.float32).reshape(2)

    T, H, W = phi.shape
    ys, xs = _grid_world_coords(H, W, dx=float(dx), h0=int(h0), w0=int(w0))
    min_r = float(min_radius_factor) * float(dx)

    X_all = []
    y_all = []

    for t in range(T):
        for body_idx in range(2):
            other_idx = 1 - body_idx

            r_self = _distance_field(ys, xs, pos[t, body_idx])
            r_other = _distance_field(ys, xs, pos[t, other_idx])

            r_self_safe = np.maximum(r_self, 1e-6)
            r_other_safe = np.maximum(r_other, 1e-6)

            phi_other = -float(G) * float(m[other_idx]) / r_other_safe
            phi_self_est = phi[t] - phi_other

            mask = (
                np.isfinite(phi_self_est)
                & np.isfinite(r_self_safe)
                & np.isfinite(r_other_safe)
                & (r_self >= min_r)
                & (r_other >= min_r)
            )

            if not np.any(mask):
                continue

            x_body = r_self_safe[mask]
            y_body = phi_self_est[mask]

            G_col = np.full_like(x_body, float(G), dtype=np.float32)
            m_col = np.full_like(x_body, float(m[body_idx]), dtype=np.float32)

            X_body = np.column_stack([G_col, m_col, x_body]).astype(np.float32)
            y_body = y_body.astype(np.float32)

            X_all.append(X_body)
            y_all.append(y_body)

    if not X_all:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    X = np.concatenate(X_all, axis=0)
    y = np.concatenate(y_all, axis=0)
    return X, y


# ---------------------------------------------------------------------
# Model fitting: GPLearn
# ---------------------------------------------------------------------

def _pretty_gplearn_expr(expr: str) -> str:
    expr = str(expr)
    expr = expr.replace("X0", "G")
    expr = expr.replace("X1", "m")
    expr = expr.replace("X2", "x")
    return expr


def fit_gplearn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
) -> dict:
    est = SymbolicRegressor(
        population_size=3000,
        generations=30,
        function_set=("add", "sub", "mul", "div", "neg"),
        parsimony_coefficient=0.01,
        max_samples=0.8,
        random_state=0,
        verbose=0,
    )
    est.fit(X_train, y_train)
    pred = np.asarray(est.predict(X_eval), dtype=np.float64).reshape(-1)

    return {
        "mse": float(np.mean((pred - y_eval) ** 2)),
        "mae": float(np.mean(np.abs(pred - y_eval))),
        "expression": _pretty_gplearn_expr(est._program),
        "n_train": int(len(y_train)),
        "n_eval": int(len(y_eval)),
    }


# ---------------------------------------------------------------------
# Model fitting: DEAP
# ---------------------------------------------------------------------

def _safe_div(x, y):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    out = np.zeros_like(x, dtype=np.float32)
    mask = np.abs(y) > 1e-12
    out[mask] = x[mask] / y[mask]
    return out


def _safe_neg(x):
    return -np.asarray(x, dtype=np.float32)


def _ensure_deap_creator():
    if not hasattr(creator, "FitnessMinPointMass"):
        creator.create("FitnessMinPointMass", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "IndividualPointMass"):
        creator.create("IndividualPointMass", gp.PrimitiveTree, fitness=creator.FitnessMinPointMass)


def _make_pset():
    pset = gp.PrimitiveSet("MAIN", 3)
    pset.renameArguments(ARG0="G")
    pset.renameArguments(ARG1="m")
    pset.renameArguments(ARG2="x")

    pset.addPrimitive(operator.add, 2)
    pset.addPrimitive(operator.sub, 2)
    pset.addPrimitive(operator.mul, 2)
    pset.addPrimitive(_safe_div, 2)
    pset.addPrimitive(_safe_neg, 1)
    return pset


def _pretty_deap_expr(expr: str) -> str:
    expr = str(expr)
    expr = expr.replace("ARG0", "G")
    expr = expr.replace("ARG1", "m")
    expr = expr.replace("ARG2", "x")
    return expr


def fit_deap(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    population_size: int = 1200,
    generations: int = 30,
) -> dict:
    _ensure_deap_creator()
    pset = _make_pset()

    random.seed(0)
    np.random.seed(0)

    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
    toolbox.register("individual", tools.initIterate, creator.IndividualPointMass, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("compile", gp.compile, pset=pset)

    def eval_individual(individual):
        fn = toolbox.compile(expr=individual)
        try:
            pred = fn(X_train[:, 0], X_train[:, 1], X_train[:, 2])
            if np.isscalar(pred):
                pred = np.full_like(y_train, float(pred), dtype=np.float32)
            else:
                pred = np.asarray(pred, dtype=np.float32).reshape(-1)

            if pred.shape != y_train.shape or not np.isfinite(pred).all():
                return (1e12,)

            mse = float(np.mean((pred - y_train) ** 2))
            penalty = 1e-6 * len(individual)
            return (mse + penalty,)
        except Exception:
            return (1e12,)

    toolbox.register("evaluate", eval_individual)
    toolbox.register("select", tools.selTournament, tournsize=5)
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)

    toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=8))
    toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=8))

    pop = toolbox.population(n=population_size)
    hof = tools.HallOfFame(1)

    algorithms.eaSimple(
        population=pop,
        toolbox=toolbox,
        cxpb=0.5,
        mutpb=0.3,
        ngen=generations,
        halloffame=hof,
        verbose=False,
    )

    best = hof[0]
    fn_best = toolbox.compile(expr=best)

    pred = fn_best(X_eval[:, 0], X_eval[:, 1], X_eval[:, 2])
    if np.isscalar(pred):
        pred = np.full_like(y_eval, float(pred), dtype=np.float32)
    else:
        pred = np.asarray(pred, dtype=np.float32).reshape(-1)

    return {
        "mse": float(np.mean((pred - y_eval) ** 2)),
        "mae": float(np.mean(np.abs(pred - y_eval))),
        "expression": _pretty_deap_expr(best),
        "n_train": int(len(y_train)),
        "n_eval": int(len(y_eval)),
    }


# ---------------------------------------------------------------------
# Model fitting: PySR
# ---------------------------------------------------------------------

def _replace_vars(expr: str) -> str:
    expr = str(expr)
    expr = expr.replace("x0", "G").replace("X0", "G")
    expr = expr.replace("x1", "m").replace("X1", "m")
    expr = expr.replace("x2", "x").replace("X2", "x")
    return expr


def fit_pysr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    niterations: int = 100,
    population_size: int = 50,
) -> dict:
    if not HAVE_PYSR:
        raise RuntimeError("PySR is not installed in this environment.")

    model = PySRRegressor(
        niterations=int(niterations),
        populations=8,
        population_size=int(population_size),
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["neg"],
        model_selection="best",
        verbosity=0,
        random_state=0,
        deterministic=True,
        parallelism="serial",
        variable_names=["G", "m", "x"],
    )

    model.fit(X_train, y_train)
    pred = np.asarray(model.predict(X_eval), dtype=np.float64).reshape(-1)

    try:
        expr = _replace_vars(str(model.sympy()))
    except Exception:
        try:
            best = model.get_best()
            expr = _replace_vars(best["equation"] if isinstance(best, dict) else str(best))
        except Exception:
            expr = "<unavailable>"

    return {
        "mse": float(np.mean((pred - y_eval) ** 2)),
        "mae": float(np.mean(np.abs(pred - y_eval))),
        "expression": expr,
        "n_train": int(len(y_train)),
        "n_eval": int(len(y_eval)),
    }


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description=(
            "Point-mass SR top-up experiment for the bare one-body law V = -Gm/x. "
            "This uses current two-body total potential files and isolates one body's contribution "
            "by subtracting the other body's analytic contribution."
        )
    )
    ap.add_argument("--in_dir", type=str, required=True)
    ap.add_argument("--out_csv", type=str, required=True)

    ap.add_argument("--G", type=float, default=1.0)
    ap.add_argument("--mode_filter", type=str, default="gen", choices=["gen", "recon", "all"])
    ap.add_argument("--limit", type=int, default=0, help="0 = all files")
    ap.add_argument("--keep_n_list", type=str, default="2,4,8,16")
    ap.add_argument("--min_radius_factor", type=float, default=2.0)
    ap.add_argument("--max_rows", type=int, default=65536)
    ap.add_argument("--eval_fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)

    # Optional spatial crop, same idea as HC
    ap.add_argument("--h0", type=int, default=-1)
    ap.add_argument("--h1", type=int, default=-1)
    ap.add_argument("--w0", type=int, default=-1)
    ap.add_argument("--w1", type=int, default=-1)

    args = ap.parse_args()

    rng = np.random.default_rng(int(args.seed))

    files, meta_by_npz = load_npz_list(args.in_dir)
    if int(args.limit) > 0:
        files = files[: int(args.limit)]
    if not files:
        raise RuntimeError(f"No .npz files found in {args.in_dir}")

    grouped: dict[tuple[str, int], dict] = {}
    results: list[dict] = []

    n_files_used = 0
    for fp in files:
        npz_name = os.path.basename(fp)
        meta = meta_by_npz.get(npz_name, {})
        file_mode = str(meta.get("mode", "")).strip().lower()

        if args.mode_filter != "all" and file_mode != args.mode_filter:
            continue

        z = np.load(fp)

        if "phi_gt_phys" not in z or "phi_pred_phys" not in z or "phi_pred_phys_corrected" not in z:
            print(f"[skip] {npz_name} missing required phi arrays")
            continue
        if "positions_gt" not in z or "masses" not in z:
            print(f"[skip] {npz_name} missing positions_gt or masses")
            continue

        phi_gt_base = canon_phi_THW(z["phi_gt_phys"].astype(np.float32))
        phi_dm_base = canon_phi_THW(z["phi_pred_phys"].astype(np.float32))
        phi_physdm_base = canon_phi_THW(z["phi_pred_phys_corrected"].astype(np.float32))

        if phi_gt_base.shape != phi_dm_base.shape or phi_gt_base.shape != phi_physdm_base.shape:
            print(f"[skip] {npz_name} shape mismatch")
            continue

        positions_gt_base = np.asarray(z["positions_gt"], dtype=np.float32)  # (T,2,2)
        masses = np.asarray(z["masses"], dtype=np.float32).reshape(2)

        if args.h0 >= 0 and args.h1 > args.h0 and args.w0 >= 0 and args.w1 > args.w0:
            phi_gt = maybe_crop_phi(phi_gt_base, args.h0, args.h1, args.w0, args.w1)
            phi_dm = maybe_crop_phi(phi_dm_base, args.h0, args.h1, args.w0, args.w1)
            phi_physdm = maybe_crop_phi(phi_physdm_base, args.h0, args.h1, args.w0, args.w1)
            h0_eff, w0_eff = int(args.h0), int(args.w0)
        else:
            phi_gt = phi_gt_base.copy()
            phi_dm = phi_dm_base.copy()
            phi_physdm = phi_physdm_base.copy()
            h0_eff, w0_eff = 0, 0

        T = int(phi_gt.shape[0])
        keep_n_list = parse_keep_n_list(args.keep_n_list, T)

        for keep_n in keep_n_list:
            kept_idx = get_uniform_kept_frame_indices(T, int(keep_n))
            removed_idx = get_removed_from_kept(T, kept_idx)

            # ---------------------------------------------------------
            # gt_sparse
            # ---------------------------------------------------------
            phi_sparse = phi_gt[kept_idx].copy()
            pos_sparse = positions_gt_base[kept_idx].copy()

            X_gt, y_gt = build_pointmass_rows_from_total_phi(
                phi_sparse,
                pos_sparse,
                masses,
                G=float(args.G),
                dx=1.0,
                min_radius_factor=float(args.min_radius_factor),
                h0=h0_eff,
                w0=w0_eff,
            )

            key = ("gt_sparse", int(keep_n))
            grouped.setdefault(key, {
                "X": [],
                "y": [],
                "fill_mse_missing": [],
                "fill_mse_all": [],
                "pred_source": "none",
            })
            if len(y_gt) > 0:
                grouped[key]["X"].append(X_gt)
                grouped[key]["y"].append(y_gt)

            # ---------------------------------------------------------
            # dm_topup
            # ---------------------------------------------------------
            phi_dm_hybrid, dm_removed = build_hybrid_sequence(phi_gt=phi_gt, phi_pred=phi_dm, kept_idx=kept_idx)
            dm_fill_mse_missing = scalar_mse(phi_dm_hybrid[dm_removed], phi_gt[dm_removed]) if len(dm_removed) > 0 else 0.0
            dm_fill_mse_all = scalar_mse(phi_dm_hybrid, phi_gt)

            X_dm, y_dm = build_pointmass_rows_from_total_phi(
                phi_dm_hybrid,
                positions_gt_base,
                masses,
                G=float(args.G),
                dx=1.0,
                min_radius_factor=float(args.min_radius_factor),
                h0=h0_eff,
                w0=w0_eff,
            )

            key = ("dm_topup", int(keep_n))
            grouped.setdefault(key, {
                "X": [],
                "y": [],
                "fill_mse_missing": [],
                "fill_mse_all": [],
                "pred_source": "phi_pred_phys",
            })
            if len(y_dm) > 0:
                grouped[key]["X"].append(X_dm)
                grouped[key]["y"].append(y_dm)
                grouped[key]["fill_mse_missing"].append(dm_fill_mse_missing)
                grouped[key]["fill_mse_all"].append(dm_fill_mse_all)

            # ---------------------------------------------------------
            # physdm_topup
            # ---------------------------------------------------------
            phi_phys_hybrid, phys_removed = build_hybrid_sequence(phi_gt=phi_gt, phi_pred=phi_physdm, kept_idx=kept_idx)
            phys_fill_mse_missing = scalar_mse(phi_phys_hybrid[phys_removed], phi_gt[phys_removed]) if len(phys_removed) > 0 else 0.0
            phys_fill_mse_all = scalar_mse(phi_phys_hybrid, phi_gt)

            X_phys, y_phys = build_pointmass_rows_from_total_phi(
                phi_phys_hybrid,
                positions_gt_base,
                masses,
                G=float(args.G),
                dx=1.0,
                min_radius_factor=float(args.min_radius_factor),
                h0=h0_eff,
                w0=w0_eff,
            )

            key = ("physdm_topup", int(keep_n))
            grouped.setdefault(key, {
                "X": [],
                "y": [],
                "fill_mse_missing": [],
                "fill_mse_all": [],
                "pred_source": "phi_pred_phys_corrected",
            })
            if len(y_phys) > 0:
                grouped[key]["X"].append(X_phys)
                grouped[key]["y"].append(y_phys)
                grouped[key]["fill_mse_missing"].append(phys_fill_mse_missing)
                grouped[key]["fill_mse_all"].append(phys_fill_mse_all)

        n_files_used += 1
        print(f"[processed] {npz_name}")

    if n_files_used == 0:
        raise RuntimeError("No files matched the requested mode_filter.")

    for (variant, keep_n), pack in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        row = {
            "variant": variant,
            "pred_source": pack["pred_source"],
            "mode_filter": args.mode_filter,
            "feature_mode": "G_m_x",
            "n_files": n_files_used,
            "keep_n": int(keep_n),
            "dx": 1.0,
            "min_radius_factor": float(args.min_radius_factor),
            "max_rows": int(args.max_rows),
            "eval_fraction": float(args.eval_fraction),
            "fill_mse_missing": (
                float(np.mean(pack["fill_mse_missing"])) if len(pack["fill_mse_missing"]) > 0 else np.nan
            ),
            "fill_mse_all": (
                float(np.mean(pack["fill_mse_all"])) if len(pack["fill_mse_all"]) > 0 else np.nan
            ),
        }

        try:
            if len(pack["y"]) == 0:
                raise RuntimeError("No usable rows collected.")

            X = np.concatenate(pack["X"], axis=0)
            y = np.concatenate(pack["y"], axis=0)

            # Global downsample for consistency
            if len(y) > int(args.max_rows):
                idx = rng.choice(len(y), size=int(args.max_rows), replace=False)
                X = X[idx]
                y = y[idx]

            n_total = len(y)
            n_eval = max(1, int(round(float(args.eval_fraction) * n_total)))
            n_train = n_total - n_eval
            if n_train < 1:
                raise RuntimeError("Not enough rows after split.")

            perm = rng.permutation(n_total)
            tr = perm[:n_train]
            ev = perm[n_train:]

            X_train, y_train = X[tr], y[tr]
            X_eval, y_eval = X[ev], y[ev]

            gpl = fit_gplearn(X_train, y_train, X_eval, y_eval)
            dep = fit_deap(X_train, y_train, X_eval, y_eval)

            try:
                pysr = fit_pysr(X_train, y_train, X_eval, y_eval)
            except Exception as e:
                pysr = {
                    "mse": np.nan,
                    "mae": np.nan,
                    "expression": f"<PySR failed: {e}>",
                    "n_train": int(len(y_train)),
                    "n_eval": int(len(y_eval)),
                }

            row.update({
                "status": "ok",
                "error": None,
                "n_rows_total": int(n_total),
                "n_rows_train": int(len(y_train)),
                "n_rows_eval": int(len(y_eval)),

                "gplearn_mse": gpl["mse"],
                "gplearn_mae": gpl["mae"],
                "gplearn_expression": gpl["expression"],
                "gplearn_n_train": gpl["n_train"],
                "gplearn_n_eval": gpl["n_eval"],

                "deap_mse": dep["mse"],
                "deap_mae": dep["mae"],
                "deap_expression": dep["expression"],
                "deap_n_train": dep["n_train"],
                "deap_n_eval": dep["n_eval"],

                "pysr_mse": pysr["mse"],
                "pysr_mae": pysr["mae"],
                "pysr_expression": pysr["expression"],
                "pysr_n_train": pysr["n_train"],
                "pysr_n_eval": pysr["n_eval"],
            })

        except Exception as e:
            row.update({
                "status": "error",
                "error": str(e),
                "n_rows_total": 0,
                "n_rows_train": 0,
                "n_rows_eval": 0,

                "gplearn_mse": np.nan,
                "gplearn_mae": np.nan,
                "gplearn_expression": None,
                "gplearn_n_train": np.nan,
                "gplearn_n_eval": np.nan,

                "deap_mse": np.nan,
                "deap_mae": np.nan,
                "deap_expression": None,
                "deap_n_train": np.nan,
                "deap_n_eval": np.nan,

                "pysr_mse": np.nan,
                "pysr_mae": np.nan,
                "pysr_expression": None,
                "pysr_n_train": np.nan,
                "pysr_n_eval": np.nan,
            })

        results.append(row)
        save_results(results, args.out_csv)
        print(f"[done] variant={variant} keep_n={keep_n}")

    print(f"\nWrote {len(results)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()