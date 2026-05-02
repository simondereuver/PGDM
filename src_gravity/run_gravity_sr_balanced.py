from __future__ import annotations

import argparse
import json
import math
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from gplearn.genetic import SymbolicRegressor
from deap import algorithms, base, creator, gp, tools

try:
    from pysr import PySRRegressor
    _HAS_PYSR = True
except Exception:
    PySRRegressor = None
    _HAS_PYSR = False


# ============================================================
# IO helpers
# ============================================================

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


def infer_mode(npz_name: str, meta: dict) -> str:
    mode = str(meta.get("mode", "")).strip().lower()
    if mode in {"gen", "recon"}:
        return mode
    if npz_name.startswith("gen_"):
        return "gen"
    if npz_name.startswith("recon_"):
        return "recon"
    return "unknown"


# ============================================================
# Array helpers
# ============================================================

def canon_phi_thw(x: np.ndarray) -> np.ndarray:
    """
    Canonicalize potential to shape (T, H, W).

    Accepts:
      - (T, H, W)
      - (T, 1, H, W)
      - (1, T, H, W)
      - (B, T, 1, H, W) -> uses batch 0
    """
    x = np.asarray(x, dtype=np.float32)

    if x.ndim == 5:
        x = x[0]

    if x.ndim == 3:
        return x

    if x.ndim == 4:
        if x.shape[1] == 1:
            return x[:, 0]
        if x.shape[0] == 1:
            return x[0]
        raise ValueError(f"Could not interpret phi shape {x.shape}")

    raise ValueError(f"Could not interpret phi shape {x.shape}")


def maybe_crop_phi(phi_thw: np.ndarray, h0: int, h1: int, w0: int, w1: int) -> np.ndarray:
    if h1 <= h0 or w1 <= w0:
        raise ValueError(f"Invalid crop h=({h0},{h1}) w=({w0},{w1})")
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
    vals = parse_int_list(text) if text else [2, 4, 8, 16]
    if not vals:
        raise ValueError("No valid keep_n values were parsed.")

    out: list[int] = []
    seen = set()
    for k in vals:
        if k < 2:
            raise ValueError(f"keep_n must be >= 2, got {k}")
        if k > total_t:
            raise ValueError(f"keep_n={k} exceeds total_t={total_t}")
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


def pick_uniform_subset(indices: np.ndarray, n_pick: int) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) <= n_pick:
        return indices.copy()
    raw = np.linspace(0, len(indices) - 1, num=n_pick)
    chosen = np.round(raw).astype(np.int64)
    return indices[chosen]


def phi_mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2))


# ============================================================
# Gravity row builder
# ============================================================

def build_inv_r_rows(
    *,
    phi_thw: np.ndarray,
    positions_gt: np.ndarray,   # (T,2,2)
    masses: np.ndarray,         # (2,)
    dx: float,
    frame_indices: np.ndarray,
    h0: int,
    h1: int,
    w0: int,
    w1: int,
    min_radius_factor: float,
    rows_per_frame: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Features:
      X[:,0] = 1/r1
      X[:,1] = 1/r2
      X[:,2] = m1
      X[:,3] = m2

    Target:
      y = phi
    """
    phi_crop = maybe_crop_phi(phi_thw, h0, h1, w0, w1)
    T, Hc, Wc = phi_crop.shape

    if positions_gt.shape[0] != T:
        raise ValueError(f"positions_gt shape {positions_gt.shape} incompatible with T={T}")

    m1 = float(masses[0])
    m2 = float(masses[1])
    min_r = float(min_radius_factor) * float(dx)

    ys, xs = np.meshgrid(
        (np.arange(h0, h1, dtype=np.float32) * float(dx)),
        (np.arange(w0, w1, dtype=np.float32) * float(dx)),
        indexing="ij",
    )

    X_all: list[np.ndarray] = []
    y_all: list[np.ndarray] = []

    for t in np.asarray(frame_indices, dtype=np.int64):
        phi_t = np.asarray(phi_crop[t], dtype=np.float32)
        p1 = np.asarray(positions_gt[t, 0], dtype=np.float32)
        p2 = np.asarray(positions_gt[t, 1], dtype=np.float32)

        r1 = np.sqrt((xs - p1[0]) ** 2 + (ys - p1[1]) ** 2).astype(np.float32)
        r2 = np.sqrt((xs - p2[0]) ** 2 + (ys - p2[1]) ** 2).astype(np.float32)

        mask = (
            np.isfinite(phi_t)
            & np.isfinite(r1)
            & np.isfinite(r2)
            & (r1 >= min_r)
            & (r2 >= min_r)
        )

        if not np.any(mask):
            continue

        inv_r1 = 1.0 / np.maximum(r1[mask], 1e-12)
        inv_r2 = 1.0 / np.maximum(r2[mask], 1e-12)
        y = phi_t[mask].astype(np.float32)

        X = np.column_stack([
            inv_r1.astype(np.float32),
            inv_r2.astype(np.float32),
            np.full_like(inv_r1, m1, dtype=np.float32),
            np.full_like(inv_r2, m2, dtype=np.float32),
        ]).astype(np.float32)

        n = X.shape[0]
        k = min(int(rows_per_frame), n)
        if k < n:
            sel = rng.choice(n, size=k, replace=False)
            X = X[sel]
            y = y[sel]

        X_all.append(X)
        y_all.append(y)

    if not X_all:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    return np.concatenate(X_all, axis=0), np.concatenate(y_all, axis=0)


# ============================================================
# Scalar SR models
# ============================================================

_VAR_NAMES = ["(1/r1)", "(1/r2)", "m1", "m2"]


# ---------------- GPLearn ----------------

def _pretty_gplearn_expr(expr: str) -> str:
    expr = str(expr)
    expr = expr.replace("X0", "(1/r1)")
    expr = expr.replace("X1", "(1/r2)")
    expr = expr.replace("X2", "m1")
    expr = expr.replace("X3", "m2")
    return expr


def fit_gplearn_scalar(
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

    mse = float(np.mean((pred - y_eval) ** 2))
    mae = float(np.mean(np.abs(pred - y_eval)))
    return {
        "mse": mse,
        "mae": mae,
        "expression": _pretty_gplearn_expr(est._program),
        "n_train": int(len(y_train)),
        "n_eval": int(len(y_eval)),
    }


# ---------------- DEAP ----------------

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
    if not hasattr(creator, "FitnessMinGravity"):
        creator.create("FitnessMinGravity", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "IndividualGravity"):
        creator.create("IndividualGravity", gp.PrimitiveTree, fitness=creator.FitnessMinGravity)


def _make_gravity_pset():
    pset = gp.PrimitiveSet("MAIN", 4)
    pset.renameArguments(ARG0="f3")  # 1/r1
    pset.renameArguments(ARG1="f4")  # 1/r2
    pset.renameArguments(ARG2="m1")
    pset.renameArguments(ARG3="m2")

    import operator
    pset.addPrimitive(operator.add, 2)
    pset.addPrimitive(operator.sub, 2)
    pset.addPrimitive(operator.mul, 2)
    pset.addPrimitive(_safe_div, 2)
    pset.addPrimitive(_safe_neg, 1)
    return pset


def _pretty_deap_expr(expr: str) -> str:
    expr = str(expr)
    expr = expr.replace("ARG0", "(1/r1)")
    expr = expr.replace("ARG1", "(1/r2)")
    expr = expr.replace("ARG2", "m1")
    expr = expr.replace("ARG3", "m2")
    expr = expr.replace("f3", "(1/r1)")
    expr = expr.replace("f4", "(1/r2)")
    return expr


def fit_deap_scalar(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    population_size: int = 1200,
    generations: int = 30,
) -> dict:
    import operator

    _ensure_deap_creator()
    pset = _make_gravity_pset()

    random.seed(0)
    np.random.seed(0)

    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
    toolbox.register("individual", tools.initIterate, creator.IndividualGravity, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("compile", gp.compile, pset=pset)

    def eval_individual(individual):
        func = toolbox.compile(expr=individual)
        try:
            pred = func(X_train[:, 0], X_train[:, 1], X_train[:, 2], X_train[:, 3])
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

    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("min", np.min)
    stats.register("mean", np.mean)

    algorithms.eaSimple(
        population=pop,
        toolbox=toolbox,
        cxpb=0.5,
        mutpb=0.3,
        ngen=generations,
        stats=stats,
        halloffame=hof,
        verbose=False,
    )

    best = hof[0]
    fn = toolbox.compile(expr=best)
    pred = fn(X_eval[:, 0], X_eval[:, 1], X_eval[:, 2], X_eval[:, 3])
    if np.isscalar(pred):
        pred = np.full_like(y_eval, float(pred), dtype=np.float32)
    else:
        pred = np.asarray(pred, dtype=np.float32).reshape(-1)

    mse = float(np.mean((pred - y_eval) ** 2))
    mae = float(np.mean(np.abs(pred - y_eval)))
    return {
        "mse": mse,
        "mae": mae,
        "expression": _pretty_deap_expr(best),
        "n_train": int(len(y_train)),
        "n_eval": int(len(y_eval)),
    }


# ---------------- PySR ----------------

def _pretty_pysr_expr(expr: str) -> str:
    expr = str(expr)
    expr = expr.replace("inv_r1", "(1/r1)")
    expr = expr.replace("inv_r2", "(1/r2)")
    return expr


def fit_pysr_scalar(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    niterations: int = 100,
    population_size: int = 50,
) -> dict:
    if not _HAS_PYSR:
        raise RuntimeError("PySR is not available in this environment.")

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
        variable_names=["inv_r1", "inv_r2", "m1", "m2"],
    )

    model.fit(X_train, y_train)
    pred = np.asarray(model.predict(X_eval), dtype=np.float64).reshape(-1)

    mse = float(np.mean((pred - y_eval) ** 2))
    mae = float(np.mean(np.abs(pred - y_eval)))

    try:
        expr = model.sympy()
    except Exception:
        expr = "<unavailable>"

    return {
        "mse": mse,
        "mae": mae,
        "expression": _pretty_pysr_expr(expr),
        "n_train": int(len(y_train)),
        "n_eval": int(len(y_eval)),
    }


# ============================================================
# Main experiment
# ============================================================

def fit_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
) -> dict:
    out = {}

    try:
        gpl = fit_gplearn_scalar(X_train, y_train, X_eval, y_eval)
    except Exception as e:
        gpl = {"mse": np.nan, "mae": np.nan, "expression": None, "n_train": len(y_train), "n_eval": len(y_eval)}
        out["gplearn_error"] = str(e)
    out["gplearn_mse"] = gpl["mse"]
    out["gplearn_mae"] = gpl["mae"]
    out["gplearn_expression"] = gpl["expression"]
    out["gplearn_n_train"] = gpl["n_train"]
    out["gplearn_n_eval"] = gpl["n_eval"]

    try:
        deap = fit_deap_scalar(X_train, y_train, X_eval, y_eval)
    except Exception as e:
        deap = {"mse": np.nan, "mae": np.nan, "expression": None, "n_train": len(y_train), "n_eval": len(y_eval)}
        out["deap_error"] = str(e)
    out["deap_mse"] = deap["mse"]
    out["deap_mae"] = deap["mae"]
    out["deap_expression"] = deap["expression"]
    out["deap_n_train"] = deap["n_train"]
    out["deap_n_eval"] = deap["n_eval"]

    try:
        pysr = fit_pysr_scalar(X_train, y_train, X_eval, y_eval)
    except Exception as e:
        pysr = {"mse": np.nan, "mae": np.nan, "expression": None, "n_train": len(y_train), "n_eval": len(y_eval)}
        out["pysr_error"] = str(e)
    out["pysr_mse"] = pysr["mse"]
    out["pysr_mae"] = pysr["mae"]
    out["pysr_expression"] = pysr["expression"]
    out["pysr_n_train"] = pysr["n_train"]
    out["pysr_n_eval"] = pysr["n_eval"]

    return out


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Balanced gravity SR top-up experiment. "
            "GT rows are made spatially sparse, and DM rows are capped so they cannot overwhelm GT."
        )
    )
    ap.add_argument("--in_dir", type=str, required=True)
    ap.add_argument("--out_csv", type=str, required=True)
    ap.add_argument("--mode_filter", type=str, default="gen", choices=["gen", "recon", "all"])
    ap.add_argument("--limit", type=int, default=0, help="0 = all files after filtering")

    ap.add_argument("--keep_n_list", type=str, default="2,4,8,16")
    ap.add_argument("--feature_mode", type=str, default="inv_r", choices=["inv_r"])
    ap.add_argument("--dx", type=float, default=1.0)
    ap.add_argument("--min_radius_factor", type=float, default=2.0)

    ap.add_argument("--h0", type=int, default=32)
    ap.add_argument("--h1", type=int, default=96)
    ap.add_argument("--w0", type=int, default=32)
    ap.add_argument("--w1", type=int, default=96)

    # key controls
    ap.add_argument("--rows_per_gt_frame", type=int, default=4096)
    ap.add_argument("--pred_to_gt_ratio", type=float, default=0.25)
    ap.add_argument("--pred_frame_budget", type=int, default=4)

    ap.add_argument("--eval_fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()

    rng = np.random.default_rng(int(args.seed))

    files, meta_by_npz = load_npz_list(args.in_dir)

    filtered = []
    for fp in files:
        npz_name = os.path.basename(fp)
        mode = infer_mode(npz_name, meta_by_npz.get(npz_name, {}))
        if args.mode_filter != "all" and mode != args.mode_filter:
            continue
        filtered.append(fp)

    files = filtered
    if int(args.limit) > 0:
        files = files[: int(args.limit)]

    if not files:
        raise RuntimeError("No matching NPZ files found.")

    results: list[dict] = []

    # read first file to get T
    z0 = np.load(files[0])
    T0 = canon_phi_thw(z0["phi_gt_phys"]).shape[0]
    keep_n_list = parse_keep_n_list(args.keep_n_list, T0)

    for keep_n in keep_n_list:
        X_gt_all: list[np.ndarray] = []
        y_gt_all: list[np.ndarray] = []

        X_dm_all: list[np.ndarray] = []
        y_dm_all: list[np.ndarray] = []

        X_phys_all: list[np.ndarray] = []
        y_phys_all: list[np.ndarray] = []

        fill_missing_dm: list[float] = []
        fill_all_dm: list[float] = []
        fill_missing_phys: list[float] = []
        fill_all_phys: list[float] = []

        for fp in files:
            npz_name = os.path.basename(fp)
            z = np.load(fp)

            required = [
                "phi_gt_phys",
                "phi_pred_phys",
                "phi_pred_phys_corrected",
                "positions_gt",
                "masses",
            ]
            missing = [k for k in required if k not in z]
            if missing:
                print(f"[skip] {npz_name} missing keys: {missing}")
                continue

            phi_gt = canon_phi_thw(z["phi_gt_phys"])
            phi_dm = canon_phi_thw(z["phi_pred_phys"])
            phi_phys = canon_phi_thw(z["phi_pred_phys_corrected"])
            positions_gt = np.asarray(z["positions_gt"], dtype=np.float32)
            masses = np.asarray(z["masses"], dtype=np.float32)

            if not (phi_gt.shape == phi_dm.shape == phi_phys.shape):
                print(f"[skip] {npz_name} shape mismatch")
                continue

            T = phi_gt.shape[0]
            kept_idx = get_uniform_kept_frame_indices(T, int(keep_n))
            missing_idx = get_removed_from_kept(T, kept_idx)

            # -------- GT sparse rows --------
            X_gt_i, y_gt_i = build_inv_r_rows(
                phi_thw=phi_gt,
                positions_gt=positions_gt,
                masses=masses,
                dx=float(args.dx),
                frame_indices=kept_idx,
                h0=int(args.h0), h1=int(args.h1),
                w0=int(args.w0), w1=int(args.w1),
                min_radius_factor=float(args.min_radius_factor),
                rows_per_frame=int(args.rows_per_gt_frame),
                rng=rng,
            )

            if len(y_gt_i) == 0:
                continue

            X_gt_all.append(X_gt_i)
            y_gt_all.append(y_gt_i)

            # -------- Pred frame selection + capped row budget --------
            pred_idx = pick_uniform_subset(missing_idx, int(args.pred_frame_budget))
            if len(pred_idx) > 0 and float(args.pred_to_gt_ratio) > 0.0:
                pred_total_target = max(1, int(round(len(y_gt_i) * float(args.pred_to_gt_ratio))))
                pred_rows_per_frame = max(1, pred_total_target // len(pred_idx))

                X_dm_i, y_dm_i = build_inv_r_rows(
                    phi_thw=phi_dm,
                    positions_gt=positions_gt,
                    masses=masses,
                    dx=float(args.dx),
                    frame_indices=pred_idx,
                    h0=int(args.h0), h1=int(args.h1),
                    w0=int(args.w0), w1=int(args.w1),
                    min_radius_factor=float(args.min_radius_factor),
                    rows_per_frame=pred_rows_per_frame,
                    rng=rng,
                )
                X_phys_i, y_phys_i = build_inv_r_rows(
                    phi_thw=phi_phys,
                    positions_gt=positions_gt,
                    masses=masses,
                    dx=float(args.dx),
                    frame_indices=pred_idx,
                    h0=int(args.h0), h1=int(args.h1),
                    w0=int(args.w0), w1=int(args.w1),
                    min_radius_factor=float(args.min_radius_factor),
                    rows_per_frame=pred_rows_per_frame,
                    rng=rng,
                )

                if len(y_dm_i) > 0:
                    X_dm_all.append(X_dm_i)
                    y_dm_all.append(y_dm_i)
                if len(y_phys_i) > 0:
                    X_phys_all.append(X_phys_i)
                    y_phys_all.append(y_phys_i)

            # fill metrics on full cropped fields
            phi_gt_crop = maybe_crop_phi(phi_gt, args.h0, args.h1, args.w0, args.w1)
            phi_dm_crop = maybe_crop_phi(phi_dm, args.h0, args.h1, args.w0, args.w1)
            phi_phys_crop = maybe_crop_phi(phi_phys, args.h0, args.h1, args.w0, args.w1)

            if len(missing_idx) > 0:
                fill_missing_dm.append(phi_mse(phi_dm_crop[missing_idx], phi_gt_crop[missing_idx]))
                fill_missing_phys.append(phi_mse(phi_phys_crop[missing_idx], phi_gt_crop[missing_idx]))
            fill_all_dm.append(phi_mse(phi_dm_crop, phi_gt_crop))
            fill_all_phys.append(phi_mse(phi_phys_crop, phi_gt_crop))

        if not X_gt_all:
            row = {
                "variant": "gt_sparse",
                "pred_source": "none",
                "mode_filter": args.mode_filter,
                "feature_mode": args.feature_mode,
                "n_files": len(files),
                "keep_n": int(keep_n),
                "dx": float(args.dx),
                "min_radius_factor": float(args.min_radius_factor),
                "rows_per_gt_frame": int(args.rows_per_gt_frame),
                "pred_to_gt_ratio": float(args.pred_to_gt_ratio),
                "pred_frame_budget": int(args.pred_frame_budget),
                "eval_fraction": float(args.eval_fraction),
                "fill_mse_missing": np.nan,
                "fill_mse_all": np.nan,
                "status": "error",
                "error": "No valid GT rows built.",
            }
            results.append(row)
            save_results(results, args.out_csv)
            continue

        X_gt = np.concatenate(X_gt_all, axis=0)
        y_gt = np.concatenate(y_gt_all, axis=0)

        n_total_gt = len(y_gt)
        perm = rng.permutation(n_total_gt)
        n_eval = max(1, int(round(float(args.eval_fraction) * n_total_gt)))
        eval_idx = perm[:n_eval]
        train_idx = perm[n_eval:]

        X_gt_train = X_gt[train_idx]
        y_gt_train = y_gt[train_idx]
        X_gt_eval = X_gt[eval_idx]
        y_gt_eval = y_gt[eval_idx]

        # cap predicted rows globally so GT remains dominant
        def _concat_and_cap(X_parts, y_parts, max_rows: int):
            if not X_parts:
                return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
            Xc = np.concatenate(X_parts, axis=0)
            yc = np.concatenate(y_parts, axis=0)
            if len(yc) > max_rows:
                sel = rng.choice(len(yc), size=max_rows, replace=False)
                Xc = Xc[sel]
                yc = yc[sel]
            return Xc, yc

        max_pred_rows = max(1, int(round(len(y_gt_train) * float(args.pred_to_gt_ratio)))) \
            if float(args.pred_to_gt_ratio) > 0.0 else 0

        X_dm, y_dm = _concat_and_cap(X_dm_all, y_dm_all, max_pred_rows) if max_pred_rows > 0 else (
            np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        )
        X_phys, y_phys = _concat_and_cap(X_phys_all, y_phys_all, max_pred_rows) if max_pred_rows > 0 else (
            np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        )

        variants = [
            {
                "variant": "gt_sparse",
                "pred_source": "none",
                "X_train": X_gt_train,
                "y_train": y_gt_train,
                "fill_mse_missing": np.nan,
                "fill_mse_all": np.nan,
            },
            {
                "variant": "dm_topup",
                "pred_source": "phi_pred_phys",
                "X_train": np.concatenate([X_gt_train, X_dm], axis=0) if len(y_dm) > 0 else X_gt_train,
                "y_train": np.concatenate([y_gt_train, y_dm], axis=0) if len(y_dm) > 0 else y_gt_train,
                "fill_mse_missing": float(np.mean(fill_missing_dm)) if fill_missing_dm else np.nan,
                "fill_mse_all": float(np.mean(fill_all_dm)) if fill_all_dm else np.nan,
            },
            {
                "variant": "physdm_topup",
                "pred_source": "phi_pred_phys_corrected",
                "X_train": np.concatenate([X_gt_train, X_phys], axis=0) if len(y_phys) > 0 else X_gt_train,
                "y_train": np.concatenate([y_gt_train, y_phys], axis=0) if len(y_phys) > 0 else y_gt_train,
                "fill_mse_missing": float(np.mean(fill_missing_phys)) if fill_missing_phys else np.nan,
                "fill_mse_all": float(np.mean(fill_all_phys)) if fill_all_phys else np.nan,
            },
        ]

        for spec in variants:
            base = {
                "variant": spec["variant"],
                "pred_source": spec["pred_source"],
                "mode_filter": args.mode_filter,
                "feature_mode": args.feature_mode,
                "n_files": len(files),
                "keep_n": int(keep_n),
                "dx": float(args.dx),
                "min_radius_factor": float(args.min_radius_factor),
                "rows_per_gt_frame": int(args.rows_per_gt_frame),
                "pred_to_gt_ratio": float(args.pred_to_gt_ratio),
                "pred_frame_budget": int(args.pred_frame_budget),
                "eval_fraction": float(args.eval_fraction),
                "fill_mse_missing": spec["fill_mse_missing"],
                "fill_mse_all": spec["fill_mse_all"],
                "status": "ok",
                "error": None,
                "n_rows_total": int(len(spec["y_train"]) + len(y_gt_eval)),
                "n_rows_train": int(len(spec["y_train"])),
                "n_rows_eval": int(len(y_gt_eval)),
            }

            try:
                model_rows = fit_all_models(
                    spec["X_train"],
                    spec["y_train"],
                    X_gt_eval,
                    y_gt_eval,
                )
                row = {**base, **model_rows}
            except Exception as e:
                row = {
                    **base,
                    "status": "error",
                    "error": str(e),
                    "gplearn_mse": np.nan,
                    "gplearn_mae": np.nan,
                    "gplearn_expression": None,
                    "gplearn_n_train": int(len(spec["y_train"])),
                    "gplearn_n_eval": int(len(y_gt_eval)),
                    "deap_mse": np.nan,
                    "deap_mae": np.nan,
                    "deap_expression": None,
                    "deap_n_train": int(len(spec["y_train"])),
                    "deap_n_eval": int(len(y_gt_eval)),
                    "pysr_mse": np.nan,
                    "pysr_mae": np.nan,
                    "pysr_expression": None,
                    "pysr_n_train": int(len(spec["y_train"])),
                    "pysr_n_eval": int(len(y_gt_eval)),
                }

            results.append(row)
            save_results(results, args.out_csv)

    print(f"\nDone. Wrote {len(results)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()