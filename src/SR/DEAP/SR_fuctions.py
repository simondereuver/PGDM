from __future__ import annotations

import math
import operator
import random
from functools import partial

import numpy as np
from deap import algorithms, base, creator, gp, tools


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------

def _as_time_seq(x: np.ndarray, name: str) -> np.ndarray:
    """
    Accept:
      - (H, W)
      - (T, H, W)

    Return:
      - (T, H, W)
    """
    x = np.asarray(x, dtype=np.float32)

    if x.ndim == 2:
        return x[None, ...]
    if x.ndim == 3:
        return x

    raise ValueError(f"{name} must be (H,W) or (T,H,W), got shape={x.shape}")


def _crop2d(x: np.ndarray, crop: int) -> np.ndarray:
    if crop <= 0:
        return x
    if x.shape[0] <= 2 * crop or x.shape[1] <= 2 * crop:
        raise ValueError(f"crop={crop} too large for array shape {x.shape}")
    return x[crop:-crop, crop:-crop]


def _pretty_expr(expr: str) -> str:
    expr = str(expr)
    expr = expr.replace("ARG0", "dTdx")
    expr = expr.replace("ARG1", "dTdy")
    expr = expr.replace("ARG2", "k")
    return expr


def build_sr_rows(
    T,
    k,
    qx,
    qy,
    dx: float = 1.0,
    crop: int = 2,
):
    """
    Build regression rows from one frame or many frames.

    Inputs
    ------
    T, qx, qy:
      - (H, W), or
      - (T, H, W)

    k:
      - (H, W)

    Features
    --------
    X[:, 0] = dTdx
    X[:, 1] = dTdy
    X[:, 2] = k

    Targets
    -------
    qx target and qy target are returned separately.

    Returns
    -------
    Xx, yx, Xy, yy
    """
    T_seq = _as_time_seq(T, "T")
    qx_seq = _as_time_seq(qx, "qx")
    qy_seq = _as_time_seq(qy, "qy")
    k = np.asarray(k, dtype=np.float32)

    if T_seq.shape != qx_seq.shape or T_seq.shape != qy_seq.shape:
        raise ValueError(
            f"Shape mismatch: T={T_seq.shape}, qx={qx_seq.shape}, qy={qy_seq.shape}"
        )

    if k.shape != T_seq.shape[-2:]:
        raise ValueError(
            f"k shape {k.shape} incompatible with field shape {T_seq.shape[-2:]}"
        )

    Xx_all, yx_all = [], []
    Xy_all, yy_all = [], []

    k_c = _crop2d(k, crop)

    for t in range(T_seq.shape[0]):
        Ti = T_seq[t]
        qxi = qx_seq[t]
        qyi = qy_seq[t]

        dTdy, dTdx = np.gradient(Ti, dx, dx, edge_order=2)

        dTdx_c = _crop2d(dTdx, crop)
        dTdy_c = _crop2d(dTdy, crop)
        qx_c = _crop2d(qxi, crop)
        qy_c = _crop2d(qyi, crop)

        X = np.column_stack([
            dTdx_c.ravel(),
            dTdy_c.ravel(),
            k_c.ravel(),
        ])

        yx = qx_c.ravel()
        yy = qy_c.ravel()

        mask_x = np.isfinite(X).all(axis=1) & np.isfinite(yx)
        mask_y = np.isfinite(X).all(axis=1) & np.isfinite(yy)

        Xx_all.append(X[mask_x])
        yx_all.append(yx[mask_x])

        Xy_all.append(X[mask_y])
        yy_all.append(yy[mask_y])

    Xx = np.concatenate(Xx_all, axis=0)
    yx = np.concatenate(yx_all, axis=0)
    Xy = np.concatenate(Xy_all, axis=0)
    yy = np.concatenate(yy_all, axis=0)

    return Xx, yx, Xy, yy


# -----------------------------------------------------------------------------
# DEAP GP setup
# -----------------------------------------------------------------------------

def _safe_div(x, y):
    y = np.asarray(y)
    out = np.zeros_like(np.asarray(x, dtype=np.float32), dtype=np.float32)
    mask = np.abs(y) > 1e-12
    out[mask] = np.asarray(x, dtype=np.float32)[mask] / y[mask]
    return out


def _safe_neg(x):
    return -np.asarray(x, dtype=np.float32)


def _make_pset():
    pset = gp.PrimitiveSet("MAIN", 3)
    pset.renameArguments(ARG0="dTdx")
    pset.renameArguments(ARG1="dTdy")
    pset.renameArguments(ARG2="k")

    pset.addPrimitive(operator.add, 2)
    pset.addPrimitive(operator.sub, 2)
    pset.addPrimitive(operator.mul, 2)
    pset.addPrimitive(_safe_div, 2)
    pset.addPrimitive(_safe_neg, 1)

    return pset


def _ensure_deap_creator():
    if not hasattr(creator, "FitnessMinSR"):
        creator.create("FitnessMinSR", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "IndividualSR"):
        creator.create("IndividualSR", gp.PrimitiveTree, fitness=creator.FitnessMinSR)


def _fit_one_deap_gp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    random_state: int = 0,
    population_size: int = 1200,
    generations: int = 30,
    cxpb: float = 0.5,
    mutpb: float = 0.3,
    tournament_size: int = 5,
    height_limit: int = 8,
):
    """
    Fit one DEAP symbolic regressor y = f(dTdx, dTdy, k).
    """
    _ensure_deap_creator()
    pset = _make_pset()

    rng = random.Random(random_state)
    np.random.seed(random_state)
    random.seed(random_state)

    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
    toolbox.register("individual", tools.initIterate, creator.IndividualSR, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("compile", gp.compile, pset=pset)

    def eval_individual(individual):
        func = toolbox.compile(expr=individual)
        try:
            pred = func(X_train[:, 0], X_train[:, 1], X_train[:, 2])

            if np.isscalar(pred):
                pred = np.full_like(y_train, float(pred), dtype=np.float32)
            else:
                pred = np.asarray(pred, dtype=np.float32)

            if pred.shape != y_train.shape:
                pred = np.asarray(pred).reshape(-1)
                if pred.shape != y_train.shape:
                    return (1e12,)

            if not np.isfinite(pred).all():
                return (1e12,)

            mse = float(np.mean((pred - y_train) ** 2))
            penalty = 1e-6 * len(individual)
            return (mse + penalty,)

        except Exception:
            return (1e12,)

    toolbox.register("evaluate", eval_individual)
    toolbox.register("select", tools.selTournament, tournsize=tournament_size)
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)

    toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=height_limit))
    toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=height_limit))

    pop = toolbox.population(n=population_size)
    hof = tools.HallOfFame(1)

    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("min", np.min)
    stats.register("mean", np.mean)

    algorithms.eaSimple(
        population=pop,
        toolbox=toolbox,
        cxpb=cxpb,
        mutpb=mutpb,
        ngen=generations,
        stats=stats,
        halloffame=hof,
        verbose=False,
    )

    best = hof[0]
    best_func = toolbox.compile(expr=best)

    return best, best_func


def fit_deap_from_rows(
    Xx_train: np.ndarray,
    yx_train: np.ndarray,
    Xy_train: np.ndarray,
    yy_train: np.ndarray,
    Xx_eval: np.ndarray | None = None,
    yx_eval: np.ndarray | None = None,
    Xy_eval: np.ndarray | None = None,
    yy_eval: np.ndarray | None = None,
    *,
    population_size: int = 1200,
    generations: int = 30,
):
    """
    Fit qx and qy DEAP regressors from already-prepared rows.
    """
    best_qx, fn_qx = _fit_one_deap_gp(
        Xx_train, yx_train,
        random_state=0,
        population_size=population_size,
        generations=generations,
    )
    best_qy, fn_qy = _fit_one_deap_gp(
        Xy_train, yy_train,
        random_state=1,
        population_size=population_size,
        generations=generations,
    )

    if Xx_eval is None:
        Xx_eval, yx_eval = Xx_train, yx_train
    if Xy_eval is None:
        Xy_eval, yy_eval = Xy_train, yy_train

    qx_pred_eval = fn_qx(Xx_eval[:, 0], Xx_eval[:, 1], Xx_eval[:, 2])
    qy_pred_eval = fn_qy(Xy_eval[:, 0], Xy_eval[:, 1], Xy_eval[:, 2])

    if np.isscalar(qx_pred_eval):
        qx_pred_eval = np.full_like(yx_eval, float(qx_pred_eval), dtype=np.float32)
    else:
        qx_pred_eval = np.asarray(qx_pred_eval, dtype=np.float32)

    if np.isscalar(qy_pred_eval):
        qy_pred_eval = np.full_like(yy_eval, float(qy_pred_eval), dtype=np.float32)
    else:
        qy_pred_eval = np.asarray(qy_pred_eval, dtype=np.float32)

    qx_mse = float(np.mean((qx_pred_eval - yx_eval) ** 2))
    qy_mse = float(np.mean((qy_pred_eval - yy_eval) ** 2))
    q_mse = 0.5 * (qx_mse + qy_mse)

    return {
        "est_qx": best_qx,
        "est_qy": best_qy,
        "qx_expression": _pretty_expr(best_qx),
        "qy_expression": _pretty_expr(best_qy),
        "qx_pred_eval": qx_pred_eval,
        "qy_pred_eval": qy_pred_eval,
        "qx_mse": qx_mse,
        "qy_mse": qy_mse,
        "q_mse": q_mse,
        "n_train_x": int(len(yx_train)),
        "n_train_y": int(len(yy_train)),
        "n_eval_x": int(len(yx_eval)),
        "n_eval_y": int(len(yy_eval)),
    }


# -----------------------------------------------------------------------------
# Main convenience API
# -----------------------------------------------------------------------------

def deap_learn_heat_flux_gp(
    T,
    k,
    qx,
    qy,
    dx: float = 1.0,
    crop: int = 0,
    *,
    population_size: int = 50,
    generations: int = 100,
):
    Xx, yx, Xy, yy = build_sr_rows(T, k, qx, qy, dx=dx, crop=crop)
    return fit_deap_from_rows(
        Xx, yx, Xy, yy,
        population_size=population_size,
        generations=generations,
    )


def compare_gt_vs_augmented_deap(
    T_gt,
    k_gt,
    qx_gt,
    qy_gt,
    T_pred,
    k_pred,
    qx_pred,
    qy_pred,
    dx: float = 1.0,
    crop: int = 2,
    eval_on_gt: bool = True,
    *,
    population_size: int = 1200,
    generations: int = 30,
):
    """
    Compare:
      1) DEAP trained on GT only
      2) DEAP trained on GT + predicted rows
    """
    Xx_gt, yx_gt, Xy_gt, yy_gt = build_sr_rows(T_gt, k_gt, qx_gt, qy_gt, dx=dx, crop=crop)
    Xx_pr, yx_pr, Xy_pr, yy_pr = build_sr_rows(T_pred, k_pred, qx_pred, qy_pred, dx=dx, crop=crop)

    Xx_aug = np.concatenate([Xx_gt, Xx_pr], axis=0)
    yx_aug = np.concatenate([yx_gt, yx_pr], axis=0)
    Xy_aug = np.concatenate([Xy_gt, Xy_pr], axis=0)
    yy_aug = np.concatenate([yy_gt, yy_pr], axis=0)

    if eval_on_gt:
        Xx_eval, yx_eval = Xx_gt, yx_gt
        Xy_eval, yy_eval = Xy_gt, yy_gt
    else:
        Xx_eval = yx_eval = Xy_eval = yy_eval = None

    gt_only = fit_deap_from_rows(
        Xx_train=Xx_gt,
        yx_train=yx_gt,
        Xy_train=Xy_gt,
        yy_train=yy_gt,
        Xx_eval=Xx_eval,
        yx_eval=yx_eval,
        Xy_eval=Xy_eval,
        yy_eval=yy_eval,
        population_size=population_size,
        generations=generations,
    )

    augmented = fit_deap_from_rows(
        Xx_train=Xx_aug,
        yx_train=yx_aug,
        Xy_train=Xy_aug,
        yy_train=yy_aug,
        Xx_eval=Xx_eval,
        yx_eval=yx_eval,
        Xy_eval=Xy_eval,
        yy_eval=yy_eval,
        population_size=population_size,
        generations=generations,
    )

    return {
        "gt_only": gt_only,
        "augmented": augmented,
        "n_gt_x": int(len(yx_gt)),
        "n_gt_y": int(len(yy_gt)),
        "n_pred_x": int(len(yx_pr)),
        "n_pred_y": int(len(yy_pr)),
        "n_aug_x": int(len(yx_aug)),
        "n_aug_y": int(len(yy_aug)),
    }