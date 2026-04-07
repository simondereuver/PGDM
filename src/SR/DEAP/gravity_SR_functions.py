from __future__ import annotations

import operator
import random

import numpy as np
from deap import algorithms, base, creator, gp, tools


def _as_time_seq(x: np.ndarray, name: str) -> np.ndarray:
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


def periodic_laplacian_2d(u: np.ndarray, dx: float) -> np.ndarray:
    return (
        np.roll(u, shift=+1, axis=-1)
        + np.roll(u, shift=-1, axis=-1)
        + np.roll(u, shift=+1, axis=-2)
        + np.roll(u, shift=-1, axis=-2)
        - 4.0 * u
    ) / (float(dx) ** 2)


def build_sr_rows(
    phi,
    rho,
    dx: float = 1.0,
    crop: int = 2,
):
    phi_seq = _as_time_seq(phi, "phi")
    rho_seq = _as_time_seq(rho, "rho")

    if phi_seq.shape != rho_seq.shape:
        raise ValueError(f"Shape mismatch: phi={phi_seq.shape}, rho={rho_seq.shape}")

    X_all, y_all = [], []

    for t in range(phi_seq.shape[0]):
        phi_t = phi_seq[t]
        rho_t = rho_seq[t]
        rho_c = rho_t - float(rho_t.mean())
        lap_phi = periodic_laplacian_2d(phi_t, dx=dx)

        rho_c_crop = _crop2d(rho_c, crop)
        lap_crop = _crop2d(lap_phi, crop)

        X = rho_c_crop.reshape(-1, 1)
        y = lap_crop.reshape(-1)

        mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X_all.append(X[mask])
        y_all.append(y[mask])

    X = np.concatenate(X_all, axis=0)
    y = np.concatenate(y_all, axis=0)
    return X, y


def _safe_div(x, y):
    y = np.asarray(y)
    out = np.zeros_like(np.asarray(x, dtype=np.float32), dtype=np.float32)
    mask = np.abs(y) > 1e-12
    out[mask] = np.asarray(x, dtype=np.float32)[mask] / y[mask]
    return out


def _safe_neg(x):
    return -np.asarray(x, dtype=np.float32)


def _pretty_expr(expr: str) -> str:
    expr = str(expr)
    expr = expr.replace("ARG0", "rho_c")
    return expr


def _make_pset():
    pset = gp.PrimitiveSet("MAIN", 1)
    pset.renameArguments(ARG0="rho_c")

    pset.addPrimitive(operator.add, 2)
    pset.addPrimitive(operator.sub, 2)
    pset.addPrimitive(operator.mul, 2)
    pset.addPrimitive(_safe_div, 2)
    pset.addPrimitive(_safe_neg, 1)

    return pset


def _ensure_deap_creator():
    if not hasattr(creator, "FitnessMinGravitySR"):
        creator.create("FitnessMinGravitySR", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "IndividualGravitySR"):
        creator.create("IndividualGravitySR", gp.PrimitiveTree, fitness=creator.FitnessMinGravitySR)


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
    _ensure_deap_creator()
    pset = _make_pset()

    np.random.seed(random_state)
    random.seed(random_state)

    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
    toolbox.register("individual", tools.initIterate, creator.IndividualGravitySR, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("compile", gp.compile, pset=pset)

    def eval_individual(individual):
        func = toolbox.compile(expr=individual)
        try:
            pred = func(X_train[:, 0])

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
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
    *,
    population_size: int = 1200,
    generations: int = 30,
):
    best, fn = _fit_one_deap_gp(
        X_train,
        y_train,
        random_state=0,
        population_size=population_size,
        generations=generations,
    )

    if X_eval is None:
        X_eval, y_eval = X_train, y_train

    y_pred = fn(X_eval[:, 0])
    if np.isscalar(y_pred):
        y_pred = np.full_like(y_eval, float(y_pred), dtype=np.float32)
    else:
        y_pred = np.asarray(y_pred, dtype=np.float32)

    mse = float(np.mean((y_pred - y_eval) ** 2))
    mae = float(np.mean(np.abs(y_pred - y_eval)))

    return {
        "est": best,
        "expression": _pretty_expr(best),
        "pred_eval": y_pred,
        "mse": mse,
        "mae": mae,
        "n_train": int(len(y_train)),
        "n_eval": int(len(y_eval)),
    }


def deap_learn_gravity_poisson_gp(
    phi,
    rho,
    dx: float = 1.0,
    crop: int = 2,
    *,
    population_size: int = 1200,
    generations: int = 30,
):
    X, y = build_sr_rows(phi, rho, dx=dx, crop=crop)
    return fit_deap_from_rows(
        X_train=X,
        y_train=y,
        population_size=population_size,
        generations=generations,
    )


def compare_gt_vs_augmented_gravity_deap(
    phi_gt,
    rho_gt,
    phi_pred,
    rho_pred,
    dx: float = 1.0,
    crop: int = 2,
    eval_on_gt: bool = True,
    *,
    population_size: int = 1200,
    generations: int = 30,
):
    X_gt, y_gt = build_sr_rows(phi_gt, rho_gt, dx=dx, crop=crop)
    X_pr, y_pr = build_sr_rows(phi_pred, rho_pred, dx=dx, crop=crop)

    X_aug = np.concatenate([X_gt, X_pr], axis=0)
    y_aug = np.concatenate([y_gt, y_pr], axis=0)

    if eval_on_gt:
        X_eval, y_eval = X_gt, y_gt
    else:
        X_eval = y_eval = None

    gt_only = fit_deap_from_rows(
        X_train=X_gt,
        y_train=y_gt,
        X_eval=X_eval,
        y_eval=y_eval,
        population_size=population_size,
        generations=generations,
    )
    augmented = fit_deap_from_rows(
        X_train=X_aug,
        y_train=y_aug,
        X_eval=X_eval,
        y_eval=y_eval,
        population_size=population_size,
        generations=generations,
    )

    return {
        "gt_only": gt_only,
        "augmented": augmented,
        "n_gt": int(len(y_gt)),
        "n_pred": int(len(y_pr)),
        "n_aug": int(len(y_aug)),
    }