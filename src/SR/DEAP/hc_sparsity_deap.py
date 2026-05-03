from __future__ import annotations

import argparse
import operator
import random
from dataclasses import dataclass

import numpy as np

try:
    from deap import algorithms, base, creator, gp, tools
except Exception as e:
    raise RuntimeError(
        "DEAP is not available in this environment. Install deap first before running this script."
    ) from e

from ..common_utils.csv_utils import append_csv_row
from ..common_utils.experiment_utils import compute_standard_regression_metrics, subsample_xy
from ..hc_utils.hc_experiment_runner import (
    HeatBackendHooks,
    HeatCommonArgs,
    add_heat_common_args,
    heat_common_args_from_namespace,
    run_heat_experiment,
)


def _as_time_seq(x: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        return x[None, ...]
    if x.ndim == 3:
        return x
    raise ValueError(f"{name} must be (H,W) or (T,H,W), got shape={x.shape}")


def _center_crop_slices(h: int, w: int, crop_h: int, crop_w: int) -> tuple[slice, slice]:
    if crop_h > h or crop_w > w:
        raise ValueError(f"Requested crop {(crop_h, crop_w)} exceeds field size {(h, w)}")
    y0 = (h - crop_h) // 2
    x0 = (w - crop_w) // 2
    return slice(y0, y0 + crop_h), slice(x0, x0 + crop_w)


def _center_crop2d(x: np.ndarray, crop_h: int, crop_w: int) -> np.ndarray:
    ys, xs = _center_crop_slices(x.shape[0], x.shape[1], crop_h, crop_w)
    return x[ys, xs]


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
    crop_h: int = 64,
    crop_w: int = 64,
):
    """
    Shared 3-feature matrix for both targets using a center crop:

      X[:, 0] = dTdx
      X[:, 1] = dTdy
      X[:, 2] = k
    """
    T_seq = _as_time_seq(T, "T")
    qx_seq = _as_time_seq(qx, "qx")
    qy_seq = _as_time_seq(qy, "qy")
    k = np.asarray(k, dtype=np.float32)

    if T_seq.shape != qx_seq.shape or T_seq.shape != qy_seq.shape:
        raise ValueError(f"Shape mismatch: T={T_seq.shape}, qx={qx_seq.shape}, qy={qy_seq.shape}")

    if k.shape != T_seq.shape[-2:]:
        raise ValueError(f"k shape {k.shape} incompatible with field shape {T_seq.shape[-2:]}")

    Xx_all, yx_all = [], []
    Xy_all, yy_all = [], []

    k_c = _center_crop2d(k, crop_h, crop_w)

    for t in range(T_seq.shape[0]):
        Ti = T_seq[t]
        qxi = qx_seq[t]
        qyi = qy_seq[t]

        dTdy, dTdx = np.gradient(Ti, dx, dx, edge_order=2)

        dTdx_c = _center_crop2d(dTdx, crop_h, crop_w)
        dTdy_c = _center_crop2d(dTdy, crop_h, crop_w)
        qx_c = _center_crop2d(qxi, crop_h, crop_w)
        qy_c = _center_crop2d(qyi, crop_h, crop_w)

        X = np.column_stack(
            [
                dTdx_c.ravel(),
                dTdy_c.ravel(),
                k_c.ravel(),
            ]
        )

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


def _safe_div(x, y):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    out = np.zeros_like(x, dtype=np.float32)
    mask = np.abs(y) > 1e-12
    out[mask] = x[mask] / y[mask]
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
    random_state: int,
    population_size: int,
    generations: int,
    cxpb: float = 0.5,
    mutpb: float = 0.3,
    tournament_size: int = 5,
    height_limit: int = 8,
    complexity_penalty: float = 1e-6,
):
    _ensure_deap_creator()
    pset = _make_pset()

    np.random.seed(int(random_state))
    random.seed(int(random_state))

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
            penalty = float(complexity_penalty) * len(individual)
            return (mse + penalty,)
        except Exception:
            return (1e12,)

    toolbox.register("evaluate", eval_individual)
    toolbox.register("select", tools.selTournament, tournsize=int(tournament_size))
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)

    toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=int(height_limit)))
    toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=int(height_limit)))

    pop = toolbox.population(n=int(population_size))
    hof = tools.HallOfFame(1)

    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("min", np.min)
    stats.register("mean", np.mean)

    algorithms.eaSimple(
        population=pop,
        toolbox=toolbox,
        cxpb=float(cxpb),
        mutpb=float(mutpb),
        ngen=int(generations),
        stats=stats,
        halloffame=hof,
        verbose=False,
    )

    if len(hof) == 0:
        raise RuntimeError("DEAP hall of fame is empty after training")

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
    random_state: int = 0,
    tournament_size: int = 5,
    height_limit: int = 8,
    complexity_penalty: float = 1e-6,
):
    best_qx, fn_qx = _fit_one_deap_gp(
        Xx_train,
        yx_train,
        random_state=int(random_state),
        population_size=population_size,
        generations=generations,
        tournament_size=tournament_size,
        height_limit=height_limit,
        complexity_penalty=complexity_penalty,
    )
    best_qy, fn_qy = _fit_one_deap_gp(
        Xy_train,
        yy_train,
        random_state=int(random_state) + 1,
        population_size=population_size,
        generations=generations,
        tournament_size=tournament_size,
        height_limit=height_limit,
        complexity_penalty=complexity_penalty,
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

    qx_metrics = compute_standard_regression_metrics(yx_eval, qx_pred_eval)
    qy_metrics = compute_standard_regression_metrics(yy_eval, qy_pred_eval)
    qx_mse = float(qx_metrics["mse"])
    qy_mse = float(qy_metrics["mse"])
    q_mse = 0.5 * (qx_mse + qy_mse)

    return {
        "est_qx": best_qx,
        "est_qy": best_qy,
        "qx_expression": _pretty_expr(str(best_qx)),
        "qy_expression": _pretty_expr(str(best_qy)),
        "qx_complexity": int(len(best_qx)),
        "qy_complexity": int(len(best_qy)),
        "qx_pred_eval": qx_pred_eval,
        "qy_pred_eval": qy_pred_eval,
        "qx_mse": qx_mse,
        "qy_mse": qy_mse,
        "q_mse": q_mse,
        "qx_mae": float(qx_metrics["mae"]),
        "qy_mae": float(qy_metrics["mae"]),
        "q_mae": 0.5 * (float(qx_metrics["mae"]) + float(qy_metrics["mae"])),
        "qx_r2": float(qx_metrics["r2"]),
        "qy_r2": float(qy_metrics["r2"]),
        "q_r2": 0.5 * (float(qx_metrics["r2"]) + float(qy_metrics["r2"])),
        "qx_r2_clipped": float(qx_metrics["r2_clipped"]),
        "qy_r2_clipped": float(qy_metrics["r2_clipped"]),
        "q_r2_clipped": 0.5 * (float(qx_metrics["r2_clipped"]) + float(qy_metrics["r2_clipped"])),
        "n_train_x": int(len(yx_train)),
        "n_train_y": int(len(yy_train)),
        "n_eval_x": int(len(yx_eval)),
        "n_eval_y": int(len(yy_eval)),
    }


@dataclass
class HeatDEAPArgs:
    population_size: int
    generations: int
    tournament_size: int
    height_limit: int
    complexity_penalty: float


def _fit_once(
    *,
    T_train,
    k_train,
    qx_train,
    qy_train,
    T_eval,
    k_eval,
    qx_eval,
    qy_eval,
    dx: float,
    crop_h: int,
    crop_w: int,
    budget_target_points: int,
    seed: int,
    backend_args: HeatDEAPArgs,
):
    Xx_train, yx_train, Xy_train, yy_train = build_sr_rows(
        T_train,
        k_train,
        qx_train,
        qy_train,
        dx=dx,
        crop_h=crop_h,
        crop_w=crop_w,
    )
    Xx_eval, yx_eval, Xy_eval, yy_eval = build_sr_rows(
        T_eval,
        k_eval,
        qx_eval,
        qy_eval,
        dx=dx,
        crop_h=crop_h,
        crop_w=crop_w,
    )

    Xx_train, yx_train = subsample_xy(
        Xx_train,
        yx_train,
        n_take=int(min(budget_target_points, len(yx_train))),
        seed=int(seed),
    )
    Xy_train, yy_train = subsample_xy(
        Xy_train,
        yy_train,
        n_take=int(min(budget_target_points, len(yy_train))),
        seed=int(seed) + 1,
    )

    out = fit_deap_from_rows(
        Xx_train=Xx_train,
        yx_train=yx_train,
        Xy_train=Xy_train,
        yy_train=yy_train,
        Xx_eval=Xx_eval,
        yx_eval=yx_eval,
        Xy_eval=Xy_eval,
        yy_eval=yy_eval,
        population_size=int(backend_args.population_size),
        generations=int(backend_args.generations),
        random_state=int(seed),
        tournament_size=int(backend_args.tournament_size),
        height_limit=int(backend_args.height_limit),
        complexity_penalty=float(backend_args.complexity_penalty),
    )

    return {
        **out,
        "selected_points": int(min(len(yx_train), len(yy_train))),
    }


def _backend_fields(args: HeatDEAPArgs):
    return {
        "population_size": int(args.population_size),
        "generations": int(args.generations),
        "tournament_size": int(args.tournament_size),
        "height_limit": int(args.height_limit),
        "complexity_penalty": float(args.complexity_penalty),
    }


def _append_equations_table(
    *,
    csv_path: str,
    seq_index: int,
    seed: int,
    split: str,
    variant: str,
    selection_mode: str,
    selection_value: int,
    removed_idx: np.ndarray,
    kept_idx: np.ndarray,
    selected_points: int,
    budget_mode: str,
    budget_target_points: int,
    common_budget: int,
    fit_output: dict,
):
    for component, expr, mse in [
        ("qx", fit_output["qx_expression"], fit_output["qx_mse"]),
        ("qy", fit_output["qy_expression"], fit_output["qy_mse"]),
    ]:
        append_csv_row(
            csv_path,
            {
                "seq_index": int(seq_index),
                "seed": int(seed),
                "split": str(split),
                "variant": str(variant),
                "component": component,
                "selection_mode": str(selection_mode),
                "selection_value": int(selection_value),
                "selected_points": int(selected_points),
                "budget_mode": str(budget_mode),
                "budget_target_points": int(budget_target_points),
                "common_budget": int(common_budget),
                "equation_str": str(expr),
                "mse": float(mse),
            },
        )


def run_heat_deap_experiment(*, common_args: HeatCommonArgs, backend_args: HeatDEAPArgs):
    hooks = HeatBackendHooks(
        name="deap",
        fit_once=_fit_once,
        build_backend_row_fields=_backend_fields,
        append_equations_table=_append_equations_table,
        error_status="error_deap",
    )
    return run_heat_experiment(common_args=common_args, backend_args=backend_args, backend_hooks=hooks)


def build_parser():
    p = argparse.ArgumentParser(description="Heat conduction sparsity/top-up experiment with DEAP.")
    add_heat_common_args(p)
    p.add_argument("--population-size", type=int, default=1200)
    p.add_argument("--generations", type=int, default=30)
    p.add_argument("--tournament-size", type=int, default=5)
    p.add_argument("--height-limit", type=int, default=8)
    p.add_argument("--complexity-penalty", type=float, default=1e-6)
    return p


def main():
    args = build_parser().parse_args()
    common_args = heat_common_args_from_namespace(args)
    backend_args = HeatDEAPArgs(
        population_size=int(args.population_size),
        generations=int(args.generations),
        tournament_size=int(args.tournament_size),
        height_limit=int(args.height_limit),
        complexity_penalty=float(args.complexity_penalty),
    )
    run_heat_deap_experiment(common_args=common_args, backend_args=backend_args)


if __name__ == "__main__":
    main()