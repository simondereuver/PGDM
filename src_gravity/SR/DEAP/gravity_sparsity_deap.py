from __future__ import annotations

import argparse
import operator
import random
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

try:
    from deap import algorithms, base, creator, gp, tools
except Exception as e:
    raise RuntimeError(
        "DEAP is not available in this environment. Install deap first before running this script."
    ) from e

from ..common_utils.csv_utils import append_csv_row, safe_scalar
from ..common_utils.experiment_utils import compute_fit_metrics
from ..gravity_utils.gravity_experiment_runner import (
    GravityBackendHooks,
    GravityCommonArgs,
    GravitySharedContext,
    add_gravity_common_args,
    gravity_common_args_from_namespace,
    run_gravity_experiment,
)


@dataclass
class DEAPArgs:
    niterations: int
    population_size: int
    tournament_size: int
    const_min: float
    const_max: float
    init_depth_min: int
    init_depth_max: int
    max_tree_height: int
    cxpb: float
    mutpb: float
    complexity_penalty: float
    function_set: str
    use_ephemeral_constants: bool
    workers: int = 1


def append_deap_program_table(
    *,
    csv_path: str,
    seq_index: int,
    seed: int,
    split: str,
    equation_target: str,
    variant: str,
    selection_mode: str,
    selection_value: int,
    removed_idx: np.ndarray,
    kept_idx: np.ndarray,
    selected_points: int,
    budget_mode: str,
    budget_target_points: int,
    common_budget: int,
    fit_output: dict[str, Any],
) -> None:
    best_individual = fit_output["best_individual"]
    logbook = fit_output["logbook"]

    removed_str = ";".join(str(int(i)) for i in np.asarray(removed_idx, dtype=np.int64).tolist())
    kept_str = ";".join(str(int(i)) for i in np.asarray(kept_idx, dtype=np.int64).tolist())

    gen = avg_fit = min_fit = max_fit = avg_size = min_size = max_size = ""
    try:
        if len(logbook) > 0:
            rec = logbook[-1]
            gen = safe_scalar(rec.get("gen", ""))
            fit_rec = rec.get("fitness", {}) or {}
            size_rec = rec.get("size", {}) or {}
            avg_fit = safe_scalar(fit_rec.get("avg", ""))
            min_fit = safe_scalar(fit_rec.get("min", ""))
            max_fit = safe_scalar(fit_rec.get("max", ""))
            avg_size = safe_scalar(size_rec.get("avg", ""))
            min_size = safe_scalar(size_rec.get("min", ""))
            max_size = safe_scalar(size_rec.get("max", ""))
    except Exception:
        pass

    row = {
        "seq_index": int(seq_index),
        "seed": int(seed),
        "split": str(split),
        "equation_target": str(equation_target),
        "variant": str(variant),
        "selection_mode": str(selection_mode),
        "selection_value": int(selection_value),
        "remove_every": int(selection_value) if selection_mode == "remove_every" else "",
        "keep_n_real": int(selection_value) if selection_mode == "keep_n_real" else "",
        "removed_frame_indices": removed_str,
        "kept_frame_indices": kept_str,
        "selected_points": int(selected_points),
        "budget_mode": str(budget_mode),
        "budget_target_points": int(budget_target_points),
        "common_budget": int(common_budget),
        "equation_rank": 0,
        "equation_str": str(best_individual),
        "fitness": safe_scalar(best_individual.fitness.values[0] if len(best_individual.fitness.values) > 0 else ""),
        "size": int(len(best_individual)),
        "height": int(getattr(best_individual, "height", -1)),
        "generation": gen,
        "avg_fitness": avg_fit,
        "min_fitness": min_fit,
        "max_fitness": max_fit,
        "avg_size": avg_size,
        "min_size": min_size,
        "max_size": max_size,
    }
    append_csv_row(csv_path, row)


def protected_div(left, right):
    left_arr = np.asarray(left, dtype=np.float64)
    right_arr = np.asarray(right, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        out = np.divide(
            left_arr,
            right_arr,
            out=np.ones_like(left_arr, dtype=np.float64),
            where=np.abs(right_arr) > 1e-12,
        )
    out = np.where(np.isfinite(out), out, 1.0)
    if out.ndim == 0:
        return float(out)
    return out


def protected_sqrt(x):
    arr = np.asarray(x, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        out = np.sqrt(np.abs(arr))
    out = np.where(np.isfinite(out), out, 0.0)
    if out.ndim == 0:
        return float(out)
    return out



def protected_square(x):
    arr = np.asarray(x, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        out = arr * arr
    out = np.where(np.isfinite(out), out, 1e12)
    if out.ndim == 0:
        return float(out)
    return out

def _ensure_creator_types() -> None:
    if not hasattr(creator, "FitnessMinGravitySR"):
        creator.create("FitnessMinGravitySR", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "IndividualGravitySR"):
        creator.create("IndividualGravitySR", gp.PrimitiveTree, fitness=creator.FitnessMinGravitySR)


def _parse_function_set(function_set: str) -> set[str]:
    allowed = {"add", "sub", "mul", "div", "neg", "sqrt", "square"}
    parsed = {s.strip().lower() for s in str(function_set).split(",") if s.strip()}
    if not parsed:
        raise ValueError("function_set must contain at least one primitive")
    unknown = sorted(parsed - allowed)
    if unknown:
        raise ValueError(f"Unknown functions in --function-set: {unknown}. Allowed: {sorted(allowed)}")
    return parsed


def _build_pset(const_min: float, const_max: float, function_set: str, use_ephemeral_constants: bool):
    funcs = _parse_function_set(function_set)
    pset = gp.PrimitiveSet("MAIN", 3)
    pset.renameArguments(ARG0="x0", ARG1="x1", ARG2="x2")

    if "add" in funcs:
        pset.addPrimitive(operator.add, 2)
    if "sub" in funcs:
        pset.addPrimitive(operator.sub, 2)
    if "mul" in funcs:
        pset.addPrimitive(operator.mul, 2)
    if "div" in funcs:
        pset.addPrimitive(protected_div, 2)
    if "sqrt" in funcs:
        pset.addPrimitive(protected_sqrt, 1)
    if "square" in funcs:
        pset.addPrimitive(protected_square, 1)
    if "neg" in funcs:
        pset.addPrimitive(operator.neg, 1)

    if bool(use_ephemeral_constants):
        pset.addEphemeralConstant("randc", partial(random.uniform, float(const_min), float(const_max)))

    return pset


def _program_predict(func, X: np.ndarray) -> np.ndarray:
    y_pred = func(X[:, 0], X[:, 1], X[:, 2])
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_pred.ndim == 0:
        y_pred = np.full(X.shape[0], float(y_pred), dtype=np.float64)
    elif y_pred.shape != (X.shape[0],):
        y_pred = np.reshape(y_pred, (X.shape[0],))
    y_pred = np.where(np.isfinite(y_pred), y_pred, 1e6)
    return y_pred


def run_deap_once(
    *,
    X: np.ndarray,
    y: np.ndarray,
    generations: int,
    population_size: int,
    tournament_size: int,
    random_state: int,
    const_min: float,
    const_max: float,
    init_depth_min: int,
    init_depth_max: int,
    max_tree_height: int,
    cxpb: float,
    mutpb: float,
    complexity_penalty: float,
    function_set: str,
    use_ephemeral_constants: bool,
    workers: int = 1,
    X_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
) -> dict[str, Any]:
    _ensure_creator_types()
    random.seed(int(random_state))
    np.random.seed(int(random_state))

    pset = _build_pset(
        const_min=const_min,
        const_max=const_max,
        function_set=function_set,
        use_ephemeral_constants=use_ephemeral_constants,
    )

    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=int(init_depth_min), max_=int(init_depth_max))
    toolbox.register("individual", tools.initIterate, creator.IndividualGravitySR, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("compile", gp.compile, pset=pset)

    def eval_individual(individual):
        try:
            func = toolbox.compile(expr=individual)
            y_pred = _program_predict(func, X)
            mse = float(np.mean((y_pred - y) ** 2))
            if not np.isfinite(mse):
                mse = 1e30
            penalty = float(complexity_penalty) * float(len(individual))
            mse = mse + penalty
        except Exception:
            mse = 1e30
        return (mse,)

    toolbox.register("evaluate", eval_individual)
    toolbox.register("select", tools.selTournament, tournsize=int(tournament_size))
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)
    toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=int(max_tree_height)))
    toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=int(max_tree_height)))

    pool = None
    if int(workers) > 1:
        from multiprocessing.dummy import Pool as ThreadPool
        ctx = None
        pool = ThreadPool(processes=int(workers))
        toolbox.register("map", pool.map)

    pop = toolbox.population(n=int(population_size))
    hof = tools.HallOfFame(1)

    stats_fit = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats_size = tools.Statistics(len)
    mstats = tools.MultiStatistics(fitness=stats_fit, size=stats_size)
    mstats.register("avg", np.mean)
    mstats.register("std", np.std)
    mstats.register("min", np.min)
    mstats.register("max", np.max)

    _, logbook = algorithms.eaSimple(
        pop,
        toolbox,
        cxpb=float(cxpb),
        mutpb=float(mutpb),
        ngen=int(generations),
        stats=mstats,
        halloffame=hof,
        verbose=False,
    )
    if pool is not None:
        pool.close()
        pool.join()

    if len(hof) == 0:
        raise RuntimeError("DEAP hall of fame is empty after training")

    best_individual = hof[0]
    func = toolbox.compile(expr=best_individual)
    if X_eval is None or y_eval is None:
        X_eval = X
        y_eval = y

    y_pred = _program_predict(func, X_eval)
    metrics = compute_fit_metrics(y_eval, y_pred)

    return {
        "best_individual": best_individual,
        "logbook": logbook,
        "y_pred": y_pred,
        "equation_str": str(best_individual),
        "equation_complexity": int(len(best_individual)),
        "metrics": metrics,
    }


def _fit_deap_backend_once(
    *,
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    backend_args: DEAPArgs,
    X_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
) -> dict[str, Any]:
    return run_deap_once(
        X=X,
        y=y,
        generations=int(backend_args.niterations),
        population_size=int(backend_args.population_size),
        tournament_size=int(backend_args.tournament_size),
        random_state=int(seed),
        const_min=float(backend_args.const_min),
        const_max=float(backend_args.const_max),
        init_depth_min=int(backend_args.init_depth_min),
        init_depth_max=int(backend_args.init_depth_max),
        max_tree_height=int(backend_args.max_tree_height),
        cxpb=float(backend_args.cxpb),
        mutpb=float(backend_args.mutpb),
        complexity_penalty=float(backend_args.complexity_penalty),
        function_set=str(backend_args.function_set),
        use_ephemeral_constants=bool(backend_args.use_ephemeral_constants),
        workers=int(backend_args.workers),
        X_eval=X_eval,
        y_eval=y_eval,
    )


def _build_deap_backend_row_fields(backend_args: DEAPArgs) -> dict[str, Any]:
    return {
        "generations": int(backend_args.niterations),
        "population_size": int(backend_args.population_size),
        "tournament_size": int(backend_args.tournament_size),
        "const_min": float(backend_args.const_min),
        "const_max": float(backend_args.const_max),
        "init_depth_min": int(backend_args.init_depth_min),
        "init_depth_max": int(backend_args.init_depth_max),
        "max_tree_height": int(backend_args.max_tree_height),
        "cxpb": float(backend_args.cxpb),
        "mutpb": float(backend_args.mutpb),
        "complexity_penalty": float(backend_args.complexity_penalty),
        "function_set": str(backend_args.function_set),
        "use_ephemeral_constants": bool(backend_args.use_ephemeral_constants),
        "deap_workers": int(backend_args.workers),
    }


def run_gravity_deap_experiment(
    *,
    common_args: GravityCommonArgs,
    backend_args: DEAPArgs,
    shared_context: GravitySharedContext | None = None,
) -> dict[str, Any]:
    hooks = GravityBackendHooks(
        name="deap",
        fit_once=_fit_deap_backend_once,
        build_backend_row_fields=_build_deap_backend_row_fields,
        append_equations_table=append_deap_program_table,
        error_status="error_deap",
    )
    return run_gravity_experiment(common_args=common_args, backend_args=backend_args, backend_hooks=hooks, shared_context=shared_context)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Per-sequence temporal sparsity / fill-in experiment for gravity symbolic regression using DEAP GP."
        )
    )
    add_gravity_common_args(parser)
    parser.add_argument("--niterations", type=int, default=100)
    parser.add_argument("--population-size", type=int, default=500)
    parser.add_argument("--tournament-size", type=int, default=5)
    parser.add_argument("--const-min", type=float, default=-1.0)
    parser.add_argument("--const-max", type=float, default=1.0)
    parser.add_argument("--init-depth-min", type=int, default=1)
    parser.add_argument("--init-depth-max", type=int, default=3)
    parser.add_argument("--max-tree-height", type=int, default=17)
    parser.add_argument("--cxpb", type=float, default=0.7)
    parser.add_argument("--mutpb", type=float, default=0.2)
    parser.add_argument("--complexity-penalty", type=float, default=0.0)
    parser.add_argument("--function-set", type=str, default="add,sub,mul,sqrt,square")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--disable-ephemeral-constants", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    common_args = gravity_common_args_from_namespace(args)
    backend_args = DEAPArgs(
        niterations=int(args.niterations),
        population_size=int(args.population_size),
        tournament_size=int(args.tournament_size),
        const_min=float(args.const_min),
        const_max=float(args.const_max),
        init_depth_min=int(args.init_depth_min),
        init_depth_max=int(args.init_depth_max),
        max_tree_height=int(args.max_tree_height),
        cxpb=float(args.cxpb),
        mutpb=float(args.mutpb),
        complexity_penalty=float(args.complexity_penalty),
        function_set=str(args.function_set),
        use_ephemeral_constants=not bool(args.disable_ephemeral_constants),
        workers=int(args.workers),
    )
    run_gravity_deap_experiment(common_args=common_args, backend_args=backend_args)


if __name__ == "__main__":
    main()
