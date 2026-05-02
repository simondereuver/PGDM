from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    from gplearn.genetic import SymbolicRegressor
    from gplearn.functions import make_function
except Exception as e:
    raise RuntimeError(
        "gplearn is not available in this environment. Install gplearn first before running this script."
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


def protected_square(x):
    arr = np.asarray(x, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        out = arr * arr
    out = np.where(np.isfinite(out), out, 1e12)
    return out


SQUARE_FUNCTION = make_function(function=protected_square, name="square", arity=1)


@dataclass
class GPLearnArgs:
    niterations: int
    population_size: int
    tournament_size: int
    parsimony_coefficient: float
    const_min: float
    const_max: float
    init_depth_min: int
    init_depth_max: int
    gp_n_jobs: int
    gp_verbose: int


def append_gplearn_program_table(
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
    model: SymbolicRegressor = fit_output["model"]
    prog = getattr(model, "_program", None)
    if prog is None:
        return

    removed_str = ";".join(str(int(i)) for i in np.asarray(removed_idx, dtype=np.int64).tolist())
    kept_str = ";".join(str(int(i)) for i in np.asarray(kept_idx, dtype=np.int64).tolist())
    run_details = getattr(model, "run_details_", {}) or {}
    last_idx = -1

    def _last(name: str, default: Any = "") -> Any:
        vals = run_details.get(name, None)
        if isinstance(vals, (list, tuple)) and len(vals) > 0:
            return safe_scalar(vals[last_idx])
        return default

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
        "equation_str": str(prog),
        "program_length": safe_scalar(getattr(prog, "length_", len(getattr(prog, "program", [])))),
        "raw_fitness": safe_scalar(getattr(prog, "raw_fitness_", "")),
        "fitness": safe_scalar(getattr(prog, "fitness_", "")),
        "generation": _last("generation", ""),
        "average_length": _last("average_length", ""),
        "average_fitness": _last("average_fitness", ""),
        "best_length": _last("best_length", ""),
        "best_fitness": _last("best_fitness", ""),
        "best_oob_fitness": _last("best_oob_fitness", ""),
        "generation_time": _last("generation_time", ""),
    }
    append_csv_row(csv_path, row)


def extract_best_equation_string(model: SymbolicRegressor) -> str:
    prog = getattr(model, "_program", None)
    return "" if prog is None else str(prog)


def run_gplearn_once(
    *,
    X: np.ndarray,
    y: np.ndarray,
    generations: int,
    population_size: int,
    tournament_size: int,
    random_state: int,
    parsimony_coefficient: float,
    const_min: float,
    const_max: float,
    init_depth_min: int,
    init_depth_max: int,
    n_jobs: int,
    verbose: int,
    X_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
) -> dict[str, Any]:
    model = SymbolicRegressor(
        population_size=int(population_size),
        generations=int(generations),
        tournament_size=int(tournament_size),
        stopping_criteria=0.0,
        const_range=(float(const_min), float(const_max)),
        init_depth=(int(init_depth_min), int(init_depth_max)),
        init_method="half and half",
        function_set=("add", "sub", "mul", "sqrt", SQUARE_FUNCTION),
        metric="mse",
        parsimony_coefficient=float(parsimony_coefficient),
        p_crossover=0.7,
        p_subtree_mutation=0.1,
        p_hoist_mutation=0.05,
        p_point_mutation=0.1,
        p_point_replace=0.05,
        max_samples=0.7,
        feature_names=["x0", "x1", "x2"],
        warm_start=False,
        low_memory=False,
        n_jobs=int(n_jobs),
        verbose=int(verbose),
        random_state=int(random_state),
    )
    model.fit(X, y)
    if X_eval is None or y_eval is None:
        X_eval = X
        y_eval = y

    y_pred = np.asarray(model.predict(X_eval), dtype=np.float64)
    metrics = compute_fit_metrics(y_eval, y_pred)
    equation_str = extract_best_equation_string(model)
    complexity = ""
    prog = getattr(model, "_program", None)
    if prog is not None:
        complexity = int(getattr(prog, "length_", len(getattr(prog, "program", []))))
    return {
        "model": model,
        "y_pred": y_pred,
        "equation_str": equation_str,
        "equation_complexity": complexity,
        "metrics": metrics,
    }


def _fit_gplearn_backend_once(
    *,
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    backend_args: GPLearnArgs,
    X_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
) -> dict[str, Any]:
    return run_gplearn_once(
        X=X,
        y=y,
        generations=int(backend_args.niterations),
        population_size=int(backend_args.population_size),
        tournament_size=int(backend_args.tournament_size),
        random_state=int(seed),
        parsimony_coefficient=float(backend_args.parsimony_coefficient),
        const_min=float(backend_args.const_min),
        const_max=float(backend_args.const_max),
        init_depth_min=int(backend_args.init_depth_min),
        init_depth_max=int(backend_args.init_depth_max),
        n_jobs=int(backend_args.gp_n_jobs),
        verbose=int(backend_args.gp_verbose),
        X_eval=X_eval,
        y_eval=y_eval,
    )


def _build_gplearn_backend_row_fields(backend_args: GPLearnArgs) -> dict[str, Any]:
    return {
        "generations": int(backend_args.niterations),
        "population_size": int(backend_args.population_size),
        "tournament_size": int(backend_args.tournament_size),
        "parsimony_coefficient": float(backend_args.parsimony_coefficient),
        "const_min": float(backend_args.const_min),
        "const_max": float(backend_args.const_max),
        "init_depth_min": int(backend_args.init_depth_min),
        "init_depth_max": int(backend_args.init_depth_max),
        "gp_n_jobs": int(backend_args.gp_n_jobs),
        "gp_verbose": int(backend_args.gp_verbose),
    }


def run_gravity_gplearn_experiment(
    *,
    common_args: GravityCommonArgs,
    backend_args: GPLearnArgs,
    shared_context: GravitySharedContext | None = None,
) -> dict[str, Any]:
    hooks = GravityBackendHooks(
        name="gplearn",
        fit_once=_fit_gplearn_backend_once,
        build_backend_row_fields=_build_gplearn_backend_row_fields,
        append_equations_table=append_gplearn_program_table,
        error_status="error_gplearn",
    )
    return run_gravity_experiment(common_args=common_args, backend_args=backend_args, backend_hooks=hooks, shared_context=shared_context)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Per-sequence temporal sparsity / fill-in experiment for gravity symbolic regression using gplearn."
        )
    )
    add_gravity_common_args(parser)
    parser.add_argument("--niterations", type=int, default=100)
    parser.add_argument("--population-size", type=int, default=500)
    parser.add_argument("--tournament-size", type=int, default=20)
    parser.add_argument("--parsimony-coefficient", type=float, default=0.001)
    parser.add_argument("--const-min", type=float, default=-1.0)
    parser.add_argument("--const-max", type=float, default=1.0)
    parser.add_argument("--init-depth-min", type=int, default=2)
    parser.add_argument("--init-depth-max", type=int, default=6)
    parser.add_argument("--gp-n-jobs", type=int, default=1)
    parser.add_argument("--gp-verbose", type=int, default=0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    common_args = gravity_common_args_from_namespace(args)
    backend_args = GPLearnArgs(
        niterations=int(args.niterations),
        population_size=int(args.population_size),
        tournament_size=int(args.tournament_size),
        parsimony_coefficient=float(args.parsimony_coefficient),
        const_min=float(args.const_min),
        const_max=float(args.const_max),
        init_depth_min=int(args.init_depth_min),
        init_depth_max=int(args.init_depth_max),
        gp_n_jobs=int(args.gp_n_jobs),
        gp_verbose=int(args.gp_verbose),
    )
    run_gravity_gplearn_experiment(common_args=common_args, backend_args=backend_args)


if __name__ == "__main__":
    main()
