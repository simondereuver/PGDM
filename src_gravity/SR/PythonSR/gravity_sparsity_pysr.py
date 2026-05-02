from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    from pysr import PySRRegressor
except Exception as e:
    raise RuntimeError(
        "PySR is not available in this environment. Install pysr first before running this script."
    ) from e

from ..common_utils.csv_utils import append_csv_row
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
class PySRArgs:
    niterations: int
    population_size: int
    parsimony: float = 0.0
    maxsize: int = 30
    model_selection: str = "best"
    procs: int = 1
    parallelism: str = "serial"


def append_pysr_equations_table(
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
    equation_str = fit_output.get("equation_str", "")
    if not equation_str:
        return

    removed_str = ";".join(str(int(i)) for i in np.asarray(removed_idx, dtype=np.int64).tolist())
    kept_str = ";".join(str(int(i)) for i in np.asarray(kept_idx, dtype=np.int64).tolist())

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
        "pysr_model_selection": str(fit_output.get("pysr_model_selection", "")),
        "equation_str": str(equation_str),
    }
    append_csv_row(csv_path, row)


def extract_best_equation_string(model: PySRRegressor) -> str:
    try:
        best = model.get_best()
    except Exception:
        return ""

    if best is None:
        return ""

    if isinstance(best, dict):
        for key in ("sympy_format", "equation", "lambda_format"):
            if key in best:
                return str(best[key])
        return str(best)

    for key in ("sympy_format", "equation", "lambda_format"):
        try:
            if key in best.index:
                return str(best[key])
        except Exception:
            pass

    return str(best)


def run_pysr_once(
    *,
    X: np.ndarray,
    y: np.ndarray,
    niterations: int,
    population_size: int,
    random_state: int,
    model_selection: str,
    procs: int = 1,
    parallelism: str = "serial",
    parsimony: float = 0.0,
    maxsize: int = 30,
    X_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
) -> dict[str, Any]:
    parallelism = str(parallelism).lower()
    if parallelism not in {"serial", "multiprocessing", "multithreading"}:
        raise ValueError(f"Unsupported PySR parallelism={parallelism!r}")

    model_kwargs = dict(
        niterations=int(niterations),
        populations=8,
        population_size=int(population_size),
        binary_operators=["+", "-", "*"],
        unary_operators=["sqrt", "square"],
        model_selection=str(model_selection),
        parsimony=float(parsimony),
        maxsize=int(maxsize),
        verbosity=0,
        random_state=int(random_state),
        deterministic=(parallelism == "serial"),
        parallelism=parallelism,
    )
    if int(procs) > 1:
        model_kwargs["procs"] = int(procs)

    try:
        model = PySRRegressor(**model_kwargs)
    except TypeError:
        model_kwargs.pop("procs", None)
        model = PySRRegressor(**model_kwargs)
    model.fit(X, y, variable_names=["x0", "x1", "x2"])
    if X_eval is None or y_eval is None:
        X_eval = X
        y_eval = y

    y_pred = np.asarray(model.predict(X_eval), dtype=np.float64)
    metrics = compute_fit_metrics(y_eval, y_pred)
    equation_str = extract_best_equation_string(model)

    complexity = ""
    try:
        best = model.get_best()
        if isinstance(best, dict) and "complexity" in best:
            complexity = int(best["complexity"])
        elif hasattr(best, "index") and "complexity" in best.index:
            complexity = int(best["complexity"])
    except Exception:
        pass

    return {
        "model": model,
        "y_pred": y_pred,
        "equation_str": equation_str,
        "equation_complexity": complexity,
        "metrics": metrics,
        "pysr_model_selection": str(model_selection),
    }


def _fit_pysr_backend_once(
    *,
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    backend_args: PySRArgs,
    X_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
) -> dict[str, Any]:
    return run_pysr_once(
        X=X,
        y=y,
        niterations=int(backend_args.niterations),
        population_size=int(backend_args.population_size),
        random_state=int(seed),
        model_selection=str(backend_args.model_selection),
        procs=int(backend_args.procs),
        parallelism=str(backend_args.parallelism),
        parsimony=float(backend_args.parsimony),
        maxsize=int(backend_args.maxsize),
        X_eval=X_eval,
        y_eval=y_eval,
    )


def _build_pysr_backend_row_fields(backend_args: PySRArgs) -> dict[str, Any]:
    return {
        "niterations": int(backend_args.niterations),
        "population_size": int(backend_args.population_size),
        "parsimony": float(backend_args.parsimony),
        "maxsize": int(backend_args.maxsize),
        "pysr_model_selection": str(backend_args.model_selection),
        "pysr_procs": int(backend_args.procs),
        "pysr_parallelism": str(backend_args.parallelism),
    }


def run_gravity_pysr_experiment(
    *,
    common_args: GravityCommonArgs,
    backend_args: PySRArgs,
    shared_context: GravitySharedContext | None = None,
) -> dict[str, Any]:
    hooks = GravityBackendHooks(
        name="pysr",
        fit_once=_fit_pysr_backend_once,
        build_backend_row_fields=_build_pysr_backend_row_fields,
        append_equations_table=append_pysr_equations_table,
        error_status="error_pysr",
    )
    return run_gravity_experiment(common_args=common_args, backend_args=backend_args, backend_hooks=hooks, shared_context=shared_context)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Per-sequence temporal sparsity / fill-in experiment for gravity symbolic regression using PySR."
        )
    )
    add_gravity_common_args(parser)
    parser.add_argument("--niterations", type=int, default=100)
    parser.add_argument("--population-size", type=int, default=50)
    parser.add_argument("--parsimony", type=float, default=0.0)
    parser.add_argument("--maxsize", type=int, default=30)
    parser.add_argument(
        "--pysr-model-selection",
        type=str,
        default="best",
        choices=["best"],
        help="PySR model-selection policy for the final equation",
    )
    parser.add_argument("--procs", type=int, default=1, help="PySR worker processes. Use with --parallelism multiprocessing.")
    parser.add_argument("--parallelism", type=str, default="serial", choices=["serial", "multiprocessing", "multithreading"])
    return parser


def main() -> None:
    args = build_parser().parse_args()
    common_args = gravity_common_args_from_namespace(args)
    backend_args = PySRArgs(
        niterations=int(args.niterations),
        population_size=int(args.population_size),
        parsimony=float(args.parsimony),
        maxsize=int(args.maxsize),
        model_selection=str(args.pysr_model_selection),
        procs=int(args.procs),
        parallelism=str(args.parallelism),
    )
    run_gravity_pysr_experiment(common_args=common_args, backend_args=backend_args)


if __name__ == "__main__":
    main()
