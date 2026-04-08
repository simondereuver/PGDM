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

from ..common_utils.csv_utils import append_csv_row, safe_scalar
from ..common_utils.experiment_utils import compute_fit_metrics
from ..ns_utils.ns_experiment_runner import (
    NSBackendHooks,
    NSCommonArgs,
    add_ns_common_args,
    ns_common_args_from_namespace,
    run_ns_experiment,
)


@dataclass
class PySRArgs:
    niterations: int
    population_size: int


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
    model: PySRRegressor = fit_output["model"]

    try:
        eq_df = model.equations_
    except Exception:
        return
    if eq_df is None:
        return

    try:
        eq_df = eq_df.reset_index(drop=True).copy()
    except Exception:
        return

    removed_str = ";".join(str(int(i)) for i in np.asarray(removed_idx, dtype=np.int64).tolist())
    kept_str = ";".join(str(int(i)) for i in np.asarray(kept_idx, dtype=np.int64).tolist())

    for rank, rec in enumerate(eq_df.to_dict(orient="records")):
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
            "equation_rank": int(rank),
        }
        for k, v in rec.items():
            row[str(k)] = safe_scalar(v)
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
) -> dict[str, Any]:
    model = PySRRegressor(
        niterations=int(niterations),
        populations=8,
        population_size=int(population_size),
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["neg"],
        model_selection="best",
        verbosity=0,
        random_state=int(random_state),
        deterministic=True,
        parallelism="serial",
    )
    model.fit(X, y)
    y_pred = np.asarray(model.predict(X), dtype=np.float64)
    metrics = compute_fit_metrics(y, y_pred)
    equation_str = extract_best_equation_string(model)
    return {
        "model": model,
        "y_pred": y_pred,
        "equation_str": equation_str,
        "metrics": metrics,
    }


def _fit_pysr_backend_once(
    *,
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    backend_args: PySRArgs,
) -> dict[str, Any]:
    return run_pysr_once(
        X=X,
        y=y,
        niterations=int(backend_args.niterations),
        population_size=int(backend_args.population_size),
        random_state=int(seed),
    )


def _build_pysr_backend_row_fields(backend_args: PySRArgs) -> dict[str, Any]:
    return {
        "niterations": int(backend_args.niterations),
        "population_size": int(backend_args.population_size),
    }


def run_ns_pysr_experiment(
    *,
    common_args: NSCommonArgs,
    backend_args: PySRArgs,
) -> dict[str, Any]:
    hooks = NSBackendHooks(
        name="pysr",
        fit_once=_fit_pysr_backend_once,
        build_backend_row_fields=_build_pysr_backend_row_fields,
        append_equations_table=append_pysr_equations_table,
        error_status="error_pysr",
    )
    return run_ns_experiment(
        common_args=common_args,
        backend_args=backend_args,
        backend_hooks=hooks,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Per-sequence temporal sparsity / fill-in experiment for NS symbolic regression using PySR."
        )
    )
    add_ns_common_args(parser)
    parser.add_argument("--niterations", type=int, default=100)
    parser.add_argument("--population-size", type=int, default=50)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    common_args = ns_common_args_from_namespace(args)
    backend_args = PySRArgs(
        niterations=int(args.niterations),
        population_size=int(args.population_size),
    )

    run_ns_pysr_experiment(common_args=common_args, backend_args=backend_args)


if __name__ == "__main__":
    main()