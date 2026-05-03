from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

try:
    from pysr import PySRRegressor
except Exception as e:
    raise RuntimeError(
        "PySR is not available in this environment. Install pysr first before running this script."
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


def _replace_var_names(expr, variable_names: list[str]) -> str:
    expr = str(expr)
    for i, name in enumerate(variable_names):
        expr = expr.replace(f"x{i}", name)
        expr = expr.replace(f"X{i}", name)
    return expr


def _best_equation_string(model: PySRRegressor, variable_names: list[str]) -> str:
    try:
        eq = model.sympy()
        return _replace_var_names(eq, variable_names)
    except Exception:
        pass

    try:
        best = model.get_best()
        if hasattr(best, "index") and "equation" in best.index:
            return _replace_var_names(best["equation"], variable_names)
        if isinstance(best, dict) and "equation" in best:
            return _replace_var_names(best["equation"], variable_names)
        return _replace_var_names(best, variable_names)
    except Exception:
        return "<unavailable>"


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
    Build separate regression rows for qx and qy from a center crop.

    qx features:
      Xx[:, 0] = dTdx
      Xx[:, 1] = k

    qy features:
      Xy[:, 0] = dTdy
      Xy[:, 1] = k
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

        Xx = np.column_stack([
            dTdx_c.ravel(),
            k_c.ravel(),
        ])
        Xy = np.column_stack([
            dTdy_c.ravel(),
            k_c.ravel(),
        ])

        yx = qx_c.ravel()
        yy = qy_c.ravel()

        mask_x = np.isfinite(Xx).all(axis=1) & np.isfinite(yx)
        mask_y = np.isfinite(Xy).all(axis=1) & np.isfinite(yy)

        Xx_all.append(Xx[mask_x])
        yx_all.append(yx[mask_x])

        Xy_all.append(Xy[mask_y])
        yy_all.append(yy[mask_y])

    Xx = np.concatenate(Xx_all, axis=0)
    yx = np.concatenate(yx_all, axis=0)
    Xy = np.concatenate(Xy_all, axis=0)
    yy = np.concatenate(yy_all, axis=0)

    return Xx, yx, Xy, yy


def _fit_single_target(
    X: np.ndarray,
    y: np.ndarray,
    variable_names: list[str],
    *,
    niterations: int,
    population_size: int,
    random_state: int,
    parsimony: float,
    maxsize: int,
    model_selection: str,
) -> dict:
    model = PySRRegressor(
        niterations=int(niterations),
        populations=8,
        population_size=int(population_size),
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["neg"],
        model_selection=str(model_selection),
        parsimony=float(parsimony),
        maxsize=int(maxsize),
        verbosity=0,
        random_state=int(random_state),
        deterministic=True,
        parallelism="serial",
    )

    model.fit(X, y, variable_names=variable_names)
    y_pred = np.asarray(model.predict(X), dtype=np.float64).reshape(-1)

    mse = float(np.mean((y_pred - y) ** 2))
    mae = float(np.mean(np.abs(y_pred - y)))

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
        "equation": _best_equation_string(model, variable_names),
        "complexity": complexity,
        "mse": mse,
        "mae": mae,
        "n_train": int(X.shape[0]),
    }


def fit_pysr_from_rows(
    Xx_train: np.ndarray,
    yx_train: np.ndarray,
    Xy_train: np.ndarray,
    yy_train: np.ndarray,
    *,
    niterations: int = 100,
    population_size: int = 50,
    random_state: int = 0,
    parsimony: float = 0.0,
    maxsize: int = 30,
    model_selection: str = "best",
    Xx_eval: np.ndarray | None = None,
    yx_eval: np.ndarray | None = None,
    Xy_eval: np.ndarray | None = None,
    yy_eval: np.ndarray | None = None,
):
    qx_variable_names = ["dTdx", "k"]
    qy_variable_names = ["dTdy", "k"]

    qx_fit = _fit_single_target(
        Xx_train,
        yx_train,
        qx_variable_names,
        niterations=niterations,
        population_size=population_size,
        random_state=random_state,
        parsimony=parsimony,
        maxsize=maxsize,
        model_selection=model_selection,
    )
    qy_fit = _fit_single_target(
        Xy_train,
        yy_train,
        qy_variable_names,
        niterations=niterations,
        population_size=population_size,
        random_state=random_state + 1,
        parsimony=parsimony,
        maxsize=maxsize,
        model_selection=model_selection,
    )

    if Xx_eval is None:
        Xx_eval, yx_eval = Xx_train, yx_train
    if Xy_eval is None:
        Xy_eval, yy_eval = Xy_train, yy_train

    qx_pred_eval = np.asarray(qx_fit["model"].predict(Xx_eval), dtype=np.float64)
    qy_pred_eval = np.asarray(qy_fit["model"].predict(Xy_eval), dtype=np.float64)

    qx_metrics = compute_standard_regression_metrics(yx_eval, qx_pred_eval)
    qy_metrics = compute_standard_regression_metrics(yy_eval, qy_pred_eval)
    qx_mse = float(qx_metrics["mse"])
    qy_mse = float(qy_metrics["mse"])
    q_mse = 0.5 * (qx_mse + qy_mse)

    qx_mae = float(qx_metrics["mae"])
    qy_mae = float(qy_metrics["mae"])
    q_mae = 0.5 * (qx_mae + qy_mae)

    return {
        "est_qx": qx_fit["model"],
        "est_qy": qy_fit["model"],
        "qx_expression": qx_fit["equation"],
        "qy_expression": qy_fit["equation"],
        "qx_complexity": qx_fit["complexity"],
        "qy_complexity": qy_fit["complexity"],
        "qx_pred_eval": qx_pred_eval,
        "qy_pred_eval": qy_pred_eval,
        "qx_mse": qx_mse,
        "qy_mse": qy_mse,
        "q_mse": q_mse,
        "qx_mae": qx_mae,
        "qy_mae": qy_mae,
        "q_mae": q_mae,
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
        "pysr_model_selection": str(model_selection),
    }


@dataclass
class HeatPySRArgs:
    niterations: int
    population_size: int
    parsimony: float
    maxsize: int
    model_selection: str = "best"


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
    backend_args: HeatPySRArgs,
):
    Xx_train, yx_train, Xy_train, yy_train = build_sr_rows(
        T_train, k_train, qx_train, qy_train, dx=dx, crop_h=crop_h, crop_w=crop_w
    )
    Xx_eval, yx_eval, Xy_eval, yy_eval = build_sr_rows(
        T_eval, k_eval, qx_eval, qy_eval, dx=dx, crop_h=crop_h, crop_w=crop_w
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

    out = fit_pysr_from_rows(
        Xx_train=Xx_train,
        yx_train=yx_train,
        Xy_train=Xy_train,
        yy_train=yy_train,
        Xx_eval=Xx_eval,
        yx_eval=yx_eval,
        Xy_eval=Xy_eval,
        yy_eval=yy_eval,
        niterations=int(backend_args.niterations),
        population_size=int(backend_args.population_size),
        random_state=int(seed),
        parsimony=float(backend_args.parsimony),
        maxsize=int(backend_args.maxsize),
        model_selection=str(backend_args.model_selection),
    )

    return {
        **out,
        "selected_points": int(min(len(yx_train), len(yy_train))),
    }


def _backend_fields(args: HeatPySRArgs):
    return {
        "niterations": int(args.niterations),
        "population_size": int(args.population_size),
        "parsimony": float(args.parsimony),
        "maxsize": int(args.maxsize),
        "pysr_model_selection": str(args.model_selection),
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
                "variant": str(variant),
                "component": component,
                "selection_mode": str(selection_mode),
                "selection_value": int(selection_value),
                "selected_points": int(selected_points),
                "budget_mode": str(budget_mode),
                "budget_target_points": int(budget_target_points),
                "common_budget": int(common_budget),
                "pysr_model_selection": str(fit_output.get("pysr_model_selection", "")),
                "equation_str": str(expr),
                "mse": float(mse),
            },
        )


def run_heat_pysr_experiment(*, common_args: HeatCommonArgs, backend_args: HeatPySRArgs):
    hooks = HeatBackendHooks(
        name="pysr",
        fit_once=_fit_once,
        build_backend_row_fields=_backend_fields,
        append_equations_table=_append_equations_table,
        error_status="error_pysr",
    )
    return run_heat_experiment(common_args=common_args, backend_args=backend_args, backend_hooks=hooks)


def build_parser():
    p = argparse.ArgumentParser(description="Heat conduction sparsity/top-up experiment with PySR.")
    add_heat_common_args(p)
    p.add_argument("--niterations", type=int, default=100)
    p.add_argument("--population-size", type=int, default=50)
    p.add_argument("--parsimony", type=float, default=0.0)
    p.add_argument("--maxsize", type=int, default=30)
    p.add_argument(
        "--pysr-model-selection",
        type=str,
        default="best",
        choices=["best"],
        help="PySR model-selection policy for the final equation",
    )
    return p


def main():
    args = build_parser().parse_args()
    common_args = heat_common_args_from_namespace(args)
    backend_args = HeatPySRArgs(
        niterations=int(args.niterations),
        population_size=int(args.population_size),
        parsimony=float(args.parsimony),
        maxsize=int(args.maxsize),
        model_selection=str(args.pysr_model_selection),
    )
    run_heat_pysr_experiment(common_args=common_args, backend_args=backend_args)


if __name__ == "__main__":
    main()