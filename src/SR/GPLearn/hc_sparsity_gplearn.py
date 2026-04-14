from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

try:
    from gplearn.genetic import SymbolicRegressor
except Exception as e:
    raise RuntimeError(
        "gplearn is not available in this environment. Install gplearn first before running this script."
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
    expr = expr.replace("X0", "dTdx")
    expr = expr.replace("X1", "dTdy")
    expr = expr.replace("X2", "k")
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
    Shared feature matrix for both targets using a center crop:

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


def _fit_gp(
    X: np.ndarray,
    y: np.ndarray,
    *,
    random_state: int,
    population_size: int,
    generations: int,
) -> SymbolicRegressor:
    est = SymbolicRegressor(
        population_size=int(population_size),
        generations=int(generations),
        function_set=("add", "sub", "mul", "div", "neg"),
        parsimony_coefficient=0.01,
        max_samples=0.8,
        random_state=int(random_state),
        verbose=0,
    )
    est.fit(X, y)
    return est


def fit_gp_from_rows(
    Xx_train: np.ndarray,
    yx_train: np.ndarray,
    Xy_train: np.ndarray,
    yy_train: np.ndarray,
    Xx_eval: np.ndarray | None = None,
    yx_eval: np.ndarray | None = None,
    Xy_eval: np.ndarray | None = None,
    yy_eval: np.ndarray | None = None,
    *,
    population_size: int,
    generations: int,
    random_state: int,
):
    est_qx = _fit_gp(
        Xx_train,
        yx_train,
        random_state=int(random_state),
        population_size=population_size,
        generations=generations,
    )
    est_qy = _fit_gp(
        Xy_train,
        yy_train,
        random_state=int(random_state) + 1,
        population_size=population_size,
        generations=generations,
    )

    if Xx_eval is None:
        Xx_eval, yx_eval = Xx_train, yx_train
    if Xy_eval is None:
        Xy_eval, yy_eval = Xy_train, yy_train

    qx_pred_eval = np.asarray(est_qx.predict(Xx_eval), dtype=np.float64)
    qy_pred_eval = np.asarray(est_qy.predict(Xy_eval), dtype=np.float64)

    qx_metrics = compute_standard_regression_metrics(yx_eval, qx_pred_eval)
    qy_metrics = compute_standard_regression_metrics(yy_eval, qy_pred_eval)
    qx_mse = float(qx_metrics["mse"])
    qy_mse = float(qy_metrics["mse"])
    q_mse = 0.5 * (qx_mse + qy_mse)

    return {
        "est_qx": est_qx,
        "est_qy": est_qy,
        "qx_expression": _pretty_expr(est_qx._program),
        "qy_expression": _pretty_expr(est_qy._program),
        "qx_complexity": int(getattr(est_qx._program, "length_", len(getattr(est_qx._program, "program", [])))),
        "qy_complexity": int(getattr(est_qy._program, "length_", len(getattr(est_qy._program, "program", [])))),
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
class HeatGPLearnArgs:
    population_size: int
    generations: int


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
    backend_args: HeatGPLearnArgs,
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

    out = fit_gp_from_rows(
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
    )

    return {
        **out,
        "selected_points": int(min(len(yx_train), len(yy_train))),
    }


def _backend_fields(args: HeatGPLearnArgs):
    return {
        "population_size": int(args.population_size),
        "generations": int(args.generations),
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


def run_heat_gplearn_experiment(*, common_args: HeatCommonArgs, backend_args: HeatGPLearnArgs):
    hooks = HeatBackendHooks(
        name="gplearn",
        fit_once=_fit_once,
        build_backend_row_fields=_backend_fields,
        append_equations_table=_append_equations_table,
        error_status="error_gplearn",
    )
    return run_heat_experiment(common_args=common_args, backend_args=backend_args, backend_hooks=hooks)


def build_parser():
    p = argparse.ArgumentParser(description="Heat conduction sparsity/top-up experiment with gplearn.")
    add_heat_common_args(p)
    p.add_argument("--population-size", type=int, default=3000)
    p.add_argument("--generations", type=int, default=30)
    return p


def main():
    args = build_parser().parse_args()
    common_args = heat_common_args_from_namespace(args)
    backend_args = HeatGPLearnArgs(
        population_size=int(args.population_size),
        generations=int(args.generations),
    )
    run_heat_gplearn_experiment(common_args=common_args, backend_args=backend_args)


if __name__ == "__main__":
    main()