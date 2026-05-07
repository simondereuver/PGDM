from __future__ import annotations

import numpy as np
from gplearn.genetic import SymbolicRegressor


def _pretty_expr(expr: str, variable_names: list[str]) -> str:
    expr = str(expr)
    for i, name in enumerate(variable_names):
        expr = expr.replace(f"X{i}", name)
    expr = expr.replace("inv_r1", "(1/r1)")
    expr = expr.replace("inv_r2", "(1/r2)")
    return expr


def fit_gp_from_rows(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    variable_names: list[str],
    random_state: int = 0,
) -> dict:
    est = SymbolicRegressor(
        population_size=3000,
        generations=30,
        function_set=("add", "sub", "mul", "div", "neg"),
        parsimony_coefficient=0.001,
        max_samples=0.8,
        verbose=0,
        random_state=int(random_state),
    )
    est.fit(X_train, y_train)

    y_pred = np.asarray(est.predict(X_eval), dtype=np.float64).reshape(-1)
    mse = float(np.mean((y_pred - y_eval) ** 2))
    mae = float(np.mean(np.abs(y_pred - y_eval)))

    return {
        "expression": _pretty_expr(est._program, variable_names),
        "mse": mse,
        "mae": mae,
        "n_train": int(len(y_train)),
        "n_eval": int(len(y_eval)),
        "model": est,
    }