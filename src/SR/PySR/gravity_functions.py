from __future__ import annotations

import numpy as np

try:
    from pysr import PySRRegressor
except Exception as e:
    raise RuntimeError(
        "PySR is not available in this environment. Install pysr before using gravity PySR."
    ) from e


def _replace_var_names(expr: str, variable_names: list[str]) -> str:
    expr = str(expr)
    for i, name in enumerate(variable_names):
        expr = expr.replace(f"x{i}", name)
        expr = expr.replace(f"X{i}", name)
    expr = expr.replace("inv_r1", "(1/r1)")
    expr = expr.replace("inv_r2", "(1/r2)")
    return expr


def _best_equation_string(model: PySRRegressor, variable_names: list[str]) -> str:
    try:
        return _replace_var_names(model.sympy(), variable_names)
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


def fit_pysr_from_rows(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    variable_names: list[str],
    niterations: int = 100,
    population_size: int = 50,
    random_state: int = 0,
) -> dict:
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
        variable_names=variable_names,
    )

    model.fit(X_train, y_train)

    y_pred = np.asarray(model.predict(X_eval), dtype=np.float64).reshape(-1)
    mse = float(np.mean((y_pred - y_eval) ** 2))
    mae = float(np.mean(np.abs(y_pred - y_eval)))

    return {
        "expression": _best_equation_string(model, variable_names),
        "mse": mse,
        "mae": mae,
        "n_train": int(len(y_train)),
        "n_eval": int(len(y_eval)),
        "model": model,
    }