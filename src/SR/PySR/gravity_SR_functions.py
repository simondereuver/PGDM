from __future__ import annotations

import numpy as np

try:
    from pysr import PySRRegressor
except Exception as e:
    raise RuntimeError(
        "PySR is not available in this environment. Install pysr first before using gravity PySR."
    ) from e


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
    phi,
    rho,
    dx: float = 1.0,
    crop: int = 2,
):
    phi_seq = np.asarray(_as_time_seq(phi, "phi"), dtype=np.float32)
    rho_seq = np.asarray(_as_time_seq(rho, "rho"), dtype=np.float32)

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


def fit_pysr_from_rows(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    niterations: int = 100,
    population_size: int = 50,
    random_state: int = 0,
    X_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
):
    variable_names = ["rho_c"]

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

    if X_eval is None:
        X_eval, y_eval = X_train, y_train

    y_pred = np.asarray(model.predict(X_eval), dtype=np.float64).reshape(-1)
    mse = float(np.mean((y_pred - y_eval) ** 2))
    mae = float(np.mean(np.abs(y_pred - y_eval)))

    return {
        "est": model,
        "expression": _best_equation_string(model, variable_names),
        "pred_eval": y_pred,
        "mse": mse,
        "mae": mae,
        "n_train": int(len(y_train)),
        "n_eval": int(len(y_eval)),
    }


def pysr_learn_gravity_poisson_gp(
    phi,
    rho,
    dx: float = 1.0,
    crop: int = 2,
    niterations: int = 100,
    population_size: int = 50,
    random_state: int = 0,
):
    X, y = build_sr_rows(phi, rho, dx=dx, crop=crop)
    return fit_pysr_from_rows(
        X_train=X,
        y_train=y,
        niterations=niterations,
        population_size=population_size,
        random_state=random_state,
    )


def compare_gt_vs_augmented_gravity_pysr(
    phi_gt,
    rho_gt,
    phi_pred,
    rho_pred,
    dx: float = 1.0,
    crop: int = 2,
    eval_on_gt: bool = True,
    niterations: int = 100,
    population_size: int = 50,
    random_state: int = 0,
):
    X_gt, y_gt = build_sr_rows(phi_gt, rho_gt, dx=dx, crop=crop)
    X_pr, y_pr = build_sr_rows(phi_pred, rho_pred, dx=dx, crop=crop)

    X_aug = np.concatenate([X_gt, X_pr], axis=0)
    y_aug = np.concatenate([y_gt, y_pr], axis=0)

    if eval_on_gt:
        X_eval, y_eval = X_gt, y_gt
    else:
        X_eval = y_eval = None

    gt_only = fit_pysr_from_rows(
        X_train=X_gt,
        y_train=y_gt,
        X_eval=X_eval,
        y_eval=y_eval,
        niterations=niterations,
        population_size=population_size,
        random_state=random_state,
    )
    augmented = fit_pysr_from_rows(
        X_train=X_aug,
        y_train=y_aug,
        X_eval=X_eval,
        y_eval=y_eval,
        niterations=niterations,
        population_size=population_size,
        random_state=random_state,
    )

    return {
        "gt_only": gt_only,
        "augmented": augmented,
        "n_gt": int(len(y_gt)),
        "n_pred": int(len(y_pr)),
        "n_aug": int(len(y_aug)),
    }