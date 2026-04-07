from __future__ import annotations

import numpy as np
from gplearn.genetic import SymbolicRegressor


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


def _pretty_expr(expr: str) -> str:
    expr = str(expr)
    expr = expr.replace("X0", "rho_c")
    return expr


def _fit_gp(X: np.ndarray, y: np.ndarray, random_state: int) -> SymbolicRegressor:
    est = SymbolicRegressor(
        population_size=3000,
        generations=30,
        function_set=("add", "sub", "mul", "div", "neg"),
        parsimony_coefficient=0.01,
        max_samples=0.8,
        random_state=random_state,
        verbose=0,
    )
    est.fit(X, y)
    return est


def build_sr_rows(
    phi,
    rho,
    dx: float = 1.0,
    crop: int = 2,
):
    """
    Build rows for learning:
        lap(phi) = f(rho_c)

    where rho_c = rho - mean(rho) per frame.

    Inputs
    ------
    phi, rho:
      - (H, W), or
      - (T, H, W)

    Returns
    -------
    X, y
      X[:,0] = rho_centered
      y      = laplacian(phi)
    """
    phi_seq = _as_time_seq(phi, "phi")
    rho_seq = _as_time_seq(rho, "rho")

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


def fit_gp_from_rows(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
):
    est = _fit_gp(X_train, y_train, random_state=0)

    if X_eval is None:
        X_eval, y_eval = X_train, y_train

    y_pred = est.predict(X_eval)

    mse = float(np.mean((y_pred - y_eval) ** 2))
    mae = float(np.mean(np.abs(y_pred - y_eval)))

    return {
        "est": est,
        "expression": _pretty_expr(est._program),
        "pred_eval": y_pred,
        "mse": mse,
        "mae": mae,
        "n_train": int(len(y_train)),
        "n_eval": int(len(y_eval)),
    }


def gp_learn_gravity_poisson_gp(
    phi,
    rho,
    dx: float = 1.0,
    crop: int = 2,
):
    X, y = build_sr_rows(phi, rho, dx=dx, crop=crop)
    return fit_gp_from_rows(X, y)


def compare_gt_vs_augmented_gravity(
    phi_gt,
    rho_gt,
    phi_pred,
    rho_pred,
    dx: float = 1.0,
    crop: int = 2,
    eval_on_gt: bool = True,
):
    X_gt, y_gt = build_sr_rows(phi_gt, rho_gt, dx=dx, crop=crop)
    X_pr, y_pr = build_sr_rows(phi_pred, rho_pred, dx=dx, crop=crop)

    X_aug = np.concatenate([X_gt, X_pr], axis=0)
    y_aug = np.concatenate([y_gt, y_pr], axis=0)

    if eval_on_gt:
        X_eval, y_eval = X_gt, y_gt
    else:
        X_eval = y_eval = None

    gt_only = fit_gp_from_rows(
        X_train=X_gt,
        y_train=y_gt,
        X_eval=X_eval,
        y_eval=y_eval,
    )
    augmented = fit_gp_from_rows(
        X_train=X_aug,
        y_train=y_aug,
        X_eval=X_eval,
        y_eval=y_eval,
    )

    return {
        "gt_only": gt_only,
        "augmented": augmented,
        "n_gt": int(len(y_gt)),
        "n_pred": int(len(y_pr)),
        "n_aug": int(len(y_aug)),
    }