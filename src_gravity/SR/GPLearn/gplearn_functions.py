from __future__ import annotations

import numpy as np
from gplearn.genetic import SymbolicRegressor


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------

def _as_time_seq(x: np.ndarray, name: str) -> np.ndarray:
    """
    Accept:
      - (H, W)
      - (T, H, W)

    Return:
      - (T, H, W)
    """
    x = np.asarray(x, dtype=np.float32)

    if x.ndim == 2:
        return x[None, ...]
    if x.ndim == 3:
        return x

    raise ValueError(f"{name} must be (H,W) or (T,H,W), got shape={x.shape}")


def _crop2d(x: np.ndarray, crop: int) -> np.ndarray:
    """
    Crop away boundary cells to reduce boundary-condition artifacts.
    """
    if crop <= 0:
        return x
    if x.shape[0] <= 2 * crop or x.shape[1] <= 2 * crop:
        raise ValueError(f"crop={crop} too large for array shape {x.shape}")
    return x[crop:-crop, crop:-crop]


def _pretty_expr(expr: str) -> str:
    """
    Replace gplearn variable names with readable names.
      X0 -> dTdx
      X1 -> dTdy
      X2 -> k
    """
    expr = str(expr)
    expr = expr.replace("X0", "dTdx")
    expr = expr.replace("X1", "dTdy")
    expr = expr.replace("X2", "k")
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


# -----------------------------------------------------------------------------
# Build SR rows
# -----------------------------------------------------------------------------

def build_sr_rows(
    T,
    k,
    qx,
    qy,
    dx: float = 1.0,
    crop: int = 2,
):
    """
    Build regression rows from one frame or many frames.

    Inputs
    ------
    T, qx, qy:
      - (H, W), or
      - (T, H, W)

    k:
      - (H, W)

    Features
    --------
    X[:, 0] = dTdx
    X[:, 1] = dTdy
    X[:, 2] = k

    Targets
    -------
    qx target and qy target are returned separately.

    Returns
    -------
    Xx, yx, Xy, yy
    """
    T_seq = _as_time_seq(T, "T")
    qx_seq = _as_time_seq(qx, "qx")
    qy_seq = _as_time_seq(qy, "qy")
    k = np.asarray(k, dtype=np.float32)

    if T_seq.shape != qx_seq.shape or T_seq.shape != qy_seq.shape:
        raise ValueError(
            f"Shape mismatch: T={T_seq.shape}, qx={qx_seq.shape}, qy={qy_seq.shape}"
        )

    if k.shape != T_seq.shape[-2:]:
        raise ValueError(
            f"k shape {k.shape} incompatible with field shape {T_seq.shape[-2:]}"
        )

    Xx_all, yx_all = [], []
    Xy_all, yy_all = [], []

    k_c = _crop2d(k, crop)

    for t in range(T_seq.shape[0]):
        Ti = T_seq[t]
        qxi = qx_seq[t]
        qyi = qy_seq[t]

        dTdy, dTdx = np.gradient(Ti, dx, dx, edge_order=2)

        dTdx_c = _crop2d(dTdx, crop)
        dTdy_c = _crop2d(dTdy, crop)
        qx_c = _crop2d(qxi, crop)
        qy_c = _crop2d(qyi, crop)

        X = np.column_stack([
            dTdx_c.ravel(),
            dTdy_c.ravel(),
            k_c.ravel(),
        ])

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


# -----------------------------------------------------------------------------
# Fit on prepared rows
# -----------------------------------------------------------------------------

def fit_gp_from_rows(
    Xx_train: np.ndarray,
    yx_train: np.ndarray,
    Xy_train: np.ndarray,
    yy_train: np.ndarray,
    Xx_eval: np.ndarray | None = None,
    yx_eval: np.ndarray | None = None,
    Xy_eval: np.ndarray | None = None,
    yy_eval: np.ndarray | None = None,
):
    """
    Fit qx and qy symbolic regressors from already-prepared rows.

    If eval rows are not supplied, evaluates on the training rows.
    """
    est_qx = _fit_gp(Xx_train, yx_train, random_state=0)
    est_qy = _fit_gp(Xy_train, yy_train, random_state=1)

    if Xx_eval is None:
        Xx_eval, yx_eval = Xx_train, yx_train
    if Xy_eval is None:
        Xy_eval, yy_eval = Xy_train, yy_train

    qx_pred_eval = est_qx.predict(Xx_eval)
    qy_pred_eval = est_qy.predict(Xy_eval)

    qx_mse = float(np.mean((qx_pred_eval - yx_eval) ** 2))
    qy_mse = float(np.mean((qy_pred_eval - yy_eval) ** 2))
    q_mse = 0.5 * (qx_mse + qy_mse)

    return {
        "est_qx": est_qx,
        "est_qy": est_qy,
        "qx_expression": _pretty_expr(est_qx._program),
        "qy_expression": _pretty_expr(est_qy._program),
        "qx_pred_eval": qx_pred_eval,
        "qy_pred_eval": qy_pred_eval,
        "qx_mse": qx_mse,
        "qy_mse": qy_mse,
        "q_mse": q_mse,
        "n_train_x": int(len(yx_train)),
        "n_train_y": int(len(yy_train)),
        "n_eval_x": int(len(yx_eval)),
        "n_eval_y": int(len(yy_eval)),
    }


# -----------------------------------------------------------------------------
# Main convenience API: single dataset
# -----------------------------------------------------------------------------

def gp_learn_heat_flux_gp(
    T,
    k,
    qx,
    qy,
    dx: float = 1.0,
    crop: int = 2,
):
    """
    Learn qx and qy from temperature gradients and conductivity.

    Inputs
    ------
    T, qx, qy:
      - (H, W), or
      - (T, H, W)

    k:
      - (H, W)

    Returns
    -------
    dict containing:
      est_qx, est_qy,
      qx_expression, qy_expression,
      qx_mse, qy_mse, q_mse
    """
    Xx, yx, Xy, yy = build_sr_rows(T, k, qx, qy, dx=dx, crop=crop)
    return fit_gp_from_rows(Xx, yx, Xy, yy)


# -----------------------------------------------------------------------------
# GT-only vs GT+pred augmentation
# -----------------------------------------------------------------------------

def compare_gt_vs_augmented(
    T_gt,
    k_gt,
    qx_gt,
    qy_gt,
    T_pred,
    k_pred,
    qx_pred,
    qy_pred,
    dx: float = 1.0,
    crop: int = 2,
    eval_on_gt: bool = True,
):
    """
    Compare:
      1) GPLearn trained on GT only
      2) GPLearn trained on GT + predicted rows

    This is the exact augmentation experiment you described.

    Parameters
    ----------
    eval_on_gt:
      If True, both models are evaluated on GT rows only.
      This is the recommended setting.
    """
    Xx_gt, yx_gt, Xy_gt, yy_gt = build_sr_rows(T_gt, k_gt, qx_gt, qy_gt, dx=dx, crop=crop)
    Xx_pr, yx_pr, Xy_pr, yy_pr = build_sr_rows(T_pred, k_pred, qx_pred, qy_pred, dx=dx, crop=crop)

    Xx_aug = np.concatenate([Xx_gt, Xx_pr], axis=0)
    yx_aug = np.concatenate([yx_gt, yx_pr], axis=0)
    Xy_aug = np.concatenate([Xy_gt, Xy_pr], axis=0)
    yy_aug = np.concatenate([yy_gt, yy_pr], axis=0)

    if eval_on_gt:
        Xx_eval, yx_eval = Xx_gt, yx_gt
        Xy_eval, yy_eval = Xy_gt, yy_gt
    else:
        Xx_eval = yx_eval = Xy_eval = yy_eval = None

    gt_only = fit_gp_from_rows(
        Xx_train=Xx_gt,
        yx_train=yx_gt,
        Xy_train=Xy_gt,
        yy_train=yy_gt,
        Xx_eval=Xx_eval,
        yx_eval=yx_eval,
        Xy_eval=Xy_eval,
        yy_eval=yy_eval,
    )

    augmented = fit_gp_from_rows(
        Xx_train=Xx_aug,
        yx_train=yx_aug,
        Xy_train=Xy_aug,
        yy_train=yy_aug,
        Xx_eval=Xx_eval,
        yx_eval=yx_eval,
        Xy_eval=Xy_eval,
        yy_eval=yy_eval,
    )

    return {
        "gt_only": gt_only,
        "augmented": augmented,
        "n_gt_x": int(len(yx_gt)),
        "n_gt_y": int(len(yy_gt)),
        "n_pred_x": int(len(yx_pr)),
        "n_pred_y": int(len(yy_pr)),
        "n_aug_x": int(len(yx_aug)),
        "n_aug_y": int(len(yy_aug)),
    }


# -----------------------------------------------------------------------------
# Optional older function kept for compatibility
# -----------------------------------------------------------------------------

def reconstruct_gravitational_potential(
    positions,
    potentials,
    masses,
    G,
    dx,
    dy,
    n_samples=5000,
    random_state=0,
):
    """
    Kept here only if you still need your older gravity experiment.
    """
    positions = np.asarray(positions)
    potentials = np.asarray(potentials, dtype=np.float32)
    masses = np.asarray(masses, dtype=np.float32)

    n_steps, Ny, Nx = potentials.shape
    xs = np.linspace(0, (Nx - 1) * dx, Nx)
    ys = np.linspace(0, (Ny - 1) * dy, Ny)
    Xg, Yg = np.meshgrid(xs, ys)

    rng = np.random.default_rng(random_state)
    features = []
    targets = []

    for t in range(n_steps):
        pos = positions[t]
        count = max(1, n_samples // n_steps)

        idx = rng.choice(Nx * Ny, size=min(count, Nx * Ny), replace=False)
        ix = idx % Nx
        iy = idx // Nx

        x = Xg[iy, ix]
        y = Yg[iy, ix]
        phi = potentials[t, iy, ix]

        r1 = np.sqrt((x - pos[0, 0]) ** 2 + (y - pos[0, 1]) ** 2)
        r2 = np.sqrt((x - pos[1, 0]) ** 2 + (y - pos[1, 1]) ** 2)

        mask = (r1 > 2 * dx) & (r2 > 2 * dy)

        r1 = r1[mask]
        r2 = r2[mask]
        phi = phi[mask]

        for i in range(len(phi)):
            features.append([r1[i], r2[i], masses[0], masses[1], G])
            targets.append(phi[i])

    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(targets, dtype=np.float32)

    est = SymbolicRegressor(
        population_size=50,
        generations=100,
        stopping_criteria=1e-13,
        p_crossover=0.7,
        p_subtree_mutation=0.1,
        p_hoist_mutation=0.05,
        p_point_mutation=0.1,
        max_samples=0.9,
        verbose=1,
        parsimony_coefficient=0.000001,
        random_state=random_state,
        function_set=["add", "sub", "mul", "div", "sqrt", "log", "inv"],
    )

    est.fit(X, y)
    return est