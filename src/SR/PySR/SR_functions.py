from __future__ import annotations

import numpy as np

try:
    from pysr import PySRRegressor
except Exception as e:
    raise RuntimeError(
        "PySR is not available in this environment. Install pysr first before using heat PySR."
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
    crop: int = 2,
):
    """
    Build separate regression rows for qx and qy.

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

    model.fit(X, y)
    y_pred = np.asarray(model.predict(X), dtype=np.float64).reshape(-1)

    mse = float(np.mean((y_pred - y) ** 2))
    mae = float(np.mean(np.abs(y_pred - y)))

    return {
        "model": model,
        "equation": _best_equation_string(model, variable_names),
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
    Xx_eval: np.ndarray | None = None,
    yx_eval: np.ndarray | None = None,
    Xy_eval: np.ndarray | None = None,
    yy_eval: np.ndarray | None = None,
):
    """
    Fit qx and qy with different feature sets:

      qx uses [dTdx, k]
      qy uses [dTdy, k]
    """
    qx_variable_names = ["dTdx", "k"]
    qy_variable_names = ["dTdy", "k"]

    qx_fit = _fit_single_target(
        Xx_train,
        yx_train,
        qx_variable_names,
        niterations=niterations,
        population_size=population_size,
        random_state=random_state,
    )
    qy_fit = _fit_single_target(
        Xy_train,
        yy_train,
        qy_variable_names,
        niterations=niterations,
        population_size=population_size,
        random_state=random_state + 1,
    )

    if Xx_eval is None:
        Xx_eval, yx_eval = Xx_train, yx_train
    if Xy_eval is None:
        Xy_eval, yy_eval = Xy_train, yy_train

    qx_pred_eval = np.asarray(qx_fit["model"].predict(Xx_eval), dtype=np.float64)
    qy_pred_eval = np.asarray(qy_fit["model"].predict(Xy_eval), dtype=np.float64)

    qx_mse = float(np.mean((qx_pred_eval - yx_eval) ** 2))
    qy_mse = float(np.mean((qy_pred_eval - yy_eval) ** 2))
    q_mse = 0.5 * (qx_mse + qy_mse)

    qx_mae = float(np.mean(np.abs(qx_pred_eval - yx_eval)))
    qy_mae = float(np.mean(np.abs(qy_pred_eval - yy_eval)))
    q_mae = 0.5 * (qx_mae + qy_mae)

    return {
        "est_qx": qx_fit["model"],
        "est_qy": qy_fit["model"],
        "qx_expression": qx_fit["equation"],
        "qy_expression": qy_fit["equation"],
        "qx_pred_eval": qx_pred_eval,
        "qy_pred_eval": qy_pred_eval,
        "qx_mse": qx_mse,
        "qy_mse": qy_mse,
        "q_mse": q_mse,
        "qx_mae": qx_mae,
        "qy_mae": qy_mae,
        "q_mae": q_mae,
        "n_train_x": int(len(yx_train)),
        "n_train_y": int(len(yy_train)),
        "n_eval_x": int(len(yx_eval)),
        "n_eval_y": int(len(yy_eval)),
    }


def pysr_learn_heat_flux_gp(
    T,
    k,
    qx,
    qy,
    dx: float = 1.0,
    crop: int = 2,
    niterations: int = 100,
    population_size: int = 50,
    random_state: int = 0,
):
    Xx, yx, Xy, yy = build_sr_rows(T, k, qx, qy, dx=dx, crop=crop)
    return fit_pysr_from_rows(
        Xx_train=Xx,
        yx_train=yx,
        Xy_train=Xy,
        yy_train=yy,
        niterations=niterations,
        population_size=population_size,
        random_state=random_state,
    )


def compare_gt_vs_augmented_pysr(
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
    niterations: int = 100,
    population_size: int = 50,
    random_state: int = 0,
):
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

    gt_only = fit_pysr_from_rows(
        Xx_train=Xx_gt,
        yx_train=yx_gt,
        Xy_train=Xy_gt,
        yy_train=yy_gt,
        Xx_eval=Xx_eval,
        yx_eval=yx_eval,
        Xy_eval=Xy_eval,
        yy_eval=yy_eval,
        niterations=niterations,
        population_size=population_size,
        random_state=random_state,
    )

    augmented = fit_pysr_from_rows(
        Xx_train=Xx_aug,
        yx_train=yx_aug,
        Xy_train=Xy_aug,
        yy_train=yy_aug,
        Xx_eval=Xx_eval,
        yx_eval=yx_eval,
        Xy_eval=Xy_eval,
        yy_eval=yy_eval,
        niterations=niterations,
        population_size=population_size,
        random_state=random_state,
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