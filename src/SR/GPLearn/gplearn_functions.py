from gplearn.genetic import SymbolicRegressor
import numpy as np


def gp_learn_heat_flux_gp(T, k, qx, qy, dx=1.0):
    """
    Learn qx and qy from temperature gradients and conductivity using gplearn.

    Parameters
    ----------
    T  : (H, W) ndarray
        Temperature field
    k  : (H, W) ndarray
        Conductivity field (known)
    qx : (H, W) ndarray
        Heat flux x-component (target)
    qy : (H, W) ndarray
        Heat flux y-component (target)
    dx : float
        Grid spacing

    Returns
    -------
    dict containing trained GP models and predictions
    """

    # -------------------------------------------------
    # 1. Compute gradients
    # -------------------------------------------------
    dTdy, dTdx = np.gradient(T, dx, dx, edge_order=2)

    # -------------------------------------------------
    # 2. Flatten data for GP
    # -------------------------------------------------
    dTdx_f = dTdx.ravel()
    dTdy_f = dTdy.ravel()
    k_f = k.ravel()
    qx_f = qx.ravel()
    qy_f = qy.ravel()

    # Feature matrix
    # X0 = dTdx, X1 = dTdy, X2 = k
    X = np.column_stack([dTdx_f, dTdy_f, k_f])

    # Optional: remove degenerate points
    mask = np.isfinite(X).all(axis=1)

    X = X[mask]
    qx_f = qx_f[mask]
    qy_f = qy_f[mask]

    # -------------------------------------------------
    # 3. Symbolic regression models
    # -------------------------------------------------
    est_qx = SymbolicRegressor(
        population_size=3000,
        generations=30,
        function_set=("add", "sub", "mul", "div", "neg"),
        parsimony_coefficient=0.01,
        max_samples=0.8,
        random_state=0,
        verbose=0
    )

    est_qy = SymbolicRegressor(
        population_size=3000,
        generations=30,
        function_set=("add", "sub", "mul", "div", "neg"),
        parsimony_coefficient=0.01,
        max_samples=0.8,
        random_state=1,
        verbose=0
    )

    est_qx.fit(X, qx_f)
    est_qy.fit(X, qy_f)

    # -------------------------------------------------
    # 4. Predictions on full field
    # -------------------------------------------------
    qx_pred = est_qx.predict(
        np.column_stack([dTdx_f, dTdy_f, k_f])
    ).reshape(T.shape)

    qy_pred = est_qy.predict(
        np.column_stack([dTdx_f, dTdy_f, k_f])
    ).reshape(T.shape)

    # -------------------------------------------------
    # 5. Errors
    # -------------------------------------------------
    q_mse = float(np.mean((qx_pred - qx)**2 + (qy_pred - qy)**2))

    # X0 = dTdx, X1 = dTdy, X2 = k
    qx_expression = str(est_qx._program)
    qx_expression = qx_expression.replace("X1", "∇T_x")
    qx_expression = qx_expression.replace("X2", "k")

    qy_expression = str(est_qy._program)
    qy_expression = qx_expression.replace("X0", "∇T_y")
    qy_expression = qx_expression.replace("X2", "k")

    # -------------------------------------------------
    # 6. Return everything useful
    # -------------------------------------------------
    return {
        "est_qx": est_qx,
        "est_qy": est_qy,
        "qx_pred": qx_pred,
        "qy_pred": qy_pred,
        "q_mse": q_mse,
        "qx_expression": qx_expression,
        "qy_expression": qy_expression,
    }
