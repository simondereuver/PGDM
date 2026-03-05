from gplearn.genetic import SymbolicRegressor
import numpy as np


def gp_learn_heat_flux_gp(T, k, qx, qy, dx=1.0, seed=0):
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
    
    H, W = T.shape
    n = 32

    i0 = (H - n) // 2
    j0 = (W - n) // 2

    mask_center = np.zeros((H, W), dtype=bool)
    mask_center[i0:i0+n, j0:j0+n] = True
    

    #k = k[mask_center]
    #dTdx = dTdx[mask_center]
    #dTdy = dTdy[mask_center]
    #qx = qx[mask_center]
    #qy = qy[mask_center]

    dTdx_f = dTdx.ravel()
    dTdy_f = dTdy.ravel()
    k_f = k.ravel()
    qx_f = qx.ravel()
    qy_f = qy.ravel()

    # Feature matrix
    # X0 = dTdx, X1 = dTdy, X2 = k
    X = np.column_stack([dTdx_f, dTdy_f, k_f])

    # Optional: remove degenerate points
    mask = np.isfinite(X).all(axis=1) & mask_center.ravel()

    X = X[mask]
    qx_f = qx_f[mask]
    qy_f = qy_f[mask]
    print(X.shape)
    # -------------------------------------------------
    # 3. Symbolic regression models
    # -------------------------------------------------
    est_qx = SymbolicRegressor(
        population_size=3000,
        generations=50,
        function_set=("add", "sub", "mul", "div", "neg"),
        parsimony_coefficient=0.01,
        max_samples=0.8,
        random_state=seed,
        verbose=0
    )

    est_qy = SymbolicRegressor(
        population_size=3000,
        generations=50,
        function_set=("add", "sub", "mul", "div", "neg"),
        parsimony_coefficient=0.01,
        max_samples=0.8,
        random_state=seed + 1,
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
    qx_expression = qx_expression.replace("X0", "∇T_y")
    qx_expression = qx_expression.replace("X1", "∇T_x")
    qx_expression = qx_expression.replace("X2", "k")

    qy_expression = str(est_qy._program)
    qy_expression = qy_expression.replace("X0", "∇T_y")
    qy_expression = qy_expression.replace("X1", "∇T_x")
    qy_expression = qy_expression.replace("X2", "k")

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
    Uses GPLearn to reconstruct the gravitational potential formula.

    positions  : (n_steps, 2, 2)
    potentials : (n_steps, Ny, Nx)
    masses     : (2,)
    """

    n_steps, Ny, Nx = potentials.shape
    xs = np.linspace(0, (Nx - 1) * dx, Nx)
    ys = np.linspace(0, (Ny - 1) * dy, Ny)
    Xg, Yg = np.meshgrid(xs, ys)

    features = []
    targets = []

    for t in range(n_steps):
        pos = positions[t]

        # sample random grid points
        idx = np.random.choice(Nx * Ny, size=n_samples // n_steps, replace=False)
        ix = idx % Nx
        iy = idx // Nx

        x = Xg[iy, ix]
        y = Yg[iy, ix]
        phi = potentials[t, iy, ix]
        print(phi)

        r1 = np.sqrt((x - pos[0, 0])**2 + (y - pos[0, 1])**2)
        r2 = np.sqrt((x - pos[1, 0])**2 + (y - pos[1, 1])**2)
        mask = (r1 > 2*dx) & (r2 > 2*dy)
        r1 = r1[mask]
        r2 = r2[mask]
        phi = phi[mask]
        for i in range(len(phi)):
            features.append([
                r1[i],
                r2[i],
                masses[0],
                masses[1],
                G
            ])
            targets.append(phi[i])

    X = np.array(features)
    y = np.array(targets)

    ## Remove mean (important!)
    #y = y - y.mean()

    est = SymbolicRegressor(
        population_size=3000,
        generations=30,
        stopping_criteria=1e-13,
        p_crossover=0.7,
        p_subtree_mutation=0.1,
        p_hoist_mutation=0.05,
        p_point_mutation=0.1,
        max_samples=0.9,
        verbose=1,
        parsimony_coefficient=0.000001,
        random_state=random_state,
        function_set=[
            "add", "sub", "mul", "div", "sqrt", "log", "inv"
        ],
    )

    est.fit(X, y)

    return est