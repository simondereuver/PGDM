"""
GPLearn-based reconstruction of Fourier's law from solver outputs.

Usage:
    - Import `generate_heat_conduction_data` from `solver.py` (same folder).
    - Call `prepare_flux_dataset(final_data, final_q, final_u, dx, component=0)`
      to get (X, y) where `component=0` is qx and `1` is qy.
    - Fit using `fit_gplearn(X, y)`.

This script expects the outputs returned by `generate_heat_conduction_data`:
    final_data: (B, S, 3, H, W)  # T, dT/dt, d2T/dt2
    final_q:    (B, S, 2, H, W)  # qx, qy
    final_u:    (B, 1, H, W)     # conductivity field per batch

The feature set includes local temperature differences and face harmonic means of k,
so GPLearn can discover expressions proportional to k * grad(T).
"""

from typing import Tuple, Optional, Sequence
import argparse
import sys
import numpy as np


def prepare_flux_dataset(final_data: np.ndarray,
                         final_q: np.ndarray,
                         final_u: Optional[np.ndarray],
                         dx: float,
                         component: int = 0,
                         max_samples: Optional[int] = None,
                         eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Prepare feature matrix X and target y for symbolic regression.

    Features (per cell):
      - centered gradient in x or y: (T_right - T_left) / (2*dx)
      - forward/backward gradients: (T_right - T_center)/dx, (T_center - T_left)/dx
      - harmonic mean face conductivity to right/left/up/down
      - local k at cell
      - dx (constant)

    Args:
      final_data: (B, S, 3, H, W)
      final_q:    (B, S, 2, H, W)
      final_u:    (B, 1, H, W) or (B, H, W)
      dx: grid spacing (assumed same in both axes)
      component: 0 for qx, 1 for qy
      max_samples: optionally cap number of rows returned

    Returns:
      X: (N, F) numpy array
      y: (N,) numpy array
    """
    B, S, _, H, W = final_data.shape

    # Normalize final_u shape to (B, H, W)
    if final_u is None:
        raise ValueError("final_u (conductivity field) is required")
    k_field = np.asarray(final_u)
    if k_field.ndim == 4 and k_field.shape[1] == 1:
        k_field = k_field[:, 0]
    elif k_field.ndim == 3:
        pass
    else:
        # attempt to squeeze
        k_field = np.squeeze(k_field)

    rows = []
    targets = []

    for b in range(B):
        for s in range(S):
            T = final_data[b, s, 0]  # shape (H, W)
            q = final_q[b, s, component]
            k = k_field[b]

            for j in range(1, H - 1):
                for i in range(1, W - 1):
                    T_c = T[j, i]
                    T_r = T[j, i + 1]
                    T_l = T[j, i - 1]
                    T_u = T[j - 1, i]
                    T_d = T[j + 1, i]

                    # gradients
                    dTdx_center = (T_r - T_l) / (2.0 * dx)
                    dTdy_center = (T_d - T_u) / (2.0 * dx)
                    dTdx_fwd = (T_r - T_c) / dx
                    dTdx_bwd = (T_c - T_l) / dx
                    dTdy_fwd = (T_d - T_c) / dx
                    dTdy_bwd = (T_c - T_u) / dx

                    # harmonic means for neighboring faces
                    k_r = 2.0 * k[j, i] * k[j, i + 1] / (k[j, i] + k[j, i + 1] + eps)
                    k_l = 2.0 * k[j, i] * k[j, i - 1] / (k[j, i] + k[j, i - 1] + eps)
                    k_u = 2.0 * k[j, i] * k[j - 1, i] / (k[j, i] + k[j - 1, i] + eps)
                    k_d = 2.0 * k[j, i] * k[j + 1, i] / (k[j, i] + k[j + 1, i] + eps)

                    feat = [
                        dTdx_center,
                        dTdy_center,
                        dTdx_fwd,
                        dTdx_bwd,
                        dTdy_fwd,
                        dTdy_bwd,
                        k[j, i],
                        k_r,
                        k_l,
                        k_u,
                        k_d,
                        dx
                    ]

                    rows.append(feat)
                    targets.append(q[j, i])

                    if max_samples is not None and len(targets) >= max_samples:
                        X = np.array(rows, dtype=np.float32)
                        y = np.array(targets, dtype=np.float32)
                        return X, y

    X = np.array(rows, dtype=np.float32)
    y = np.array(targets, dtype=np.float32)
    return X, y


FEATURE_NAMES = [
    "dTdx_center",    # X0
    "dTdy_center",    # X1
    "dTdx_fwd",       # X2
    "dTdx_bwd",       # X3
    "dTdy_fwd",       # X4
    "dTdy_bwd",       # X5
    "k_center",       # X6
    "k_r",            # X7
    "k_l",            # X8
    "k_u",            # X9
    "k_d",            # X10
    "dx",             # X11
]


def restrict_features(X: np.ndarray, feature_names: Sequence[str], keep: Sequence[str]) -> Tuple[np.ndarray, Sequence[str]]:
    """Return X with only columns whose names are in `keep` (preserve order of keep).
    If `keep` is empty or None, return X unchanged.
    """
    if not keep:
        return X, list(feature_names)
    name_to_idx = {n: i for i, n in enumerate(feature_names)}
    indices = []
    for k in keep:
        if k not in name_to_idx:
            raise ValueError(f"Unknown feature: {k}")
        indices.append(name_to_idx[k])
    Xr = X[:, indices]
    return Xr, [feature_names[i] for i in indices]


def fit_gplearn(X: np.ndarray,
                y: np.ndarray,
                target_name: str = "q",
                save_path: Optional[str] = None,
                random_state: int = 0) -> object:
    """Fit a GPLearn (gplearn) SymbolicRegressor to (X, y).

    Returns the fitted regressor object. If `save_path` provided, the regressor
    will be pickled to that path.

    Note: `gplearn` must be installed in your environment (`pip install gplearn`).
    """
    try:
        from gplearn.genetic import SymbolicRegressor
    except Exception as e:
        raise ImportError("gplearn is required. Install via `pip install gplearn`. Error: " + str(e))

    from sklearn.model_selection import train_test_split
    import joblib

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)

    function_set = ("add", "sub", "mul", "div")

    sr = SymbolicRegressor(population_size=2000,
                           generations=20,
                           stopping_criteria=1e-6,
                           function_set=function_set,
                           parsimony_coefficient=0.001,
                           p_crossover=0.7,
                           p_subtree_mutation=0.1,
                           p_hoist_mutation=0.05,
                           p_point_mutation=0.1,
                           max_samples=1.0,
                           verbose=1,
                           n_jobs=-1,
                           random_state=random_state)

    sr.fit(X_train, y_train)

    # program string
    prog_str = str(sr._program)
    print(f"Discovered expression for {target_name}: {prog_str}")

    # test score
    train_score = sr.score(X_train, y_train)
    test_score = sr.score(X_test, y_test)
    print(f"Train R^2: {train_score:.6f}  Test R^2: {test_score:.6f}")

    if save_path is not None:
        joblib.dump(sr, save_path)
        print(f"Saved regressor to {save_path}")

    return sr


if __name__ == "__main__":
    # Quick example usage. This requires the local solver to be importable.
    try:
        from solver import generate_heat_conduction_data
    except Exception:
        # try relative import when executed as module
        from .solver import generate_heat_conduction_data

    parser = argparse.ArgumentParser(description="Fit GPLearn to solver flux outputs")
    parser.add_argument("--component", type=int, choices=[0, 1], default=0,
                        help="Flux component to fit: 0=qx, 1=qy")
    parser.add_argument("--features", type=str, default="",
                        help="Comma-separated subset of feature names to keep (e.g. 'dTdx_center,k_r')")
    parser.add_argument("--max-samples", type=int, default=20000)
    parser.add_argument("--try-both", action="store_true",
                        help="Try both components sequentially and print results")
    args = parser.parse_args()

    # Build a small dataset (user can adjust parameters as needed)
    params = {
        "Nx": 32,
        "Ny": 32,
        "dx": 1.0,
        "dt": 0.1,
        "temp": np.zeros((32, 32), dtype=np.float32),
        "k": np.ones((32, 32), dtype=np.float32) * 2.0,
        "source_pos": (16, 16),
        "init_heat": 10.0,
        "source_continuous": True,
    }

    print("Generating toy dataset (this may take a few seconds)...")
    final_data, final_q, final_u = generate_heat_conduction_data([params], time_steps=20)
    dx = params["dx"] if isinstance(params, dict) and "dx" in params else 1.0

    def run_for_component(comp: int):
        X, y = prepare_flux_dataset(final_data, final_q, final_u, dx=dx, component=comp, max_samples=args.max_samples)
        print(f"Prepared dataset: X.shape= {X.shape}, y.shape= {y.shape}")

        # restrict features if requested
        feature_list = FEATURE_NAMES
        if args.features:
            keep = [s.strip() for s in args.features.split(",") if s.strip()]
            Xr, feat_names = restrict_features(X, feature_list, keep)
            print("Using feature subset:", feat_names)
        else:
            Xr, feat_names = X, feature_list
            print("Using all features:", feat_names)

        try:
            sr = fit_gplearn(Xr, y, target_name=("qx" if comp == 0 else "qy"), save_path=("gplearn_qx.pkl" if comp == 0 else "gplearn_qy.pkl"))
        except ImportError as e:
            print(str(e))
            print("Install gplearn and retry: pip install gplearn")
            sys.exit(1)

    if args.try_both:
        run_for_component(0)
        run_for_component(1)
    else:
        run_for_component(args.component)
