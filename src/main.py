"""
Docstring for src.main
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from pysr import PySRRegressor

from src.equations.scalar_equations import make_scalar_dataset
#from src.equations.ode_systems import make_ode_dataset
#from src.equations.pde_systems import make_pde_dataset


def fit_pysr(X, y, var_names):
    model = PySRRegressor(
        niterations=200,
        binary_operators=["+", "-", "*"],
        unary_operators=[],
        model_selection="best",
        maxsize=12,
        populations=15,
        random_state=0,
        verbosity=0,
    )
    model.fit(X, y, variable_names=var_names)
    return model


def run_task(task: str):
    if task == "scalar":
        X, y, var_names, y_name = make_scalar_dataset(n=800, k=2.5, noise_std=0.02, seed=0)
    elif task == "ode":
        pass
    elif task == "pde":
        pass
        raise ValueError("task must be one of: scalar, ode, pde")

    # Train/test split
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)

    model = fit_pysr(Xtr, ytr, var_names)
    yhat = model.predict(Xte)
    mse = mean_squared_error(yte, yhat)

    # should probably add in information of the known equation
    print(f"\n=== Task: {task} ===")
    print(f"Target: {y_name}")
    print(f"Test MSE: {mse:.6g}")
    print("\nBest equation PySR found:")
    print(model.get_best())  # includes equation + complexity + score


if __name__ == "__main__":
    #["scalar", "ode", "pde"]
    for task in ["scalar"]:
        run_task(task)
