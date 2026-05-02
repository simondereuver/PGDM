from __future__ import annotations

import argparse

from src.SR.gravity_rows import (
    collect_gravity_sr_rows,
    train_eval_split_rows,
    variable_names_for_feature_mode,
)
from src.SR.GPLearn.gravity_functions import fit_gp_from_rows
from src.SR.DEAP.gravity_functions import fit_deap_from_rows
from src.SR.PySR.gravity_functions import fit_pysr_from_rows


def run_gravity(
    args: argparse.Namespace | None = None,
    *,
    examples: list[dict] | None = None,
    phi_data=None,
    positions_data=None,
    masses=None,
    dx: float = 1.0,
    feature_mode: str = "inv_r",
    min_radius_factor: float = 2.0,
    max_rows: int = 150_000,
    eval_fraction: float = 0.2,
    random_state: int = 0,
    pysr_niterations: int = 100,
    pysr_population_size: int = 50,
):
    """
    Run symbolic regression for the direct Newtonian potential law.

    Preferred usage:
      run_gravity(examples=[{"phi": ..., "positions": ..., "masses": ...}, ...])

    Single-example usage:
      run_gravity(phi_data=phi, positions_data=positions, masses=masses)
    """
    if examples is None:
        if phi_data is None or positions_data is None or masses is None:
            raise ValueError("Provide either examples=... or (phi_data, positions_data, masses).")
        examples = [{
            "phi": phi_data,
            "positions": positions_data,
            "masses": masses,
        }]

    variable_names = variable_names_for_feature_mode(feature_mode)

    X, y = collect_gravity_sr_rows(
        examples=examples,
        dx=float(dx),
        feature_mode=feature_mode,
        min_radius_factor=float(min_radius_factor),
        max_rows=int(max_rows) if max_rows > 0 else None,
        random_state=int(random_state),
    )

    X_train, y_train, X_eval, y_eval = train_eval_split_rows(
        X,
        y,
        eval_fraction=float(eval_fraction),
        random_state=int(random_state),
    )

    ret = {
        "feature_mode": feature_mode,
        "variable_names": variable_names,
        "n_rows_total": int(len(y)),
        "n_rows_train": int(len(y_train)),
        "n_rows_eval": int(len(y_eval)),
    }

    gp_res = fit_gp_from_rows(
        X_train=X_train,
        y_train=y_train,
        X_eval=X_eval,
        y_eval=y_eval,
        variable_names=variable_names,
        random_state=int(random_state),
    )
    ret["gplearn"] = gp_res

    deap_res = fit_deap_from_rows(
        X_train=X_train,
        y_train=y_train,
        X_eval=X_eval,
        y_eval=y_eval,
        variable_names=variable_names,
        population_size=1200,
        generations=30,
    )
    ret["deap"] = deap_res

    try:
        pysr_res = fit_pysr_from_rows(
            X_train=X_train,
            y_train=y_train,
            X_eval=X_eval,
            y_eval=y_eval,
            variable_names=variable_names,
            niterations=int(pysr_niterations),
            population_size=int(pysr_population_size),
            random_state=int(random_state),
        )
        ret["pysr"] = pysr_res
    except RuntimeError as e:
        ret["pysr_error"] = str(e)

    return ret