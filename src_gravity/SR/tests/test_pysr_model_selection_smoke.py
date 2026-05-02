from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from src.SR.common_utils.csv_utils import append_csv_row
from src.SR.PythonSR.hc_sparsity_pysr import HeatPySRArgs, _backend_fields as heat_backend_fields, fit_pysr_from_rows
from src.SR.PythonSR.ns_sparsity_pysr import PySRArgs, _build_pysr_backend_row_fields, run_pysr_once


class _DummyPySRRegressor:
    calls: list[dict[str, Any]] = []

    def __init__(self, **kwargs: Any) -> None:
        type(self).calls.append(dict(kwargs))
        self._y = None

    def fit(self, X, y, variable_names=None):
        self._y = np.asarray(y, dtype=np.float64).reshape(-1)
        return self

    def predict(self, X):
        if self._y is None:
            return np.zeros((len(X),), dtype=np.float64)
        return np.asarray(self._y[: len(X)], dtype=np.float64)

    def sympy(self):
        return "x0 + x1"

    def get_best(self):
        return {"complexity": 2, "equation": "x0 + x1"}


class _DummyPySRRegressorNS(_DummyPySRRegressor):
    calls: list[dict[str, Any]] = []


def _write_row_and_read_back(csv_path: Path, row: dict[str, Any]) -> dict[str, str]:
    append_csv_row(str(csv_path), row)
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    return rows[0]


def test_heat_pysr_model_selection_accuracy(monkeypatch, tmp_path: Path) -> None:
    from src.SR.PythonSR import hc_sparsity_pysr as module

    _DummyPySRRegressor.calls = []
    monkeypatch.setattr(module, "PySRRegressor", _DummyPySRRegressor)

    Xx_train = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    yx_train = np.array([1.0, 2.0], dtype=np.float64)
    Xy_train = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64)
    yy_train = np.array([3.0, 4.0], dtype=np.float64)

    out = fit_pysr_from_rows(
        Xx_train=Xx_train,
        yx_train=yx_train,
        Xy_train=Xy_train,
        yy_train=yy_train,
        niterations=1,
        population_size=5,
        random_state=0,
        parsimony=0.0,
        maxsize=5,
        model_selection="accuracy",
        Xx_eval=Xx_train,
        yx_eval=yx_train,
        Xy_eval=Xy_train,
        yy_eval=yy_train,
    )

    assert out["pysr_model_selection"] == "accuracy"
    assert len(_DummyPySRRegressor.calls) == 2
    assert all(call["model_selection"] == "accuracy" for call in _DummyPySRRegressor.calls)

    csv_path = tmp_path / "heat_main.csv"
    row = {
        "backend": "pysr",
        **heat_backend_fields(HeatPySRArgs(niterations=1, population_size=5, parsimony=0.0, maxsize=5, model_selection="accuracy")),
    }
    saved = _write_row_and_read_back(csv_path, row)
    assert saved["pysr_model_selection"] == "accuracy"


def test_ns_pysr_model_selection_accuracy(monkeypatch, tmp_path: Path) -> None:
    from src.SR.PythonSR import ns_sparsity_pysr as module

    _DummyPySRRegressorNS.calls = []
    monkeypatch.setattr(module, "PySRRegressor", _DummyPySRRegressorNS)

    X = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    y = np.array([1.0, 2.0], dtype=np.float64)

    out = run_pysr_once(
        X=X,
        y=y,
        niterations=1,
        population_size=5,
        random_state=0,
        model_selection="accuracy",
        X_eval=X,
        y_eval=y,
    )

    assert out["pysr_model_selection"] == "accuracy"
    assert len(_DummyPySRRegressorNS.calls) == 1
    assert _DummyPySRRegressorNS.calls[0]["model_selection"] == "accuracy"

    csv_path = tmp_path / "ns_main.csv"
    row = {
        "backend": "pysr",
        **_build_pysr_backend_row_fields(PySRArgs(niterations=1, population_size=5, model_selection="accuracy")),
    }
    saved = _write_row_and_read_back(csv_path, row)
    assert saved["pysr_model_selection"] == "accuracy"
