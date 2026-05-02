from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from src.SR.common_utils.csv_utils import append_csv_row
from src.SR.common_utils.experiment_utils import compute_standard_regression_metrics


def test_same_equation_same_target_same_metric() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    y_pred = np.array([1.1, 1.9, 3.2, 3.8], dtype=np.float64)

    m1 = compute_standard_regression_metrics(y_true, y_pred)
    m2 = compute_standard_regression_metrics(y_true, y_pred)

    assert m1 == m2


def test_metrics_written_correctly() -> None:
    y_true = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    y_pred = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)

    metrics = compute_standard_regression_metrics(y_true, y_pred)

    assert np.isclose(metrics["mse"], 0.0)
    assert np.isclose(metrics["mae"], 0.0)
    assert np.isclose(metrics["r2"], 1.0)
    assert np.isclose(metrics["r2_clipped"], 1.0)


def test_variant_rows_can_keep_different_point_counts(tmp_path: Path) -> None:
    out_csv = tmp_path / "main.csv"

    append_csv_row(
        str(out_csv),
        {
            "backend": "deap",
            "source_seq_index": 0,
            "seed": 0,
            "split": "test",
            "keep_n_real": 2,
            "variant": "gt_sparse",
            "budget_mode": "independent",
            "selected_points": 5568,
            "candidate_points": 5568,
            "crop_h": 64,
            "crop_w": 64,
            "equation_final": "x0 + x1",
            "mse": 0.1,
            "mae": 0.2,
            "r2": 0.9,
            "r2_clipped": 0.9,
        },
    )

    append_csv_row(
        str(out_csv),
        {
            "backend": "deap",
            "source_seq_index": 0,
            "seed": 0,
            "split": "test",
            "keep_n_real": 2,
            "variant": "physdm_fill",
            "budget_mode": "independent",
            "selected_points": 83520,
            "candidate_points": 83520,
            "crop_h": 64,
            "crop_w": 64,
            "equation_final": "x0 + x1 + x2",
            "mse": 0.05,
            "mae": 0.1,
            "r2": 0.95,
            "r2_clipped": 0.95,
        },
    )

    with out_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 2
    assert rows[0]["variant"] == "gt_sparse"
    assert rows[1]["variant"] == "physdm_fill"
    assert int(rows[0]["selected_points"]) != int(rows[1]["selected_points"])
    assert int(rows[0]["candidate_points"]) != int(rows[1]["candidate_points"])
