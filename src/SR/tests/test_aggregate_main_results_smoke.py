from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.SR.common_utils.aggregate_main_results import (
    DEFAULT_COMPARISONS,
    apply_protocol_filters,
    load_main_csvs,
    paired_deltas,
    summarize_metrics,
)


def test_aggregate_smoke_heat_and_ns(tmp_path: Path) -> None:
    rows = [
        {
            "track": "heat_conduction",
            "backend": "deap",
            "source_seq_index": 0,
            "seed": 0,
            "split": "test",
            "budget_mode": "independent",
            "keep_n_real": 2,
            "variant": "gt_sparse",
            "status": "ok",
            "q_mse": 1.00,
            "q_mae": 1.00,
            "q_r2": 0.10,
            "q_r2_clipped": 0.10,
            "joint_exact_recovery": 0.0,
        },
        {
            "track": "heat_conduction",
            "backend": "deap",
            "source_seq_index": 0,
            "seed": 0,
            "split": "test",
            "budget_mode": "independent",
            "keep_n_real": 2,
            "variant": "dm_fill",
            "status": "ok",
            "q_mse": 0.80,
            "q_mae": 0.90,
            "q_r2": 0.20,
            "q_r2_clipped": 0.20,
            "joint_exact_recovery": 0.0,
        },
        {
            "track": "heat_conduction",
            "backend": "deap",
            "source_seq_index": 0,
            "seed": 0,
            "split": "test",
            "budget_mode": "independent",
            "keep_n_real": 2,
            "variant": "physdm_fill",
            "status": "ok",
            "q_mse": 0.50,
            "q_mae": 0.70,
            "q_r2": 0.30,
            "q_r2_clipped": 0.30,
            "joint_exact_recovery": 1.0,
        },
        {
            "track": "navier_stokes",
            "backend": "gplearn",
            "source_seq_index": 1,
            "seed": 1,
            "split": "test",
            "equation_target": "v",
            "budget_mode": "independent",
            "keep_n_real": 4,
            "variant": "gt_sparse",
            "status": "ok",
            "mse": 2.0,
            "mae": 1.5,
            "r2": 0.2,
            "r2_clipped": 0.2,
            "n_expected_terms_present": 2.0,
            "all_expected_terms_present": 0.0,
        },
        {
            "track": "navier_stokes",
            "backend": "gplearn",
            "source_seq_index": 1,
            "seed": 1,
            "split": "test",
            "equation_target": "v",
            "budget_mode": "independent",
            "keep_n_real": 4,
            "variant": "physdm_fill",
            "status": "ok",
            "mse": 1.5,
            "mae": 1.1,
            "r2": 0.4,
            "r2_clipped": 0.4,
            "n_expected_terms_present": 3.0,
            "all_expected_terms_present": 1.0,
        },
    ]

    csv_path = tmp_path / "main.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    df = load_main_csvs([csv_path])
    df = apply_protocol_filters(
        df,
        budget_mode="independent",
        keep_n_real_values=[2, 4, 8],
        variants=["gt_sparse", "dm_fill", "physdm_fill"],
        status_ok_only=True,
    )

    heat = df[df["track"] == "heat_conduction"]
    h_summary = summarize_metrics(
        heat,
        group_cols=["track", "backend", "keep_n_real", "variant"],
        metric_cols=["q_mse", "q_mae", "q_r2", "q_r2_clipped", "joint_exact_recovery"],
        n_boot=32,
        seed=7,
    )
    assert not h_summary.empty
    assert set(["mean", "median", "std", "ci95_mean_low", "ci95_mean_high"]).issubset(h_summary.columns)

    h_deltas = paired_deltas(
        heat,
        group_cols=["track", "backend", "keep_n_real", "variant"],
        unit_cols=["source_seq_index", "seed"],
        metric_cols=["q_mse", "q_mae", "q_r2", "q_r2_clipped", "joint_exact_recovery"],
        comparisons=DEFAULT_COMPARISONS,
        n_boot=32,
        seed=9,
        paired_test="none",
    )
    assert not h_deltas.empty

    # physdm_fill - gt_sparse for q_mse should be 0.50 - 1.00 = -0.50
    target = h_deltas[
        (h_deltas["comparison"] == "physdm_fill_minus_gt_sparse")
        & (h_deltas["metric"] == "q_mse")
    ]
    assert len(target) == 1
    assert abs(float(target.iloc[0]["delta_mean"]) - (-0.5)) < 1e-9
