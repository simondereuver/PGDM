from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import csv
import numpy as np

from src.SR.hc_utils import hc_experiment_runner as hc
from src.SR.hc_utils.hc_experiment_runner import HeatBackendHooks, HeatCommonArgs, run_heat_experiment
from src.SR.ns_utils import ns_experiment_runner as ns
from src.SR.ns_utils.ns_experiment_runner import NSBackendHooks, NSCommonArgs, run_ns_experiment


def _write_split_file(path) -> None:
    np.save(path, {"train": np.array([0, 1, 2], dtype=np.int64), "val": np.array([0, 1, 2], dtype=np.int64), "test": np.array([0, 1, 2], dtype=np.int64)})


def _build_spec() -> SimpleNamespace:
    return SimpleNamespace(mode="keep_n_real", value=1, removed_idx=np.array([0], dtype=np.int64), kept_idx=np.array([1], dtype=np.int64))


def test_heat_runner_keeps_one_sequence_per_fit(monkeypatch, tmp_path) -> None:
    split_path = tmp_path / "heat_split.npy"
    _write_split_file(split_path)

    csv_out = tmp_path / "heat_rows.csv"
    eq_out = tmp_path / "heat_eq.csv"
    fit_calls: list[tuple[int, int]] = []

    monkeypatch.setattr(hc, "load_heat_dm_bundle", lambda *args, **kwargs: SimpleNamespace(T=2, split_path=str(split_path)))
    monkeypatch.setattr(hc, "load_heat_corrector_bundle", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(hc, "load_conditioning_cache", lambda *args, **kwargs: (
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        [SimpleNamespace()] * 3,
    ))
    monkeypatch.setattr(hc, "select_split_sequence_indices", lambda **kwargs: [0, 1, 2])
    monkeypatch.setattr(hc, "parse_seed_list", lambda seeds: [0, 1])
    monkeypatch.setattr(hc, "parse_keep_n_real_list", lambda keep_n_real_list, total_t: [1])
    monkeypatch.setattr(hc, "parse_remove_every_list", lambda remove_every_list, total_t: [])
    monkeypatch.setattr(hc, "build_frame_selection_specs", lambda total_t, remove_every_list, keep_n_real_list: [_build_spec()])

    def fake_prepare_sequence_bundle(*, seq_index, **kwargs):
        marker = float(seq_index)
        temperature = np.full((2, 2, 2), marker, dtype=np.float64)
        flux_faces = np.full((2, 4, 2, 2), marker, dtype=np.float64)
        flux_center = np.full((2, 2, 2), marker, dtype=np.float64)
        return SimpleNamespace(
            seq_index=int(seq_index),
            T_real=temperature,
            flux_real_faces=flux_faces,
            flux_dm_faces=flux_faces,
            flux_phys_faces=flux_faces,
            qx_real=flux_center,
            qy_real=flux_center,
            qx_dm=flux_center,
            qy_dm=flux_center,
            qx_phys=flux_center,
            qy_phys=flux_center,
            k_map=np.ones((2, 2), dtype=np.float64),
            dx=1.0,
            dt=1.0,
            T0=np.zeros((2, 2), dtype=np.float64),
            source_seq=np.zeros((2, 2, 2), dtype=np.float64),
        )

    monkeypatch.setattr(hc, "prepare_sequence_bundle", fake_prepare_sequence_bundle)

    def fake_fit_once(*, T_train, qx_train, qy_train, seed, **kwargs):
        marker = int(np.unique(np.asarray(T_train, dtype=np.float64))[0])
        assert np.unique(np.asarray(qx_train, dtype=np.float64)).size == 1
        assert np.unique(np.asarray(qy_train, dtype=np.float64)).size == 1
        fit_calls.append((marker, int(seed)))
        return {
            "selected_points": int(np.asarray(T_train).size),
            "qx_expression": f"qx_{marker}",
            "qy_expression": f"qy_{marker}",
            "qx_complexity": 1,
            "qy_complexity": 1,
            "qx_mse": 0.0,
            "qy_mse": 0.0,
            "q_mse": 0.0,
            "qx_mae": 0.0,
            "qy_mae": 0.0,
            "q_mae": 0.0,
            "qx_r2": 1.0,
            "qy_r2": 1.0,
            "q_r2": 1.0,
            "qx_r2_clipped": 1.0,
            "qy_r2_clipped": 1.0,
            "q_r2_clipped": 1.0,
            "n_train_x": int(np.asarray(T_train).size),
            "n_train_y": int(np.asarray(T_train).size),
            "n_eval_x": int(np.asarray(T_train).size),
            "n_eval_y": int(np.asarray(T_train).size),
        }

    result = run_heat_experiment(
        common_args=HeatCommonArgs(
            dm_ckpt="heat-dm.pt",
            corrector_ckpt="heat-corrector.pt",
            data_root="data/heat_conduction",
            split="test",
            num_seq=3,
            seq_indices=None,
            seeds="0,1",
            remove_every_list="",
            keep_n_real_list="1",
            budget_mode="matched",
            crop_h=2,
            crop_w=2,
            max_points=8,
            dm_steps=1,
            dm_rho=7.0,
            synth_seed_base=100,
            save_every=1,
            csv_out=str(csv_out),
            equations_csv_out=str(eq_out),
        ),
        backend_args=SimpleNamespace(),
        backend_hooks=HeatBackendHooks(
            name="fake_heat",
            fit_once=fake_fit_once,
            build_backend_row_fields=lambda backend_args: {},
            append_equations_table=None,
            error_status="error",
        ),
    )

    assert result["n_ok"] == 18
    assert result["n_failed"] == 0
    assert len(fit_calls) == 18
    assert {marker for marker, _ in fit_calls} == {0, 1, 2}
    assert {seed for _, seed in fit_calls} == {0, 1}

    with csv_out.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 18
    assert {int(row["source_seq_index"]) for row in rows} == {0, 1, 2}
    assert {int(row["seed"]) for row in rows} == {0, 1}
    counts = Counter((int(row["source_seq_index"]), int(row["seed"])) for row in rows)
    assert len(counts) == 6
    assert all(count == 3 for count in counts.values())


def test_ns_runner_keeps_one_sequence_per_fit(monkeypatch, tmp_path) -> None:
    split_path = tmp_path / "ns_split.npy"
    _write_split_file(split_path)

    csv_out = tmp_path / "ns_rows.csv"
    eq_out = tmp_path / "ns_eq.csv"
    fit_calls: list[tuple[int, int]] = []

    monkeypatch.setattr(ns, "load_dm_bundle", lambda *args, **kwargs: SimpleNamespace(field_kind="uv_faces_p", T=2, split_path=str(split_path)))
    monkeypatch.setattr(ns, "load_corrector_bundle", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(ns, "load_conditioning_cache", lambda *args, **kwargs: (
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        [SimpleNamespace()] * 3,
    ))
    monkeypatch.setattr(ns, "select_split_sequence_indices", lambda **kwargs: [0, 1, 2])
    monkeypatch.setattr(ns, "parse_seed_list", lambda seeds: [0, 1])
    monkeypatch.setattr(ns, "parse_keep_n_real_list", lambda keep_n_real_list, total_t: [1])
    monkeypatch.setattr(ns, "parse_remove_every_list", lambda remove_every_list, total_t: [])
    monkeypatch.setattr(ns, "build_frame_selection_specs", lambda total_t, remove_every_list, keep_n_real_list: [_build_spec()])
    monkeypatch.setattr(ns, "feature_names_for_equation", lambda equation, viscous_feature_mode: ["x0", "x1"])

    def fake_prepare_sequence_bundle(*, seq_index, **kwargs):
        marker = float(seq_index)
        array = np.full((2, 2, 2), marker, dtype=np.float64)
        return SimpleNamespace(
            seq_index=int(seq_index),
            u_real=array,
            v_real=array,
            p_real=array,
            u_dm=array,
            v_dm=array,
            p_dm=array,
            u_phys=array,
            v_phys=array,
            p_phys=array,
            mask_2d=np.ones((2, 2), dtype=np.float64),
            dx=1.0,
            dy=1.0,
            dt=1.0,
            rho=1.0,
            mu=1.0,
        )

    def fake_make_variant_data(*, seq, variant_name, removed_idx, kept_idx):
        marker = float(seq.seq_index)
        array = np.full((2, 2, 2), marker, dtype=np.float64)
        return SimpleNamespace(
            name=variant_name,
            u_seq=array,
            v_seq=array,
            p_seq=array,
            time_coords=np.array([0.0, 1.0], dtype=np.float64),
            n_gt_timesteps=1,
            n_pred_timesteps=1,
            total_timesteps=2,
            fill_mse_u_missing=0.0,
            fill_mse_v_missing=0.0,
            fill_mse_p_missing=0.0,
            fill_mse_all_missing=0.0,
            seq_mse_u_all=0.0,
            seq_mse_v_all=0.0,
            seq_mse_p_all=0.0,
            seq_mse_all=0.0,
        )

    def fake_extract_feature_matrix_for_sequence(*, u_seq, **kwargs):
        marker = float(np.asarray(u_seq, dtype=np.float64).reshape(-1)[0])
        n_rows = int(np.asarray(u_seq).shape[0]) * 4
        X = np.column_stack(
            [
                np.full(n_rows, marker, dtype=np.float64),
                np.arange(n_rows, dtype=np.float64),
            ]
        )
        y = np.full(n_rows, marker, dtype=np.float64)
        return X, y, {}

    monkeypatch.setattr(ns, "prepare_sequence_bundle", fake_prepare_sequence_bundle)
    monkeypatch.setattr(ns, "make_variant_data", fake_make_variant_data)
    monkeypatch.setattr(ns, "extract_feature_matrix_for_sequence", fake_extract_feature_matrix_for_sequence)

    def fake_fit_once(*, X, y, seed, **kwargs):
        marker = int(np.unique(np.asarray(X[:, 0], dtype=np.float64))[0])
        assert np.unique(np.asarray(y, dtype=np.float64)).size == 1
        fit_calls.append((marker, int(seed)))
        return {
            "equation_str": f"x_{marker}",
            "equation_complexity": 1,
            "metrics": {
                "mse": 0.0,
                "mae": 0.0,
                "y_rms": 1.0,
                "r2": 1.0,
                "r2_clipped": 1.0,
            },
        }

    result = run_ns_experiment(
        common_args=NSCommonArgs(
            dm_ckpt="ns-dm.pt",
            corrector_ckpt="ns-corrector.pt",
            data_root="data/ns2d",
            split="test",
            equation="v",
            num_seq=3,
            seq_indices=None,
            seeds="0,1",
            remove_every_list="",
            keep_n_real_list="1",
            budget_mode="matched",
            crop_h=2,
            crop_w=2,
            boundary_margin=1,
            obstacle_margin=1,
            generation_chunk_size=4,
            use_multiprocessing=False,
            dm_steps=1,
            dm_rho=7.0,
            synth_seed_base=100,
            max_points=8,
            viscous_feature_mode="nu_scaled",
            csv_out=str(csv_out),
            equations_csv_out=str(eq_out),
        ),
        backend_args=SimpleNamespace(),
        backend_hooks=NSBackendHooks(
            name="fake_ns",
            fit_once=fake_fit_once,
            build_backend_row_fields=lambda backend_args: {},
            append_equations_table=None,
            error_status="error",
        ),
    )

    assert result["n_ok"] == 18
    assert result["n_failed"] == 0
    assert len(fit_calls) == 18
    assert {marker for marker, _ in fit_calls} == {0, 1, 2}
    assert {seed for _, seed in fit_calls} == {0, 1}

    with csv_out.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 18
    assert {int(row["source_seq_index"]) for row in rows} == {0, 1, 2}
    assert {int(row["seed"]) for row in rows} == {0, 1}
    counts = Counter((int(row["source_seq_index"]), int(row["seed"])) for row in rows)
    assert len(counts) == 6
    assert all(count == 3 for count in counts.values())