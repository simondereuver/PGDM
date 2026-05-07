from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
<<<<<<< HEAD
import torch
=======
>>>>>>> origin

from ..common_utils.csv_utils import append_csv_row, default_equations_csv_path
from ..common_utils.experiment_utils import (
    build_base_result_row,
    build_failed_result_row,
    compute_correlation_summary,
    select_split_sequence_indices,
    subsample_xy,
)
<<<<<<< HEAD
from ..common_utils.recovery_utils import expected_terms_from_equation
=======
>>>>>>> origin
from ..common_utils.frame_selection import (
    FrameSelectionSpec,
    build_frame_selection_specs,
    get_removed_from_kept,
<<<<<<< HEAD
=======
    get_uniform_kept_frame_indices,
>>>>>>> origin
    parse_int_list,
    parse_keep_n_real_list,
    parse_remove_every_list,
    parse_seed_list,
)
from .ns_corrector_utils import load_corrector_bundle
from .ns_dm_utils import load_dm_bundle
from .ns_topup_common import (
    extract_feature_matrix_for_sequence,
    feature_names_for_equation,
    load_conditioning_cache,
    make_variant_data,
    prepare_sequence_bundle,
)


@dataclass
class NSCommonArgs:
    dm_ckpt: str
    corrector_ckpt: str
    data_root: str
    split: str
    equation: str
    num_seq: int
    seq_indices: str | None
    seeds: str
    remove_every_list: str
    keep_n_real_list: str
<<<<<<< HEAD
=======
    keep_n_real_policy: str
>>>>>>> origin
    budget_mode: str
    crop_h: int
    crop_w: int
    boundary_margin: int
    obstacle_margin: int
    generation_chunk_size: int
    use_multiprocessing: bool
    dm_steps: int
    dm_rho: float
    synth_seed_base: int
    max_points: int
    viscous_feature_mode: str
    csv_out: str
    equations_csv_out: str


@dataclass
class NSBackendHooks:
    name: str
    fit_once: Callable[..., dict[str, Any]]
    build_backend_row_fields: Callable[[Any], dict[str, Any]]
    append_equations_table: Callable[..., None] | None
    error_status: str


def add_ns_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--viscous-feature-mode", type=str, default="nu_scaled", choices=["raw", "nu_scaled"])
    parser.add_argument("--dm-ckpt", type=str, required=True)
    parser.add_argument("--corrector-ckpt", type=str, required=True)
    parser.add_argument("--data-root", type=str, default="data/ns2d")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--equation", type=str, choices=["u", "v"], default="v")
    parser.add_argument("--num-seq", type=int, default=8)
    parser.add_argument("--seq-indices", type=str, default=None)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--remove-every-list", type=str, default="")
    parser.add_argument("--keep-n-real-list", type=str, default="")
<<<<<<< HEAD
=======
    parser.add_argument(
        "--keep-n-real-policy",
        type=str,
        default="interior_uniform",
        choices=["interior_uniform", "full_range_uniform"],
        help="Policy used to pick kept frames when --keep-n-real-list is set.",
    )
>>>>>>> origin
    parser.add_argument("--budget-mode", type=str, default="matched", choices=["matched", "independent"])
    parser.add_argument("--crop-h", type=int, default=64)
    parser.add_argument("--crop-w", type=int, default=64)
    parser.add_argument("--boundary-margin", type=int, default=4)
    parser.add_argument("--obstacle-margin", type=int, default=4)
    parser.add_argument("--generation-chunk-size", type=int, default=16)
    parser.add_argument("--use-multiprocessing", action="store_true")
    parser.add_argument("--dm-steps", type=int, default=80)
    parser.add_argument("--dm-rho", type=float, default=7.0)
    parser.add_argument("--synth-seed-base", type=int, default=10000)
    parser.add_argument("--max-points", type=int, default=25000)
    parser.add_argument("--csv-out", type=str, required=True)
    parser.add_argument("--equations-csv-out", type=str, default="")
    return parser


def ns_common_args_from_namespace(args: argparse.Namespace) -> NSCommonArgs:
    equations_csv_out = (
        args.equations_csv_out.strip()
        if str(args.equations_csv_out).strip() != ""
        else default_equations_csv_path(args.csv_out)
    )

    return NSCommonArgs(
        dm_ckpt=str(args.dm_ckpt),
        corrector_ckpt=str(args.corrector_ckpt),
        data_root=str(args.data_root),
        split=str(args.split),
        equation=str(args.equation),
        num_seq=int(args.num_seq),
        seq_indices=args.seq_indices,
        seeds=str(args.seeds),
        remove_every_list=str(args.remove_every_list),
        keep_n_real_list=str(args.keep_n_real_list),
<<<<<<< HEAD
=======
        keep_n_real_policy=str(args.keep_n_real_policy),
>>>>>>> origin
        budget_mode=str(args.budget_mode),
        crop_h=int(args.crop_h),
        crop_w=int(args.crop_w),
        boundary_margin=int(args.boundary_margin),
        obstacle_margin=int(args.obstacle_margin),
        generation_chunk_size=int(args.generation_chunk_size),
        use_multiprocessing=bool(args.use_multiprocessing),
        dm_steps=int(args.dm_steps),
        dm_rho=float(args.dm_rho),
        synth_seed_base=int(args.synth_seed_base),
        max_points=int(args.max_points),
        viscous_feature_mode=str(args.viscous_feature_mode),
        csv_out=str(args.csv_out),
        equations_csv_out=str(equations_csv_out),
    )


def _build_common_row_fields(common_args: NSCommonArgs) -> dict[str, Any]:
    return {
        "track": "navier_stokes",
        "split": str(common_args.split),
        "equation_target": str(common_args.equation),
        "crop_h": int(common_args.crop_h),
        "crop_w": int(common_args.crop_w),
        "boundary_margin": int(common_args.boundary_margin),
        "obstacle_margin": int(common_args.obstacle_margin),
        "budget_mode": str(common_args.budget_mode),
<<<<<<< HEAD
=======
        "keep_n_real_policy": str(common_args.keep_n_real_policy),
>>>>>>> origin
        "dm_ckpt": str(common_args.dm_ckpt),
        "corrector_ckpt": str(common_args.corrector_ckpt),
        "dm_steps": int(common_args.dm_steps),
        "dm_rho": float(common_args.dm_rho),
        "viscous_feature_mode": str(common_args.viscous_feature_mode),
        "schema_version": "sr_main_v1",
    }


def _build_ns_track_fields(variant) -> dict[str, Any]:
    return {
        "n_gt_timesteps": int(variant.n_gt_timesteps),
        "n_pred_timesteps": int(variant.n_pred_timesteps),
        "total_timesteps_for_variant": int(variant.total_timesteps),
        "fill_mse_u_missing": float(variant.fill_mse_u_missing),
        "fill_mse_v_missing": float(variant.fill_mse_v_missing),
        "fill_mse_p_missing": float(variant.fill_mse_p_missing),
        "fill_mse_all_missing": float(variant.fill_mse_all_missing),
        "seq_mse_u_all": float(variant.seq_mse_u_all),
        "seq_mse_v_all": float(variant.seq_mse_v_all),
        "seq_mse_p_all": float(variant.seq_mse_p_all),
        "seq_mse_all": float(variant.seq_mse_all),
    }


def _get_uniform_kept_frame_indices_ns(total_t: int, n_keep: int) -> np.ndarray:
    if n_keep < 0:
        raise ValueError(f"n_keep must be >= 0, got {n_keep}")
    if n_keep == 0:
        return np.asarray([], dtype=np.int64)
    if n_keep > total_t:
        raise ValueError(f"n_keep {n_keep} exceeds total_t {total_t}")
    if n_keep == total_t:
        return np.arange(total_t, dtype=np.int64)

    # NS-only policy: use interior anchors to avoid endpoint splice artifacts
    # in temporal derivatives used as SR targets.
    raw = np.linspace(0, total_t - 1, num=n_keep + 2)[1:-1]
    idx = np.round(raw).astype(np.int64)
    idx = np.clip(idx, 0, total_t - 1)

    used = set()
    out: list[int] = []
    for i in idx.tolist():
        if i not in used:
            used.add(i)
            out.append(int(i))

    if len(out) < n_keep:
        for i in range(total_t):
            if i not in used:
                out.append(i)
                used.add(i)
            if len(out) == n_keep:
                break

    return np.asarray(sorted(out), dtype=np.int64)


<<<<<<< HEAD
=======
def _get_kept_frame_indices_ns(total_t: int, n_keep: int, policy: str) -> np.ndarray:
    policy = str(policy).strip().lower()
    if policy == "interior_uniform":
        return _get_uniform_kept_frame_indices_ns(total_t, n_keep)
    if policy == "full_range_uniform":
        return get_uniform_kept_frame_indices(total_t, n_keep)
    raise ValueError(f"Unknown keep-n-real policy: {policy}")


>>>>>>> origin
def _build_ns_frame_selection_specs(
    *,
    total_t: int,
    remove_every_list: list[int],
    keep_n_real_list: list[int],
<<<<<<< HEAD
=======
    keep_n_real_policy: str,
>>>>>>> origin
) -> list[FrameSelectionSpec]:
    if keep_n_real_list:
        specs: list[FrameSelectionSpec] = []
        for k in keep_n_real_list:
<<<<<<< HEAD
            kept_idx = _get_uniform_kept_frame_indices_ns(total_t, int(k))
            removed_idx = get_removed_from_kept(total_t, kept_idx)
            label = "generated_only" if int(k) == 0 else f"keep_{int(k)}_uniform_interior"
=======
            kept_idx = _get_kept_frame_indices_ns(total_t, int(k), keep_n_real_policy)
            removed_idx = get_removed_from_kept(total_t, kept_idx)
            label = "generated_only" if int(k) == 0 else f"keep_{int(k)}_{str(keep_n_real_policy).strip().lower()}"
>>>>>>> origin
            specs.append(
                FrameSelectionSpec(
                    mode="keep_n_real",
                    value=int(k),
                    kept_idx=kept_idx,
                    removed_idx=removed_idx,
                    label=label,
                )
            )
        return specs

    return build_frame_selection_specs(
        total_t=total_t,
        remove_every_list=remove_every_list,
        keep_n_real_list=keep_n_real_list,
    )


def run_ns_experiment(
    *,
    common_args: NSCommonArgs,
    backend_args: Any,
    backend_hooks: NSBackendHooks,
) -> dict[str, Any]:
<<<<<<< HEAD
=======
    import torch

>>>>>>> origin
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    bundle = load_dm_bundle(common_args.dm_ckpt, device=device)
    corrector_bundle = load_corrector_bundle(common_args.corrector_ckpt, device=device)

    if bundle.field_kind != "uv_faces_p":
        raise RuntimeError(f"This script expects DM field_kind='uv_faces_p'. Got '{bundle.field_kind}'.")

    raw_x, raw_mask, raw_sdf, params_list = load_conditioning_cache(
        bundle=bundle,
        data_root=common_args.data_root,
        generation_chunk_size=common_args.generation_chunk_size,
        use_multiprocessing=common_args.use_multiprocessing,
    )

    total_b = int(raw_x.shape[0])
    split_path = bundle.split_path
    if split_path is None or not Path(split_path).exists():
        raise RuntimeError("DM checkpoint does not provide a valid split path")

    seq_indices = select_split_sequence_indices(
        split_path=str(split_path),
        split_name=common_args.split,
        num_seq=int(common_args.num_seq),
        seq_indices_str=common_args.seq_indices,
        total_b=total_b,
        parse_int_list_fn=parse_int_list,
    )

    seeds = parse_seed_list(common_args.seeds)
    keep_n_real_list = parse_keep_n_real_list(common_args.keep_n_real_list, int(bundle.T))
    if keep_n_real_list:
        if str(common_args.remove_every_list).strip() != "":
            raise ValueError("Use either --keep-n-real-list or --remove-every-list, not both.")
        remove_every_list = []
    else:
        remove_every_list = parse_remove_every_list(common_args.remove_every_list, int(bundle.T))

    frame_specs = _build_ns_frame_selection_specs(
        total_t=int(bundle.T),
        remove_every_list=remove_every_list,
        keep_n_real_list=keep_n_real_list,
<<<<<<< HEAD
=======
        keep_n_real_policy=str(common_args.keep_n_real_policy),
>>>>>>> origin
    )

    feature_names = feature_names_for_equation(
        common_args.equation,
        viscous_feature_mode=str(common_args.viscous_feature_mode),
    )

    common_row_fields = _build_common_row_fields(common_args)
    backend_row_fields = backend_hooks.build_backend_row_fields(backend_args)

    n_total = 0
    n_ok = 0
    n_failed = 0
<<<<<<< HEAD
=======
    header_written = False
>>>>>>> origin

    for seq_pos, seq_index in enumerate(seq_indices):
        for seed in seeds:
            synth_seed = int(common_args.synth_seed_base + 100000 * seed + seq_pos)

            try:
                seq = prepare_sequence_bundle(
                    seq_index=int(seq_index),
                    raw_x=raw_x,
                    raw_mask=raw_mask,
                    raw_sdf=raw_sdf,
                    params_list=params_list,
                    bundle=bundle,
                    corrector_bundle=corrector_bundle,
                    crop_h=int(common_args.crop_h),
                    crop_w=int(common_args.crop_w),
                    synth_seed=synth_seed,
                    dm_steps=int(common_args.dm_steps),
                    dm_rho=float(common_args.dm_rho),
                )
            except Exception as e:
                append_csv_row(
                    common_args.csv_out,
                    {
                        "status": "error_prepare_sequence",
                        "track": "navier_stokes",
                        "split": str(common_args.split),
                        "seq_index": int(seq_index),
                        "seed": int(seed),
                        "equation_target": str(common_args.equation),
                        "variant": "prepare_sequence",
                        "sr_algorithm": backend_hooks.name,
                        "remove_every": "",
                        "error": repr(e),
                        "dm_ckpt": str(common_args.dm_ckpt),
                        "corrector_ckpt": str(common_args.corrector_ckpt),
                    },
                )
                n_failed += 1
                continue

            for spec in frame_specs:
                removed_idx = np.asarray(spec.removed_idx, dtype=np.int64)
                kept_idx = np.asarray(spec.kept_idx, dtype=np.int64)

                variants = [
                    make_variant_data(seq=seq, variant_name="gt_sparse", removed_idx=removed_idx, kept_idx=kept_idx),
                    make_variant_data(seq=seq, variant_name="dm_fill", removed_idx=removed_idx, kept_idx=kept_idx),
                    make_variant_data(seq=seq, variant_name="physdm_fill", removed_idx=removed_idx, kept_idx=kept_idx),
                ]

                # Paper protocol: evaluate each fitted equation on full GT of the same source sequence.
                eval_build_error: Exception | None = None
                X_eval_full_gt = None
                y_eval_full_gt = None
                try:
                    gt_full_time = np.arange(seq.u_real.shape[0], dtype=np.float64) * float(seq.dt)
                    X_eval_full_gt, y_eval_full_gt, _ = extract_feature_matrix_for_sequence(
                        u_seq=seq.u_real,
                        v_seq=seq.v_real,
                        p_seq=seq.p_real,
                        mask_2d=seq.mask_2d,
                        time_coords=gt_full_time,
                        dx=float(seq.dx),
                        dy=float(seq.dy),
                        rho=float(seq.rho),
                        mu=float(seq.mu),
                        equation=str(common_args.equation),
                        boundary_margin=int(common_args.boundary_margin),
                        obstacle_margin=int(common_args.obstacle_margin),
                        viscous_feature_mode=str(common_args.viscous_feature_mode),
                    )
                except Exception as e:
                    eval_build_error = e

                build_errors: dict[str, Exception] = {}
                variant_xy: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                candidate_counts: dict[str, int] = {}

                for variant in variants:
                    try:
                        X, y, _ = extract_feature_matrix_for_sequence(
                            u_seq=variant.u_seq,
                            v_seq=variant.v_seq,
                            p_seq=variant.p_seq,
                            mask_2d=seq.mask_2d,
                            time_coords=variant.time_coords,
                            dx=float(seq.dx),
                            dy=float(seq.dy),
                            rho=float(seq.rho),
                            mu=float(seq.mu),
                            equation=str(common_args.equation),
                            boundary_margin=int(common_args.boundary_margin),
                            obstacle_margin=int(common_args.obstacle_margin),
                            viscous_feature_mode=str(common_args.viscous_feature_mode),
                        )
                        if X.shape[0] < 8:
                            raise RuntimeError(f"Too few symbolic points after masking: {X.shape[0]}")
                        variant_xy[variant.name] = (X, y)
                        candidate_counts[variant.name] = int(X.shape[0])
                    except Exception as e:
                        build_errors[variant.name] = e

                successful_candidates = [candidate_counts[v.name] for v in variants if v.name in candidate_counts]
                common_budget = int(min([int(common_args.max_points)] + successful_candidates)) if successful_candidates else 0

                for variant in variants:
                    n_total += 1

                    if variant.name in candidate_counts:
                        budget_target_points = (
                            int(common_budget)
                            if common_args.budget_mode == "matched"
                            else int(min(int(common_args.max_points), int(candidate_counts[variant.name])))
                        )
                    else:
                        budget_target_points = 0

                    base_row = build_base_result_row(
                        sr_algorithm=backend_hooks.name,
                        seq_index=int(seq_index),
                        seed=int(seed),
                        selection_mode=str(spec.mode),
                        selection_value=int(spec.value),
                        removed_idx=removed_idx,
                        kept_idx=kept_idx,
                        variant_name=str(variant.name),
                        budget_target_points=int(budget_target_points),
                        common_fields=common_row_fields,
                        track_fields=_build_ns_track_fields(variant),
                        extra_backend_fields=backend_row_fields,
                    )
                    base_row["feature_names"] = ";".join(feature_names)
                    base_row["backend"] = str(backend_hooks.name)
                    base_row["source_seq_index"] = int(seq_index)
                    base_row["candidate_points"] = int(candidate_counts.get(variant.name, 0))
                    base_row["eval_policy"] = "full_gt_same_source_sequence"

<<<<<<< HEAD
                    if eval_build_error is not None:
                        append_csv_row(
                            common_args.csv_out,
                            build_failed_result_row(
                                base_row=base_row,
                                status="error_build_eval_dataset",
                                error=eval_build_error,
                                selected_points=0,
                                n_features=4,
                            ),
=======
                    if not header_written:
                        init_row = build_failed_result_row(
                            base_row=base_row,
                            status="init",
                            error="init_row",
                            selected_points=0,
                            n_features=4,
                        )
                        append_csv_row(common_args.csv_out, init_row)
                        header_written = True

                    if eval_build_error is not None:
                        failed_row = build_failed_result_row(
                            base_row=base_row,
                            status="error_build_eval_dataset",
                            error=eval_build_error,
                            selected_points=0,
                            n_features=4,
                        )
                        append_csv_row(
                            common_args.csv_out,
                            failed_row,
>>>>>>> origin
                        )
                        n_failed += 1
                        continue

                    if variant.name in build_errors:
<<<<<<< HEAD
                        append_csv_row(
                            common_args.csv_out,
                            build_failed_result_row(
                                base_row=base_row,
                                status="error_build_dataset",
                                error=build_errors[variant.name],
                                selected_points=0,
                                n_features=4,
                            ),
=======
                        failed_row = build_failed_result_row(
                            base_row=base_row,
                            status="error_build_dataset",
                            error=build_errors[variant.name],
                            selected_points=0,
                            n_features=4,
                        )
                        append_csv_row(
                            common_args.csv_out,
                            failed_row,
>>>>>>> origin
                        )
                        n_failed += 1
                        continue

                    try:
                        X_full, y_full = variant_xy[variant.name]
                        X_used, y_used = subsample_xy(
                            X_full,
                            y_full,
                            n_take=int(budget_target_points),
                            seed=int(seed),
                        )
                        corr_used = compute_correlation_summary(X_used, y_used)

                        fit_output = backend_hooks.fit_once(
                            X=X_used,
                            y=y_used,
                            seed=int(seed),
                            backend_args=backend_args,
                            X_eval=X_eval_full_gt,
                            y_eval=y_eval_full_gt,
                        )

                        eq_str = str(fit_output["equation_str"])
                        metrics = fit_output["metrics"]

                        row = {
                            **base_row,
                            "status": "ok",
                            "selected_points": int(X_used.shape[0]),
                            "mse": float(metrics["mse"]),
                            "mae": float(metrics["mae"]),
                            "y_rms": float(metrics["y_rms"]),
                            "r2": float(metrics["r2"]),
                            "r2_clipped": float(metrics["r2_clipped"]),
                            "equation_best": eq_str,
<<<<<<< HEAD
                            "equation_final": eq_str,
                            "equation_complexity": fit_output.get("equation_complexity", ""),
                            **expected_terms_from_equation(eq_str, n_features=4),
                            **corr_used,
                            "target_mse": float(metrics["mse"]),
                            "target_mae": float(metrics["mae"]),
                            "target_r2": float(metrics["r2"]),
                            "target_r2_clipped": float(metrics["r2_clipped"]),
=======
                            "equation_complexity": fit_output.get("equation_complexity", ""),
                            **corr_used,
>>>>>>> origin
                            "error": "",
                        }
                        append_csv_row(common_args.csv_out, row)
                        n_ok += 1

                        if backend_hooks.append_equations_table is not None:
                            backend_hooks.append_equations_table(
                                csv_path=common_args.equations_csv_out,
                                seq_index=int(seq_index),
                                seed=int(seed),
                                split=str(common_args.split),
                                equation_target=str(common_args.equation),
                                variant=str(variant.name),
                                selection_mode=str(spec.mode),
                                selection_value=int(spec.value),
                                removed_idx=removed_idx,
                                kept_idx=kept_idx,
                                selected_points=int(X_used.shape[0]),
                                budget_mode=str(common_args.budget_mode),
                                budget_target_points=int(budget_target_points),
                                common_budget=int(common_budget),
                                fit_output=fit_output,
                            )

                    except Exception as e:
<<<<<<< HEAD
                        append_csv_row(
                            common_args.csv_out,
                            build_failed_result_row(
                                base_row=base_row,
                                status=str(backend_hooks.error_status),
                                error=e,
                                selected_points=int(budget_target_points),
                                n_features=4,
                            ),
=======
                        failed_row = build_failed_result_row(
                            base_row=base_row,
                            status=str(backend_hooks.error_status),
                            error=e,
                            selected_points=int(budget_target_points),
                            n_features=4,
                        )
                        append_csv_row(
                            common_args.csv_out,
                            failed_row,
>>>>>>> origin
                        )
                        n_failed += 1

    print("\n[done] results written to", common_args.csv_out)
    print("[done] equations written to", common_args.equations_csv_out)

    return {
        "backend": backend_hooks.name,
        "results_csv": common_args.csv_out,
        "equations_csv": common_args.equations_csv_out,
        "n_total": int(n_total),
        "n_ok": int(n_ok),
        "n_failed": int(n_failed),
    }