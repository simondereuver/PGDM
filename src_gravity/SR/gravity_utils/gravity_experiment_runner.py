from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from ..common_utils.csv_utils import append_csv_row, default_equations_csv_path
from ..common_utils.experiment_utils import (
    build_base_result_row,
    build_failed_result_row,
    compute_correlation_summary,
    select_split_sequence_indices,
    subsample_xy,
)
from ..common_utils.frame_selection import (
    build_frame_selection_specs,
    parse_int_list,
    parse_keep_n_real_list,
    parse_remove_every_list,
    parse_seed_list,
)
from ..common_utils.recovery_utils import expected_terms_from_equation
from .gravity_corrector_utils import load_gravity_corrector_bundle
from .gravity_dm_utils import build_dm_bundle
from .gravity_recovery_utils import evaluate_gravity_exact_recovery, gravity_expected_equation_string
from .gravity_topup_common import (
    extract_feature_matrix_for_sequence,
    feature_names_for_equation,
    load_conditioning_cache,
    make_variant_data,
    prepare_sequence_bundle,
)


@dataclass
class GravityCommonArgs:
    dm_ckpt: str
    corrector_ckpt: str
    data_root: str
    split: str
    num_seq: int
    seq_indices: str | None
    seeds: str
    remove_every_list: str
    keep_n_real_list: str
    budget_mode: str
    crop_h: int
    crop_w: int
    max_points: int
    dm_steps: int
    dm_rho: float
    synth_seed_base: int
    generation_chunk_size: int
    source_mask_radius_factor: float
    source_mask_radius_pix: float
    data_workers: int
    csv_out: str
    equations_csv_out: str


@dataclass
class GravityBackendHooks:
    name: str
    fit_once: Callable[..., dict[str, Any]]
    build_backend_row_fields: Callable[[Any], dict[str, Any]]
    append_equations_table: Callable[..., None] | None
    error_status: str


@dataclass
class GravitySharedContext:
    """Shared expensive state for a run_all invocation.

    The DM, VAE, corrector, cached solver arrays, selected sequence indices,
    frame specs, and generated DM/PhysDM sequences are shared across backends.
    This prevents sampling the same conditioned sequence once for DEAP, once
    for GPLearn, and once for PySR.
    """

    device: torch.device
    bundle: Any
    corrector_bundle: Any
    raw_maps: np.ndarray
    raw_positions: np.ndarray
    params_list: list[dict]
    seq_indices: list[int]
    seeds: list[int]
    frame_specs: list[Any]
    sequence_cache: dict[tuple[int, int], Any] = field(default_factory=dict)


def add_gravity_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--dm-ckpt", type=str, required=True)
    parser.add_argument("--corrector-ckpt", type=str, required=True)
    parser.add_argument("--data-root", type=str, default="data/gravity_newton")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--num-seq", type=int, default=30)
    parser.add_argument("--seq-indices", type=str, default=None)
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--remove-every-list", type=str, default="")
    parser.add_argument("--keep-n-real-list", type=str, default="2,4,8,16")
    parser.add_argument("--budget-mode", type=str, default="independent", choices=["matched", "common", "independent"])
    parser.add_argument("--crop-h", type=int, default=64)
    parser.add_argument("--crop-w", type=int, default=64)
    parser.add_argument("--max-points", type=int, default=132000)
    parser.add_argument("--dm-steps", type=int, default=80)
    parser.add_argument("--dm-rho", type=float, default=7.0)
    parser.add_argument("--synth-seed-base", type=int, default=10000)
    parser.add_argument("--generation-chunk-size", type=int, default=32)
    parser.add_argument(
        "--source-mask-radius-factor",
        type=float,
        default=0.0,
        help="Exclude SR rows with r < factor*softening around the source. Set 0 together with --source-mask-radius-pix 0 to disable.",
    )
    parser.add_argument(
        "--source-mask-radius-pix",
        type=float,
        default=0.0,
        help="Optional absolute source-mask radius in pixels; effective radius is max(factor*softening, pix*dx).",
    )
    parser.add_argument(
        "--data-workers",
        type=int,
        default=1,
        help="CPU workers for generating the cached gravity solver data. Existing caches are loaded normally.",
    )
    parser.add_argument("--csv-out", type=str, required=True)
    parser.add_argument("--equations-csv-out", type=str, default="")
    return parser


def gravity_common_args_from_namespace(args: argparse.Namespace) -> GravityCommonArgs:
    equations_csv_out = (
        args.equations_csv_out.strip()
        if str(args.equations_csv_out).strip() != ""
        else default_equations_csv_path(args.csv_out)
    )
    return GravityCommonArgs(
        dm_ckpt=str(args.dm_ckpt),
        corrector_ckpt=str(args.corrector_ckpt),
        data_root=str(args.data_root),
        split=str(args.split),
        num_seq=int(args.num_seq),
        seq_indices=args.seq_indices,
        seeds=str(args.seeds),
        remove_every_list=str(args.remove_every_list),
        keep_n_real_list=str(args.keep_n_real_list),
        budget_mode=str(args.budget_mode),
        crop_h=int(args.crop_h),
        crop_w=int(args.crop_w),
        max_points=int(args.max_points),
        dm_steps=int(args.dm_steps),
        dm_rho=float(args.dm_rho),
        synth_seed_base=int(args.synth_seed_base),
        generation_chunk_size=int(args.generation_chunk_size),
        source_mask_radius_factor=float(args.source_mask_radius_factor),
        source_mask_radius_pix=float(args.source_mask_radius_pix),
        data_workers=int(args.data_workers),
        csv_out=str(args.csv_out),
        equations_csv_out=str(equations_csv_out),
    )


def build_gravity_shared_context(common_args: GravityCommonArgs) -> GravitySharedContext:
    """Load models/data and prepare split/frame metadata once.

    Pass the returned object into each backend run to reuse the same generated
    DM/PhysDM sequence for every backend.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    bundle = build_dm_bundle(common_args.dm_ckpt, device=device)
    corrector_bundle = load_gravity_corrector_bundle(common_args.corrector_ckpt, device=device)

    raw_maps, raw_positions, params_list = load_conditioning_cache(
        bundle=bundle,
        data_root=common_args.data_root,
        generation_chunk_size=int(common_args.generation_chunk_size),
        generation_num_workers=int(common_args.data_workers),
    )

    total_b = int(raw_maps.shape[0])
    split_path = bundle.split_path
    if split_path is None or not Path(split_path).exists():
        raise RuntimeError("Gravity DM checkpoint does not provide a valid split path")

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

    frame_specs = build_frame_selection_specs(
        total_t=int(bundle.T),
        remove_every_list=remove_every_list,
        keep_n_real_list=keep_n_real_list,
    )

    return GravitySharedContext(
        device=device,
        bundle=bundle,
        corrector_bundle=corrector_bundle,
        raw_maps=raw_maps,
        raw_positions=raw_positions,
        params_list=params_list,
        seq_indices=[int(x) for x in seq_indices],
        seeds=[int(x) for x in seeds],
        frame_specs=list(frame_specs),
    )


def _build_common_row_fields(common_args: GravityCommonArgs) -> dict[str, Any]:
    return {
        "track": "gravity_potential",
        "split": str(common_args.split),
        "equation_target": "distance_from_phi",
        "schema_version": "sr_main_v1",
        "crop_h": int(common_args.crop_h),
        "crop_w": int(common_args.crop_w),
        "budget_mode": str(common_args.budget_mode),
        "dm_ckpt": str(common_args.dm_ckpt),
        "corrector_ckpt": str(common_args.corrector_ckpt),
        "dm_steps": int(common_args.dm_steps),
        "dm_rho": float(common_args.dm_rho),
        "source_mask_radius_factor": float(common_args.source_mask_radius_factor),
        "source_mask_radius_pix": float(common_args.source_mask_radius_pix),
        "data_workers": int(common_args.data_workers),
        "target_equation": gravity_expected_equation_string(G_value=1.0),
    }


def _build_track_fields(seq, variant) -> dict[str, Any]:
    return {
        "n_gt_timesteps": int(variant.n_gt_timesteps),
        "n_pred_timesteps": int(variant.n_pred_timesteps),
        "total_timesteps_for_variant": int(variant.total_timesteps),
        "fill_mse_missing": float(variant.fill_mse_missing),
        "seq_mse_all": float(variant.seq_mse_all),
        "mass_gt": float(seq.mass),
        "softening_gt": float(seq.softening),
        "dx": float(seq.dx),
        "dt_saved": float(seq.dt_saved),
        "G": float(seq.G),
    }


def run_gravity_experiment(
    *,
    common_args: GravityCommonArgs,
    backend_args: Any,
    backend_hooks: GravityBackendHooks,
    shared_context: GravitySharedContext | None = None,
) -> dict[str, Any]:
    if shared_context is None:
        shared_context = build_gravity_shared_context(common_args)
    else:
        print(f"[shared] reusing sampled gravity context for backend={backend_hooks.name}")

    bundle = shared_context.bundle
    corrector_bundle = shared_context.corrector_bundle
    raw_maps = shared_context.raw_maps
    raw_positions = shared_context.raw_positions
    params_list = shared_context.params_list
    seq_indices = shared_context.seq_indices
    seeds = shared_context.seeds
    frame_specs = shared_context.frame_specs

    feature_names = feature_names_for_equation()
    common_row_fields = _build_common_row_fields(common_args)
    backend_row_fields = backend_hooks.build_backend_row_fields(backend_args)

    n_total = 0
    n_ok = 0
    n_failed = 0

    for seq_pos, seq_index in enumerate(seq_indices):
        for seed in seeds:
            synth_seed = int(common_args.synth_seed_base + 100000 * seed + seq_pos)
            try:
                cache_key = (int(seq_index), int(seed))
                if cache_key not in shared_context.sequence_cache:
                    print(
                        f"[sample] seq_index={int(seq_index)} seed={int(seed)} synth_seed={int(synth_seed)}",
                        flush=True,
                    )
                    shared_context.sequence_cache[cache_key] = prepare_sequence_bundle(
                        seq_index=int(seq_index),
                        raw_maps=raw_maps,
                        raw_positions=raw_positions,
                        params_list=params_list,
                        bundle=bundle,
                        corrector_bundle=corrector_bundle,
                        synth_seed=synth_seed,
                        dm_steps=int(common_args.dm_steps),
                        dm_rho=float(common_args.dm_rho),
                    )
                else:
                    print(
                        f"[sample] reuse cached seq_index={int(seq_index)} seed={int(seed)} for backend={backend_hooks.name}",
                        flush=True,
                    )
                seq = shared_context.sequence_cache[cache_key]
            except Exception as e:
                append_csv_row(
                    common_args.csv_out,
                    {
                        "status": "error_prepare_sequence",
                        "track": "gravity_potential",
                        "split": str(common_args.split),
                        "seq_index": int(seq_index),
                        "seed": int(seed),
                        "equation_target": "distance_from_phi",
                        "variant": "prepare_sequence",
                        "sr_algorithm": backend_hooks.name,
                        "error": repr(e),
                        "dm_ckpt": str(common_args.dm_ckpt),
                        "corrector_ckpt": str(common_args.corrector_ckpt),
                    },
                )
                n_failed += 1
                continue

            eval_build_error: Exception | None = None
            X_eval_full_gt = None
            y_eval_full_gt = None
            try:
                X_eval_full_gt, y_eval_full_gt = extract_feature_matrix_for_sequence(
                    phi_seq=seq.phi_real,
                    positions_seq=seq.positions,
                    mass=float(seq.mass),
                    G=float(seq.G),
                    softening=float(seq.softening),
                    dx=float(seq.dx),
                    crop_h=int(common_args.crop_h),
                    crop_w=int(common_args.crop_w),
                    source_mask_radius_factor=float(common_args.source_mask_radius_factor),
                    source_mask_radius_pix=float(common_args.source_mask_radius_pix),
                )
            except Exception as e:
                eval_build_error = e

            for spec in frame_specs:
                removed_idx = np.asarray(spec.removed_idx, dtype=np.int64)
                kept_idx = np.asarray(spec.kept_idx, dtype=np.int64)
                variants = [
                    make_variant_data(seq=seq, variant_name="gt_sparse", removed_idx=removed_idx, kept_idx=kept_idx),
                    make_variant_data(seq=seq, variant_name="dm_fill", removed_idx=removed_idx, kept_idx=kept_idx),
                    make_variant_data(seq=seq, variant_name="physdm_fill", removed_idx=removed_idx, kept_idx=kept_idx),
                ]

                build_errors: dict[str, Exception] = {}
                variant_xy: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                candidate_counts: dict[str, int] = {}

                for variant in variants:
                    try:
                        X, y = extract_feature_matrix_for_sequence(
                            phi_seq=variant.phi_seq,
                            positions_seq=variant.positions_seq,
                            mass=float(seq.mass),
                            G=float(seq.G),
                            softening=float(seq.softening),
                            dx=float(seq.dx),
                            crop_h=int(common_args.crop_h),
                            crop_w=int(common_args.crop_w),
                            source_mask_radius_factor=float(common_args.source_mask_radius_factor),
                            source_mask_radius_pix=float(common_args.source_mask_radius_pix),
                        )
                        if X.shape[0] < 8:
                            raise RuntimeError(f"Too few symbolic points after cropping: {X.shape[0]}")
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
                            if common_args.budget_mode in {"matched", "common"}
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
                        track_fields=_build_track_fields(seq, variant),
                        extra_backend_fields=backend_row_fields,
                    )
                    base_row["feature_names"] = ";".join(feature_names)
                    base_row["backend"] = str(backend_hooks.name)
                    base_row["source_seq_index"] = int(seq_index)
                    base_row["candidate_points"] = int(candidate_counts.get(variant.name, 0))
                    base_row["eval_policy"] = "full_gt_same_source_sequence"

                    if eval_build_error is not None:
                        append_csv_row(
                            common_args.csv_out,
                            build_failed_result_row(
                                base_row=base_row,
                                status="error_build_eval_dataset",
                                error=eval_build_error,
                                selected_points=0,
                                n_features=3,
                            ),
                        )
                        n_failed += 1
                        continue

                    if variant.name in build_errors:
                        append_csv_row(
                            common_args.csv_out,
                            build_failed_result_row(
                                base_row=base_row,
                                status="error_build_dataset",
                                error=build_errors[variant.name],
                                selected_points=0,
                                n_features=3,
                            ),
                        )
                        n_failed += 1
                        continue

                    try:
                        X_full, y_full = variant_xy[variant.name]
                        X_used, y_used = subsample_xy(X_full, y_full, n_take=int(budget_target_points), seed=int(seed))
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
                        rec = evaluate_gravity_exact_recovery(eq_str, G_value=float(seq.G))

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
                            "equation_final": eq_str,
                            "equation_complexity": fit_output.get("equation_complexity", ""),
                            **expected_terms_from_equation(eq_str, n_features=3),
                            **corr_used,
                            "target_mse": float(metrics["mse"]),
                            "target_mae": float(metrics["mae"]),
                            "target_r2": float(metrics["r2"]),
                            "target_r2_clipped": float(metrics["r2_clipped"]),
                            "exact_recovery": bool(rec["exact_recovery"]),
                            "recovery_scale": rec["scale_estimate"],
                            "recovery_residual_rel": rec["residual_rel"],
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
                                equation_target="distance_from_phi",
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
                        row = build_failed_result_row(
                            base_row=base_row,
                            status=str(backend_hooks.error_status),
                            error=e,
                            selected_points=int(budget_target_points),
                            n_features=3,
                        )
                        row.update({
                            "equation_final": "",
                            "exact_recovery": False,
                            "recovery_scale": float("nan"),
                            "recovery_residual_rel": float("nan"),
                        })
                        append_csv_row(common_args.csv_out, row)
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
