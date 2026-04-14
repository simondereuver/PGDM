from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from ..common_utils.csv_utils import append_csv_row, default_equations_csv_path
from ..common_utils.experiment_utils import select_split_sequence_indices
from ..common_utils.recovery_utils import evaluate_heat_exact_recovery
from ..common_utils.frame_selection import (
    build_frame_selection_specs,
    parse_int_list,
    parse_keep_n_real_list,
    parse_remove_every_list,
    parse_seed_list,
)
from .hc_corrector_utils import load_heat_corrector_bundle
from .hc_dm_utils import load_heat_dm_bundle
from .hc_topup_common import (
    candidate_points_for_variant,
    load_conditioning_cache,
    make_variant_data,
    prepare_sequence_bundle,
)


@dataclass
class HeatCommonArgs:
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
    save_every: int
    csv_out: str
    equations_csv_out: str


@dataclass
class HeatBackendHooks:
    name: str
    fit_once: Callable[..., dict[str, Any]]
    build_backend_row_fields: Callable[[Any], dict[str, Any]]
    append_equations_table: Callable[..., None] | None
    error_status: str


def add_heat_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--dm-ckpt", type=str, required=True)
    parser.add_argument("--corrector-ckpt", type=str, required=True)
    parser.add_argument("--data-root", type=str, default="data/heat_conduction")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--num-seq", type=int, default=8)
    parser.add_argument("--seq-indices", type=str, default=None)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--remove-every-list", type=str, default="")
    parser.add_argument("--keep-n-real-list", type=str, default="")
    parser.add_argument("--budget-mode", type=str, default="matched", choices=["matched", "independent"])
    parser.add_argument("--crop-h", type=int, default=64)
    parser.add_argument("--crop-w", type=int, default=64)
    parser.add_argument("--max-points", type=int, default=25000)
    parser.add_argument("--dm-steps", type=int, default=80)
    parser.add_argument("--dm-rho", type=float, default=7.0)
    parser.add_argument("--synth-seed-base", type=int, default=10000)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--csv-out", type=str, required=True)
    parser.add_argument("--equations-csv-out", type=str, default="")
    return parser


def heat_common_args_from_namespace(args: argparse.Namespace) -> HeatCommonArgs:
    equations_csv_out = (
        args.equations_csv_out.strip()
        if str(args.equations_csv_out).strip() != ""
        else default_equations_csv_path(args.csv_out)
    )

    return HeatCommonArgs(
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
        save_every=int(args.save_every),
        csv_out=str(args.csv_out),
        equations_csv_out=str(equations_csv_out),
    )


def run_heat_experiment(
    *,
    common_args: HeatCommonArgs,
    backend_args: Any,
    backend_hooks: HeatBackendHooks,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    bundle = load_heat_dm_bundle(common_args.dm_ckpt, device=device)
    corrector_bundle = load_heat_corrector_bundle(common_args.corrector_ckpt, device=device)

    raw_flux, raw_T, params_list = load_conditioning_cache(
        bundle=bundle,
        data_root=common_args.data_root,
        save_every=int(common_args.save_every),
    )

    total_b = int(raw_flux.shape[0])
    split_path = bundle.split_path
    if split_path is None or not Path(split_path).exists():
        raise RuntimeError("Heat DM checkpoint does not provide a valid split path")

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

    n_total = 0
    n_ok = 0
    n_failed = 0

    for seq_pos, seq_index in enumerate(seq_indices):
        for seed in seeds:
            synth_seed = int(common_args.synth_seed_base + 100000 * seed + seq_pos)

            try:
                seq = prepare_sequence_bundle(
                    seq_index=int(seq_index),
                    raw_flux=raw_flux,
                    raw_T=raw_T,
                    params_list=params_list,
                    bundle=bundle,
                    corrector_bundle=corrector_bundle,
                    synth_seed=synth_seed,
                    dm_steps=int(common_args.dm_steps),
                    dm_rho=float(common_args.dm_rho),
                )
            except Exception as e:
                append_csv_row(
                    common_args.csv_out,
                    {
                        "status": "error_prepare_sequence",
                        "track": "heat_conduction",
                        "split": str(common_args.split),
                        "seq_index": int(seq_index),
                        "seed": int(seed),
                        "variant": "prepare_sequence",
                        "sr_algorithm": backend_hooks.name,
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

                candidate_counts = {
                    v.name: candidate_points_for_variant(
                        variant=v,
                        k_map=seq.k_map,
                        dx=float(seq.dx),
                        crop_h=int(common_args.crop_h),
                        crop_w=int(common_args.crop_w),
                    )
                    for v in variants
                }
                common_budget = int(min([int(common_args.max_points)] + list(candidate_counts.values())))

                for variant in variants:
                    n_total += 1

                    budget_target_points = (
                        int(common_budget)
                        if common_args.budget_mode == "matched"
                        else int(min(int(common_args.max_points), int(candidate_counts[variant.name])))
                    )

                    base_row = {
                        "status": "ok",
                        "schema_version": "sr_main_v1",
                        "track": "heat_conduction",
                        "split": str(common_args.split),
                        "seq_index": int(seq_index),
                        "source_seq_index": int(seq_index),
                        "seed": int(seed),
                        "variant": str(variant.name),
                        "backend": backend_hooks.name,
                        "sr_algorithm": backend_hooks.name,
                        "selection_mode": str(spec.mode),
                        "selection_value": int(spec.value),
                        "remove_every": int(spec.value) if spec.mode == "remove_every" else "",
                        "keep_n_real": int(spec.value) if spec.mode == "keep_n_real" else "",
                        "removed_frame_indices": ";".join(str(int(i)) for i in removed_idx.tolist()),
                        "kept_frame_indices": ";".join(str(int(i)) for i in kept_idx.tolist()),
                        "n_removed_frames": int(len(removed_idx)),
                        "n_kept_frames": int(len(kept_idx)),
                        "n_gt_timesteps": int(variant.n_gt_timesteps),
                        "n_pred_timesteps": int(variant.n_pred_timesteps),
                        "total_timesteps_for_variant": int(variant.total_timesteps),
                        "budget_mode": str(common_args.budget_mode),
                        "budget_target_points": int(budget_target_points),
                        "candidate_points": int(candidate_counts[variant.name]),
                        "crop_h": int(common_args.crop_h),
                        "crop_w": int(common_args.crop_w),
                        "dm_ckpt": str(common_args.dm_ckpt),
                        "corrector_ckpt": str(common_args.corrector_ckpt),
                        "dm_steps": int(common_args.dm_steps),
                        "dm_rho": float(common_args.dm_rho),
                        "fill_mse_qx_missing": float(variant.fill_mse_qx_missing),
                        "fill_mse_qy_missing": float(variant.fill_mse_qy_missing),
                        "fill_mse_all_missing": float(variant.fill_mse_all_missing),
                        "seq_mse_qx_all": float(variant.seq_mse_qx_all),
                        "seq_mse_qy_all": float(variant.seq_mse_qy_all),
                        "seq_mse_all": float(variant.seq_mse_all),
                        "heat_T_policy": (
                            "reconstructed_from_sparse_real_face_flux"
                            if variant.name == "gt_sparse"
                            else "reconstructed_from_filled_face_flux"
                        ),
                        "eval_policy": "full_gt_same_source_sequence",
                        **backend_hooks.build_backend_row_fields(backend_args),
                    }

                    try:
                        fit_output = backend_hooks.fit_once(
                            T_train=variant.T_seq,
                            k_train=seq.k_map,
                            qx_train=variant.qx_seq,
                            qy_train=variant.qy_seq,
                            T_eval=seq.T_real,
                            k_eval=seq.k_map,
                            qx_eval=seq.qx_real,
                            qy_eval=seq.qy_real,
                            dx=float(seq.dx),
                            crop_h=int(common_args.crop_h),
                            crop_w=int(common_args.crop_w),
                            budget_target_points=int(budget_target_points),
                            seed=int(seed),
                            backend_args=backend_args,
                        )

                        row = {
                            **base_row,
                            "selected_points": int(fit_output["selected_points"]),
                            "qx_expression": str(fit_output["qx_expression"]),
                            "qy_expression": str(fit_output["qy_expression"]),
                            "equation_qx_final": str(fit_output["qx_expression"]),
                            "equation_qy_final": str(fit_output["qy_expression"]),
                            "equation_final": f"qx={fit_output['qx_expression']} || qy={fit_output['qy_expression']}",
                            "qx_complexity": fit_output.get("qx_complexity", ""),
                            "qy_complexity": fit_output.get("qy_complexity", ""),
                            "qx_mse": float(fit_output["qx_mse"]),
                            "qy_mse": float(fit_output["qy_mse"]),
                            "q_mse": float(fit_output["q_mse"]),
                            "qx_mae": float(fit_output["qx_mae"]),
                            "qy_mae": float(fit_output["qy_mae"]),
                            "q_mae": float(fit_output["q_mae"]),
                            "qx_r2": float(fit_output["qx_r2"]),
                            "qy_r2": float(fit_output["qy_r2"]),
                            "q_r2": float(fit_output["q_r2"]),
                            "qx_r2_clipped": float(fit_output["qx_r2_clipped"]),
                            "qy_r2_clipped": float(fit_output["qy_r2_clipped"]),
                            "q_r2_clipped": float(fit_output["q_r2_clipped"]),
                            "n_train_x": int(fit_output["n_train_x"]),
                            "n_train_y": int(fit_output["n_train_y"]),
                            "n_eval_x": int(fit_output["n_eval_x"]),
                            "n_eval_y": int(fit_output["n_eval_y"]),
                            "error": "",
                        }

                        qx_rec = evaluate_heat_exact_recovery(
                            str(fit_output["qx_expression"]),
                            component="qx",
                        )
                        qy_rec = evaluate_heat_exact_recovery(
                            str(fit_output["qy_expression"]),
                            component="qy",
                        )
                        row["qx_exact_recovery"] = bool(qx_rec["exact_recovery"])
                        row["qy_exact_recovery"] = bool(qy_rec["exact_recovery"])
                        row["joint_exact_recovery"] = bool(
                            row["qx_exact_recovery"] and row["qy_exact_recovery"]
                        )
                        row["qx_recovery_scale"] = qx_rec["scale_estimate"]
                        row["qy_recovery_scale"] = qy_rec["scale_estimate"]
                        row["qx_recovery_residual_rel"] = qx_rec["residual_rel"]
                        row["qy_recovery_residual_rel"] = qy_rec["residual_rel"]
                        append_csv_row(common_args.csv_out, row)
                        n_ok += 1

                        if backend_hooks.append_equations_table is not None:
                            backend_hooks.append_equations_table(
                                csv_path=common_args.equations_csv_out,
                                seq_index=int(seq_index),
                                seed=int(seed),
                                split=str(common_args.split),
                                variant=str(variant.name),
                                selection_mode=str(spec.mode),
                                selection_value=int(spec.value),
                                removed_idx=removed_idx,
                                kept_idx=kept_idx,
                                selected_points=int(fit_output["selected_points"]),
                                budget_mode=str(common_args.budget_mode),
                                budget_target_points=int(budget_target_points),
                                common_budget=int(common_budget),
                                fit_output=fit_output,
                            )

                    except Exception as e:
                        append_csv_row(
                            common_args.csv_out,
                            {
                                **base_row,
                                "status": str(backend_hooks.error_status),
                                "selected_points": int(budget_target_points),
                                "qx_expression": "",
                                "qy_expression": "",
                                "qx_mse": float("nan"),
                                "qy_mse": float("nan"),
                                "q_mse": float("nan"),
                                "qx_mae": float("nan"),
                                "qy_mae": float("nan"),
                                "q_mae": float("nan"),
                                "qx_r2": float("nan"),
                                "qy_r2": float("nan"),
                                "q_r2": float("nan"),
                                "qx_r2_clipped": float("nan"),
                                "qy_r2_clipped": float("nan"),
                                "q_r2_clipped": float("nan"),
                                "equation_qx_final": "",
                                "equation_qy_final": "",
                                "equation_final": "",
                                "qx_complexity": "",
                                "qy_complexity": "",
                                "qx_exact_recovery": False,
                                "qy_exact_recovery": False,
                                "joint_exact_recovery": False,
                                "qx_recovery_scale": float("nan"),
                                "qy_recovery_scale": float("nan"),
                                "qx_recovery_residual_rel": float("nan"),
                                "qy_recovery_residual_rel": float("nan"),
                                "n_train_x": 0,
                                "n_train_y": 0,
                                "n_eval_x": 0,
                                "n_eval_y": 0,
                                "error": repr(e),
                            },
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