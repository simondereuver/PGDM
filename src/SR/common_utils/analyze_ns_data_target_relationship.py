from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.SR.common_utils.experiment_utils import compute_correlation_summary, select_split_sequence_indices
from src.SR.common_utils.frame_selection import parse_int_list, parse_seed_list
from src.SR.ns_utils.ns_corrector_utils import load_corrector_bundle
from src.SR.ns_utils.ns_dm_utils import load_dm_bundle
from src.SR.ns_utils.ns_topup_common import (
    extract_feature_matrix_for_sequence,
    load_conditioning_cache,
    prepare_sequence_bundle,
)


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y_true.size == 0 or y_true.size != y_pred.size:
        return float("nan")
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    y_mean = float(np.mean(y_true))
    ss_tot = float(np.sum((y_true - y_mean) ** 2))
    if ss_tot <= 1e-20:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def _fit_linear_full(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    Xa = np.column_stack([np.ones((X.shape[0], 1), dtype=np.float64), X])
    beta, *_ = np.linalg.lstsq(Xa, y, rcond=None)
    yhat = Xa @ beta
    return beta, _safe_r2(y, yhat)


def _fit_c_only(X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x0, x1, x2, x3 = [X[:, i] for i in range(4)]
    z = y - (x0 + x1 + x2)
    denom = float(np.dot(x3, x3))
    if denom <= 1e-20:
        return float("nan"), float("nan")
    c = float(np.dot(x3, z) / denom)
    yhat = x0 + x1 + x2 + c * x3
    return c, _safe_r2(y, yhat)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Analyze NS data-target relationship on full GT/DM/PhysDM sequences (not SR outputs)."
    )
    p.add_argument("--dm-ckpt", type=str, required=True)
    p.add_argument("--corrector-ckpt", type=str, required=True)
    p.add_argument("--data-root", type=str, default="data/ns2d")
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--equation", type=str, default="v", choices=["u", "v"])
    p.add_argument("--num-seq", type=int, default=1)
    p.add_argument("--seq-indices", type=str, default="")
    p.add_argument("--seeds", type=str, default="0")
    p.add_argument("--crop-h", type=int, default=64)
    p.add_argument("--crop-w", type=int, default=64)
    p.add_argument("--boundary-margin", type=int, default=4)
    p.add_argument("--obstacle-margin", type=int, default=4)
    p.add_argument("--generation-chunk-size", type=int, default=16)
    p.add_argument("--use-multiprocessing", action="store_true")
    p.add_argument("--dm-steps", type=int, default=80)
    p.add_argument("--dm-rho", type=float, default=7.0)
    p.add_argument("--synth-seed-base", type=int, default=10000)
    p.add_argument("--viscous-feature-mode", type=str, default="raw", choices=["raw", "nu_scaled"])
    p.add_argument("--out-csv", type=str, default="")
    return p


def main() -> None:
    args = build_parser().parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dm_bundle = load_dm_bundle(args.dm_ckpt, device=device)
    corr_bundle = load_corrector_bundle(args.corrector_ckpt, device=device)

    raw_x, raw_mask, raw_sdf, params_list = load_conditioning_cache(
        bundle=dm_bundle,
        data_root=args.data_root,
        generation_chunk_size=int(args.generation_chunk_size),
        use_multiprocessing=bool(args.use_multiprocessing),
    )

    split_path = dm_bundle.split_path
    if split_path is None or not Path(split_path).exists():
        raise RuntimeError("DM checkpoint does not provide a valid split path")

    total_b = int(raw_x.shape[0])
    seq_indices = select_split_sequence_indices(
        split_path=str(split_path),
        split_name=str(args.split),
        num_seq=int(args.num_seq),
        seq_indices_str=(str(args.seq_indices) if str(args.seq_indices).strip() else None),
        total_b=total_b,
        parse_int_list_fn=parse_int_list,
    )
    seeds = parse_seed_list(args.seeds)

    rows: list[dict[str, object]] = []

    for seq_pos, seq_index in enumerate(seq_indices):
        for seed in seeds:
            synth_seed = int(args.synth_seed_base + 100000 * int(seed) + seq_pos)
            seq = prepare_sequence_bundle(
                seq_index=int(seq_index),
                raw_x=raw_x,
                raw_mask=raw_mask,
                raw_sdf=raw_sdf,
                params_list=params_list,
                bundle=dm_bundle,
                corrector_bundle=corr_bundle,
                crop_h=int(args.crop_h),
                crop_w=int(args.crop_w),
                synth_seed=synth_seed,
                dm_steps=int(args.dm_steps),
                dm_rho=float(args.dm_rho),
            )

            variants = {
                "gt_full": (seq.u_real, seq.v_real, seq.p_real),
                "dm_full": (seq.u_dm, seq.v_dm, seq.p_dm),
                "physdm_full": (seq.u_phys, seq.v_phys, seq.p_phys),
            }

            for variant_name, (u_seq, v_seq, p_seq) in variants.items():
                tcoords = seq.dt * np.arange(u_seq.shape[0], dtype=np.float64)
                X, y, _ = extract_feature_matrix_for_sequence(
                    u_seq=np.asarray(u_seq, dtype=np.float64),
                    v_seq=np.asarray(v_seq, dtype=np.float64),
                    p_seq=np.asarray(p_seq, dtype=np.float64),
                    mask_2d=seq.mask_2d,
                    time_coords=tcoords,
                    dx=float(seq.dx),
                    dy=float(seq.dy),
                    rho=float(seq.rho),
                    mu=float(seq.mu),
                    equation=str(args.equation),
                    boundary_margin=int(args.boundary_margin),
                    obstacle_margin=int(args.obstacle_margin),
                    viscous_feature_mode=str(args.viscous_feature_mode),
                )

                corr = compute_correlation_summary(X, y)
                beta, r2_lin = _fit_linear_full(X, y)
                c_only, r2_c_only = _fit_c_only(X, y)

                row = {
                    "seq_index": int(seq_index),
                    "seed": int(seed),
                    "variant": variant_name,
                    "n_points": int(X.shape[0]),
                    "coef_intercept": float(beta[0]),
                    "coef_x0": float(beta[1]),
                    "coef_x1": float(beta[2]),
                    "coef_x2": float(beta[3]),
                    "coef_x3": float(beta[4]),
                    "r2_linear_full": float(r2_lin),
                    "coef_c_only": float(c_only),
                    "r2_c_only_model": float(r2_c_only),
                    "corr_x0_y": float(corr.get("corr_x0_y", float("nan"))),
                    "corr_x1_y": float(corr.get("corr_x1_y", float("nan"))),
                    "corr_x2_y": float(corr.get("corr_x2_y", float("nan"))),
                    "corr_x3_y": float(corr.get("corr_x3_y", float("nan"))),
                }
                rows.append(row)

    out = pd.DataFrame(rows).sort_values(["seq_index", "seed", "variant"]).reset_index(drop=True)

    with pd.option_context("display.max_columns", None, "display.width", 220):
        print(out.to_string(index=False))

    if args.out_csv:
        out_path = Path(args.out_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_path, index=False)
        print(f"\n[done] wrote: {out_path}")


if __name__ == "__main__":
    main()
