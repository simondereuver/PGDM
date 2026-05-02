from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.SR.common_utils.experiment_utils import compute_correlation_summary, select_split_sequence_indices
from src.SR.common_utils.frame_selection import parse_int_list, parse_seed_list
from src.SR.hc_utils.hc_corrector_utils import load_heat_corrector_bundle
from src.SR.hc_utils.hc_dm_utils import load_heat_dm_bundle
from src.SR.hc_utils.hc_topup_common import (
    load_conditioning_cache,
    prepare_sequence_bundle,
    reconstruct_temperature_from_faces,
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


def _fit_physics_scale(phi: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    phi = np.asarray(phi, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if phi.size == 0 or phi.size != y.size:
        return float("nan"), float("nan")
    denom = float(np.dot(phi, phi))
    if denom <= 1e-20:
        return float("nan"), float("nan")
    c = float(np.dot(phi, y) / denom)
    yhat = c * phi
    return c, _safe_r2(y, yhat)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size == 0 or a.size != b.size:
        return float("nan")
    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _center_crop_slices(h: int, w: int, crop_h: int, crop_w: int) -> tuple[slice, slice]:
    if crop_h > h or crop_w > w:
        raise ValueError(f"Requested crop {(crop_h, crop_w)} exceeds field size {(h, w)}")
    y0 = (h - crop_h) // 2
    x0 = (w - crop_w) // 2
    return slice(y0, y0 + crop_h), slice(x0, x0 + crop_w)


def extract_feature_matrix_for_sequence(
    *,
    T_seq: np.ndarray,
    qx_seq: np.ndarray,
    qy_seq: np.ndarray,
    k_map: np.ndarray,
    dx: float,
    equation: str,
    crop_h: int,
    crop_w: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    T_seq = np.asarray(T_seq, dtype=np.float64)
    qx_seq = np.asarray(qx_seq, dtype=np.float64)
    qy_seq = np.asarray(qy_seq, dtype=np.float64)
    k_map = np.asarray(k_map, dtype=np.float64)

    if T_seq.ndim != 3 or qx_seq.shape != T_seq.shape or qy_seq.shape != T_seq.shape:
        raise ValueError(f"Expected (T,H,W) with matching shapes, got T={T_seq.shape}, qx={qx_seq.shape}, qy={qy_seq.shape}")
    if k_map.shape != T_seq.shape[-2:]:
        raise ValueError(f"k_map shape {k_map.shape} incompatible with field shape {T_seq.shape[-2:]}")

    eq = str(equation).lower()
    if eq not in {"qx", "qy"}:
        raise ValueError(f"Unknown equation '{equation}', expected 'qx' or 'qy'")

    ys, xs = _center_crop_slices(T_seq.shape[1], T_seq.shape[2], int(crop_h), int(crop_w))
    k_c = k_map[ys, xs]

    X_all: list[np.ndarray] = []
    y_all: list[np.ndarray] = []
    phi_all: list[np.ndarray] = []

    for t in range(T_seq.shape[0]):
        Ti = T_seq[t]
        qxi = qx_seq[t]
        qyi = qy_seq[t]

        dTdy, dTdx = np.gradient(Ti, float(dx), float(dx), edge_order=2)

        dTdx_c = dTdx[ys, xs]
        dTdy_c = dTdy[ys, xs]
        qx_c = qxi[ys, xs]
        qy_c = qyi[ys, xs]

        X = np.column_stack([
            dTdx_c.reshape(-1),
            dTdy_c.reshape(-1),
            k_c.reshape(-1),
        ])

        if eq == "qx":
            y = qx_c.reshape(-1)
            phi = (-k_c * dTdx_c).reshape(-1)
        else:
            y = qy_c.reshape(-1)
            phi = (-k_c * dTdy_c).reshape(-1)

        mask = np.isfinite(X).all(axis=1) & np.isfinite(y) & np.isfinite(phi)
        X_all.append(X[mask])
        y_all.append(y[mask])
        phi_all.append(phi[mask])

    if not X_all:
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)

    return (
        np.concatenate(X_all, axis=0),
        np.concatenate(y_all, axis=0),
        np.concatenate(phi_all, axis=0),
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Analyze HC data-target relationship on full GT/DM/PhysDM sequences (not SR outputs)."
    )
    p.add_argument("--dm-ckpt", type=str, required=True)
    p.add_argument("--corrector-ckpt", type=str, required=True)
    p.add_argument("--data-root", type=str, default="data/heat_conduction")
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--equation", type=str, default="qx", choices=["qx", "qy"])
    p.add_argument("--num-seq", type=int, default=1)
    p.add_argument("--seq-indices", type=str, default="")
    p.add_argument("--seeds", type=str, default="0")
    p.add_argument("--crop-h", type=int, default=64)
    p.add_argument("--crop-w", type=int, default=64)
    p.add_argument("--save-every", type=int, default=1)
    p.add_argument("--dm-steps", type=int, default=80)
    p.add_argument("--dm-rho", type=float, default=7.0)
    p.add_argument("--synth-seed-base", type=int, default=10000)
    p.add_argument("--out-csv", type=str, default="")
    return p


def main() -> None:
    args = build_parser().parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dm_bundle = load_heat_dm_bundle(args.dm_ckpt, device=device)
    corr_bundle = load_heat_corrector_bundle(args.corrector_ckpt, device=device)

    raw_flux, raw_T, params_list = load_conditioning_cache(
        bundle=dm_bundle,
        data_root=args.data_root,
        save_every=int(args.save_every),
    )

    split_path = dm_bundle.split_path
    if split_path is None or not Path(split_path).exists():
        raise RuntimeError("DM checkpoint does not provide a valid split path")

    total_b = int(raw_flux.shape[0])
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
                raw_flux=raw_flux,
                raw_T=raw_T,
                params_list=params_list,
                bundle=dm_bundle,
                corrector_bundle=corr_bundle,
                synth_seed=synth_seed,
                dm_steps=int(args.dm_steps),
                dm_rho=float(args.dm_rho),
            )

            T_dm = reconstruct_temperature_from_faces(
                flux_faces=seq.flux_dm_faces,
                T0=seq.T0,
                dt=float(seq.dt),
                dx=float(seq.dx),
                source_seq=seq.source_seq,
            )
            T_phys = reconstruct_temperature_from_faces(
                flux_faces=seq.flux_phys_faces,
                T0=seq.T0,
                dt=float(seq.dt),
                dx=float(seq.dx),
                source_seq=seq.source_seq,
            )

            variants = {
                "gt_full": (seq.T_real, seq.qx_real, seq.qy_real),
                "dm_full": (T_dm, seq.qx_dm, seq.qy_dm),
                "physdm_full": (T_phys, seq.qx_phys, seq.qy_phys),
            }

            for variant_name, (T_seq, qx_seq, qy_seq) in variants.items():
                X, y, phi = extract_feature_matrix_for_sequence(
                    T_seq=np.asarray(T_seq, dtype=np.float64),
                    qx_seq=np.asarray(qx_seq, dtype=np.float64),
                    qy_seq=np.asarray(qy_seq, dtype=np.float64),
                    k_map=np.asarray(seq.k_map, dtype=np.float64),
                    dx=float(seq.dx),
                    equation=str(args.equation),
                    crop_h=int(args.crop_h),
                    crop_w=int(args.crop_w),
                )

                corr = compute_correlation_summary(X, y)
                beta, r2_lin = _fit_linear_full(X, y)
                c_phys, r2_phys = _fit_physics_scale(phi, y)

                row = {
                    "seq_index": int(seq_index),
                    "seed": int(seed),
                    "variant": variant_name,
                    "equation": str(args.equation),
                    "n_points": int(X.shape[0]),
                    "coef_intercept": float(beta[0]),
                    "coef_x0": float(beta[1]),
                    "coef_x1": float(beta[2]),
                    "coef_x2": float(beta[3]),
                    "r2_linear_full": float(r2_lin),
                    "coef_physics_scale": float(c_phys),
                    "r2_physics_model": float(r2_phys),
                    "corr_x0_y": float(corr.get("corr_x0_y", float("nan"))),
                    "corr_x1_y": float(corr.get("corr_x1_y", float("nan"))),
                    "corr_x2_y": float(corr.get("corr_x2_y", float("nan"))),
                    "corr_phi_y": float(_safe_corr(phi, y)),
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
