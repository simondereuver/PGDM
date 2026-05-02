from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .SR.common_utils.experiment_utils import select_split_sequence_indices
from .SR.common_utils.frame_selection import parse_int_list, parse_seed_list
from .SR.gravity_utils.gravity_corrector_utils import load_gravity_corrector_bundle
from .SR.gravity_utils.gravity_dm_utils import build_dm_bundle
from .SR.gravity_utils.gravity_topup_common import (
    center_crop_slices,
    load_conditioning_cache,
    prepare_sequence_bundle,
)
from .equations.gravity_newton.solver import (
    make_xy_grid,
    render_single_mass_potential_sequence_from_positions,
)


# -----------------------------------------------------------------------------
# Basic metrics
# -----------------------------------------------------------------------------

def _finite_pair(pred: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)

    if pred.size != target.size:
        raise ValueError(f"pred and target must have same size, got {pred.size} vs {target.size}")

    mask = np.isfinite(pred) & np.isfinite(target)
    return pred[mask], target[mask]


def pearson_corr(pred: np.ndarray, target: np.ndarray, eps: float = 1e-12) -> float:
    pred, target = _finite_pair(pred, target)
    if pred.size == 0:
        return float("nan")

    p = pred - float(np.mean(pred))
    t = target - float(np.mean(target))
    denom = math.sqrt(max(float(np.dot(p, p) * np.dot(t, t)), 0.0))

    if denom < eps:
        return float("nan")

    return float(np.dot(p, t) / denom)


def mse(pred: np.ndarray, target: np.ndarray) -> float:
    pred, target = _finite_pair(pred, target)
    if pred.size == 0:
        return float("nan")
    return float(np.mean((pred - target) ** 2))


def mae(pred: np.ndarray, target: np.ndarray) -> float:
    pred, target = _finite_pair(pred, target)
    if pred.size == 0:
        return float("nan")
    return float(np.mean(np.abs(pred - target)))


def r2_score(pred: np.ndarray, target: np.ndarray, eps: float = 1e-12) -> float:
    pred, target = _finite_pair(pred, target)
    if pred.size == 0:
        return float("nan")

    ss_res = float(np.sum((pred - target) ** 2))
    ss_tot = float(np.sum((target - float(np.mean(target))) ** 2))

    if ss_tot < eps:
        return float("nan")

    return float(1.0 - ss_res / ss_tot)


def nrmse(pred: np.ndarray, target: np.ndarray, eps: float = 1e-12) -> float:
    pred, target = _finite_pair(pred, target)
    if pred.size == 0:
        return float("nan")

    target_std = float(np.std(target))
    if target_std < eps:
        return float("nan")

    return float(math.sqrt(max(mse(pred, target), 0.0)) / target_std)


def metric_block(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred_f, target_f = _finite_pair(pred, target)

    return {
        "pearson": pearson_corr(pred_f, target_f),
        "r2": r2_score(pred_f, target_f),
        "mse": mse(pred_f, target_f),
        "mae": mae(pred_f, target_f),
        "nrmse": nrmse(pred_f, target_f),
        "finite_n": int(pred_f.size),
    }


def prefix_metrics(prefix: str, values: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{k}": float(v) for k, v in values.items()}


# -----------------------------------------------------------------------------
# Exact equation rendering and SR target transformation
# -----------------------------------------------------------------------------

def render_phi_equation_for_sequence(
    *,
    positions: np.ndarray,
    mass: float,
    softening: float,
    dx: float,
    G: float,
    H: int,
    W: int,
) -> np.ndarray:
    """
    Exact softened Newtonian potential:

        phi(x,y,t) = -G*m / sqrt((x-x_m(t))^2 + (y-y_m(t))^2 + softening^2)

    Returns:
      phi: (T,H,W)
    """
    phi = render_single_mass_potential_sequence_from_positions(
        np.asarray(positions, dtype=np.float32),
        mass=float(mass),
        Nx=int(W),
        Ny=int(H),
        dx=float(dx),
        G=float(G),
        softening=float(softening),
    )

    return np.asarray(phi[:, 0], dtype=np.float64)


def render_distance_equation_for_sequence(
    *,
    positions: np.ndarray,
    softening: float,
    dx: float,
    H: int,
    W: int,
) -> np.ndarray:
    """
    Exact target for the new SR formulation.

    Variables:
      x0  = source x position
      x1  = grid/measurement x position
      y0  = source y position
      y1  = grid/measurement y position
      eps = softening

    Equation:

        y = sqrt((x0 - x1)^2 + (y0 - y1)^2 + eps^2)

    Returns:
      distance: (T,H,W)
    """
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError(f"positions must be (T,2), got {tuple(positions.shape)}")

    xg, yg = make_xy_grid(int(W), int(H), float(dx))
    xg = np.asarray(xg, dtype=np.float64)
    yg = np.asarray(yg, dtype=np.float64)

    x0 = positions[:, 0][:, None, None]
    y0 = positions[:, 1][:, None, None]
    x1 = xg[None, :, :]
    y1 = yg[None, :, :]

    dist2 = (x0 - x1) ** 2 + (y0 - y1) ** 2 + float(softening) ** 2
    dist = np.sqrt(np.maximum(dist2, 0.0))

    return np.asarray(dist, dtype=np.float64)


def sr_distance_target_from_phi(
    phi: np.ndarray,
    *,
    mass: float,
    G: float,
    denom_eps: float = 1e-12,
) -> np.ndarray:
    """
    New SR target derived from the potential:

        phi = -G*m / distance

    so:

        distance = -G*m / phi

    This is the quantity that should match:

        sqrt((x0-x1)^2 + (y0-y1)^2 + eps^2)

    Important:
      phi must be physical unnormalized potential values, not normalized VAE values.
    """
    phi = np.asarray(phi, dtype=np.float64)

    eps = float(denom_eps)
    if eps <= 0.0:
        raise ValueError(f"denom_eps must be > 0, got {eps}")

    denom = phi.copy()
    small = np.abs(denom) < eps

    if np.any(small):
        denom[small] = np.where(denom[small] >= 0.0, eps, -eps)

    target = -float(G) * float(mass) / denom
    return np.asarray(target, dtype=np.float64)


# -----------------------------------------------------------------------------
# SR-region extraction
# -----------------------------------------------------------------------------

def source_exclusion_mask(
    *,
    rel_x: np.ndarray,
    rel_y: np.ndarray,
    softening: float,
    dx: float,
    enabled: bool,
    radius_factor: float,
    radius_pix: float,
) -> np.ndarray:
    """
    Boolean mask for excluding the source/core region.

    Keeps points where:

        sqrt(rel_x^2 + rel_y^2) >= max(radius_factor * softening,
                                       radius_pix * dx)

    If disabled, or if the radius is <= 0, returns all True.

    This matches the newer SR style better than the old softened-core-only mask.
    """
    rel_x = np.asarray(rel_x, dtype=np.float64)
    rel_y = np.asarray(rel_y, dtype=np.float64)

    if not enabled:
        return np.ones_like(rel_x, dtype=bool)

    radius_world = max(
        float(radius_factor) * float(softening),
        float(radius_pix) * float(dx),
    )

    if radius_world <= 0.0:
        return np.ones_like(rel_x, dtype=bool)

    r = np.sqrt(np.maximum(rel_x ** 2 + rel_y ** 2, 0.0))
    return np.asarray(r >= radius_world, dtype=bool)


def build_sr_region(
    *,
    H: int,
    W: int,
    dx: float,
    positions: np.ndarray,
    softening: float,
    crop_h: int,
    crop_w: int,
    mask_source_region: bool,
    source_mask_radius_factor: float,
    source_mask_radius_pix: float,
) -> tuple[slice, slice, np.ndarray]:
    """
    Build the same spatial region that the gravity SR route uses:
      1. centered crop
      2. optional source/core exclusion mask

    Returns:
      ys, xs: centered crop slices
      valid: boolean mask with shape (T,crop_h,crop_w)
    """
    crop_h = int(H if crop_h <= 0 else crop_h)
    crop_w = int(W if crop_w <= 0 else crop_w)

    ys, xs = center_crop_slices(int(H), int(W), crop_h, crop_w)

    xg, yg = make_xy_grid(int(W), int(H), float(dx))
    xg = np.asarray(xg[ys, xs], dtype=np.float64)
    yg = np.asarray(yg[ys, xs], dtype=np.float64)

    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError(f"positions must be (T,2), got {tuple(positions.shape)}")

    rel_x = xg[None, :, :] - positions[:, 0][:, None, None]
    rel_y = yg[None, :, :] - positions[:, 1][:, None, None]

    valid = source_exclusion_mask(
        rel_x=rel_x,
        rel_y=rel_y,
        softening=float(softening),
        dx=float(dx),
        enabled=bool(mask_source_region),
        radius_factor=float(source_mask_radius_factor),
        radius_pix=float(source_mask_radius_pix),
    )

    if not np.any(valid):
        raise RuntimeError(
            "The SR crop/mask removed all points. Increase --crop-h/--crop-w, "
            "use --disable-source-mask, reduce --source-mask-radius-factor, "
            "or reduce --source-mask-radius-pix."
        )

    return ys, xs, np.asarray(valid, dtype=bool)


def values_in_region(
    arr: np.ndarray,
    *,
    region: str,
    ys: slice | None = None,
    xs: slice | None = None,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)

    if arr.ndim != 3:
        raise ValueError(f"arr must be (T,H,W), got {tuple(arr.shape)}")

    if region == "full":
        return arr.reshape(-1)

    if region == "sr_region":
        if ys is None or xs is None or valid is None:
            raise ValueError("sr_region requires ys, xs, and valid mask")

        cropped = arr[:, ys, xs]
        if cropped.shape != valid.shape:
            raise ValueError(
                f"cropped array and valid mask shape mismatch: "
                f"{cropped.shape} vs {valid.shape}"
            )

        return cropped[valid].reshape(-1)

    raise ValueError(f"Unknown region={region!r}")


# -----------------------------------------------------------------------------
# IO helpers
# -----------------------------------------------------------------------------

def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise RuntimeError("No rows to write")

    fieldnames: list[str] = []
    seen = set()

    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def finite_mean(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        return float("nan")

    return float(np.mean(arr))


def finite_std(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        return float("nan")

    return float(np.std(arr))


def finite_min(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        return float("nan")

    return float(np.min(arr))


def finite_max(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        return float("nan")

    return float(np.max(arr))


def _is_metric_key(key: str) -> bool:
    suffixes = (
        "_pearson",
        "_r2",
        "_mse",
        "_mae",
        "_nrmse",
        "_finite_n",
    )
    return any(key.endswith(s) for s in suffixes)


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        grouped[(str(row["sample_kind"]), str(row["region"]))].append(row)

    metric_keys: list[str] = []
    seen = set()

    for row in rows:
        for key in row.keys():
            if _is_metric_key(key) and key not in seen:
                seen.add(key)
                metric_keys.append(key)

    out: dict[str, Any] = {"groups": {}}

    for (sample_kind, region), group_rows in sorted(grouped.items()):
        key = f"{sample_kind}/{region}"
        out["groups"][key] = {"n": len(group_rows)}

        for metric_key in metric_keys:
            vals = [float(r[metric_key]) for r in group_rows if metric_key in r]

            out["groups"][key][f"mean_{metric_key}"] = finite_mean(vals)
            out["groups"][key][f"std_{metric_key}"] = finite_std(vals)
            out["groups"][key][f"min_{metric_key}"] = finite_min(vals)
            out["groups"][key][f"max_{metric_key}"] = finite_max(vals)

    return out


def save_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Generate gravity DM/PhysDM samples and compare them against the new "
            "gravity SR target. The new SR target is y = -G*m/phi, whose expected "
            "equation is sqrt((x0-x1)^2 + (y0-y1)^2 + eps^2)."
        )
    )

    p.add_argument("--dm-ckpt", type=str, required=True)
    p.add_argument("--corrector-ckpt", type=str, required=True)
    p.add_argument("--data-root", type=str, default="data/gravity_newton")
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--num-seq", type=int, default=5)
    p.add_argument("--seq-indices", type=str, default=None)
    p.add_argument("--seeds", type=str, default="0")

    p.add_argument("--dm-steps", type=int, default=40)
    p.add_argument("--dm-rho", type=float, default=7.0)
    p.add_argument("--synth-seed-base", type=int, default=10000)
    p.add_argument("--generation-chunk-size", type=int, default=32)

    p.add_argument("--crop-h", type=int, default=64, help="SR-region crop height. Use <=0 for full height.")
    p.add_argument("--crop-w", type=int, default=64, help="SR-region crop width. Use <=0 for full width.")

    p.add_argument(
        "--disable-source-mask",
        action="store_true",
        help="If set, do not remove points around the source from the SR-region metrics.",
    )
    p.add_argument(
        "--source-mask-radius-factor",
        type=float,
        default=0.0,
        help=(
            "Exclude points with r < factor * softening. "
            "Default 0.0 because the new equation includes eps/softening exactly."
        ),
    )
    p.add_argument(
        "--source-mask-radius-pix",
        type=float,
        default=0.0,
        help="Also exclude points with r < this many pixels * dx. Default 0.0.",
    )

    # Legacy compatibility with the previous script.
    p.add_argument(
        "--disable-softened-core-mask",
        action="store_true",
        help="Legacy alias for --disable-source-mask.",
    )
    p.add_argument(
        "--softened-core-mask-factor",
        type=float,
        default=None,
        help="Legacy alias for --source-mask-radius-factor.",
    )

    p.add_argument(
        "--target-denom-eps",
        type=float,
        default=1e-12,
        help="Denominator epsilon for y = -G*m/phi.",
    )

    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument(
        "--save-npz",
        action="store_true",
        help="Save per-sample phi and transformed SR target arrays.",
    )
    p.add_argument(
        "--use-non-ema",
        action="store_true",
        help="Use raw DM weights instead of EMA weights if the checkpoint has EMA.",
    )
    p.add_argument("--vae-ckpt-override", type=str, default="")

    return p


def main() -> None:
    args = build_parser().parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Legacy flag handling.
    source_mask_radius_factor = float(args.source_mask_radius_factor)
    if args.softened_core_mask_factor is not None:
        source_mask_radius_factor = float(args.softened_core_mask_factor)

    disable_mask = bool(args.disable_source_mask) or bool(args.disable_softened_core_mask)

    mask_source_region = (
        not disable_mask
        and (
            source_mask_radius_factor > 0.0
            or float(args.source_mask_radius_pix) > 0.0
        )
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    bundle = build_dm_bundle(
        args.dm_ckpt,
        device=device,
        use_ema=not bool(args.use_non_ema),
        vae_ckpt_override=str(args.vae_ckpt_override),
    )

    corrector_bundle = load_gravity_corrector_bundle(
        args.corrector_ckpt,
        device=device,
    )

    raw_maps, raw_positions, params_list = load_conditioning_cache(
        bundle=bundle,
        data_root=str(args.data_root),
        generation_chunk_size=int(args.generation_chunk_size),
    )

    split_path = bundle.split_path
    if split_path is None or not Path(split_path).exists():
        raise RuntimeError(f"DM checkpoint does not provide a valid split path: {split_path}")

    seq_indices = select_split_sequence_indices(
        split_path=str(split_path),
        split_name=str(args.split),
        num_seq=int(args.num_seq),
        seq_indices_str=args.seq_indices,
        total_b=int(raw_maps.shape[0]),
        parse_int_list_fn=parse_int_list,
    )

    seeds = parse_seed_list(str(args.seeds))

    rows: list[dict[str, Any]] = []

    run_config = {
        "dm_ckpt": str(args.dm_ckpt),
        "corrector_ckpt": str(args.corrector_ckpt),
        "data_root": str(args.data_root),
        "split": str(args.split),
        "seq_indices": [int(x) for x in seq_indices],
        "seeds": [int(x) for x in seeds],
        "dm_steps": int(args.dm_steps),
        "dm_rho": float(args.dm_rho),
        "crop_h": int(args.crop_h),
        "crop_w": int(args.crop_w),
        "mask_source_region": bool(mask_source_region),
        "source_mask_radius_factor": float(source_mask_radius_factor),
        "source_mask_radius_pix": float(args.source_mask_radius_pix),
        "target_denom_eps": float(args.target_denom_eps),
        "sr_target": "-G*m/phi",
        "expected_equation": "sqrt((x0-x1)^2 + (y0-y1)^2 + eps^2)",
        "feature_meaning": {
            "x0": "source/mass x-position",
            "x1": "measurement/grid x-position",
            "y0": "source/mass y-position",
            "y1": "measurement/grid y-position",
            "eps": "softening",
        },
        "representation": str(bundle.representation),
        "H": int(bundle.H),
        "W": int(bundle.W),
        "T": int(bundle.T),
        "cond_map_channels": int(bundle.cond_map_channels),
        "cond_vec_dim": int(bundle.cond_vec_dim),
        "time_aware_maps": bool(bundle.time_aware_maps),
        "field_meta": bundle.field_meta,
    }

    with (out_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)

    for seq_pos, seq_index in enumerate(seq_indices):
        for seed in seeds:
            synth_seed = int(args.synth_seed_base + 100000 * int(seed) + int(seq_pos))

            print(f"\n[generate] seq_index={seq_index} seed={seed} synth_seed={synth_seed}")

            seq = prepare_sequence_bundle(
                seq_index=int(seq_index),
                raw_maps=raw_maps,
                raw_positions=raw_positions,
                params_list=params_list,
                bundle=bundle,
                corrector_bundle=corrector_bundle,
                synth_seed=synth_seed,
                dm_steps=int(args.dm_steps),
                dm_rho=float(args.dm_rho),
            )

            H, W = int(seq.phi_real.shape[1]), int(seq.phi_real.shape[2])

            phi_equation = render_phi_equation_for_sequence(
                positions=seq.positions,
                mass=float(seq.mass),
                softening=float(seq.softening),
                dx=float(seq.dx),
                G=float(seq.G),
                H=H,
                W=W,
            )

            distance_equation = render_distance_equation_for_sequence(
                positions=seq.positions,
                softening=float(seq.softening),
                dx=float(seq.dx),
                H=H,
                W=W,
            )

            ys, xs, valid = build_sr_region(
                H=H,
                W=W,
                dx=float(seq.dx),
                positions=seq.positions,
                softening=float(seq.softening),
                crop_h=int(args.crop_h),
                crop_w=int(args.crop_w),
                mask_source_region=bool(mask_source_region),
                source_mask_radius_factor=float(source_mask_radius_factor),
                source_mask_radius_pix=float(args.source_mask_radius_pix),
            )

            phi_samples = {
                "gt": np.asarray(seq.phi_real, dtype=np.float64),
                "dm": np.asarray(seq.phi_dm, dtype=np.float64),
                "physdm": np.asarray(seq.phi_phys, dtype=np.float64),
            }

            sr_target_samples = {
                name: sr_distance_target_from_phi(
                    phi,
                    mass=float(seq.mass),
                    G=float(seq.G),
                    denom_eps=float(args.target_denom_eps),
                )
                for name, phi in phi_samples.items()
            }

            for region in ["full", "sr_region"]:
                distance_vals = values_in_region(
                    distance_equation,
                    region=region,
                    ys=ys,
                    xs=xs,
                    valid=valid,
                )

                phi_equation_vals = values_in_region(
                    phi_equation,
                    region=region,
                    ys=ys,
                    xs=xs,
                    valid=valid,
                )

                gt_phi_vals = values_in_region(
                    phi_samples["gt"],
                    region=region,
                    ys=ys,
                    xs=xs,
                    valid=valid,
                )

                gt_sr_target_vals = values_in_region(
                    sr_target_samples["gt"],
                    region=region,
                    ys=ys,
                    xs=xs,
                    valid=valid,
                )

                for sample_kind, phi_sample in phi_samples.items():
                    phi_vals = values_in_region(
                        phi_sample,
                        region=region,
                        ys=ys,
                        xs=xs,
                        valid=valid,
                    )

                    sr_target_vals = values_in_region(
                        sr_target_samples[sample_kind],
                        region=region,
                        ys=ys,
                        xs=xs,
                        valid=valid,
                    )

                    finite_sr = np.isfinite(sr_target_vals)
                    finite_phi = np.isfinite(phi_vals)

                    row: dict[str, Any] = {
                        "seq_index": int(seq.seq_index),
                        "seed": int(seed),
                        "synth_seed": int(synth_seed),
                        "sample_kind": str(sample_kind),
                        "region": str(region),
                        "n_values": int(phi_vals.size),
                        "mass": float(seq.mass),
                        "softening": float(seq.softening),
                        "dx": float(seq.dx),
                        "dt_saved": float(seq.dt_saved),
                        "G": float(seq.G),
                        "crop_h": int(H if args.crop_h <= 0 else args.crop_h),
                        "crop_w": int(W if args.crop_w <= 0 else args.crop_w),
                        "mask_source_region": bool(mask_source_region),
                        "source_mask_radius_factor": float(source_mask_radius_factor),
                        "source_mask_radius_pix": float(args.source_mask_radius_pix),
                        "target_denom_eps": float(args.target_denom_eps),
                        "sr_target": "-G*m/phi",
                        "expected_equation": "sqrt((x0-x1)^2 + (y0-y1)^2 + eps^2)",
                        "finite_phi_fraction": float(np.mean(finite_phi)) if phi_vals.size else float("nan"),
                        "finite_sr_target_fraction": float(np.mean(finite_sr)) if sr_target_vals.size else float("nan"),
                        "phi_min": float(np.nanmin(phi_vals)) if phi_vals.size else float("nan"),
                        "phi_max": float(np.nanmax(phi_vals)) if phi_vals.size else float("nan"),
                        "sr_target_min": float(np.nanmin(sr_target_vals)) if sr_target_vals.size else float("nan"),
                        "sr_target_max": float(np.nanmax(sr_target_vals)) if sr_target_vals.size else float("nan"),
                        "distance_target_min": float(np.nanmin(distance_vals)) if distance_vals.size else float("nan"),
                        "distance_target_max": float(np.nanmax(distance_vals)) if distance_vals.size else float("nan"),
                    }

                    # Main new-SR diagnostic:
                    # Does -G*m/phi match the expected geometric softened distance?
                    row.update(
                        prefix_metrics(
                            "sr_target_to_distance",
                            metric_block(sr_target_vals, distance_vals),
                        )
                    )

                    # Compare generated transformed targets against the GT transformed target.
                    row.update(
                        prefix_metrics(
                            "sr_target_to_gt_target",
                            metric_block(sr_target_vals, gt_sr_target_vals),
                        )
                    )

                    # Old diagnostic:
                    # Does phi itself match the exact potential equation?
                    row.update(
                        prefix_metrics(
                            "phi_to_equation",
                            metric_block(phi_vals, phi_equation_vals),
                        )
                    )

                    # Old generated-field diagnostic:
                    # Does generated phi match GT phi?
                    row.update(
                        prefix_metrics(
                            "phi_to_gt",
                            metric_block(phi_vals, gt_phi_vals),
                        )
                    )

                    rows.append(row)

            def get_metric(sample_name: str, region_name: str, metric_key: str) -> float:
                for r in rows[::-1]:
                    if (
                        int(r["seq_index"]) == int(seq.seq_index)
                        and int(r["seed"]) == int(seed)
                        and str(r["sample_kind"]) == str(sample_name)
                        and str(r["region"]) == str(region_name)
                    ):
                        return float(r.get(metric_key, float("nan")))

                return float("nan")

            print(
                "  SR target corr_to_distance full: "
                f"gt={get_metric('gt', 'full', 'sr_target_to_distance_pearson'):.6f}, "
                f"dm={get_metric('dm', 'full', 'sr_target_to_distance_pearson'):.6f}, "
                f"physdm={get_metric('physdm', 'full', 'sr_target_to_distance_pearson'):.6f}"
            )

            print(
                "  SR target corr_to_distance sr_region: "
                f"gt={get_metric('gt', 'sr_region', 'sr_target_to_distance_pearson'):.6f}, "
                f"dm={get_metric('dm', 'sr_region', 'sr_target_to_distance_pearson'):.6f}, "
                f"physdm={get_metric('physdm', 'sr_region', 'sr_target_to_distance_pearson'):.6f}"
            )

            print(
                "  phi corr_to_equation full: "
                f"gt={get_metric('gt', 'full', 'phi_to_equation_pearson'):.6f}, "
                f"dm={get_metric('dm', 'full', 'phi_to_equation_pearson'):.6f}, "
                f"physdm={get_metric('physdm', 'full', 'phi_to_equation_pearson'):.6f}"
            )

            print(
                "  phi corr_to_equation sr_region: "
                f"gt={get_metric('gt', 'sr_region', 'phi_to_equation_pearson'):.6f}, "
                f"dm={get_metric('dm', 'sr_region', 'phi_to_equation_pearson'):.6f}, "
                f"physdm={get_metric('physdm', 'sr_region', 'phi_to_equation_pearson'):.6f}"
            )

            if args.save_npz:
                npz_path = out_dir / "npz" / f"seq{int(seq.seq_index):06d}_seed{int(seed):03d}.npz"

                save_npz(
                    npz_path,
                    phi_gt=np.asarray(phi_samples["gt"], dtype=np.float32),
                    phi_dm=np.asarray(phi_samples["dm"], dtype=np.float32),
                    phi_phys=np.asarray(phi_samples["physdm"], dtype=np.float32),
                    phi_equation=np.asarray(phi_equation, dtype=np.float32),
                    distance_equation=np.asarray(distance_equation, dtype=np.float32),
                    sr_target_gt=np.asarray(sr_target_samples["gt"], dtype=np.float32),
                    sr_target_dm=np.asarray(sr_target_samples["dm"], dtype=np.float32),
                    sr_target_phys=np.asarray(sr_target_samples["physdm"], dtype=np.float32),
                    positions=np.asarray(seq.positions, dtype=np.float32),
                    mass=np.asarray(seq.mass, dtype=np.float32),
                    softening=np.asarray(seq.softening, dtype=np.float32),
                    dx=np.asarray(seq.dx, dtype=np.float32),
                    dt_saved=np.asarray(seq.dt_saved, dtype=np.float32),
                    G=np.asarray(seq.G, dtype=np.float32),
                    sr_valid_mask=np.asarray(valid, dtype=np.bool_),
                )

    csv_path = out_dir / "gravity_model_vs_distance_sr_target_metrics.csv"
    summary_path = out_dir / "gravity_model_vs_distance_sr_target_summary.json"

    write_csv(csv_path, rows)

    summary = summarize_rows(rows)
    summary["run_config"] = run_config

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Summary: mean SR-target correlation to distance equation ===")
    for key, group in summary["groups"].items():
        print(
            f"{key:18s} "
            f"pearson={group.get('mean_sr_target_to_distance_pearson', float('nan')):.6f} "
            f"r2={group.get('mean_sr_target_to_distance_r2', float('nan')):.6f} "
            f"nrmse={group.get('mean_sr_target_to_distance_nrmse', float('nan')):.6f}"
        )

    print("\n=== Summary: mean phi correlation to potential equation ===")
    for key, group in summary["groups"].items():
        print(
            f"{key:18s} "
            f"pearson={group.get('mean_phi_to_equation_pearson', float('nan')):.6f} "
            f"r2={group.get('mean_phi_to_equation_r2', float('nan')):.6f} "
            f"nrmse={group.get('mean_phi_to_equation_nrmse', float('nan')):.6f}"
        )

    print(f"\nWrote CSV:     {csv_path}")
    print(f"Wrote summary: {summary_path}")


if __name__ == "__main__":
    main()