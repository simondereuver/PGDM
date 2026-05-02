from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src_gravity.data.gravity_dataloader import load_or_generate_gravity_potential
from src_gravity.equations.gravity_newton.solver import make_xy_grid

from ..common_utils.frame_selection import build_filled_sequence
from .gravity_corrector_utils import GravityCorrectorBundle, generate_synthetic_gravity_sequence_pair
from .gravity_dm_utils import GravityDMBundle


@dataclass
class GravitySequenceBundle:
    seq_index: int
    phi_real: np.ndarray          # (T,H,W)
    phi_dm: np.ndarray            # (T,H,W)
    phi_phys: np.ndarray          # (T,H,W)
    positions: np.ndarray         # (T,2)
    mass: float
    softening: float
    dx: float
    dt_saved: float
    G: float


@dataclass
class GravityVariantData:
    name: str
    phi_seq: np.ndarray           # (T,H,W)
    positions_seq: np.ndarray     # (T,2)
    time_coords: np.ndarray       # (T,)
    n_gt_timesteps: int
    n_pred_timesteps: int
    total_timesteps: int
    fill_mse_missing: float
    seq_mse_all: float


def center_crop_slices(h: int, w: int, crop_h: int, crop_w: int) -> tuple[slice, slice]:
    if crop_h <= 0:
        crop_h = int(h)
    if crop_w <= 0:
        crop_w = int(w)
    if crop_h > h or crop_w > w:
        raise ValueError(f"Requested crop {(crop_h, crop_w)} exceeds field size {(h, w)}")
    y0 = (h - crop_h) // 2
    x0 = (w - crop_w) // 2
    return slice(y0, y0 + crop_h), slice(x0, x0 + crop_w)


def load_conditioning_cache(
    *,
    bundle: GravityDMBundle,
    data_root: str,
    generation_chunk_size: int,
    generation_num_workers: int = 1,
):
    split_path = bundle.split_path
    if split_path is None or not str(split_path):
        raise RuntimeError("Gravity DM checkpoint does not provide a valid split path")

    zsplit = np.load(split_path)
    b_cache = int(len(zsplit["train"]) + len(zsplit["val"]) + len(zsplit["test"]))

    load_kwargs = dict(
        H=int(bundle.H),
        W=int(bundle.W),
        T=int(bundle.T),
        B=int(b_cache),
        data_root=str(data_root),
        include_positions=True,
        seed=0,
        generation_chunk_size=int(generation_chunk_size),
    )
    try:
        raw_maps, raw_positions, params_list = load_or_generate_gravity_potential(
            **load_kwargs,
            generation_num_workers=int(generation_num_workers),
        )
    except TypeError as e:
        if "generation_num_workers" not in str(e):
            raise
        print("[warn] src_gravity.data.gravity_dataloader does not support generation_num_workers yet; using serial cache generation.")
        raw_maps, raw_positions, params_list = load_or_generate_gravity_potential(**load_kwargs)
    return raw_maps, raw_positions, params_list


def prepare_sequence_bundle(
    *,
    seq_index: int,
    raw_maps: np.ndarray,
    raw_positions: np.ndarray,
    params_list: list[dict],
    bundle: GravityDMBundle,
    corrector_bundle: GravityCorrectorBundle,
    synth_seed: int,
    dm_steps: int,
    dm_rho: float,
) -> GravitySequenceBundle:
    params = params_list[int(seq_index)]
    phi_real = np.asarray(raw_maps[int(seq_index), :, 0], dtype=np.float32)
    positions = np.asarray(raw_positions[int(seq_index)], dtype=np.float32)

    phi_dm, phi_phys = generate_synthetic_gravity_sequence_pair(
        bundle=bundle,
        corrector_bundle=corrector_bundle,
        phi_seq_raw=np.asarray(raw_maps[int(seq_index)], dtype=np.float32),
        positions_raw=positions,
        params=params,
        steps=int(dm_steps),
        rho=float(dm_rho),
        seed=int(synth_seed),
    )

    return GravitySequenceBundle(
        seq_index=int(seq_index),
        phi_real=np.asarray(phi_real, dtype=np.float64),
        phi_dm=np.asarray(phi_dm, dtype=np.float64),
        phi_phys=np.asarray(phi_phys, dtype=np.float64),
        positions=np.asarray(positions, dtype=np.float64),
        mass=float(params["mass"]),
        softening=float(params.get("softening", 0.0)),
        dx=float(params.get("dx", 1.0)),
        dt_saved=float(params.get("dt_saved", 1.0)),
        G=float(params.get("G", 1.0)),
    )


def make_variant_data(
    *,
    seq: GravitySequenceBundle,
    variant_name: str,
    removed_idx: np.ndarray,
    kept_idx: np.ndarray,
) -> GravityVariantData:
    total_t = int(seq.phi_real.shape[0])
    removed_idx = np.asarray(removed_idx, dtype=np.int64)
    kept_idx = np.asarray(kept_idx, dtype=np.int64)

    if variant_name == "gt_sparse":
        phi_seq = np.asarray(seq.phi_real[kept_idx], dtype=np.float64)
        pos_seq = np.asarray(seq.positions[kept_idx], dtype=np.float64)
        time_coords = seq.dt_saved * kept_idx.astype(np.float64)
        return GravityVariantData(
            name=variant_name,
            phi_seq=phi_seq,
            positions_seq=pos_seq,
            time_coords=time_coords,
            n_gt_timesteps=int(len(kept_idx)),
            n_pred_timesteps=0,
            total_timesteps=int(len(kept_idx)),
            fill_mse_missing=float("nan"),
            seq_mse_all=float("nan"),
        )

    if variant_name == "dm_fill":
        phi_full = build_filled_sequence(seq.phi_real, seq.phi_dm, kept_idx)
    elif variant_name == "physdm_fill":
        phi_full = build_filled_sequence(seq.phi_real, seq.phi_phys, kept_idx)
    else:
        raise ValueError(f"Unknown variant '{variant_name}'")

    fill_mse = float(np.mean((phi_full[removed_idx] - seq.phi_real[removed_idx]) ** 2)) if len(removed_idx) > 0 else 0.0
    seq_mse = float(np.mean((phi_full - seq.phi_real) ** 2))

    return GravityVariantData(
        name=variant_name,
        phi_seq=np.asarray(phi_full, dtype=np.float64),
        positions_seq=np.asarray(seq.positions, dtype=np.float64),
        time_coords=seq.dt_saved * np.arange(total_t, dtype=np.float64),
        n_gt_timesteps=int(len(kept_idx)),
        n_pred_timesteps=int(len(removed_idx)),
        total_timesteps=int(total_t),
        fill_mse_missing=float(fill_mse),
        seq_mse_all=float(seq_mse),
    )


def candidate_points_for_variant(*, variant: GravityVariantData, crop_h: int, crop_w: int) -> int:
    T = int(variant.phi_seq.shape[0])
    return int(T * crop_h * crop_w)


def feature_names_for_equation() -> list[str]:
    """Feature layout for the simplified gravity SR target.

    Columns are:
      x0 = dx_rel = source_x - measurement_x
      x1 = dy_rel = source_y - measurement_y
      x2 = eps    = softening length

    The SR target is y = -G*m/Phi. For solver data this equals:
      sqrt(x0*x0 + x1*x1 + x2*x2)
    """
    return ["x0", "x1", "x2"]


def effective_source_mask_radius(
    *,
    softening: float,
    dx: float,
    source_mask_radius_factor: float = 0.0,
    source_mask_radius_pix: float = 0.0,
) -> float:
    """Radius, in world units, of an optional circular exclusion zone around the source.

    For the simplified distance target, the recommended default is no
    source mask, because eps is part of the target equation and is most
    identifiable near the source.
    """
    by_softening = max(0.0, float(source_mask_radius_factor)) * max(0.0, float(softening))
    by_pixels = max(0.0, float(source_mask_radius_pix)) * max(float(dx), 1e-12)
    return float(max(by_softening, by_pixels))


def extract_feature_matrix_for_sequence(
    *,
    phi_seq: np.ndarray,
    positions_seq: np.ndarray,
    mass: float,
    softening: float,
    dx: float,
    crop_h: int,
    crop_w: int,
    G: float = 1.0,
    source_mask_radius_factor: float = 0.0,
    source_mask_radius_pix: float = 0.0,
    phi_eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Build SR rows for the simplified distance gravity target.

    Features:
      x0 = source_x - measurement_x
      x1 = source_y - measurement_y
      x2 = softening

    Target:
      y = -G*m/Phi

    Expected symbolic equation:
      y = sqrt(x0*x0 + x1*x1 + x2*x2)

    Phi must be physical, unnormalized potential. GT/DM/PhysDM differences
    still affect y because y is computed from the chosen variant's Phi values.
    """
    phi = np.asarray(phi_seq, dtype=np.float64)
    pos = np.asarray(positions_seq, dtype=np.float64)

    if phi.ndim != 3:
        raise ValueError(f"Expected phi_seq (T,H,W), got {phi.shape}")
    if pos.ndim != 2 or pos.shape[-1] != 2:
        raise ValueError(f"Expected positions_seq (T,2), got {pos.shape}")
    if phi.shape[0] != pos.shape[0]:
        raise ValueError(f"Time length mismatch: phi T={phi.shape[0]} vs pos T={pos.shape[0]}")

    T, H, W = phi.shape
    ys, xs = center_crop_slices(H, W, int(crop_h), int(crop_w))

    xg, yg = make_xy_grid(int(W), int(H), float(dx))
    xg = np.asarray(xg[ys, xs], dtype=np.float64)
    yg = np.asarray(yg[ys, xs], dtype=np.float64)
    phi_crop = np.asarray(phi[:, ys, xs], dtype=np.float64)

    src_x = pos[:, 0][:, None, None]
    src_y = pos[:, 1][:, None, None]
    rel_x = src_x - xg[None, :, :]
    rel_y = src_y - yg[None, :, :]

    radial_dist = np.sqrt(rel_x**2 + rel_y**2)
    mask_radius = effective_source_mask_radius(
        softening=float(softening),
        dx=float(dx),
        source_mask_radius_factor=float(source_mask_radius_factor),
        source_mask_radius_pix=float(source_mask_radius_pix),
    )

    valid = np.isfinite(phi_crop) & np.isfinite(rel_x) & np.isfinite(rel_y)
    if mask_radius > 0.0:
        valid &= radial_dist >= float(mask_radius)

    # Physical Newtonian potential should be negative. Generated fields may
    # contain rare near-zero/positive values; those rows would explode after
    # y=-G*m/Phi and destabilize GP-style SR.
    valid &= phi_crop < -float(phi_eps)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        y_all = -float(G) * float(mass) / phi_crop

    max_dist2 = (
        ((int(W) - 1) * float(dx)) ** 2
        + ((int(H) - 1) * float(dx)) ** 2
        + float(softening) ** 2
    )
    max_dist = float(np.sqrt(max(max_dist2, 0.0)))
    valid &= np.isfinite(y_all) & (y_all >= 0.0) & (y_all <= 2.0 * max_dist)

    n = int(valid.sum())
    if n <= 0:
        raise RuntimeError(
            "No valid simplified gravity SR rows remain after crop/mask/phi filtering. "
            f"crop=({crop_h},{crop_w}), softening={softening}, "
            f"mask_radius={mask_radius:.6g}, phi_eps={phi_eps:.3g}."
        )

    X = np.column_stack([
        rel_x[valid].reshape(-1),
        rel_y[valid].reshape(-1),
        np.full((n,), float(softening), dtype=np.float64),
    ]).astype(np.float64)
    y = y_all[valid].reshape(-1).astype(np.float64)

    finite = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X = X[finite]
    y = y[finite]
    if X.shape[0] <= 0:
        raise RuntimeError("No finite simplified gravity SR rows remain after filtering.")

    return X, y
