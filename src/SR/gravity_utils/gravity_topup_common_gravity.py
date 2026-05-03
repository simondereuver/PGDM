from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.dataloader_gravity import load_or_generate_gravity_potential
from src.equations.gravity_newton.solver_gravity import make_xy_grid

from ..common_utils.frame_selection_gravity import build_filled_sequence
from .gravity_corrector_utils_gravity import GravityCorrectorBundle, generate_synthetic_gravity_sequence_pair
from .gravity_dm_utils_gravity import GravityDMBundle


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
):
    split_path = bundle.split_path
    if split_path is None or not str(split_path):
        raise RuntimeError("Gravity DM checkpoint does not provide a valid split path")

    zsplit = np.load(split_path)
    b_cache = int(len(zsplit["train"]) + len(zsplit["val"]) + len(zsplit["test"]))

    raw_maps, raw_positions, params_list = load_or_generate_gravity_potential(
        H=int(bundle.H),
        W=int(bundle.W),
        T=int(bundle.T),
        B=int(b_cache),
        data_root=str(data_root),
        include_positions=True,
        seed=0,
        generation_chunk_size=int(generation_chunk_size),
    )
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


def feature_names_for_equation(*, include_softening_feature: bool) -> list[str]:
    if include_softening_feature:
        return ["mass", "x_rel", "y_rel", "softening"]
    return ["mass", "x_rel", "y_rel"]


def soft_core_mask(
    *,
    rel_x: np.ndarray,
    rel_y: np.ndarray,
    softening: float,
    enabled: bool,
    radius_factor: float,
) -> np.ndarray:
    if not enabled:
        return np.ones_like(rel_x, dtype=bool)
    r2 = rel_x * rel_x + rel_y * rel_y
    radius = max(float(radius_factor) * float(softening), 1e-12)
    return r2 >= float(radius * radius)


def extract_feature_matrix_for_sequence(
    *,
    phi_seq: np.ndarray,
    positions_seq: np.ndarray,
    mass: float,
    softening: float,
    dx: float,
    crop_h: int,
    crop_w: int,
    mask_softened_core: bool,
    softened_core_mask_factor: float,
) -> tuple[np.ndarray, np.ndarray]:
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

    rel_x = xg[None, :, :] - pos[:, 0][:, None, None]
    rel_y = yg[None, :, :] - pos[:, 1][:, None, None]

    valid = soft_core_mask(
        rel_x=rel_x,
        rel_y=rel_y,
        softening=float(softening),
        enabled=bool(mask_softened_core),
        radius_factor=float(softened_core_mask_factor),
    )

    if not np.any(valid):
        raise RuntimeError(
            "Softened-core mask removed all symbolic-regression points. "
            "Increase crop size or reduce --softened-core-mask-factor."
        )

    include_softening_feature = not bool(mask_softened_core)

    cols = [
        np.full(rel_x.shape, float(mass), dtype=np.float64),
        rel_x,
        rel_y,
    ]
    if include_softening_feature:
        cols.append(np.full(rel_x.shape, float(softening), dtype=np.float64))

    X = np.column_stack([c[valid].reshape(-1) for c in cols])
    y = phi_crop[valid].reshape(-1)
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
