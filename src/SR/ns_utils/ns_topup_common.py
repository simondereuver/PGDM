from __future__ import annotations

from dataclasses import dataclass
<<<<<<< HEAD
=======
from typing import Any
>>>>>>> origin

import numpy as np
from scipy.ndimage import binary_dilation

from src.data.ns_dataloader import load_or_generate_ns_data
from .ns_corrector_utils import generate_synthetic_packed_sequence_pair
from ..common_utils.frame_selection import build_filled_sequence

@dataclass
class SequenceBundle:
    seq_index: int
    u_real: np.ndarray
    v_real: np.ndarray
    p_real: np.ndarray
    u_dm: np.ndarray
    v_dm: np.ndarray
    p_dm: np.ndarray
    u_phys: np.ndarray
    v_phys: np.ndarray
    p_phys: np.ndarray
    mask_2d: np.ndarray
    dx: float
    dy: float
    dt: float
    rho: float
    mu: float
<<<<<<< HEAD
=======
    params: dict[str, Any]
>>>>>>> origin


@dataclass
class VariantData:
    name: str
    u_seq: np.ndarray
    v_seq: np.ndarray
    p_seq: np.ndarray
    time_coords: np.ndarray
    n_gt_timesteps: int
    n_pred_timesteps: int
    total_timesteps: int
    fill_mse_u_missing: float
    fill_mse_v_missing: float
    fill_mse_p_missing: float
    fill_mse_all_missing: float
    seq_mse_u_all: float
    seq_mse_v_all: float
    seq_mse_p_all: float
    seq_mse_all: float


def load_conditioning_cache(
    *,
    bundle,
    data_root: str,
    generation_chunk_size: int,
    use_multiprocessing: bool,
):
    split_path = bundle.split_path
    if split_path is None or not str(split_path):
        raise RuntimeError("DM checkpoint does not provide a valid split path")

    zsplit = np.load(split_path)
    b_cache = int(len(zsplit["train"]) + len(zsplit["val"]) + len(zsplit["test"]))

    raw_x, raw_mask, raw_sdf, params_list = load_or_generate_ns_data(
        data_root=data_root,
        B=b_cache,
        T=bundle.T,
        H=bundle.H,
        W=bundle.W,
        cache_name=bundle.cache_name,
        field_kind=bundle.field_kind,
        face_pack_pad_to_hw=bundle.face_pack_pad_to_hw,
        face_pack_pad_multiple=bundle.face_pack_pad_multiple,
        generation_chunk_size=int(generation_chunk_size),
        seed=0,
        use_multiprocessing=bool(use_multiprocessing),
    )

    print(f"[cond cache] raw_x={raw_x.shape} raw_mask={raw_mask.shape} raw_sdf={raw_sdf.shape}")
    return raw_x, raw_mask, raw_sdf, params_list


def unpack_uv_faces_p_native(packed_seq: np.ndarray, H: int, W: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if packed_seq.ndim != 4 or packed_seq.shape[1] != 3:
        raise ValueError(f"Expected packed_seq shape (T,3,Hp,Wp), got {packed_seq.shape}")

    u_faces = packed_seq[:, 0, :H, : W + 1]
    v_faces = packed_seq[:, 1, : H + 1, :W]
    p_cent = packed_seq[:, 2, :H, :W]
    return (
        np.asarray(u_faces, dtype=np.float64),
        np.asarray(v_faces, dtype=np.float64),
        np.asarray(p_cent, dtype=np.float64),
    )


def faces_to_centers_time_series(u_faces: np.ndarray, v_faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if u_faces.ndim != 3 or v_faces.ndim != 3:
        raise ValueError(f"Expected 3D face arrays, got {u_faces.shape} and {v_faces.shape}")

    u_center = 0.5 * (u_faces[:, :, :-1] + u_faces[:, :, 1:])
    v_center = 0.5 * (v_faces[:, :-1, :] + v_faces[:, 1:, :])
    return np.asarray(u_center, dtype=np.float64), np.asarray(v_center, dtype=np.float64)


def center_crop_slices(h: int, w: int, crop_h: int, crop_w: int) -> tuple[slice, slice]:
    if crop_h > h or crop_w > w:
        raise ValueError(f"Requested crop {(crop_h, crop_w)} exceeds field size {(h, w)}")
    y0 = (h - crop_h) // 2
    x0 = (w - crop_w) // 2
    return slice(y0, y0 + crop_h), slice(x0, x0 + crop_w)


def crop_center_fields(
    u_seq: np.ndarray,
    v_seq: np.ndarray,
    p_seq: np.ndarray,
    mask_2d: np.ndarray,
    crop_h: int,
    crop_w: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ys, xs = center_crop_slices(mask_2d.shape[0], mask_2d.shape[1], crop_h, crop_w)
    return (
        np.asarray(u_seq[:, ys, xs], dtype=np.float64),
        np.asarray(v_seq[:, ys, xs], dtype=np.float64),
        np.asarray(p_seq[:, ys, xs], dtype=np.float64),
        np.asarray(mask_2d[ys, xs], dtype=bool),
    )


def ddx(f: np.ndarray, dx: float) -> np.ndarray:
    edge_order = 2 if f.shape[-1] >= 3 else 1
    return np.gradient(f, dx, axis=-1, edge_order=edge_order)


def ddy(f: np.ndarray, dy: float) -> np.ndarray:
    edge_order = 2 if f.shape[-2] >= 3 else 1
    return np.gradient(f, dy, axis=-2, edge_order=edge_order)


def ddt_from_times(f: np.ndarray, t: np.ndarray) -> np.ndarray:
    if f.shape[0] != t.shape[0]:
        raise ValueError(f"Time axis mismatch: f has {f.shape[0]} steps, t has {t.shape[0]}")
    if len(t) < 2:
        raise ValueError("Need at least 2 timesteps to estimate temporal derivatives")
    edge_order = 2 if len(t) >= 3 else 1
    return np.gradient(f, t, axis=0, edge_order=edge_order)


def d2dx2(f: np.ndarray, dx: float) -> np.ndarray:
    return ddx(ddx(f, dx), dx)


def d2dy2(f: np.ndarray, dy: float) -> np.ndarray:
    return ddy(ddy(f, dy), dy)


def laplacian(f: np.ndarray, dx: float, dy: float) -> np.ndarray:
    return d2dx2(f, dx) + d2dy2(f, dy)


def make_valid_mask(solid_mask: np.ndarray, boundary_margin: int = 4, obstacle_margin: int = 4) -> np.ndarray:
    valid = ~solid_mask.astype(bool)

    if obstacle_margin > 0:
        dilated = binary_dilation(solid_mask.astype(bool), iterations=obstacle_margin)
        valid[dilated] = False

    if boundary_margin > 0:
        valid[:boundary_margin, :] = False
        valid[-boundary_margin:, :] = False
        valid[:, :boundary_margin] = False
        valid[:, -boundary_margin:] = False

    return valid


def feature_names_for_equation(equation: str, viscous_feature_mode: str = "raw") -> list[str]:
    if viscous_feature_mode not in {"raw", "nu_scaled"}:
        raise ValueError(
            f"Unknown viscous_feature_mode '{viscous_feature_mode}', expected 'raw' or 'nu_scaled'"
        )

    visc_name_u = "lap_u" if viscous_feature_mode == "raw" else "(mu/rho)*lap_u"
    visc_name_v = "lap_v" if viscous_feature_mode == "raw" else "(mu/rho)*lap_v"

    if equation == "u":
        return ["-(u*u_x)", "-(v*u_y)", "-(p_x/rho)", visc_name_u]
    return ["-(u*v_x)", "-(v*v_y)", "-(p_y/rho)", visc_name_v]


def extract_feature_matrix_for_sequence(
    *,
    u_seq: np.ndarray,
    v_seq: np.ndarray,
    p_seq: np.ndarray,
    mask_2d: np.ndarray,
    time_coords: np.ndarray,
    dx: float,
    dy: float,
    rho: float,
    mu: float,
    equation: str,
    boundary_margin: int,
    obstacle_margin: int,
    viscous_feature_mode: str = "raw",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if u_seq.shape != v_seq.shape or u_seq.shape != p_seq.shape:
        raise ValueError(f"Field shape mismatch: {u_seq.shape}, {v_seq.shape}, {p_seq.shape}")
    if u_seq.ndim != 3:
        raise ValueError(f"Expected (T,H,W) arrays, got {u_seq.shape}")
    if len(time_coords) != u_seq.shape[0]:
        raise ValueError(f"time_coords length {len(time_coords)} does not match T={u_seq.shape[0]}")
    if u_seq.shape[0] < 2:
        raise ValueError("Need at least 2 timesteps to build symbolic features")

    u = np.asarray(u_seq, dtype=np.float64)
    v = np.asarray(v_seq, dtype=np.float64)
    p = np.asarray(p_seq, dtype=np.float64)

    ut = ddt_from_times(u, time_coords)
    vt = ddt_from_times(v, time_coords)

    ux = ddx(u, dx)
    uy = ddy(u, dy)
    vx = ddx(v, dx)
    vy = ddy(v, dy)
    px = ddx(p, dx)
    py = ddy(p, dy)
    lap_u = laplacian(u, dx, dy)
    lap_v = laplacian(v, dx, dy)

    if viscous_feature_mode not in {"raw", "nu_scaled"}:
        raise ValueError(
            f"Unknown viscous_feature_mode '{viscous_feature_mode}', expected 'raw' or 'nu_scaled'"
        )

    nu = float(mu / rho)
    if viscous_feature_mode == "raw":
        visc_u = lap_u
        visc_v = lap_v
    else:
        visc_u = nu * lap_u
        visc_v = nu * lap_v

    valid_space = make_valid_mask(
        solid_mask=mask_2d.astype(bool),
        boundary_margin=boundary_margin,
        obstacle_margin=obstacle_margin,
    )
    T, H, W = u.shape
    valid_st = np.broadcast_to(valid_space[None, :, :], (T, H, W)).copy()

    flat_mask = valid_st.ravel()

    if equation == "u":
        X = np.column_stack([
            (-(u * ux)).ravel(),
            (-(v * uy)).ravel(),
            (-(px / rho)).ravel(),
            visc_u.ravel(),
        ])[flat_mask]
        y = ut.ravel()[flat_mask]
    elif equation == "v":
        X = np.column_stack([
            (-(u * vx)).ravel(),
            (-(v * vy)).ravel(),
            (-(py / rho)).ravel(),
            visc_v.ravel(),
        ])[flat_mask]
        y = vt.ravel()[flat_mask]
    else:
        raise ValueError(f"Unknown equation '{equation}', expected 'u' or 'v'")

    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64), valid_st


def prepare_sequence_bundle(
    *,
    seq_index: int,
    raw_x: np.ndarray,
    raw_mask: np.ndarray,
    raw_sdf: np.ndarray,
    params_list: list[dict],
    bundle,
    corrector_bundle,
    crop_h: int,
    crop_w: int,
    synth_seed: int,
    dm_steps: int,
    dm_rho: float,
) -> SequenceBundle:
    params_src = params_list[int(seq_index)]
    mask_src = np.asarray(raw_mask[int(seq_index)], dtype=np.float32)
    sdf_src = np.asarray(raw_sdf[int(seq_index)], dtype=np.float32)
    packed_real = np.asarray(raw_x[int(seq_index)], dtype=np.float64)

    raw_dm_packed, corr_dm_packed = generate_synthetic_packed_sequence_pair(
        bundle=bundle,
        corrector_bundle=corrector_bundle,
        params=params_src,
        mask=mask_src,
        sdf=sdf_src,
        steps=int(dm_steps),
        rho=float(dm_rho),
        seed=int(synth_seed),
    )

    u_real_f, v_real_f, p_real_c = unpack_uv_faces_p_native(packed_real, H=bundle.H, W=bundle.W)
    u_dm_f, v_dm_f, p_dm_c = unpack_uv_faces_p_native(np.asarray(raw_dm_packed), H=bundle.H, W=bundle.W)
    u_phys_f, v_phys_f, p_phys_c = unpack_uv_faces_p_native(np.asarray(corr_dm_packed), H=bundle.H, W=bundle.W)

    u_real_c, v_real_c = faces_to_centers_time_series(u_real_f, v_real_f)
    u_dm_c, v_dm_c = faces_to_centers_time_series(u_dm_f, v_dm_f)
    u_phys_c, v_phys_c = faces_to_centers_time_series(u_phys_f, v_phys_f)

    mask_2d = np.asarray(raw_mask[int(seq_index), 0], dtype=bool)

    u_real_crop, v_real_crop, p_real_crop, mask_crop = crop_center_fields(
        u_real_c, v_real_c, p_real_c, mask_2d, crop_h, crop_w
    )
    u_dm_crop, v_dm_crop, p_dm_crop, _ = crop_center_fields(
        u_dm_c, v_dm_c, p_dm_c, mask_2d, crop_h, crop_w
    )
    u_phys_crop, v_phys_crop, p_phys_crop, _ = crop_center_fields(
        u_phys_c, v_phys_c, p_phys_c, mask_2d, crop_h, crop_w
    )

    return SequenceBundle(
        seq_index=int(seq_index),
        u_real=u_real_crop,
        v_real=v_real_crop,
        p_real=p_real_crop,
        u_dm=u_dm_crop,
        v_dm=v_dm_crop,
        p_dm=p_dm_crop,
        u_phys=u_phys_crop,
        v_phys=v_phys_crop,
        p_phys=p_phys_crop,
        mask_2d=mask_crop,
        dx=float(params_src["dx"]),
        dy=float(params_src["dy"]),
        dt=float(params_src["dt_frame"]),
        rho=float(params_src["rho"]),
        mu=float(params_src["mu"]),
<<<<<<< HEAD
=======
        params=dict(params_src),
>>>>>>> origin
    )


def make_variant_data(
    *,
    seq: SequenceBundle,
    variant_name: str,
    removed_idx: np.ndarray,
    kept_idx: np.ndarray,
) -> VariantData:
    total_t = int(seq.u_real.shape[0])
    removed_idx = np.asarray(removed_idx, dtype=np.int64)
    kept_idx = np.asarray(kept_idx, dtype=np.int64)

    if variant_name == "gt_sparse":
        u_seq = np.asarray(seq.u_real[kept_idx], dtype=np.float64)
        v_seq = np.asarray(seq.v_real[kept_idx], dtype=np.float64)
        p_seq = np.asarray(seq.p_real[kept_idx], dtype=np.float64)
        time_coords = seq.dt * kept_idx.astype(np.float64)
        fill_missing = (float("nan"), float("nan"), float("nan"), float("nan"))
        seq_all = (float("nan"), float("nan"), float("nan"), float("nan"))
        return VariantData(
            name=variant_name,
            u_seq=u_seq,
            v_seq=v_seq,
            p_seq=p_seq,
            time_coords=time_coords,
            n_gt_timesteps=int(len(kept_idx)),
            n_pred_timesteps=0,
            total_timesteps=int(len(kept_idx)),
            fill_mse_u_missing=fill_missing[0],
            fill_mse_v_missing=fill_missing[1],
            fill_mse_p_missing=fill_missing[2],
            fill_mse_all_missing=fill_missing[3],
            seq_mse_u_all=seq_all[0],
            seq_mse_v_all=seq_all[1],
            seq_mse_p_all=seq_all[2],
            seq_mse_all=seq_all[3],
        )

    if variant_name == "dm_fill":
        u_full = build_filled_sequence(seq.u_real, seq.u_dm, kept_idx)
        v_full = build_filled_sequence(seq.v_real, seq.v_dm, kept_idx)
        p_full = build_filled_sequence(seq.p_real, seq.p_dm, kept_idx)
    elif variant_name == "physdm_fill":
        u_full = build_filled_sequence(seq.u_real, seq.u_phys, kept_idx)
        v_full = build_filled_sequence(seq.v_real, seq.v_phys, kept_idx)
        p_full = build_filled_sequence(seq.p_real, seq.p_phys, kept_idx)
    else:
        raise ValueError(f"Unknown variant '{variant_name}'")

    def mse(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2))

    fill_u = mse(u_full[removed_idx], seq.u_real[removed_idx]) if len(removed_idx) > 0 else 0.0
    fill_v = mse(v_full[removed_idx], seq.v_real[removed_idx]) if len(removed_idx) > 0 else 0.0
    fill_p = mse(p_full[removed_idx], seq.p_real[removed_idx]) if len(removed_idx) > 0 else 0.0
    fill_all = float(np.mean([fill_u, fill_v, fill_p])) if len(removed_idx) > 0 else 0.0

    seq_u = mse(u_full, seq.u_real)
    seq_v = mse(v_full, seq.v_real)
    seq_p = mse(p_full, seq.p_real)
    seq_all = float(np.mean([seq_u, seq_v, seq_p]))

    return VariantData(
        name=variant_name,
        u_seq=np.asarray(u_full, dtype=np.float64),
        v_seq=np.asarray(v_full, dtype=np.float64),
        p_seq=np.asarray(p_full, dtype=np.float64),
        time_coords=seq.dt * np.arange(total_t, dtype=np.float64),
        n_gt_timesteps=int(len(kept_idx)),
        n_pred_timesteps=int(len(removed_idx)),
        total_timesteps=int(total_t),
        fill_mse_u_missing=fill_u,
        fill_mse_v_missing=fill_v,
        fill_mse_p_missing=fill_p,
        fill_mse_all_missing=fill_all,
        seq_mse_u_all=seq_u,
        seq_mse_v_all=seq_v,
        seq_mse_p_all=seq_p,
        seq_mse_all=seq_all,
    )
