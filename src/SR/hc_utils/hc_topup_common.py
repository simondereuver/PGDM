from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.data.hc_dataloader import build_cond_from_params, load_or_generate_heat_flux
from src.equations.heat_conduction.solver import reconstruct_from_flux_faces
from ..common_utils.frame_selection import build_filled_sequence
from .hc_dm_utils import HeatDMBundle, generate_synthetic_heat_flux
from .hc_corrector_utils import HeatCorrectorBundle


@dataclass
class HeatSequenceBundle:
    seq_index: int
    T_real: np.ndarray                    # (T,H,W) ground-truth saved temperature
    flux_real_faces: np.ndarray           # (T,4,H,W)
    flux_dm_faces: np.ndarray             # (T,4,H,W)
    flux_phys_faces: np.ndarray           # (T,4,H,W)
    qx_real: np.ndarray                   # (T,H,W)
    qy_real: np.ndarray                   # (T,H,W)
    qx_dm: np.ndarray                     # (T,H,W)
    qy_dm: np.ndarray                     # (T,H,W)
    qx_phys: np.ndarray                   # (T,H,W)
    qy_phys: np.ndarray                   # (T,H,W)
    k_map: np.ndarray                     # (H,W)
    dx: float
    dt: float                             # saved-step dt
    T0: np.ndarray                        # (H,W) initial temperature before first saved frame
    source_seq: np.ndarray | None         # (T,H,W) saved source term


@dataclass
class HeatVariantData:
    name: str
    T_seq: np.ndarray
    qx_seq: np.ndarray
    qy_seq: np.ndarray
    time_coords: np.ndarray
    n_gt_timesteps: int
    n_pred_timesteps: int
    total_timesteps: int
    fill_mse_qx_missing: float
    fill_mse_qy_missing: float
    fill_mse_all_missing: float
    seq_mse_qx_all: float
    seq_mse_qy_all: float
    seq_mse_all: float


def center_crop_slices(h: int, w: int, crop_h: int, crop_w: int) -> tuple[slice, slice]:
    if crop_h > h or crop_w > w:
        raise ValueError(f"Requested crop {(crop_h, crop_w)} exceeds field size {(h, w)}")
    y0 = (h - crop_h) // 2
    x0 = (w - crop_w) // 2
    return slice(y0, y0 + crop_h), slice(x0, x0 + crop_w)

def compute_sparse_dt(dt_saved: float, kept_idx: np.ndarray) -> float:
    """
    Match old run_heat_sr.py semantics for sparse GT:
    use the mean temporal gap between kept indices.
    """
    kept_idx = np.asarray(kept_idx, dtype=np.int64)
    if len(kept_idx) < 2:
        return float(dt_saved)
    gaps = np.diff(kept_idx).astype(np.float64)
    mean_gap = float(np.mean(gaps))
    return float(dt_saved) * mean_gap

def _ensure_hw(arr: np.ndarray, H: int, W: int, name: str) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)

    if arr.shape == (H, W):
        return arr
    if arr.shape == (W, H):
        return arr.T
    if arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[1:] == (H, W):
        return arr[0]

    raise ValueError(f"{name} shape {arr.shape} incompatible with expected {(H, W)}")


def _ensure_flux_faces_tchw(flux4: np.ndarray) -> np.ndarray:
    flux4 = np.asarray(flux4, dtype=np.float32)
    if flux4.ndim != 4 or flux4.shape[1] != 4:
        raise ValueError(f"Expected face flux shape (T,4,H,W), got {flux4.shape}")
    return flux4


def flux4_to_center_qx_qy(flux4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Assumed face channel order:
      0 = qx_p
      1 = qx_m
      2 = qy_p
      3 = qy_m
    """
    flux4 = _ensure_flux_faces_tchw(flux4)

    qx = 0.5 * (flux4[:, 0] + flux4[:, 1])
    qy = 0.5 * (flux4[:, 2] + flux4[:, 3])
    return np.asarray(qx, dtype=np.float64), np.asarray(qy, dtype=np.float64)


def _extract_saved_source_profile(params: dict, T: int) -> np.ndarray | None:
    for key in ("_a_out", "a_out", "source_profile", "source_time_profile"):
        if key in params and params[key] is not None:
            a = np.asarray(params[key], dtype=np.float32).reshape(-1)
            if a.shape[0] != T:
                raise ValueError(
                    f"Saved source profile '{key}' has length {a.shape[0]}, expected T={T}"
                )
            return a
    return None


def _extract_normalized_source_blob(params: dict, H: int, W: int) -> np.ndarray | None:
    """
    Prefer exact normalized source blobs. If only blob_mask exists, normalize it
    so the returned blob matches the solver convention used for source_power.
    """
    for key in ("_source_blob", "source_blob", "blob_norm"):
        if key in params and params[key] is not None:
            return _ensure_hw(params[key], H, W, key)

    if "blob_mask" in params and params["blob_mask"] is not None:
        blob_mask = _ensure_hw(params["blob_mask"], H, W, "blob_mask")
        s = float(blob_mask.sum())
        if s <= 0.0:
            raise ValueError("blob_mask exists but has zero mass")
        return (blob_mask / s).astype(np.float32)

    return None


def _build_saved_source_sequence_from_params(
    params: dict,
    T: int,
    H: int,
    W: int,
) -> np.ndarray | None:
    """
    Rebuild the source term at saved resolution:
      source[t] = source_power * a_out[t] * normalized_blob

    Returns:
      (T,H,W) float32 or None if source_power is effectively zero.

    Raises:
      KeyError if required source metadata is missing for a nonzero source_power.
    """
    source_power = float(params.get("source_power", 0.0))
    if abs(source_power) < 1e-12:
        return None

    a_out = _extract_saved_source_profile(params, T)
    blob = _extract_normalized_source_blob(params, H, W)

    if a_out is None:
        raise KeyError(
            "Cannot reconstruct temperature exactly: params_list entry is missing "
            "saved source profile (_a_out / a_out / source_profile / source_time_profile)."
        )
    if blob is None:
        raise KeyError(
            "Cannot reconstruct temperature exactly: params_list entry is missing "
            "normalized source blob (_source_blob / source_blob / blob_norm / blob_mask)."
        )

    return (source_power * a_out[:, None, None] * blob[None, :, :]).astype(np.float32)


def reconstruct_temperature_from_faces(
    *,
    flux_faces: np.ndarray,
    T0: np.ndarray,
    dt: float,
    dx: float,
    source_seq: np.ndarray | None,
) -> np.ndarray:
    """
    Reconstruct saved temperature sequence from face fluxes using the same solver helper
    as in the old NPZ workflow.

    Returns:
      T_seq: (T,H,W)
    """
    flux_faces = _ensure_flux_faces_tchw(flux_faces)
    T_steps, _, H, W = flux_faces.shape

    T0 = _ensure_hw(T0, H, W, "T0")

    source_arg = None
    if source_seq is not None:
        source_arg = np.asarray(source_seq, dtype=np.float32)
        if source_arg.shape != (T_steps, H, W):
            raise ValueError(
                f"source_seq shape {source_arg.shape} incompatible with expected {(T_steps, H, W)}"
            )

    recon = reconstruct_from_flux_faces(
        flux_faces=flux_faces,
        T0=T0,
        dt=float(dt),
        dx=float(dx),
        source=source_arg,
        bc="neumann",
    )  # (T,3,H,W)

    return np.asarray(recon[:, 0], dtype=np.float64)


def load_conditioning_cache(
    *,
    bundle: HeatDMBundle,
    data_root: str,
    save_every: int,
):
    split_path = bundle.split_path
    if split_path is None or not str(split_path):
        raise RuntimeError("Heat DM checkpoint does not provide a valid split path")

    zsplit = np.load(split_path)
    b_cache = int(len(zsplit["train"]) + len(zsplit["val"]) + len(zsplit["test"]))

    raw_flux, raw_T, params_list = load_or_generate_heat_flux(
        H=bundle.H,
        W=bundle.W,
        T=bundle.T,
        B=b_cache,
        data_root=data_root,
        include_T=True,
        save_every=int(save_every),
        seed=0,
    )

    return raw_flux, raw_T, params_list


def prepare_sequence_bundle(
    *,
    seq_index: int,
    raw_flux: np.ndarray,
    raw_T: np.ndarray,
    params_list: list[dict],
    bundle: HeatDMBundle,
    corrector_bundle: HeatCorrectorBundle,
    synth_seed: int,
    dm_steps: int,
    dm_rho: float,
) -> HeatSequenceBundle:
    params_src = params_list[int(seq_index)]

    flux_real_4 = _ensure_flux_faces_tchw(np.asarray(raw_flux[int(seq_index)], dtype=np.float32))
    T_real = np.asarray(raw_T[int(seq_index), :, 0], dtype=np.float64)

    dt = float(params_src.get("dt_saved", params_src.get("dt", 1.0)))
    dx = float(params_src.get("dx", 1.0))

    T0 = _ensure_hw(params_src["temp"], bundle.H, bundle.W, "temp")
    source_seq = _build_saved_source_sequence_from_params(
        params=params_src,
        T=bundle.T,
        H=bundle.H,
        W=bundle.W,
    )

    flux_dm_4 = _ensure_flux_faces_tchw(
        generate_synthetic_heat_flux(
            bundle=bundle,
            params=params_src,
            steps=int(dm_steps),
            rho=float(dm_rho),
            seed=int(synth_seed),
        )
    )

    cond_np = build_cond_from_params(params_src, bundle.T, bundle.H, bundle.W)
    cond = {
        "maps": cond_np["maps"].unsqueeze(0).to(bundle.device),
        "vec": cond_np["vec"].unsqueeze(0).to(bundle.device),
    }

    with torch.no_grad():
        flux_dm_t = (
            torch.from_numpy(flux_dm_4)
            .permute(1, 0, 2, 3)
            .unsqueeze(0)
            .to(bundle.device)
            .float()
        )
        flux_phys_t = corrector_bundle.model(flux_dm_t, cond)
        flux_phys_4 = (
            flux_phys_t[0]
            .detach()
            .cpu()
            .numpy()
            .transpose(1, 0, 2, 3)
            .astype(np.float32)
        )
    flux_phys_4 = _ensure_flux_faces_tchw(flux_phys_4)

    qx_real, qy_real = flux4_to_center_qx_qy(flux_real_4)
    qx_dm, qy_dm = flux4_to_center_qx_qy(flux_dm_4)
    qx_phys, qy_phys = flux4_to_center_qx_qy(flux_phys_4)

    k_map = np.asarray(params_src["k"], dtype=np.float64)

    T_real_recon = reconstruct_temperature_from_faces(
        flux_faces=flux_real_4,
        T0=T0,
        dt=float(dt),
        dx=float(dx),
        source_seq=source_seq,
    )
    recon_mae = float(np.mean(np.abs(T_real_recon - T_real)))
    print(f"[hc recon check] seq={seq_index} real-face T recon MAE={recon_mae:.6e}")

    return HeatSequenceBundle(
        seq_index=int(seq_index),
        T_real=T_real,
        flux_real_faces=flux_real_4.astype(np.float32, copy=False),
        flux_dm_faces=flux_dm_4.astype(np.float32, copy=False),
        flux_phys_faces=flux_phys_4.astype(np.float32, copy=False),
        qx_real=qx_real,
        qy_real=qy_real,
        qx_dm=qx_dm,
        qy_dm=qy_dm,
        qx_phys=qx_phys,
        qy_phys=qy_phys,
        k_map=k_map,
        dx=dx,
        dt=dt,
        T0=T0.astype(np.float32, copy=False),
        source_seq=None if source_seq is None else source_seq.astype(np.float32, copy=False),
    )


def _count_rows(
    T_seq: np.ndarray,
    k_map: np.ndarray,
    qx_seq: np.ndarray,
    qy_seq: np.ndarray,
    dx: float,
    crop_h: int,
    crop_w: int,
) -> int:
    T_seq = np.asarray(T_seq, dtype=np.float64)
    qx_seq = np.asarray(qx_seq, dtype=np.float64)
    qy_seq = np.asarray(qy_seq, dtype=np.float64)
    k_map = np.asarray(k_map, dtype=np.float64)

    h, w = k_map.shape
    ys, xs = center_crop_slices(h, w, crop_h, crop_w)

    T_seq = T_seq[:, ys, xs]
    qx_seq = qx_seq[:, ys, xs]
    qy_seq = qy_seq[:, ys, xs]

    if T_seq.shape[0] == 0:
        return 0

    return int(T_seq.shape[0] * T_seq.shape[1] * T_seq.shape[2])


def candidate_points_for_variant(
    *,
    variant,
    k_map: np.ndarray,
    dx: float,
    crop_h: int,
    crop_w: int,
) -> int:
    return _count_rows(
        T_seq=variant.T_seq,
        k_map=k_map,
        qx_seq=variant.qx_seq,
        qy_seq=variant.qy_seq,
        dx=dx,
        crop_h=crop_h,
        crop_w=crop_w,
    )


def make_variant_data(
    *,
    seq: HeatSequenceBundle,
    variant_name: str,
    removed_idx: np.ndarray,
    kept_idx: np.ndarray,
) -> HeatVariantData:
    total_t = int(seq.T_real.shape[0])
    removed_idx = np.asarray(removed_idx, dtype=np.int64)
    kept_idx = np.asarray(kept_idx, dtype=np.int64)

    if variant_name == "gt_sparse":
        # Match old run_heat_sr.py/run_heat.py semantics:
        # reconstruct T from the sparse kept face-flux sequence itself.
        sparse_flux_4 = _ensure_flux_faces_tchw(seq.flux_real_faces[kept_idx])
        sparse_dt = compute_sparse_dt(float(seq.dt), kept_idx)

        source_sparse = None
        if seq.source_seq is not None:
            # For the current heat setup this is typically constant over time,
            # so selecting kept frames is consistent enough for sparse reconstruction.
            source_sparse = np.asarray(seq.source_seq[kept_idx], dtype=np.float32)

        T_sparse = reconstruct_temperature_from_faces(
            flux_faces=sparse_flux_4,
            T0=seq.T0,
            dt=float(sparse_dt),
            dx=float(seq.dx),
            source_seq=source_sparse,
        )
        qx_sparse, qy_sparse = flux4_to_center_qx_qy(sparse_flux_4)

        return HeatVariantData(
            name=variant_name,
            T_seq=np.asarray(T_sparse, dtype=np.float64),
            qx_seq=np.asarray(qx_sparse, dtype=np.float64),
            qy_seq=np.asarray(qy_sparse, dtype=np.float64),
            time_coords=float(sparse_dt) * np.arange(len(kept_idx), dtype=np.float64),
            n_gt_timesteps=int(len(kept_idx)),
            n_pred_timesteps=0,
            total_timesteps=int(len(kept_idx)),
            fill_mse_qx_missing=float("nan"),
            fill_mse_qy_missing=float("nan"),
            fill_mse_all_missing=float("nan"),
            seq_mse_qx_all=float("nan"),
            seq_mse_qy_all=float("nan"),
            seq_mse_all=float("nan"),
        )

    if variant_name == "dm_fill":
        flux_full_4 = build_filled_sequence(seq.flux_real_faces, seq.flux_dm_faces, kept_idx)
    elif variant_name == "physdm_fill":
        flux_full_4 = build_filled_sequence(seq.flux_real_faces, seq.flux_phys_faces, kept_idx)
    else:
        raise ValueError(f"Unknown variant '{variant_name}'")

    flux_full_4 = _ensure_flux_faces_tchw(flux_full_4)

    T_full = reconstruct_temperature_from_faces(
        flux_faces=flux_full_4,
        T0=seq.T0,
        dt=float(seq.dt),
        dx=float(seq.dx),
        source_seq=seq.source_seq,
    )
    qx_full, qy_full = flux4_to_center_qx_qy(flux_full_4)

    def mse(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2))

    fill_qx = mse(qx_full[removed_idx], seq.qx_real[removed_idx]) if len(removed_idx) > 0 else 0.0
    fill_qy = mse(qy_full[removed_idx], seq.qy_real[removed_idx]) if len(removed_idx) > 0 else 0.0
    fill_all = float(np.mean([fill_qx, fill_qy])) if len(removed_idx) > 0 else 0.0

    seq_qx = mse(qx_full, seq.qx_real)
    seq_qy = mse(qy_full, seq.qy_real)
    seq_all = float(np.mean([seq_qx, seq_qy]))

    return HeatVariantData(
        name=variant_name,
        T_seq=np.asarray(T_full, dtype=np.float64),
        qx_seq=np.asarray(qx_full, dtype=np.float64),
        qy_seq=np.asarray(qy_full, dtype=np.float64),
        time_coords=seq.dt * np.arange(total_t, dtype=np.float64),
        n_gt_timesteps=int(len(kept_idx)),
        n_pred_timesteps=int(len(removed_idx)),
        total_timesteps=int(total_t),
        fill_mse_qx_missing=fill_qx,
        fill_mse_qy_missing=fill_qy,
        fill_mse_all_missing=fill_all,
        seq_mse_qx_all=seq_qx,
        seq_mse_qy_all=seq_qy,
        seq_mse_all=seq_all,
    )