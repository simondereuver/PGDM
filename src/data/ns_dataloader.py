from __future__ import annotations

import os
import json
import pickle
import time
import traceback
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from tqdm import tqdm

# IMPORTANT: this must be importable in worker processes
from src.equations.navier_stokes.dataset_gen import generate_ns_dataset_chunk
from src.data.ns_face_packing import (
    pack_uv_faces_to_canvas,
    resolve_face_canvas_hw,
    pack_uv_faces_and_pressure,
    build_face_valid_masks,
    pack_uv_faces_p_valid_mask_from_obstacle_mask,
)

# ----------------------------
# Scaling
# ----------------------------

class FieldScaler:
    """
    Invertible scaling for generic multi-channel fields.
    Supports:
      - mode: "linear" | "std" | "asinh"
      - scale: scalar or per-channel array shape (C,)
    """

    def __init__(self, mode: str = "asinh", scale: np.ndarray | float = 1.0, eps: float = 1e-12):
        self.mode = str(mode).lower()
        self.scale = np.asarray(scale, dtype=np.float32)
        self.eps = float(eps)
        if self.mode not in {"linear", "std", "asinh"}:
            raise ValueError(f"Unknown scaler.mode={self.mode} (use linear|std|asinh)")

    def forward_np(self, x: np.ndarray) -> np.ndarray:
        """
        x: (T,C,H,W)
        returns: (T,C,H,W) float32
        """
        s = self.scale
        if s.ndim == 0:
            denom = float(s) + self.eps
            z = x / denom
        else:
            denom = (s.reshape(1, -1, 1, 1) + self.eps).astype(np.float32)
            z = x / denom

        if self.mode in {"linear", "std"}:
            return z.astype(np.float32)
        # asinh
        return np.arcsinh(z).astype(np.float32)

    def inverse_np(self, y: np.ndarray) -> np.ndarray:
        """
        y: (T,C,H,W)
        returns: (T,C,H,W) float32
        """
        s = self.scale
        if self.mode in {"linear", "std"}:
            z = y
        else:
            z = np.sinh(y)

        if np.ndim(s) == 0:
            return (z * (float(s) + self.eps)).astype(np.float32)
        denom = (s.reshape(1, -1, 1, 1) + self.eps).astype(np.float32)
        return (z * denom).astype(np.float32)


def compute_channel_scales(raw: np.ndarray, mode: str = "std") -> np.ndarray:
    """
    raw: (B,T,C,H,W)
    returns per-channel scale: (C,)
    """
    mode = str(mode).lower()
    if raw.ndim != 5:
        raise ValueError(f"expected raw shape (B,T,C,H,W), got {raw.shape}")

    C = raw.shape[2]
    out = np.zeros((C,), dtype=np.float64)
    for c in range(C):
        x = raw[:, :, c].astype(np.float64)
        if mode == "std":
            s = float(np.std(x))
        elif mode == "p99":
            s = float(np.percentile(np.abs(x), 99.0))
        else:
            raise ValueError("mode must be std|p99")
        out[c] = max(s, 1e-8)
    return out.astype(np.float32)


# ----------------------------
# Conditioning
# ----------------------------

def _get_range_from_params(
    params: dict,
    key: str,
    default: tuple[float, float],
) -> tuple[float, float]:
    """
    Read a [lo, hi] range from params metadata, with safe fallback.
    """
    v = params.get(key, None)
    if isinstance(v, (list, tuple)) and len(v) == 2:
        lo = float(v[0])
        hi = float(v[1])
    else:
        lo = float(default[0])
        hi = float(default[1])

    if not np.isfinite(lo) or not np.isfinite(hi):
        lo = float(default[0])
        hi = float(default[1])

    if hi < lo:
        lo, hi = hi, lo

    if hi <= lo:
        hi = lo + 1e-12

    return lo, hi


def _norm01(
    value: float,
    lo: float,
    hi: float,
) -> float:
    lo = float(lo)
    hi = float(hi)
    value = float(value)

    if (not np.isfinite(lo)) or (not np.isfinite(hi)) or hi <= lo:
        return 0.5

    return float(np.clip((value - lo) / (hi - lo + 1e-12), 0.0, 1.0))


def build_cond_from_params_ns(params: dict, mask: np.ndarray, sdf: np.ndarray) -> dict:
    """
    mask,sdf: (1,H,W) numpy arrays for this sample.

    Returns dict with:
      maps: (Cc,H,W) torch
      vec:  (3,) torch = [nu_norm, u_in_norm, obstacle_size_norm]

    Notes:
    - rho is assumed fixed globally, so it is NOT included in the conditioning vector.
    - nu is the physically relevant coefficient multiplying the Laplacian term in the PDE.
    - This method prefers explicit metadata such as:
        sampled_nu, sampled_mu, sampled_rho, re_range, u_in_range, radius_range
      but also falls back safely to mu/rho and default regime ranges.
    """
    mask_t = torch.from_numpy(mask.astype(np.float32))  # (1,H,W)

    sdf_np = sdf.astype(np.float32)
    H, W = sdf_np.shape[-2], sdf_np.shape[-1]

    lx = float(params.get("lx", 4.0))
    ly = float(params.get("ly", 1.0))
    obstacle_kind = str(params.get("obstacle_kind", "circle")).lower()

    # -------------------------------------------------
    # SDF normalization
    # -------------------------------------------------
    if obstacle_kind == "circle":
        radius = float(params.get("obstacle_radius", 0.09))
        sdf_scale = max(2.0 * radius, 1e-12)
    elif obstacle_kind == "airfoil_naca4":
        chord = float(params.get("obstacle_chord", 0.25))
        sdf_scale = max(chord, 1e-12)
    else:
        sdf_scale = max(min(lx, ly), 1e-12)

    sdf_t = torch.from_numpy(np.clip(sdf_np / sdf_scale, -1.0, 1.0))

    # -------------------------------------------------
    # Inflow map
    # -------------------------------------------------
    inflow_type = str(params.get("inflow_type", "poiseuille")).lower()
    u_in_max = float(params.get("u_in_max", 1.0))

    dy_phys = ly / float(H)
    y = (torch.arange(H, dtype=torch.float32) + 0.5) * float(dy_phys)
    y = y.view(H, 1)

    if inflow_type == "uniform":
        prof = torch.full((H, 1), u_in_max, dtype=torch.float32)
    else:
        prof = (
            4.0 * u_in_max * y * (float(ly) - y) / (float(ly) * float(ly) + 1e-12)
        ).float()

    inflow_map = prof.repeat(1, W).unsqueeze(0)  # (1,H,W)

    # -------------------------------------------------
    # Relative coordinate maps
    # -------------------------------------------------
    cx = float(params.get("obstacle_cx", 1.0))
    cy = float(params.get("obstacle_cy", 0.5))
    dx_phys = lx / float(W)

    xs = (torch.arange(W, dtype=torch.float32) + 0.5) * float(dx_phys)
    ys = (torch.arange(H, dtype=torch.float32) + 0.5) * float(dy_phys)
    Y, X = torch.meshgrid(ys, xs, indexing="ij")

    x_rel = ((X - cx) / (lx + 1e-12)).unsqueeze(0)
    y_rel = ((Y - cy) / (ly + 1e-12)).unsqueeze(0)

    maps = torch.cat([mask_t, sdf_t, inflow_map, x_rel, y_rel], dim=0).float()

    # -------------------------------------------------
    # Conditioning vector
    # vec = [nu_norm, u_in_norm, obstacle_size_norm]
    # -------------------------------------------------

    # Fixed-rho setup: use nu = mu / rho as the physically correct x3 coefficient.
    rho = float(
        params.get(
            "sampled_rho",
            params.get("rho", 1.0),
        )
    )
    mu = float(
        params.get(
            "sampled_mu",
            params.get("mu", 1.0e-3),
        )
    )

    nu = params.get("sampled_nu", None)
    if nu is None:
        nu = mu / max(rho, 1e-12)
    nu = float(nu)

    # Stored regime ranges from dataset metadata, with safe fallbacks.
    u_in_lo, u_in_hi = _get_range_from_params(params, "u_in_range", (0.55, 0.90))
    re_lo, re_hi = _get_range_from_params(params, "re_range", (80.0, 250.0))

    # Obstacle-size normalization + nu-range derivation from regime ranges.
    if obstacle_kind == "circle":
        radius = float(params.get("obstacle_radius", 0.09))
        r_lo, r_hi = _get_range_from_params(params, "radius_range", (0.075, 0.105))
        obstacle_size_norm = _norm01(radius, r_lo, r_hi)

        # For circle: L_ref = 2r, so nu = U * (2r) / Re
        nu_lo = u_in_lo * (2.0 * r_lo) / max(re_hi, 1e-12)
        nu_hi = u_in_hi * (2.0 * r_hi) / max(re_lo, 1e-12)

    elif obstacle_kind == "airfoil_naca4":
        chord = float(params.get("obstacle_chord", 0.25))
        c_lo, c_hi = _get_range_from_params(params, "chord_range", (0.15, 0.35))
        obstacle_size_norm = _norm01(chord, c_lo, c_hi)

        # For airfoil: L_ref = chord, so nu = U * chord / Re
        nu_lo = u_in_lo * c_lo / max(re_hi, 1e-12)
        nu_hi = u_in_hi * c_hi / max(re_lo, 1e-12)

    else:
        obstacle_size_norm = 0.5
        # Fallback broad band for unknown obstacle families.
        nu_lo, nu_hi = _get_range_from_params(params, "nu_range", (5.0e-4, 2.0e-3))

    if nu_hi < nu_lo:
        nu_lo, nu_hi = nu_hi, nu_lo

    nu_norm = _norm01(nu, nu_lo, nu_hi)
    u_in_norm = _norm01(u_in_max, u_in_lo, u_in_hi)

    vec = torch.tensor(
        [nu_norm, u_in_norm, obstacle_size_norm],
        dtype=torch.float32,
    )

    return {"maps": maps, "vec": vec}


def collate_fn_ns_ldm(batch):
    x0s, conds = zip(*batch)
    x0_b = torch.stack(x0s, dim=0)  # (B,C,T,H,W)
    maps_b = torch.stack([c["maps"] for c in conds], dim=0)  # (B,Cc,H,W)
    vec_b = torch.stack([c["vec"] for c in conds], dim=0)    # (B,D)
    return x0_b, {"maps": maps_b, "vec": vec_b}


# ----------------------------
# Datasets
# ----------------------------

class NSVAEDataset(Dataset):
    """
    VAE dataset.

    raw_x: (B,T,C,H,W)

    Returns:
      - x0 only, if use_valid_mask=False
      - (x0, valid_mask), if use_valid_mask=True

    x0:         (C,T,H,W)
    valid_mask: (C,1,H,W)
    """
    def __init__(
        self,
        raw_x: np.ndarray,
        scaler: FieldScaler,
        *,
        field_kind: str = "uvp_obs",
        raw_mask: np.ndarray | None = None,
        face_pack_pad_to_hw: tuple[int, int] | None = None,
        face_pack_pad_multiple: int | None = None,
        use_valid_mask: bool = False,
    ):
        self.raw_x = raw_x
        self.scaler = scaler
        self.field_kind = str(field_kind).lower()
        self.raw_mask = raw_mask
        self.face_pack_pad_to_hw = face_pack_pad_to_hw
        self.face_pack_pad_multiple = face_pack_pad_multiple
        self.use_valid_mask = bool(use_valid_mask)

    def __len__(self):
        return self.raw_x.shape[0]

    def __getitem__(self, idx: int):
        x = self.raw_x[idx]                     # (T,C,H,W)
        x_scaled = self.scaler.forward_np(x)    # (T,C,H,W)
        x0 = torch.from_numpy(x_scaled).permute(1, 0, 2, 3).float()  # (C,T,H,W)

        if not self.use_valid_mask:
            return x0

        if self.field_kind == "uv_faces":
            if self.raw_mask is None:
                raise ValueError("raw_mask is required for uv_faces valid masking")
            H = int(self.raw_mask.shape[-2])
            W = int(self.raw_mask.shape[-1])
            valid_np = build_face_valid_masks(
                H,
                W,
                pad_to_hw=self.face_pack_pad_to_hw,
                pad_multiple=self.face_pack_pad_multiple,
                dtype=np.float32,
            )

        elif self.field_kind == "uv_faces_p":
            if self.raw_mask is None:
                raise ValueError("raw_mask is required for uv_faces_p valid masking")
            obstacle_mask = self.raw_mask[idx, 0].astype(bool)  # (H,W)
            valid_np = pack_uv_faces_p_valid_mask_from_obstacle_mask(
                obstacle_mask,
                pad_to_hw=self.face_pack_pad_to_hw,
                pad_multiple=self.face_pack_pad_multiple,
                dtype=np.float32,
            )

        else:
            C = int(x0.shape[0])
            Hc = int(x0.shape[2])
            Wc = int(x0.shape[3])
            valid_np = np.ones((C, Hc, Wc), dtype=np.float32)

        valid_t = torch.from_numpy(valid_np).unsqueeze(1).float()  # (C,1,H,W)
        return x0, valid_t


class NSLDMDataset(Dataset):
    """
    LDM: returns (x0, cond).
    raw_x:    (B,T,C,H,W)
    raw_mask: (B,1,H,W)
    raw_sdf:  (B,1,H,W)
    """
    def __init__(
        self,
        raw_x: np.ndarray,
        raw_mask: np.ndarray,
        raw_sdf: np.ndarray,
        params_list: list[dict],
        scaler: FieldScaler,
    ):
        self.raw_x = raw_x
        self.raw_mask = raw_mask
        self.raw_sdf = raw_sdf
        self.params_list = params_list
        self.scaler = scaler

    def __len__(self):
        return self.raw_x.shape[0]

    def __getitem__(self, idx: int):
        x = self.raw_x[idx]                     # (T,C,H,W)
        x_scaled = self.scaler.forward_np(x)    # (T,C,H,W)
        x0 = torch.from_numpy(x_scaled).permute(1, 0, 2, 3).float()  # (C,T,H,W)

        cond = build_cond_from_params_ns(
            self.params_list[idx],
            mask=self.raw_mask[idx],
            sdf=self.raw_sdf[idx],
        )
        return x0, cond


def ns_vae_dataloader(
    *,
    raw_x: np.ndarray,
    batch_size: int,
    num_workers: int,
    scaler: FieldScaler,
    shuffle: bool = True,
    drop_last: bool = True,
):
    ds = NSVAEDataset(raw_x=raw_x, scaler=scaler)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )
    return ds, dl


def ns_ldm_dataloader(
    *,
    raw_x: np.ndarray,
    raw_mask: np.ndarray,
    raw_sdf: np.ndarray,
    params_list: list[dict],
    batch_size: int,
    num_workers: int,
    scaler: FieldScaler,
    shuffle: bool = True,
    drop_last: bool = True,
):
    ds = NSLDMDataset(raw_x=raw_x, raw_mask=raw_mask, raw_sdf=raw_sdf, params_list=params_list, scaler=scaler)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
        collate_fn=collate_fn_ns_ldm,
    )
    return ds, dl


# ----------------------------
# Multiprocess generation
# ----------------------------

@dataclass(frozen=True)
class _GenJob:
    start: int
    count: int
    seed: int


def _env_int(name: str) -> Optional[int]:
    v = os.environ.get(name, None)
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _resolve_default_mp_workers(mp_workers: Optional[int], n_jobs: int) -> int:
    if mp_workers is not None:
        return max(1, min(int(mp_workers), n_jobs))

    slurm_cpus = _env_int("SLURM_CPUS_PER_TASK")
    cpu_total = int(os.cpu_count() or 1)
    if slurm_cpus is not None and slurm_cpus > 0:
        # Reserve one CPU for the parent process / I/O
        return max(1, min(slurm_cpus - 1, n_jobs))

    return max(1, min(cpu_total - 1, n_jobs))


def _resolve_mp_start_method(mp_start_method: str) -> str:
    m = str(mp_start_method or "auto").lower()
    if m != "auto":
        return m
    # On Linux HPC, forkserver avoids many spawn-import overhead issues
    # while remaining safer than raw fork for complex runtimes.
    if os.name == "posix":
        return "forkserver"
    return "spawn"


def _configure_thread_limits(thread_limit: Optional[int]) -> None:
    if thread_limit is None:
        return
    n = max(1, int(thread_limit))
    for env_name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(env_name, str(n))

    try:
        torch.set_num_threads(n)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def _worker_init(thread_limit: Optional[int]) -> None:
    _configure_thread_limits(thread_limit)

def _worker_generate_chunk(args):
    start = int(args["start"])
    count = int(args["count"])
    seed = int(args["seed"])
    H = int(args["H"])
    W = int(args["W"])
    T = int(args["T"])
    field_kind = str(args.get("field_kind", "uvp_obs")).lower()
    face_pack_pad_to_hw = args.get("face_pack_pad_to_hw", None)
    face_pack_pad_multiple = args.get("face_pack_pad_multiple", None)
    direct_write = bool(args.get("direct_write", False))
    x_path = args.get("x_path", None)
    mask_path = args.get("mask_path", None)
    sdf_path = args.get("sdf_path", None)
    p_path = args.get("p_path", None)

    p_obs = None

    if field_kind == "uvp_obs":
        _force_true, mask, sdf, params_list, uvp_obs = generate_ns_dataset_chunk(
            B=count,
            nx=W,
            ny=H,
            T_expected=T,
            seed=seed,
            store_uvp=True,
            progress=False,  # IMPORTANT: no tqdm in workers
        )

        if uvp_obs is None:
            raise RuntimeError("UVP observations are required from generator, got None")
        uvp_obs = np.asarray(uvp_obs, dtype=np.float32)
        expected_obs_shape = (count, T + 1, 3, H, W)
        if uvp_obs.shape != expected_obs_shape:
            raise ValueError(
                f"uvp_obs shape mismatch in worker: expected {expected_obs_shape}, got {uvp_obs.shape}"
            )
        # Policy: include initial and post-step observations in generator output (T+1),
        # but train VAE/LDM on coarse intervals only using the first T frames.
        learned_x = uvp_obs[:, :-1].astype(np.float32)

    elif field_kind == "uv_faces":
        payload = generate_ns_dataset_chunk(
            B=count,
            nx=W,
            ny=H,
            T_expected=T,
            seed=seed,
            store_uvp=True,
            store_uv_faces=True,
            return_payload=True,
            progress=False,  # IMPORTANT: no tqdm in workers
        )
        mask = np.asarray(payload["mask"], dtype=np.uint8)
        sdf = np.asarray(payload["sdf"], dtype=np.float32)
        params_list = payload["params_list"]
        uvp_obs = payload.get("uvp_obs", None)
        u_faces_obs = payload.get("u_faces_obs", None)
        v_faces_obs = payload.get("v_faces_obs", None)

        if uvp_obs is None:
            raise RuntimeError("Expected uvp_obs in face-mode payload, got None")
        if u_faces_obs is None:
            raise RuntimeError("Expected u_faces_obs in face-mode payload, got None")
        if v_faces_obs is None:
            raise RuntimeError("Expected v_faces_obs in face-mode payload, got None")

        uvp_obs = np.asarray(uvp_obs, dtype=np.float32)
        u_faces_obs = np.asarray(u_faces_obs, dtype=np.float32)
        v_faces_obs = np.asarray(v_faces_obs, dtype=np.float32)

        expected_uvp_shape = (count, T + 1, 3, H, W)
        if uvp_obs.shape != expected_uvp_shape:
            raise ValueError(
                f"uvp_obs shape mismatch in worker: expected {expected_uvp_shape}, got {uvp_obs.shape}"
            )

        expected_u_shape = (count, T + 1, H, W + 1)
        expected_v_shape = (count, T + 1, H + 1, W)
        if u_faces_obs.shape != expected_u_shape:
            raise ValueError(
                f"u_faces_obs shape mismatch in worker: expected {expected_u_shape}, got {u_faces_obs.shape}"
            )
        if v_faces_obs.shape != expected_v_shape:
            raise ValueError(
                f"v_faces_obs shape mismatch in worker: expected {expected_v_shape}, got {v_faces_obs.shape}"
            )

        u_faces_t = u_faces_obs[:, :-1]
        v_faces_t = v_faces_obs[:, :-1]
        p_obs = uvp_obs[:, :-1, 2].astype(np.float32)
        packed_list = []
        for i in range(count):
            packed_i, _pack_meta = pack_uv_faces_to_canvas(
                u_faces_t[i],
                v_faces_t[i],
                pad_to_hw=face_pack_pad_to_hw,
                pad_multiple=face_pack_pad_multiple,
            )
            packed_list.append(packed_i)
        learned_x = np.stack(packed_list, axis=0).astype(np.float32)
    
    elif field_kind == "uv_faces_p":
        payload = generate_ns_dataset_chunk(
            B=count,
            nx=W,
            ny=H,
            T_expected=T,
            seed=seed,
            store_uvp=True,
            store_uv_faces=True,
            return_payload=True,
            progress=False,
            max_tries_factor=50,
        )

        mask = np.asarray(payload["mask"], dtype=np.uint8)
        sdf = np.asarray(payload["sdf"], dtype=np.float32)
        params_list = payload["params_list"]

        u_faces_obs = payload.get("u_faces_obs", None)
        v_faces_obs = payload.get("v_faces_obs", None)
        p_obs = payload.get("p_obs", None)

        if u_faces_obs is None:
            raise RuntimeError("Expected u_faces_obs in uv_faces_p payload, got None")
        if v_faces_obs is None:
            raise RuntimeError("Expected v_faces_obs in uv_faces_p payload, got None")
        if p_obs is None:
            raise RuntimeError("Expected p_obs in uv_faces_p payload, got None")

        u_faces_obs = np.asarray(u_faces_obs, dtype=np.float32)   # (B,T+1,H,W+1)
        v_faces_obs = np.asarray(v_faces_obs, dtype=np.float32)   # (B,T+1,H+1,W)
        p_obs = np.asarray(p_obs, dtype=np.float32)               # (B,T+1,H,W)

        expected_u_shape = (count, T + 1, H, W + 1)
        expected_v_shape = (count, T + 1, H + 1, W)
        expected_p_shape = (count, T + 1, H, W)

        if u_faces_obs.shape != expected_u_shape:
            raise ValueError(
                f"u_faces_obs shape mismatch in worker: expected {expected_u_shape}, got {u_faces_obs.shape}"
            )
        if v_faces_obs.shape != expected_v_shape:
            raise ValueError(
                f"v_faces_obs shape mismatch in worker: expected {expected_v_shape}, got {v_faces_obs.shape}"
            )
        if p_obs.shape != expected_p_shape:
            raise ValueError(
                f"p_obs shape mismatch in worker: expected {expected_p_shape}, got {p_obs.shape}"
            )

        # Keep exactly T learned frames, same policy as other branches
        u_faces_t = u_faces_obs[:, :-1]   # (B,T,H,W+1)
        v_faces_t = v_faces_obs[:, :-1]   # (B,T,H+1,W)
        p_obs = p_obs[:, :-1]             # (B,T,H,W)

        fluid_mask = ~mask[:, 0].astype(bool)   # (B,H,W)

        p_centered = p_obs.copy()
        for i in range(count):
            fm = fluid_mask[i]
            for t_idx in range(p_centered.shape[1]):
                vals = p_centered[i, t_idx][fm]
                if vals.size > 0:
                    p_centered[i, t_idx][fm] -= vals.mean()
                p_centered[i, t_idx][~fm] = 0.0

        p_obs = p_centered   # <- important

        packed_list = []
        for i in range(count):
            packed_i = pack_uv_faces_and_pressure(
                u_faces_t[i],
                v_faces_t[i],
                p_obs[i],
                pad_to_hw=face_pack_pad_to_hw,
                pad_multiple=face_pack_pad_multiple,
                dtype=np.float32,
            )
            packed_list.append(packed_i)

        learned_x = np.stack(packed_list, axis=0).astype(np.float32)

    if direct_write:
        if x_path is None or mask_path is None or sdf_path is None:
            raise ValueError("direct_write=True requires x_path/mask_path/sdf_path")
        if field_kind in {"uv_faces", "uv_faces_p"} and p_path is None:
            raise ValueError(f"direct_write=True with field_kind='{field_kind}' requires p_path")
        x_mm = np.lib.format.open_memmap(x_path, mode="r+")
        mask_mm = np.lib.format.open_memmap(mask_path, mode="r+")
        sdf_mm = np.lib.format.open_memmap(sdf_path, mode="r+")

        n = int(learned_x.shape[0])
        x_mm[start: start + n] = learned_x
        mask_mm[start: start + n] = mask
        sdf_mm[start: start + n] = sdf
        if field_kind in {"uv_faces", "uv_faces_p"}:
            p_mm = np.lib.format.open_memmap(p_path, mode="r+")
            p_mm[start: start + n] = p_obs
            p_mm.flush()

        x_mm.flush()
        mask_mm.flush()
        sdf_mm.flush()
        return start, n, params_list

    return start, learned_x, mask, sdf, params_list, p_obs

def _resolve_field_metadata(
    *,
    field_kind: str,
    B: int,
    T: int,
    H: int,
    W: int,
    face_pack_pad_to_hw: tuple[int, int] | None,
    face_pack_pad_multiple: int | None,
) -> dict:
    fk = str(field_kind).lower()
    native_hw = [int(H), int(W)]

    if fk == "uvp_obs":
        C = 3
        channel_names = ["u", "v", "p"]
        canvas_hw = [int(H), int(W)]
    elif fk == "uv_faces":
        C = 2
        channel_names = ["u_face", "v_face"]
        Hp, Wp = resolve_face_canvas_hw(
            H,
            W,
            pad_to_hw=face_pack_pad_to_hw,
            pad_multiple=face_pack_pad_multiple,
        )
        canvas_hw = [int(Hp), int(Wp)]
    elif fk == "uv_faces_p":
        C = 3
        channel_names = ["u_face", "v_face", "p_center"]
        Hp, Wp = resolve_face_canvas_hw(
            H,
            W,
            pad_to_hw=face_pack_pad_to_hw,
            pad_multiple=face_pack_pad_multiple,
        )
        canvas_hw = [int(Hp), int(Wp)]
    else:
        raise ValueError(
            f"Unknown field_kind='{field_kind}', expected 'uvp_obs', 'uv_faces', or 'uv_faces_p'"
        )

    return {
        "field_kind": fk,
        "C": int(C),
        "channel_names": channel_names,
        "native_hw": native_hw,
        "canvas_hw": canvas_hw,
        "raw_x_shape": [int(B), int(T), int(C), int(canvas_hw[0]), int(canvas_hw[1])],
    }

def _validate_cached_arrays(
    *,
    raw_x: np.ndarray,
    raw_mask: np.ndarray,
    raw_sdf: np.ndarray,
    params_list: list[dict],
    meta: dict,
    requested_meta: dict,
    raw_p: np.ndarray | None = None,
    requested_face_pack_pad_to_hw: tuple[int, int] | None,
    requested_face_pack_pad_multiple: int | None,
) -> None:
    if not meta:
        raise ValueError("Cache metadata missing in meta.json; cannot validate cached dataset")

    req_fk = requested_meta["field_kind"]
    meta_fk = str(meta.get("field_kind", "")).lower()
    if meta_fk != req_fk:
        raise ValueError(f"Cached field_kind mismatch: expected '{req_fk}', cache has '{meta_fk}'")

    meta_raw_x_shape = meta.get("raw_x_shape", None)
    if meta_raw_x_shape is None:
        raise ValueError("Cached metadata missing 'raw_x_shape'")

    try:
        meta_raw_x_shape_t = tuple(int(v) for v in meta_raw_x_shape)
    except Exception as e:
        raise ValueError(f"Invalid cached raw_x_shape={meta_raw_x_shape}: {e}") from e

    if meta_raw_x_shape_t != tuple(raw_x.shape):
        raise ValueError(
            f"Cached raw_x shape does not match metadata: raw_x={tuple(raw_x.shape)} vs meta.raw_x_shape={meta_raw_x_shape_t}"
        )

    req_shape = tuple(requested_meta["raw_x_shape"])
    if tuple(raw_x.shape) != req_shape:
        raise ValueError(
            f"Cached raw_x shape mismatch for request: expected {req_shape}, got {tuple(raw_x.shape)}"
        )

    meta_channels = int(meta_raw_x_shape_t[2])
    req_channels = int(requested_meta["C"])
    if meta_channels != req_channels:
        raise ValueError(
            f"Cached channel count mismatch: expected {req_channels}, cache metadata has {meta_channels}"
        )

    meta_native_hw = meta.get("native_hw", None)
    if meta_native_hw is None:
        raise ValueError("Cached metadata missing 'native_hw'")
    meta_native_hw_t = tuple(int(v) for v in meta_native_hw)
    req_native_hw_t = tuple(int(v) for v in requested_meta["native_hw"])
    if meta_native_hw_t != req_native_hw_t:
        raise ValueError(
            f"Cached native_hw mismatch: expected {req_native_hw_t}, cache has {meta_native_hw_t}"
        )

    meta_canvas_hw = meta.get("canvas_hw", None)
    if meta_canvas_hw is None:
        raise ValueError("Cached metadata missing 'canvas_hw'")
    meta_canvas_hw_t = tuple(int(v) for v in meta_canvas_hw)
    req_canvas_hw_t = tuple(int(v) for v in requested_meta["canvas_hw"])
    if meta_canvas_hw_t != req_canvas_hw_t:
        raise ValueError(
            f"Cached canvas_hw mismatch: expected {req_canvas_hw_t}, cache has {meta_canvas_hw_t}"
        )

    if tuple(raw_x.shape[-2:]) != req_canvas_hw_t:
        raise ValueError(
            f"Cached raw_x canvas mismatch: expected {req_canvas_hw_t}, got {tuple(raw_x.shape[-2:])}"
        )

    meta_channel_names = meta.get("channel_names", None)
    if not isinstance(meta_channel_names, list):
        raise ValueError("Cached metadata missing valid 'channel_names' list")
    if len(meta_channel_names) != req_channels:
        raise ValueError(
            f"Cached channel_names length mismatch: expected {req_channels}, got {len(meta_channel_names)}"
        )

    meta_pad_to_hw = meta.get("face_pack_pad_to_hw", None)
    req_pad_to_hw = (
        [int(requested_face_pack_pad_to_hw[0]), int(requested_face_pack_pad_to_hw[1])]
        if requested_face_pack_pad_to_hw is not None else None
    )
    if meta_pad_to_hw != req_pad_to_hw:
        raise ValueError(
            f"Cached face_pack_pad_to_hw mismatch: expected {req_pad_to_hw}, cache has {meta_pad_to_hw}"
        )

    meta_pad_multiple = meta.get("face_pack_pad_multiple", None)
    req_pad_multiple = int(requested_face_pack_pad_multiple) if requested_face_pack_pad_multiple is not None else None
    if meta_pad_multiple != req_pad_multiple:
        raise ValueError(
            f"Cached face_pack_pad_multiple mismatch: expected {req_pad_multiple}, cache has {meta_pad_multiple}"
        )

    B = int(requested_meta["raw_x_shape"][0])
    H = int(requested_meta["native_hw"][0])
    W = int(requested_meta["native_hw"][1])
    if tuple(raw_mask.shape) != (B, 1, H, W):
        raise ValueError(f"Cached raw_mask shape mismatch: expected {(B, 1, H, W)}, got {tuple(raw_mask.shape)}")
    if tuple(raw_sdf.shape) != (B, 1, H, W):
        raise ValueError(f"Cached raw_sdf shape mismatch: expected {(B, 1, H, W)}, got {tuple(raw_sdf.shape)}")
    if len(params_list) != B:
        raise ValueError(f"Cached params_list length mismatch: expected {B}, got {len(params_list)}")

    if req_fk in {"uv_faces", "uv_faces_p"}:
        has_p_obs = bool(meta.get("has_p_obs", False))
        if not has_p_obs:
            raise ValueError(f"Cached metadata indicates missing p_obs for {req_fk} cache")

        p_obs_shape = meta.get("p_obs_shape", None)
        expected_p_shape = (B, requested_meta["raw_x_shape"][1], H, W)

        if p_obs_shape is None:
            raise ValueError(f"Cached metadata missing 'p_obs_shape' for {req_fk} cache")

        if tuple(int(v) for v in p_obs_shape) != expected_p_shape:
            raise ValueError(
                f"Cached p_obs shape mismatch in metadata: expected {expected_p_shape}, "
                f"got {tuple(int(v) for v in p_obs_shape)}"
            )

        if raw_p is None:
            raise ValueError(f"Cached p_obs array missing for {req_fk} cache")

        if tuple(raw_p.shape) != expected_p_shape:
            raise ValueError(f"Cached p_obs shape mismatch: expected {expected_p_shape}, got {tuple(raw_p.shape)}")

def load_or_generate_ns_data(
    *,
    data_root: str = "data/ns2d",
    B: int,
    T: int,
    H: int,
    W: int,
    cache_name: str = "ns_uvp_obs_v1",
    field_kind: str = "uvp_obs",
    face_pack_pad_to_hw: tuple[int, int] | None = None,
    face_pack_pad_multiple: int | None = None,
    generation_chunk_size: int = 8,
    seed: int = 0,
    # multiprocessing knobs
    use_multiprocessing: bool = True,
    mp_workers: Optional[int] = None,
    mp_start_method: str = "auto",   # auto->forkserver(posix) else spawn
    mp_future_timeout_s: float = 120.0,
    mp_direct_write: bool = True,
    mp_worker_thread_limit: Optional[int] = 1,
    mp_fallback_to_sequential: bool = True,
    return_pressure: bool = False,
):
    """
        Cache format:
            UVP mode raw_x.npy:      (B,T,3,H,W) float32 [u,v,p]
            UV faces mode raw_x.npy: (B,T,2,Hp,Wp) float32 [u_face,v_face]
      raw_mask.npy: (B,1,H,W)   uint8
      raw_sdf.npy:  (B,1,H,W)   float32
      params_list.pkl
      meta.json

    Returns:
            Default (backward-compatible): raw_x, raw_mask, raw_sdf, params_list
            If return_pressure=True: raw_x, raw_mask, raw_sdf, params_list, raw_p
                - raw_p is (B,T,H,W) float32 for field_kind='uv_faces'
                - raw_p is None for field_kind='uvp_obs'
    """

    data_dir = os.path.join(data_root, f"{cache_name}_{H}x{W}_T{T}_B{B}")
    os.makedirs(data_dir, exist_ok=True)

    x_path = os.path.join(data_dir, "raw_x.npy")
    mask_path = os.path.join(data_dir, "raw_mask.npy")
    sdf_path = os.path.join(data_dir, "raw_sdf.npy")
    p_path = os.path.join(data_dir, "p_obs.npy")
    params_path = os.path.join(data_dir, "params_list.pkl")
    meta_path = os.path.join(data_dir, "meta.json")

    requested_meta = _resolve_field_metadata(
        field_kind=field_kind,
        B=B,
        T=T,
        H=H,
        W=W,
        face_pack_pad_to_hw=face_pack_pad_to_hw,
        face_pack_pad_multiple=face_pack_pad_multiple,
    )
    expected_shape = tuple(requested_meta["raw_x_shape"])
    C = int(requested_meta["C"])

    # fast path
    p_required = requested_meta["field_kind"] in {"uv_faces", "uv_faces_p"}
    has_cache = (
        os.path.exists(x_path)
        and os.path.exists(mask_path)
        and os.path.exists(sdf_path)
        and os.path.exists(params_path)
        and ((not p_required) or os.path.exists(p_path))
    )
    if has_cache:
        raw_x = np.load(x_path, mmap_mode="r")
        raw_mask = np.load(mask_path, mmap_mode="r")
        raw_sdf = np.load(sdf_path, mmap_mode="r")
        raw_p = np.load(p_path, mmap_mode="r") if p_required else None
        with open(params_path, "rb") as f:
            params_list = pickle.load(f)

        meta = {}
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

        _validate_cached_arrays(
            raw_x=raw_x,
            raw_mask=raw_mask,
            raw_sdf=raw_sdf,
            params_list=params_list,
            meta=meta,
            requested_meta=requested_meta,
            raw_p=raw_p,
            requested_face_pack_pad_to_hw=face_pack_pad_to_hw,
            requested_face_pack_pad_multiple=face_pack_pad_multiple,
        )

        if return_pressure:
            return raw_x, raw_mask, raw_sdf, params_list, raw_p
        return raw_x, raw_mask, raw_sdf, params_list

    # allocate memmaps
    raw_x_mm = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.float32, shape=expected_shape)
    raw_mask_mm = np.lib.format.open_memmap(mask_path, mode="w+", dtype=np.uint8, shape=(B, 1, H, W))
    raw_sdf_mm = np.lib.format.open_memmap(sdf_path, mode="w+", dtype=np.float32, shape=(B, 1, H, W))
    raw_p_mm = (
        np.lib.format.open_memmap(p_path, mode="w+", dtype=np.float32, shape=(B, T, H, W))
        if requested_meta["field_kind"] in {"uv_faces", "uv_faces_p"} else None
    )

    chunk = max(1, int(generation_chunk_size))

    jobs: list[_GenJob] = []
    filled = 0
    while filled < B:
        n = min(chunk, B - filled)
        # IMPORTANT: different seeds per chunk; start index is enough as offset
        jobs.append(_GenJob(start=filled, count=n, seed=seed + filled))
        filled += n

    params_list_all: list[dict] = [None] * B  # will fill in-place

    def _run_jobs_sequential() -> None:
        filled_local = 0
        for jb in jobs:
            start, F, mask, sdf, params_chunk, p_obs = _worker_generate_chunk(
                {
                    "start": jb.start,
                    "count": jb.count,
                    "seed": jb.seed,
                    "H": H,
                    "W": W,
                    "T": T,
                    "field_kind": requested_meta["field_kind"],
                    "face_pack_pad_to_hw": face_pack_pad_to_hw,
                    "face_pack_pad_multiple": face_pack_pad_multiple,
                    "direct_write": False,
                }
            )

            n = int(F.shape[0])
            raw_x_mm[start: start + n] = F
            raw_mask_mm[start: start + n] = mask
            raw_sdf_mm[start: start + n] = sdf
            if raw_p_mm is not None:
                raw_p_mm[start: start + n] = p_obs
            params_list_all[start: start + n] = params_chunk

            raw_x_mm.flush()
            raw_mask_mm.flush()
            raw_sdf_mm.flush()
            if raw_p_mm is not None:
                raw_p_mm.flush()

            filled_local += n
            print(f"[ns_gen] filled {filled_local}/{B} (sequential)", flush=True)

    # generation
    if use_multiprocessing and len(jobs) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

        start_method = _resolve_mp_start_method(mp_start_method)
        try:
            mp_ctx = mp.get_context(start_method)
        except ValueError:
            print(f"[ns_gen] unknown start method '{start_method}', falling back to spawn", flush=True)
            mp_ctx = mp.get_context("spawn")
            start_method = "spawn"

        max_workers = _resolve_default_mp_workers(mp_workers, n_jobs=len(jobs))
        _configure_thread_limits(mp_worker_thread_limit)

        print(
            f"[ns_gen] launch mp workers={max_workers} jobs={len(jobs)} chunk={chunk} "
            f"start_method={start_method} direct_write={mp_direct_write} timeout={mp_future_timeout_s}s",
            flush=True,
        )

        try:
            future_to_job = {}
            with ProcessPoolExecutor(
                max_workers=max_workers,
                mp_context=mp_ctx,
                initializer=_worker_init,
                initargs=(mp_worker_thread_limit,),
            ) as ex:
                for jb in jobs:
                    args = {
                        "start": jb.start,
                        "count": jb.count,
                        "seed": jb.seed,
                        "H": H,
                        "W": W,
                        "T": T,
                        "field_kind": requested_meta["field_kind"],
                        "face_pack_pad_to_hw": face_pack_pad_to_hw,
                        "face_pack_pad_multiple": face_pack_pad_multiple,
                        "direct_write": mp_direct_write,
                        "x_path": x_path,
                        "mask_path": mask_path,
                        "sdf_path": sdf_path,
                        "p_path": p_path,
                    }
                    fut = ex.submit(_worker_generate_chunk, args)
                    future_to_job[fut] = jb

                pending = set(future_to_job.keys())
                completed_chunks = 0
                filled_samples = 0
                last_progress_time = time.time()

                while pending:
                    done, pending = wait(
                        pending,
                        timeout=max(1.0, float(mp_future_timeout_s)),
                        return_when=FIRST_COMPLETED,
                    )

                    if not done:
                        idle = time.time() - last_progress_time
                        print(
                            f"[ns_gen] waiting... filled={filled_samples}/{B} "
                            f"chunks={completed_chunks}/{len(jobs)} pending={len(pending)} "
                            f"idle={idle:.1f}s",
                            flush=True,
                        )
                        continue

                    for fut in done:
                        jb = future_to_job[fut]
                        try:
                            result = fut.result()
                        except Exception as e:
                            for p in pending:
                                p.cancel()
                            tb = traceback.format_exc()
                            raise RuntimeError(
                                f"NS generation worker failed for chunk start={jb.start} count={jb.count}: {e}\n{tb}"
                            ) from e

                        if mp_direct_write:
                            start, n, params_chunk = result
                        else:
                            start, F, mask, sdf, params_chunk, p_obs = result
                            n = int(F.shape[0])
                            raw_x_mm[start: start + n] = F
                            raw_mask_mm[start: start + n] = mask
                            raw_sdf_mm[start: start + n] = sdf
                            if raw_p_mm is not None:
                                raw_p_mm[start: start + n] = p_obs
                            raw_x_mm.flush()
                            raw_mask_mm.flush()
                            raw_sdf_mm.flush()
                            if raw_p_mm is not None:
                                raw_p_mm.flush()

                        params_list_all[start: start + n] = params_chunk

                        completed_chunks += 1
                        filled_samples += n
                        last_progress_time = time.time()
                        print(
                            f"[ns_gen] filled {filled_samples}/{B} "
                            f"(chunks {completed_chunks}/{len(jobs)}; last start={start} size={n})",
                            flush=True,
                        )

        except Exception as e:
            if not mp_fallback_to_sequential:
                raise
            print(f"[ns_gen] multiprocessing failed ({type(e).__name__}: {e}); falling back to sequential", flush=True)
            _run_jobs_sequential()

    else:
        _run_jobs_sequential()

    # save params/meta
    with open(params_path, "wb") as f:
        pickle.dump(params_list_all, f)

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "B": B,
                "T": T,
                "H": H,
                "W": W,
                "C": C,
                "cache_name": cache_name,
                "field_kind": requested_meta["field_kind"],
                "channel_names": requested_meta["channel_names"],
                "raw_x_shape": requested_meta["raw_x_shape"],
                "native_hw": requested_meta["native_hw"],
                "canvas_hw": requested_meta["canvas_hw"],
                "face_pack_pad_to_hw": (
                    [int(face_pack_pad_to_hw[0]), int(face_pack_pad_to_hw[1])]
                    if face_pack_pad_to_hw is not None else None
                ),
                "face_pack_pad_multiple": int(face_pack_pad_multiple) if face_pack_pad_multiple is not None else None,
                "uvp_crop_policy": "uvp_obs[:, :-1]",
                "has_p_obs": bool(requested_meta["field_kind"] in {"uv_faces", "uv_faces_p"}),
                "p_obs_shape": [int(B), int(T), int(H), int(W)] if requested_meta["field_kind"] in {"uv_faces", "uv_faces_p"} else None,
            },
            f,
            indent=2
        )

    raw_x = np.load(x_path, mmap_mode="r")
    raw_mask = np.load(mask_path, mmap_mode="r")
    raw_sdf = np.load(sdf_path, mmap_mode="r")
    raw_p = np.load(p_path, mmap_mode="r") if requested_meta["field_kind"] in {"uv_faces", "uv_faces_p"} else None
    if return_pressure:
        return raw_x, raw_mask, raw_sdf, params_list_all, raw_p
    return raw_x, raw_mask, raw_sdf, params_list_all