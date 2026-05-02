from __future__ import annotations

import os
import pickle
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src_gravity.equations.gravity_newton.params import generate_new_gravity_newton_data


CACHE_VERSION = "v6_anchoronly16_blob8_wide"

TRAJ_ANCHOR_COUNT = 2
TRAJ_INCLUDE_T0 = True

# Each anchor is rendered as a square binary mask.
ANCHOR_STAMP_SIZE_PIX = 16


def _norm01(x: float, lo: float, hi: float, eps: float = 1e-12) -> float:
    return float((float(x) - float(lo)) / (float(hi) - float(lo) + eps))


def _compute_phi_norm_stats(phi_seq: np.ndarray, eps: float = 1e-6) -> tuple[float, float]:
    x = np.asarray(phi_seq, dtype=np.float32)
    mu = float(x.mean())
    std = max(float(x.std()), float(eps))
    return mu, std


def compute_global_phi_stats(
    raw_maps: np.ndarray,
    *,
    indices: Optional[Sequence[int]] = None,
    eps: float = 1e-6,
) -> tuple[float, float]:
    if raw_maps.ndim != 5 or raw_maps.shape[2] != 1:
        raise ValueError(f"raw_maps must be (B,T,1,H,W), got {tuple(raw_maps.shape)}")

    if indices is None:
        indices = range(raw_maps.shape[0])

    tot_sum = 0.0
    tot_sumsq = 0.0
    tot_n = 0

    for idx in indices:
        x = np.asarray(raw_maps[int(idx)], dtype=np.float64)
        tot_sum += float(x.sum())
        tot_sumsq += float((x * x).sum())
        tot_n += int(x.size)

    if tot_n == 0:
        raise RuntimeError("No elements found while computing global phi stats")

    mu = tot_sum / float(tot_n)
    var = max(tot_sumsq / float(tot_n) - mu * mu, float(eps) ** 2)
    std = float(np.sqrt(var))
    return float(mu), float(std)


def compute_or_load_global_phi_stats(
    *,
    raw_maps: np.ndarray,
    train_indices: Sequence[int],
    save_path: Optional[str] = None,
    eps: float = 1e-6,
) -> dict:
    if save_path is not None and os.path.exists(save_path):
        z = np.load(save_path)
        return {
            "mode": str(z["mode"].item() if hasattr(z["mode"], "item") else z["mode"]),
            "mu": float(z["mu"]),
            "std": float(z["std"]),
        }

    mu, std = compute_global_phi_stats(
        raw_maps,
        indices=train_indices,
        eps=eps,
    )
    out = {
        "mode": "global_fixed",
        "mu": float(mu),
        "std": float(std),
    }

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savez(
            save_path,
            mode=np.array(out["mode"]),
            mu=np.array(out["mu"], dtype=np.float64),
            std=np.array(out["std"], dtype=np.float64),
        )

    return out


def _resolve_phi_norm_stats(
    phi_seq_raw: np.ndarray,
    *,
    normalize_mode: str,
    phi_norm_eps: float = 1e-6,
    global_phi_mu: Optional[float] = None,
    global_phi_std: Optional[float] = None,
) -> tuple[float, float]:
    mode = str(normalize_mode).lower()

    if mode == "none":
        return 0.0, 1.0

    if mode == "cond_global":
        return _compute_phi_norm_stats(phi_seq_raw, eps=phi_norm_eps)

    if mode == "global_fixed":
        if global_phi_mu is None or global_phi_std is None:
            raise ValueError("global_fixed normalization requires global_phi_mu and global_phi_std")
        return float(global_phi_mu), max(float(global_phi_std), float(phi_norm_eps))

    raise ValueError(f"Unknown normalize_mode='{normalize_mode}'")


def _apply_phi_normalization(
    phi_seq: np.ndarray,
    *,
    normalize_mode: str,
    mu: float,
    std: float,
) -> np.ndarray:
    x = np.asarray(phi_seq, dtype=np.float32)
    mode = str(normalize_mode).lower()

    if mode == "none":
        return x.astype(np.float32, copy=False)

    if mode in {"cond_global", "global_fixed"}:
        return ((x - float(mu)) / float(std)).astype(np.float32)

    raise ValueError(f"Unknown normalize_mode='{normalize_mode}'")


def _make_traj_anchor_indices(
    T: int,
    n: int = TRAJ_ANCHOR_COUNT,
    include_t0: bool = TRAJ_INCLUDE_T0,
) -> np.ndarray:
    start = 0 if include_t0 else 1
    if T <= start:
        raise ValueError(f"T must be > {start}, got T={T}")
    if n <= 0:
        raise ValueError(f"n must be > 0, got n={n}")

    idx = np.rint(np.linspace(start, T - 1, num=int(n))).astype(np.int64)
    idx = np.clip(idx, start, T - 1)
    idx = np.maximum.accumulate(idx)
    return idx


def _make_vec_from_params(params: dict) -> torch.Tensor:
    """
    Global 5D vector conditioning:
      [
        mass_norm,
        softening_norm,
        dt_norm,
        vx_norm,
        vy_norm,
      ]
    """
    mass = float(params["mass"])
    mass_lo, mass_hi = params.get("mass_range", (20.0, 80.0))

    softening = float(params.get("softening", 1.0))
    soft_lo, soft_hi = params.get("softening_range", (3.5, 7.0))

    dt_saved = float(params.get("dt_saved", 1.0))
    dt_lo, dt_hi = params.get("dt_saved_range", (0.9, 1.1))

    init_vel = np.asarray(params["init_vel"], dtype=np.float32).reshape(2)
    speed_lo, speed_hi = params.get("speed_range", (0.0, 1.0))
    vmax = max(abs(float(speed_lo)), abs(float(speed_hi)), 1e-6)

    vx = float(init_vel[0])
    vy = float(init_vel[1])

    vec = [
        _norm01(mass, float(mass_lo), float(mass_hi)),
        _norm01(softening, float(soft_lo), float(soft_hi)),
        _norm01(dt_saved, float(dt_lo), float(dt_hi)),
        _norm01(vx, -vmax, +vmax),
        _norm01(vy, -vmax, +vmax),
    ]
    return torch.tensor(vec, dtype=torch.float32)


def _render_square_anchor_mask(
    *,
    H: int,
    W: int,
    dx: float,
    position_xy: np.ndarray,
    stamp_size_pix: int = ANCHOR_STAMP_SIZE_PIX,
) -> np.ndarray:
    pos = np.asarray(position_xy, dtype=np.float32).reshape(2)

    x_pix = int(np.rint(float(pos[0]) / float(dx)))
    y_pix = int(np.rint(float(pos[1]) / float(dx)))

    size = int(stamp_size_pix)
    if size <= 0:
        raise ValueError(f"stamp_size_pix must be > 0, got {size}")

    x0 = x_pix - size // 2
    y0 = y_pix - size // 2
    x1 = x0 + size
    y1 = y0 + size

    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(W, x1)
    y1 = min(H, y1)

    mask = np.zeros((H, W), dtype=np.float32)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = 1.0
    return mask


def _build_condition_maps_static(
    *,
    positions_raw: np.ndarray,
    params: dict,
    H: int,
    W: int,
) -> np.ndarray:
    """
    Static path for old models.
    Output:
      maps: (3,H,W)

    Channels:
      0: occupancy over sampled anchors
      1: time-coded anchor map
      2: decay-coded anchor map
    """
    positions_raw = np.asarray(positions_raw, dtype=np.float32)
    if positions_raw.ndim != 2 or positions_raw.shape[1] != 2:
        raise ValueError(f"positions_raw must be (T,2), got {tuple(positions_raw.shape)}")

    dx = float(params.get("dx", 1.0))
    anchor_idx = _make_traj_anchor_indices(
        T=positions_raw.shape[0],
        n=TRAJ_ANCHOR_COUNT,
        include_t0=TRAJ_INCLUDE_T0,
    )

    occupancy = np.zeros((H, W), dtype=np.float32)
    time_map = np.zeros((H, W), dtype=np.float32)
    decay_map = np.zeros((H, W), dtype=np.float32)

    n = len(anchor_idx)
    alpha = 4.0

    for j, t_idx in enumerate(anchor_idx):
        s = 0.0 if n == 1 else float(j) / float(n - 1)

        mask = _render_square_anchor_mask(
            H=H,
            W=W,
            dx=dx,
            position_xy=positions_raw[int(t_idx)],
            stamp_size_pix=ANCHOR_STAMP_SIZE_PIX,
        )

        occupancy = np.maximum(occupancy, mask)
        time_map = np.maximum(time_map, s * mask)

        decay_val = float(np.exp(-alpha * (1.0 - s)))
        decay_map = np.maximum(decay_map, decay_val * mask)

    maps = np.stack([occupancy, time_map, decay_map], axis=0)
    return np.ascontiguousarray(maps, dtype=np.float32)


def _build_condition_maps_timeaware(
    *,
    positions_raw: np.ndarray,
    params: dict,
    H: int,
    W: int,
) -> np.ndarray:
    """
    Time-aware path for new models.
    Output:
      maps: (1,T,H,W)

    Channel 0:
      per-frame anchor mask at the mass position for that exact timestep.
    """
    positions_raw = np.asarray(positions_raw, dtype=np.float32)
    if positions_raw.ndim != 2 or positions_raw.shape[1] != 2:
        raise ValueError(f"positions_raw must be (T,2), got {tuple(positions_raw.shape)}")

    dx = float(params.get("dx", 1.0))
    T = int(positions_raw.shape[0])

    current = np.zeros((T, H, W), dtype=np.float32)

    for t in range(T):
        mask = _render_square_anchor_mask(
            H=H,
            W=W,
            dx=dx,
            position_xy=positions_raw[t],
            stamp_size_pix=ANCHOR_STAMP_SIZE_PIX,
        )
        current[t] = mask

    maps = current[None, ...]  # (1,T,H,W)
    return np.ascontiguousarray(maps, dtype=np.float32)


def _build_condition_maps(
    *,
    positions_raw: np.ndarray,
    params: dict,
    H: int,
    W: int,
    time_aware_maps: bool = False,
) -> np.ndarray:
    if time_aware_maps:
        return _build_condition_maps_timeaware(
            positions_raw=positions_raw,
            params=params,
            H=H,
            W=W,
        )
    return _build_condition_maps_static(
        positions_raw=positions_raw,
        params=params,
        H=H,
        W=W,
    )


def build_newton_cond_from_sample(
    phi_seq_raw: np.ndarray,
    positions_raw: np.ndarray,
    params: dict,
    H: int,
    W: int,
    *,
    normalize_mode: str = "global_fixed",
    phi_norm_eps: float = 1e-6,
    global_phi_mu: Optional[float] = None,
    global_phi_std: Optional[float] = None,
    time_aware_maps: bool = False,
) -> dict:
    phi_seq_raw = np.asarray(phi_seq_raw, dtype=np.float32)
    positions_raw = np.asarray(positions_raw, dtype=np.float32)

    if phi_seq_raw.ndim != 4 or phi_seq_raw.shape[1] != 1:
        raise ValueError(f"phi_seq_raw must be (T,1,H,W), got {tuple(phi_seq_raw.shape)}")
    if positions_raw.ndim != 2 or positions_raw.shape[1] != 2:
        raise ValueError(f"positions_raw must be (T,2), got {tuple(positions_raw.shape)}")
    if phi_seq_raw.shape[0] != positions_raw.shape[0]:
        raise ValueError(
            f"phi_seq_raw and positions_raw must have same T, got "
            f"{phi_seq_raw.shape[0]} vs {positions_raw.shape[0]}"
        )

    mu, std = _resolve_phi_norm_stats(
        phi_seq_raw,
        normalize_mode=normalize_mode,
        phi_norm_eps=phi_norm_eps,
        global_phi_mu=global_phi_mu,
        global_phi_std=global_phi_std,
    )

    cond_maps = _build_condition_maps(
        positions_raw=positions_raw,
        params=params,
        H=H,
        W=W,
        time_aware_maps=time_aware_maps,
    )

    mass = float(params["mass"])
    init_pos = np.asarray(positions_raw[0], dtype=np.float32)
    final_pos = np.asarray(positions_raw[-1], dtype=np.float32)
    init_vel = np.asarray(params["init_vel"], dtype=np.float32)

    return {
        "maps": torch.from_numpy(cond_maps).float(),
        "vec": _make_vec_from_params(params),
        "mass": torch.tensor(mass, dtype=torch.float32),
        "init_pos": torch.from_numpy(init_pos).float(),
        "final_pos": torch.from_numpy(final_pos).float(),
        "init_vel": torch.from_numpy(init_vel).float(),
        "dt_saved": torch.tensor(float(params["dt_saved"]), dtype=torch.float32),
        "softening": torch.tensor(float(params["softening"]), dtype=torch.float32),
        "phi_norm_mu": torch.tensor(float(mu), dtype=torch.float32),
        "phi_norm_std": torch.tensor(float(std), dtype=torch.float32),
    }


def build_newton_cond_from_params(
    params: dict,
    H: int,
    W: int,
    *,
    normalize_mode: str = "global_fixed",
    phi_norm_eps: float = 1e-6,
    global_phi_mu: Optional[float] = None,
    global_phi_std: Optional[float] = None,
    time_aware_maps: bool = False,
) -> dict:
    if "_positions" not in params:
        raise KeyError("params missing '_positions'; use build_newton_cond_from_sample(...) instead")
    if "_phi0_raw" not in params:
        raise KeyError("params missing '_phi0_raw'; use build_newton_cond_from_sample(...) instead")

    positions_raw = np.asarray(params["_positions"], dtype=np.float32)
    phi0_raw = np.asarray(params["_phi0_raw"], dtype=np.float32)

    if phi0_raw.ndim != 2 or phi0_raw.shape != (H, W):
        raise ValueError(f"_phi0_raw must be ({H},{W}), got {tuple(phi0_raw.shape)}")
    if positions_raw.ndim != 2 or positions_raw.shape[1] != 2:
        raise ValueError(f"_positions must be (T,2), got {tuple(positions_raw.shape)}")

    phi_seq_raw = phi0_raw[None, None, :, :]

    mu, std = _resolve_phi_norm_stats(
        phi_seq_raw,
        normalize_mode=normalize_mode,
        phi_norm_eps=phi_norm_eps,
        global_phi_mu=global_phi_mu,
        global_phi_std=global_phi_std,
    )

    cond_maps = _build_condition_maps(
        positions_raw=positions_raw,
        params=params,
        H=H,
        W=W,
        time_aware_maps=time_aware_maps,
    )

    init_pos = np.asarray(positions_raw[0], dtype=np.float32)
    final_pos = np.asarray(positions_raw[-1], dtype=np.float32)
    init_vel = np.asarray(params["init_vel"], dtype=np.float32)

    return {
        "maps": torch.from_numpy(cond_maps).float(),
        "vec": _make_vec_from_params(params),
        "mass": torch.tensor(float(params["mass"]), dtype=torch.float32),
        "init_pos": torch.from_numpy(init_pos).float(),
        "final_pos": torch.from_numpy(final_pos).float(),
        "init_vel": torch.from_numpy(init_vel).float(),
        "dt_saved": torch.tensor(float(params["dt_saved"]), dtype=torch.float32),
        "softening": torch.tensor(float(params["softening"]), dtype=torch.float32),
        "phi_norm_mu": torch.tensor(float(mu), dtype=torch.float32),
        "phi_norm_std": torch.tensor(float(std), dtype=torch.float32),
    }


class GravityVAEDataset(Dataset):
    def __init__(
        self,
        raw_maps: np.ndarray,
        T: int,
        H: int,
        W: int,
        normalize_mode: str = "global_fixed",
        phi_norm_eps: float = 1e-6,
        global_phi_mu: Optional[float] = None,
        global_phi_std: Optional[float] = None,
    ):
        assert raw_maps.ndim == 5, raw_maps.shape
        assert raw_maps.shape[2] == 1, raw_maps.shape

        self.raw_maps = raw_maps
        self.T, self.H, self.W = int(T), int(H), int(W)
        self.normalize_mode = str(normalize_mode).lower()
        self.phi_norm_eps = float(phi_norm_eps)
        self.global_phi_mu = global_phi_mu
        self.global_phi_std = global_phi_std

    def __len__(self):
        return self.raw_maps.shape[0]

    def __getitem__(self, idx):
        x_raw = np.array(self.raw_maps[idx], dtype=np.float32, copy=True)

        mu, std = _resolve_phi_norm_stats(
            x_raw,
            normalize_mode=self.normalize_mode,
            phi_norm_eps=self.phi_norm_eps,
            global_phi_mu=self.global_phi_mu,
            global_phi_std=self.global_phi_std,
        )

        x_model = _apply_phi_normalization(
            x_raw,
            normalize_mode=self.normalize_mode,
            mu=mu,
            std=std,
        )

        x_model = np.ascontiguousarray(x_model, dtype=np.float32)
        return torch.from_numpy(x_model).permute(1, 0, 2, 3).float()


class GravityLDMDataset(Dataset):
    def __init__(
        self,
        raw_maps: np.ndarray,
        raw_positions: np.ndarray,
        params_list: list,
        T: int,
        H: int,
        W: int,
        normalize_mode: str = "global_fixed",
        phi_norm_eps: float = 1e-6,
        global_phi_mu: Optional[float] = None,
        global_phi_std: Optional[float] = None,
        time_aware_maps: bool = False,
    ):
        assert raw_maps.ndim == 5, raw_maps.shape
        assert raw_maps.shape[2] == 1, raw_maps.shape
        assert raw_positions.ndim == 3, raw_positions.shape
        assert raw_maps.shape[0] == raw_positions.shape[0] == len(params_list)

        self.raw_maps = raw_maps
        self.raw_positions = raw_positions
        self.params_list = params_list
        self.T, self.H, self.W = int(T), int(H), int(W)
        self.normalize_mode = str(normalize_mode).lower()
        self.phi_norm_eps = float(phi_norm_eps)
        self.global_phi_mu = global_phi_mu
        self.global_phi_std = global_phi_std
        self.time_aware_maps = bool(time_aware_maps)

    def __len__(self):
        return len(self.params_list)

    def __getitem__(self, idx):
        x_raw = np.array(self.raw_maps[idx], dtype=np.float32, copy=True)
        positions = np.array(self.raw_positions[idx], dtype=np.float32, copy=True)

        mu, std = _resolve_phi_norm_stats(
            x_raw,
            normalize_mode=self.normalize_mode,
            phi_norm_eps=self.phi_norm_eps,
            global_phi_mu=self.global_phi_mu,
            global_phi_std=self.global_phi_std,
        )

        x_model = _apply_phi_normalization(
            x_raw,
            normalize_mode=self.normalize_mode,
            mu=mu,
            std=std,
        )

        x_model = np.ascontiguousarray(x_model, dtype=np.float32)
        positions = np.ascontiguousarray(positions, dtype=np.float32)

        x0 = torch.from_numpy(x_model).permute(1, 0, 2, 3).float()
        positions_gt = torch.from_numpy(positions).float()

        cond = build_newton_cond_from_sample(
            phi_seq_raw=x_raw,
            positions_raw=positions,
            params=self.params_list[idx],
            H=self.H,
            W=self.W,
            normalize_mode=self.normalize_mode,
            phi_norm_eps=self.phi_norm_eps,
            global_phi_mu=self.global_phi_mu,
            global_phi_std=self.global_phi_std,
            time_aware_maps=self.time_aware_maps,
        )
        return x0, cond, positions_gt


def load_or_generate_gravity_potential(
    H: int,
    W: int,
    T: int,
    B: int,
    data_root: str = "data/gravity_newton",
    include_positions: bool = True,
    seed: int = 0,
    generation_chunk_size: int = 32,
    **gen_kwargs,
):
    data_dir = os.path.join(
        data_root,
        f"single_mass_cache_{CACHE_VERSION}_{H}x{W}_T{T}_B{B}_seed{seed}",
    )
    maps_path = os.path.join(data_dir, "raw_maps.npy")
    pos_path = os.path.join(data_dir, "raw_positions.npy")
    params_path = os.path.join(data_dir, "params_list.pkl")

    have_maps = os.path.exists(maps_path)
    have_pos = os.path.exists(pos_path)
    have_params = os.path.exists(params_path)

    if have_maps and have_params and (have_pos or not include_positions):
        print("Loading cached single-mass gravity data (memmap)...")
        raw_maps = np.load(maps_path, mmap_mode="r")
        with open(params_path, "rb") as f:
            params_list = pickle.load(f)
        if include_positions:
            raw_positions = np.load(pos_path, mmap_mode="r")
            return raw_maps, raw_positions, params_list
        return raw_maps, params_list

    print("Generating single-mass gravity data (chunked to avoid OOM)...")
    os.makedirs(data_dir, exist_ok=True)

    chunk = max(1, int(generation_chunk_size))
    maps_mm = np.lib.format.open_memmap(
        maps_path,
        mode="w+",
        dtype=np.float32,
        shape=(B, T, 1, H, W),
    )

    pos_mm = None
    if include_positions:
        pos_mm = np.lib.format.open_memmap(
            pos_path,
            mode="w+",
            dtype=np.float32,
            shape=(B, T, 2),
        )

    params_list: list[dict] = []
    for start in range(0, B, chunk):
        b_chunk = min(chunk, B - start)
        end = start + b_chunk
        print(f"  chunk {start}:{end} / {B}")

        data_chunk, pos_chunk, params_chunk = generate_new_gravity_newton_data(
            Nx=W,
            Ny=H,
            max_samples=b_chunk,
            time_steps=T,
            return_params=True,
            return_positions=True,
            seed=seed + start,
            **gen_kwargs,
        )

        maps_mm[start:end] = data_chunk.astype(np.float32, copy=False)
        if include_positions and pos_mm is not None:
            pos_mm[start:end] = pos_chunk.astype(np.float32, copy=False)

        params_list.extend(params_chunk)
        del data_chunk, pos_chunk, params_chunk

    maps_mm.flush()
    if pos_mm is not None:
        pos_mm.flush()

    with open(params_path, "wb") as f:
        pickle.dump(params_list, f)

    raw_maps = np.load(maps_path, mmap_mode="r")
    if include_positions:
        raw_positions = np.load(pos_path, mmap_mode="r")
        return raw_maps, raw_positions, params_list
    return raw_maps, params_list


def collate_fn_gravity(batch):
    x0s, conds, positions = zip(*batch)

    x0_b = torch.stack(x0s, dim=0)
    pos_b = torch.stack(positions, dim=0)

    maps_list = [c["maps"] for c in conds]
    cond_maps = None if maps_list[0] is None else torch.stack(maps_list, dim=0)

    cond_b = {
        "maps": cond_maps,
        "vec": torch.stack([c["vec"] for c in conds], dim=0),
        "mass": torch.stack([c["mass"] for c in conds], dim=0),
        "init_pos": torch.stack([c["init_pos"] for c in conds], dim=0),
        "final_pos": torch.stack([c["final_pos"] for c in conds], dim=0),
        "init_vel": torch.stack([c["init_vel"] for c in conds], dim=0),
        "dt_saved": torch.stack([c["dt_saved"] for c in conds], dim=0),
        "softening": torch.stack([c["softening"] for c in conds], dim=0),
        "phi_norm_mu": torch.stack([c["phi_norm_mu"] for c in conds], dim=0),
        "phi_norm_std": torch.stack([c["phi_norm_std"] for c in conds], dim=0),
    }
    return x0_b, cond_b, pos_b


def gravity_ldm_dataloader(
    raw_phi: np.ndarray,
    raw_rho: np.ndarray,
    params_list: list,
    T: int,
    H: int,
    W: int,
    batch_size: int,
    num_workers: int,
    shuffle: bool = True,
    drop_last: bool = True,
    pin_memory_device: Optional[str] = None,
    normalize_mode: str = "global_fixed",
    phi_norm_eps: float = 1e-6,
    global_phi_mu: Optional[float] = None,
    global_phi_std: Optional[float] = None,
    time_aware_maps: bool = False,
):
    ds = GravityLDMDataset(
        raw_phi,
        raw_rho,
        params_list,
        T=T,
        H=H,
        W=W,
        normalize_mode=normalize_mode,
        phi_norm_eps=phi_norm_eps,
        global_phi_mu=global_phi_mu,
        global_phi_std=global_phi_std,
        time_aware_maps=time_aware_maps,
    )
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        pin_memory_device=pin_memory_device,
        drop_last=drop_last,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
        collate_fn=collate_fn_gravity,
    )
    return ds, dl


def gravity_vae_dataloader(
    raw_phi: np.ndarray,
    T: int,
    H: int,
    W: int,
    batch_size: int,
    num_workers: int,
    shuffle: bool = True,
    drop_last: bool = True,
    normalize_mode: str = "global_fixed",
    phi_norm_eps: float = 1e-6,
    global_phi_mu: Optional[float] = None,
    global_phi_std: Optional[float] = None,
):
    ds = GravityVAEDataset(
        raw_phi,
        T=T,
        H=H,
        W=W,
        normalize_mode=normalize_mode,
        phi_norm_eps=phi_norm_eps,
        global_phi_mu=global_phi_mu,
        global_phi_std=global_phi_std,
    )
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