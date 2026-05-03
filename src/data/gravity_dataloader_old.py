from __future__ import annotations

import math
import os
import pickle
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.equations.gravity_newton.params import generate_new_gravity_newton_data


def _norm01(x: float, lo: float, hi: float, eps: float = 1e-12) -> float:
    return float((float(x) - float(lo)) / (float(hi) - float(lo) + eps))


def build_newton_cond_from_params(params: dict, H: int, W: int) -> dict:
    """
    Consistent Newtonian conditioning.

    Returns:
      maps: (2, H, W)
        - initial body-1 map
        - initial body-2 map

      vec: (10,)
        [m1, m2, x1, y1, x2, y2, vx1, vy1, vx2, vy2]
    """
    masses = np.asarray(params["masses"], dtype=np.float32)          # (2,)
    init_pos = np.asarray(params["init_pos"], dtype=np.float32)      # (2,2)
    init_vel = np.asarray(params["init_vel"], dtype=np.float32)      # (2,2)
    maps0 = np.asarray(params["_maps0"], dtype=np.float32)           # (2,H,W)

    dx = float(params.get("dx", 1.0))
    G = float(params.get("G", 1.0))

    mass_lo, mass_hi = params.get("mass_range", (0.5, 2.5))
    sep_lo_pix, sep_hi_pix = params.get("sep_range_pix", (0.18 * min(H, W), 0.30 * min(H, W)))
    sep_lo = max(float(sep_lo_pix) * dx, 1e-6)

    # Velocity reference based on max total mass and smallest expected separation.
    v_ref = math.sqrt(max(G * (2.0 * float(mass_hi)) / sep_lo, 1e-6))

    x_scale = max((W - 1) * dx, 1e-6)
    y_scale = max((H - 1) * dx, 1e-6)

    vec = torch.tensor(
        [
            _norm01(float(masses[0]), float(mass_lo), float(mass_hi)),
            _norm01(float(masses[1]), float(mass_lo), float(mass_hi)),
            float(init_pos[0, 0] / x_scale),
            float(init_pos[0, 1] / y_scale),
            float(init_pos[1, 0] / x_scale),
            float(init_pos[1, 1] / y_scale),
            float(init_vel[0, 0] / v_ref),
            float(init_vel[0, 1] / v_ref),
            float(init_vel[1, 0] / v_ref),
            float(init_vel[1, 1] / v_ref),
        ],
        dtype=torch.float32,
    )

    return {
        "maps": torch.from_numpy(np.ascontiguousarray(maps0)).float(),
        "vec": vec,
        "masses": torch.from_numpy(masses).float(),
        "init_pos": torch.from_numpy(init_pos).float(),
        "init_vel": torch.from_numpy(init_vel).float(),
    }


class GravityVAEDataset(Dataset):
    """
    Newtonian body-map VAE dataset.

    Returns:
      x: (2, T, H, W)
    """

    def __init__(self, raw_maps: np.ndarray, T: int, H: int, W: int):
        assert raw_maps.ndim == 5, raw_maps.shape   # (B,T,2,H,W)
        assert raw_maps.shape[2] == 2, raw_maps.shape
        self.raw_maps = raw_maps
        self.T, self.H, self.W = int(T), int(H), int(W)

    def __len__(self):
        return self.raw_maps.shape[0]

    def __getitem__(self, idx):
        x = np.array(self.raw_maps[idx], dtype=np.float32, copy=True)   # (T,2,H,W)
        x = np.ascontiguousarray(x, dtype=np.float32)
        return torch.from_numpy(x).permute(1, 0, 2, 3).float()          # (2,T,H,W)


class GravityLDMDataset(Dataset):
    """
    Newtonian latent-DM dataset.

    Returns:
      x0: (2, T, H, W)
      cond: dict with
        maps: (2, H, W)
        vec:  (10,)
      positions_gt: (T, 2, 2)
    """

    def __init__(
        self,
        raw_maps: np.ndarray,
        raw_positions: np.ndarray,
        params_list: list,
        T: int,
        H: int,
        W: int,
    ):
        assert raw_maps.ndim == 5, raw_maps.shape            # (B,T,2,H,W)
        assert raw_maps.shape[2] == 2, raw_maps.shape
        assert raw_positions.ndim == 4, raw_positions.shape  # (B,T,2,2)
        assert raw_maps.shape[0] == raw_positions.shape[0] == len(params_list)

        self.raw_maps = raw_maps
        self.raw_positions = raw_positions
        self.params_list = params_list
        self.T, self.H, self.W = int(T), int(H), int(W)

    def __len__(self):
        return len(self.params_list)

    def __getitem__(self, idx):
        x = np.array(self.raw_maps[idx], dtype=np.float32, copy=True)          # (T,2,H,W)
        positions = np.array(self.raw_positions[idx], dtype=np.float32, copy=True)

        x = np.ascontiguousarray(x, dtype=np.float32)
        positions = np.ascontiguousarray(positions, dtype=np.float32)

        x0 = torch.from_numpy(x).permute(1, 0, 2, 3).float()                   # (2,T,H,W)
        positions_gt = torch.from_numpy(positions).float()                      # (T,2,2)
        cond = build_newton_cond_from_params(self.params_list[idx], self.H, self.W)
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
    """
    Backward-compatible function name, but now loads/generates NEWTONIAN body-map data.

    Returns:
      raw_maps:      (B,T,2,H,W)
      raw_positions: (B,T,2,2)    if include_positions=True
      params_list:   list[dict]
    """
    data_dir = os.path.join(data_root, f"newton_cache_{H}x{W}_T{T}_B{B}_seed{seed}")
    maps_path = os.path.join(data_dir, "raw_maps.npy")
    pos_path = os.path.join(data_dir, "raw_positions.npy")
    params_path = os.path.join(data_dir, "params_list.pkl")

    have_maps = os.path.exists(maps_path)
    have_pos = os.path.exists(pos_path)
    have_params = os.path.exists(params_path)

    if have_maps and have_params and (have_pos or not include_positions):
        print("Loading cached Newtonian gravity data (memmap)...")
        raw_maps = np.load(maps_path, mmap_mode="r")
        with open(params_path, "rb") as f:
            params_list = pickle.load(f)
        if include_positions:
            raw_positions = np.load(pos_path, mmap_mode="r")
            return raw_maps, raw_positions, params_list
        return raw_maps, params_list

    print("Generating Newtonian gravity data (chunked to avoid OOM)...")
    os.makedirs(data_dir, exist_ok=True)

    chunk = max(1, int(generation_chunk_size))
    maps_mm = np.lib.format.open_memmap(
        maps_path,
        mode="w+",
        dtype=np.float32,
        shape=(B, T, 2, H, W),
    )

    pos_mm = None
    if include_positions:
        pos_mm = np.lib.format.open_memmap(
            pos_path,
            mode="w+",
            dtype=np.float32,
            shape=(B, T, 2, 2),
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

    x0_b = torch.stack(x0s, dim=0)           # (B,2,T,H,W)
    pos_b = torch.stack(positions, dim=0)    # (B,T,2,2)

    cond_b = {
        "maps": torch.stack([c["maps"] for c in conds], dim=0),
        "vec": torch.stack([c["vec"] for c in conds], dim=0),
        "masses": torch.stack([c["masses"] for c in conds], dim=0),
        "init_pos": torch.stack([c["init_pos"] for c in conds], dim=0),
        "init_vel": torch.stack([c["init_vel"] for c in conds], dim=0),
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
):
    ds = GravityLDMDataset(raw_phi, raw_rho, params_list, T=T, H=H, W=W)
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
):
    ds = GravityVAEDataset(raw_phi, T=T, H=H, W=W)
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