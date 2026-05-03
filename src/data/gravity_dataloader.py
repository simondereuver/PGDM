from __future__ import annotations

import math
import os
import pickle
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.gravity_scaling import PotentialScaler
from src.equations.gravity.params import generate_new_gravity_data


def _norm01_np(x: np.ndarray, lo: float, hi: float, eps: float = 1e-12) -> np.ndarray:
    return (x - lo) / (hi - lo + eps)


def build_gravity_cond_from_params(params: dict, T: int, H: int, W: int, debug_cond: bool = False) -> dict:
    """
    Build gravity-specific conditioning.

    Maps (C=8):
      0: body1 initial density blob      [0,1]
      1: body2 initial density blob      [0,1]
      2: rho0 total                      [0,1]
      3: phi0 local normalized           [-1,1]
      4: dist to body1                   [0,1]
      5: dist to body2                   [0,1]
      6: radial distance to COM          [0,1]
      7: union of initial mass supports  [0,1]

    Vec (D=10):
      [m1, m2, x1, y1, x2, y2, vx1, vy1, vx2, vy2] with simple global normalization.
    """
    dx = float(params["dx"])
    G = float(params.get("G", 1.0))
    masses = np.asarray(params["masses"], dtype=np.float32)
    init_pos = np.asarray(params["init_pos"], dtype=np.float32)
    init_vel = np.asarray(params["init_vel"], dtype=np.float32)

    body1 = np.asarray(params["_body1_blob0"], dtype=np.float32)
    body2 = np.asarray(params["_body2_blob0"], dtype=np.float32)
    rho0 = np.asarray(params["_rho0"], dtype=np.float32)
    phi0 = np.asarray(params["_phi0"], dtype=np.float32)
    mask1 = np.asarray(params["_body1_mask0"], dtype=np.float32)
    mask2 = np.asarray(params["_body2_mask0"], dtype=np.float32)

    # Density normalization by total-mass density scale.
    mass_lo, mass_hi = params.get("mass_range", (0.5, 2.5))
    rho_scale = max(float(mass_hi) / max(dx * dx, 1e-12), 1e-6)
    body1_n = np.clip(body1 / rho_scale, 0.0, 1.0)
    body2_n = np.clip(body2 / rho_scale, 0.0, 1.0)
    rho0_n = np.clip(rho0 / (2.0 * rho_scale), 0.0, 1.0)

    # Frame-wise robust normalization for phi0 to keep sign information.
    phi0_scale = max(float(np.percentile(np.abs(phi0), 99.0)), 1e-6)
    phi0_n = np.clip(phi0 / phi0_scale, -1.0, 1.0)

    ys, xs = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    xw = xs * dx
    yw = ys * dx

    p1 = init_pos[0]
    p2 = init_pos[1]
    com = (masses[0] * p1 + masses[1] * p2) / float(masses.sum())

    d1 = np.sqrt((xw - p1[0]) ** 2 + (yw - p1[1]) ** 2)
    d2 = np.sqrt((xw - p2[0]) ** 2 + (yw - p2[1]) ** 2)
    dcom = np.sqrt((xw - com[0]) ** 2 + (yw - com[1]) ** 2)
    maxR = math.sqrt(((W - 1) * dx) ** 2 + ((H - 1) * dx) ** 2)

    dist1_n = np.clip(d1 / max(maxR, 1e-6), 0.0, 1.0)
    dist2_n = np.clip(d2 / max(maxR, 1e-6), 0.0, 1.0)
    dcom_n = np.clip(dcom / max(maxR, 1e-6), 0.0, 1.0)
    union_n = np.clip(mask1 + mask2, 0.0, 1.0)

    maps = torch.from_numpy(np.stack([
        body1_n,
        body2_n,
        rho0_n,
        phi0_n,
        dist1_n.astype(np.float32),
        dist2_n.astype(np.float32),
        dcom_n.astype(np.float32),
        union_n,
    ], axis=0)).float()

    # Vector normalization.
    sep_lo_pix, sep_hi_pix = params.get("sep_range_pix", (0.18 * min(W, H), 0.36 * min(W, H)))
    sep_lo = float(sep_lo_pix) * dx
    v_ref = math.sqrt(float(G) * (2.0 * float(mass_hi)) / max(sep_lo, 1e-6))
    v_ref = max(v_ref, 1e-6)

    m1_n = float(_norm01_np(np.array(masses[0]), float(mass_lo), float(mass_hi)))
    m2_n = float(_norm01_np(np.array(masses[1]), float(mass_lo), float(mass_hi)))

    vec = torch.tensor([
        m1_n,
        m2_n,
        float(init_pos[0, 0] / max((W - 1) * dx, 1e-6)),
        float(init_pos[0, 1] / max((H - 1) * dx, 1e-6)),
        float(init_pos[1, 0] / max((W - 1) * dx, 1e-6)),
        float(init_pos[1, 1] / max((H - 1) * dx, 1e-6)),
        float(init_vel[0, 0] / v_ref),
        float(init_vel[0, 1] / v_ref),
        float(init_vel[1, 0] / v_ref),
        float(init_vel[1, 1] / v_ref),
    ], dtype=torch.float32)

    if debug_cond:
        print("[gravity cond] maps", tuple(maps.shape), "vec", tuple(vec.shape))

    return {
        "maps": maps,
        "vec": vec,
        "rho0": torch.from_numpy(rho0_n[None]).float(),
        "phi0": torch.from_numpy(phi0_n[None]).float(),
        "orig_rho0": torch.from_numpy(rho0[None]).float(),
        "orig_phi0": torch.from_numpy(phi0[None]).float(),
        "masses": torch.from_numpy(masses).float(),
        "init_pos": torch.from_numpy(init_pos).float(),
        "init_vel": torch.from_numpy(init_vel).float(),
    }


class GravityVAEDataset(Dataset):
    """
    Returns:
      x0_phi_scaled: (C, T, H, W)
    """

    def __init__(self, raw_phi: np.ndarray, scaler: PotentialScaler, T: int, H: int, W: int):
        assert raw_phi.ndim == 5, raw_phi.shape  # (B,T,C,H,W)
        self.raw_phi = raw_phi
        self.scaler = scaler
        self.T, self.H, self.W = int(T), int(H), int(W)

    def __len__(self):
        return self.raw_phi.shape[0]

    def __getitem__(self, idx):
        phi = np.array(self.raw_phi[idx, :, 0:1], dtype=np.float32, copy=True)   # (T,1,H,W)
        phi_scaled = self.scaler.forward_np(phi)
        phi_scaled = np.ascontiguousarray(phi_scaled, dtype=np.float32)

        return torch.from_numpy(phi_scaled).permute(1, 0, 2, 3).float()  # (1,T,H,W)


class GravityLDMDataset(Dataset):
    """
    Returns:
      x0_phi_scaled: (1, T, H, W)
      cond: dict
      positions_gt: (T, 2, 2)
    """

    def __init__(
        self,
        raw_phi: np.ndarray,
        raw_positions: np.ndarray,
        params_list: list,
        scaler: PotentialScaler,
        T: int,
        H: int,
        W: int,
    ):
        assert raw_phi.ndim == 5, raw_phi.shape
        assert raw_positions.ndim == 4, raw_positions.shape  # (B,T,2,2)
        assert raw_phi.shape[0] == raw_positions.shape[0] == len(params_list)
        self.raw_phi = raw_phi
        self.raw_positions = raw_positions
        self.params_list = params_list
        self.scaler = scaler
        self.T, self.H, self.W = int(T), int(H), int(W)

    def __len__(self):
        return len(self.params_list)

    def __getitem__(self, idx):
        phi = np.array(self.raw_phi[idx, :, 0:1], dtype=np.float32, copy=True)  # (T,1,H,W)
        positions = np.array(self.raw_positions[idx], dtype=np.float32, copy=True)  # (T,2,2)

        phi_scaled = self.scaler.forward_np(phi)
        phi_scaled = np.ascontiguousarray(phi_scaled, dtype=np.float32)
        positions = np.ascontiguousarray(positions, dtype=np.float32)

        x0 = torch.from_numpy(phi_scaled).permute(1, 0, 2, 3).float()  # (1,T,H,W)
        positions_gt = torch.from_numpy(positions).float()              # (T,2,2)

        cond = build_gravity_cond_from_params(self.params_list[idx], self.T, self.H, self.W)
        return x0, cond, positions_gt

def load_or_generate_gravity_potential(
    H: int,
    W: int,
    T: int,
    B: int,
    data_root: str = "data/gravity",
    include_positions: bool = True,
    seed: int = 0,
    generation_chunk_size: int = 32,
    **gen_kwargs,
):
    data_dir = os.path.join(data_root, f"gravity_cache_{H}x{W}_T{T}_B{B}")
    phi_path = os.path.join(data_dir, "raw_phi.npy")
    pos_path = os.path.join(data_dir, "raw_positions.npy")
    params_path = os.path.join(data_dir, "params_list.pkl")

    have_phi = os.path.exists(phi_path)
    have_pos = os.path.exists(pos_path)
    have_params = os.path.exists(params_path)

    if have_phi and have_params and (have_pos or not include_positions):
        print("Loading cached gravity data (memmap)...")
        raw_phi = np.load(phi_path, mmap_mode="r")
        with open(params_path, "rb") as f:
            params_list = pickle.load(f)
        if include_positions:
            raw_positions = np.load(pos_path, mmap_mode="r")
            return raw_phi, raw_positions, params_list
        return raw_phi, params_list

    print("Generating gravity data (chunked to avoid OOM)...")
    os.makedirs(data_dir, exist_ok=True)

    chunk = max(1, int(generation_chunk_size))
    phi_mm = np.lib.format.open_memmap(
        phi_path,
        mode="w+",
        dtype=np.float32,
        shape=(B, T, 3, H, W),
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

        dx_value = float(gen_kwargs.get("dx", 1.0))
        call_kwargs = {k: v for k, v in gen_kwargs.items() if k != "dx"}

        data_chunk, pos_chunk, params_chunk = generate_new_gravity_data(
            Nx=W,
            Ny=H,
            dx=dx_value,
            max_samples=b_chunk,
            time_steps=T,
            return_params=True,
            return_positions=True,
            seed=seed + start,
            **call_kwargs,
        )

        phi_mm[start:end] = data_chunk.astype(np.float32, copy=False)
        if include_positions and pos_mm is not None:
            pos_mm[start:end] = pos_chunk.astype(np.float32, copy=False)

        params_list.extend(params_chunk)
        del data_chunk, pos_chunk, params_chunk

    phi_mm.flush()
    if pos_mm is not None:
        pos_mm.flush()

    with open(params_path, "wb") as f:
        pickle.dump(params_list, f)

    raw_phi = np.load(phi_path, mmap_mode="r")
    if include_positions:
        raw_positions = np.load(pos_path, mmap_mode="r")
        return raw_phi, raw_positions, params_list
    return raw_phi, params_list


def collate_fn_gravity(batch):
    x0s, conds, positions = zip(*batch)

    x0_b = torch.stack(x0s, dim=0)           # (B,1,T,H,W)
    pos_b = torch.stack(positions, dim=0)    # (B,T,2,2)

    maps_b = torch.stack([c["maps"] for c in conds], dim=0)
    vec_b = torch.stack([c["vec"] for c in conds], dim=0)
    rho0_b = torch.stack([c["rho0"] for c in conds], dim=0)
    phi0_b = torch.stack([c["phi0"] for c in conds], dim=0)
    orig_rho0_b = torch.stack([c["orig_rho0"] for c in conds], dim=0)
    orig_phi0_b = torch.stack([c["orig_phi0"] for c in conds], dim=0)
    masses_b = torch.stack([c["masses"] for c in conds], dim=0)
    init_pos_b = torch.stack([c["init_pos"] for c in conds], dim=0)
    init_vel_b = torch.stack([c["init_vel"] for c in conds], dim=0)

    cond_b = {
        "maps": maps_b,
        "vec": vec_b,
        "rho0": rho0_b,
        "phi0": phi0_b,
        "orig_rho0": orig_rho0_b,
        "orig_phi0": orig_phi0_b,
        "masses": masses_b,
        "init_pos": init_pos_b,
        "init_vel": init_vel_b,
    }
    return x0_b, cond_b, pos_b


def gravity_ldm_dataloader(
    raw_phi: np.ndarray,
    raw_rho: np.ndarray,
    params_list: list,
    scaler: PotentialScaler,
    T: int,
    H: int,
    W: int,
    batch_size: int,
    num_workers: int,
    shuffle: bool = True,
    drop_last: bool = True,
    pin_memory_device: Optional[str] = None,
):
    ds = GravityLDMDataset(raw_phi, raw_rho, params_list, scaler=scaler, T=T, H=H, W=W)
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
    scaler: PotentialScaler,
    T: int,
    H: int,
    W: int,
    batch_size: int,
    num_workers: int,
    shuffle: bool = True,
    drop_last: bool = True,
):
    ds = GravityVAEDataset(raw_phi, scaler=scaler, T=T, H=H, W=W)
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
