from __future__ import annotations

import os
import pickle
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.equations.gravity_newton.params_residual import generate_new_gravity_newton_data


CACHE_VERSION = "v3_phi0_vec10_residual"


def _norm01(x: float, lo: float, hi: float, eps: float = 1e-12) -> float:
    return float((float(x) - float(lo)) / (float(hi) - float(lo) + eps))


def _clip01(x: float) -> float:
    return float(np.clip(float(x), 0.0, 1.0))


def _clip11(x: float) -> float:
    return float(np.clip(float(x), -1.0, 1.0))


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

    mu, std = compute_global_phi_stats(raw_maps, indices=train_indices, eps=eps)
    out = {"mode": "global_fixed", "mu": float(mu), "std": float(std)}

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savez(
            save_path,
            mode=np.array(out["mode"]),
            mu=np.array(out["mu"], dtype=np.float64),
            std=np.array(out["std"], dtype=np.float64),
        )

    return out


def compute_global_residual_stats(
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
        x0 = x[0:1]
        r = x - x0
        tot_sum += float(r.sum())
        tot_sumsq += float((r * r).sum())
        tot_n += int(r.size)

    if tot_n == 0:
        raise RuntimeError("No elements found while computing global residual stats")

    mu = tot_sum / float(tot_n)
    var = max(tot_sumsq / float(tot_n) - mu * mu, float(eps) ** 2)
    std = float(np.sqrt(var))
    return float(mu), float(std)


def compute_or_load_global_residual_stats(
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

    mu, std = compute_global_residual_stats(raw_maps, indices=train_indices, eps=eps)
    out = {"mode": "global_fixed", "mu": float(mu), "std": float(std)}

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savez(
            save_path,
            mode=np.array(out["mode"]),
            mu=np.array(out["mu"], dtype=np.float64),
            std=np.array(out["std"], dtype=np.float64),
        )

    return out


def _apply_norm(x: np.ndarray, *, mu: float, std: float) -> np.ndarray:
    return ((np.asarray(x, dtype=np.float32) - float(mu)) / float(std)).astype(np.float32)


def _make_vec_from_params(
    params: dict,
    *,
    positions: Optional[np.ndarray] = None,
) -> torch.Tensor:
    mass = float(params["mass"])
    mass_lo, mass_hi = params.get("mass_range", (20.0, 80.0))

    init_vel = np.asarray(params["init_vel"], dtype=np.float32).reshape(2)
    speed = float(params.get("speed", np.linalg.norm(init_vel)))
    theta = float(params.get("theta", np.arctan2(float(init_vel[1]), float(init_vel[0]))))

    if positions is not None and len(positions) > 0:
        init_pos = np.asarray(positions[0], dtype=np.float32).reshape(2)
    else:
        init_pos = np.asarray(params["init_pos"], dtype=np.float32).reshape(2)

    softening = float(params.get("softening", 1.0))
    soft_lo, soft_hi = params.get("softening_range", (4.0, 6.0))

    dt_saved = float(params.get("dt_saved", 1.0))
    dt_lo, dt_hi = params.get("dt_saved_range", (0.99, 1.00))

    speed_lo, speed_hi = params.get("speed_range", (3.0, 4.0))
    v_scale = max(abs(float(speed_hi)), 1e-6)

    dx = float(params.get("dx", 1.0))
    Nx = int(params["Nx"])
    Ny = int(params["Ny"])

    x_extent = max((Nx - 1) * dx, 1e-6)
    y_extent = max((Ny - 1) * dx, 1e-6)

    vec = [
        _norm01(mass, float(mass_lo), float(mass_hi)),
        _clip11(float(init_vel[0]) / v_scale),
        _clip11(float(init_vel[1]) / v_scale),
        float(np.sin(theta)),
        float(np.cos(theta)),
        _clip01(float(init_pos[0]) / x_extent),
        _clip01(float(init_pos[1]) / y_extent),
        _norm01(speed, float(speed_lo), float(speed_hi)),
        _norm01(softening, float(soft_lo), float(soft_hi)),
        _norm01(dt_saved, float(dt_lo), float(dt_hi)),
    ]
    return torch.tensor(vec, dtype=torch.float32)


def _residualize_sequence(phi_seq_raw: np.ndarray) -> np.ndarray:
    x = np.asarray(phi_seq_raw, dtype=np.float32)
    return (x - x[0:1]).astype(np.float32)


def build_newton_cond_from_sample(
    *,
    phi_seq_raw: np.ndarray,
    positions_raw: np.ndarray,
    params: dict,
    phi0_global_mu: float,
    phi0_global_std: float,
) -> dict:
    phi_seq_raw = np.asarray(phi_seq_raw, dtype=np.float32)
    positions_raw = np.asarray(positions_raw, dtype=np.float32)

    if phi_seq_raw.ndim != 4 or phi_seq_raw.shape[1] != 1:
        raise ValueError(f"phi_seq_raw must be (T,1,H,W), got {tuple(phi_seq_raw.shape)}")
    if positions_raw.ndim != 2 or positions_raw.shape[1] != 2:
        raise ValueError(f"positions_raw must be (T,2), got {tuple(positions_raw.shape)}")

    phi0_raw = phi_seq_raw[0:1]
    phi0_model = _apply_norm(phi0_raw, mu=phi0_global_mu, std=phi0_global_std)
    cond_maps = np.ascontiguousarray(phi0_model[0], dtype=np.float32)

    init_pos = np.asarray(positions_raw[0], dtype=np.float32)
    final_pos = np.asarray(positions_raw[-1], dtype=np.float32)
    init_vel = np.asarray(params["init_vel"], dtype=np.float32)

    return {
        "maps": torch.from_numpy(cond_maps).float(),
        "vec": _make_vec_from_params(params, positions=positions_raw),
        "mass": torch.tensor(float(params["mass"]), dtype=torch.float32),
        "init_pos": torch.from_numpy(init_pos).float(),
        "final_pos": torch.from_numpy(final_pos).float(),
        "init_vel": torch.from_numpy(init_vel).float(),
        "dt_saved": torch.tensor(float(params["dt_saved"]), dtype=torch.float32),
        "softening": torch.tensor(float(params["softening"]), dtype=torch.float32),
        "phi0_norm_mu": torch.tensor(float(phi0_global_mu), dtype=torch.float32),
        "phi0_norm_std": torch.tensor(float(phi0_global_std), dtype=torch.float32),
    }


class GravityVAEResidualDataset(Dataset):
    def __init__(
        self,
        raw_maps: np.ndarray,
        T: int,
        H: int,
        W: int,
        *,
        residual_global_mu: float,
        residual_global_std: float,
    ):
        assert raw_maps.ndim == 5, raw_maps.shape
        assert raw_maps.shape[2] == 1, raw_maps.shape

        self.raw_maps = raw_maps
        self.T, self.H, self.W = int(T), int(H), int(W)
        self.residual_global_mu = float(residual_global_mu)
        self.residual_global_std = float(residual_global_std)

    def __len__(self):
        return self.raw_maps.shape[0]

    def __getitem__(self, idx):
        x_raw = np.array(self.raw_maps[idx], dtype=np.float32, copy=True)
        x_resid_raw = _residualize_sequence(x_raw)
        x_model = _apply_norm(x_resid_raw, mu=self.residual_global_mu, std=self.residual_global_std)
        x_model = np.ascontiguousarray(x_model, dtype=np.float32)
        return torch.from_numpy(x_model).permute(1, 0, 2, 3).float()


class GravityLDMResidualDataset(Dataset):
    def __init__(
        self,
        raw_maps: np.ndarray,
        raw_positions: np.ndarray,
        params_list: list,
        T: int,
        H: int,
        W: int,
        *,
        residual_global_mu: float,
        residual_global_std: float,
        phi0_global_mu: float,
        phi0_global_std: float,
    ):
        assert raw_maps.ndim == 5, raw_maps.shape
        assert raw_maps.shape[2] == 1, raw_maps.shape
        assert raw_positions.ndim == 3, raw_positions.shape
        assert raw_maps.shape[0] == raw_positions.shape[0] == len(params_list)

        self.raw_maps = raw_maps
        self.raw_positions = raw_positions
        self.params_list = params_list
        self.T, self.H, self.W = int(T), int(H), int(W)
        self.residual_global_mu = float(residual_global_mu)
        self.residual_global_std = float(residual_global_std)
        self.phi0_global_mu = float(phi0_global_mu)
        self.phi0_global_std = float(phi0_global_std)

    def __len__(self):
        return len(self.params_list)

    def __getitem__(self, idx):
        x_raw = np.array(self.raw_maps[idx], dtype=np.float32, copy=True)
        positions = np.array(self.raw_positions[idx], dtype=np.float32, copy=True)

        x_resid_raw = _residualize_sequence(x_raw)
        x_model = _apply_norm(x_resid_raw, mu=self.residual_global_mu, std=self.residual_global_std)

        x_model = np.ascontiguousarray(x_model, dtype=np.float32)
        positions = np.ascontiguousarray(positions, dtype=np.float32)

        x0 = torch.from_numpy(x_model).permute(1, 0, 2, 3).float()
        positions_gt = torch.from_numpy(positions).float()

        cond = build_newton_cond_from_sample(
            phi_seq_raw=x_raw,
            positions_raw=positions,
            params=self.params_list[idx],
            phi0_global_mu=self.phi0_global_mu,
            phi0_global_std=self.phi0_global_std,
        )
        cond["target_norm_mu"] = torch.tensor(float(self.residual_global_mu), dtype=torch.float32)
        cond["target_norm_std"] = torch.tensor(float(self.residual_global_std), dtype=torch.float32)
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
        print("Loading cached single-mass gravity residual data (memmap)...")
        raw_maps = np.load(maps_path, mmap_mode="r")
        with open(params_path, "rb") as f:
            params_list = pickle.load(f)
        if include_positions:
            raw_positions = np.load(pos_path, mmap_mode="r")
            return raw_maps, raw_positions, params_list
        return raw_maps, params_list

    print("Generating single-mass gravity residual data (chunked to avoid OOM)...")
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


def collate_fn_gravity_residual(batch):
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
        "phi0_norm_mu": torch.stack([c["phi0_norm_mu"] for c in conds], dim=0),
        "phi0_norm_std": torch.stack([c["phi0_norm_std"] for c in conds], dim=0),
        "target_norm_mu": torch.stack([c["target_norm_mu"] for c in conds], dim=0),
        "target_norm_std": torch.stack([c["target_norm_std"] for c in conds], dim=0),
    }
    return x0_b, cond_b, pos_b


collate_fn_gravity = collate_fn_gravity_residual


def gravity_ldm_dataloader_residual(
    raw_phi: np.ndarray,
    raw_positions: np.ndarray,
    params_list: list,
    T: int,
    H: int,
    W: int,
    batch_size: int,
    num_workers: int,
    *,
    residual_global_mu: float,
    residual_global_std: float,
    phi0_global_mu: float,
    phi0_global_std: float,
    shuffle: bool = True,
    drop_last: bool = True,
    pin_memory_device: Optional[str] = None,
):
    ds = GravityLDMResidualDataset(
        raw_phi,
        raw_positions,
        params_list,
        T=T,
        H=H,
        W=W,
        residual_global_mu=residual_global_mu,
        residual_global_std=residual_global_std,
        phi0_global_mu=phi0_global_mu,
        phi0_global_std=phi0_global_std,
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
        collate_fn=collate_fn_gravity_residual,
    )
    return ds, dl


def gravity_vae_dataloader_residual(
    raw_phi: np.ndarray,
    T: int,
    H: int,
    W: int,
    batch_size: int,
    num_workers: int,
    *,
    residual_global_mu: float,
    residual_global_std: float,
    shuffle: bool = True,
    drop_last: bool = True,
):
    ds = GravityVAEResidualDataset(
        raw_phi,
        T=T,
        H=H,
        W=W,
        residual_global_mu=residual_global_mu,
        residual_global_std=residual_global_std,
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
