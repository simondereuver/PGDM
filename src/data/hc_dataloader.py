# src/data/hc_dataloader.py
import os
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from typing import Optional

from src.equations.heat_conduction.params_dm_v2 import generate_new_heat_data
from src.data.scaling import FluxScaler

# Keep consistent with params_dm_v2.py if you use source normalization
INIT_HEAT_MAX = 500.0
K_MIN = 5.0
K_MAX = 30.0
DT_SAFETY = 0.8

def compute_dt_min_global(dx: float, k_max: float = K_MAX) -> float:
    return float(DT_SAFETY * (dx**2 / (8.0 * float(k_max))))

def build_cond_from_params(params: dict, T: int, H: int, W: int) -> dict:
    """
    Returns:
      k:      (1,H,W)
      bmask:  (1,H,W)
      source: (1,T,H,W)

    NOTE (aligned with solver "physics-correct save_every"):
      - init_heat (or source_power) is POWER PER UNIT TIME
      - source(t,y,x) = source_power * a(t) * blob(y,x)
      - NO division by dt_saved here.
    """
    k_np = params["k"]                  # (H,W)
    blob_np = params["_source_blob"]    # (H,W)
    a_out_np = params["_a_out"]         # (T,)

    if a_out_np.shape[0] != T:
        raise ValueError(f"_a_out length {a_out_np.shape[0]} != T {T}. Ensure solver stores the used window.")

    k = torch.from_numpy(k_np).float()
    blob = torch.from_numpy(blob_np).float()
    a_out = torch.from_numpy(a_out_np).float()  # (T,)

    # --- k map (static 0..1) ---
    k_map = ((k - K_MIN) / (K_MAX - K_MIN)).clamp(0.0, 1.0).unsqueeze(0)  # (1,H,W)

    # --- source map (dynamic) ---
    # Prefer explicit "source_power" if present, else fall back to init_heat.
    source_power = float(params.get("source_power", params["init_heat"]))  # per unit time

    a_out = a_out[:, None, None]  # (T,1,1)
    source = (source_power * a_out * blob[None, :, :]).unsqueeze(0)  # (1,T,H,W)

    # --- normalize to 0..1 for conditioning only ---
    # IMPORTANT: this should NOT depend on save_every if source_power is per-unit-time.
    SOURCE_POWER_MAX = 500.0  # keep consistent with params_dm_v2 INIT_HEAT_MAX (or set once centrally)
    source = (source / max(1e-12, SOURCE_POWER_MAX)).clamp(0.0, 1.0)

    # --- boundary mask (static) ---
    bmask = torch.zeros((1, H, W), dtype=torch.float32)
    bmask[:, 0, :] = 1
    bmask[:, -1, :] = 1
    bmask[:, :, 0] = 1
    bmask[:, :, -1] = 1

    return {"k": k_map, "bmask": bmask, "source": source}

class VAEDataset(Dataset):
    """
    Flux-only dataset for VAE pretraining.

    Returns:
      x0_flux_scaled: (2, T, H, W) torch.float32
    """
    def __init__(self, raw_flux: np.ndarray, scaler: FluxScaler, T: int, H: int, W: int):
        assert raw_flux.ndim == 5, raw_flux.shape  # (B,T,2,H,W)
        self.raw_flux = raw_flux
        self.scaler = scaler
        self.T, self.H, self.W = int(T), int(H), int(W)

    def __len__(self):
        return self.raw_flux.shape[0]

    def __getitem__(self, idx):
        f = self.raw_flux[idx]  # (T,2,H,W)
        f_scaled = self.scaler.forward_np(f)  # (T,2,H,W), no clipping
        x0 = torch.from_numpy(f_scaled).permute(1, 0, 2, 3).float()  # (2,T,H,W)
        return x0

class LDMDataset(Dataset):
    """
    Returns:
      x0_flux_scaled: (2, T, H, W)
      cond: {"k":(1,H,W), "bmask":(1,H,W), "source":(1,T,H,W)}
      T_gt: (1, T, H, W)   ground-truth temperature (UNSCALED, solver units)
    """
    def __init__(
        self,
        raw_flux: np.ndarray,
        raw_T: np.ndarray,
        params_list: list,
        scaler: FluxScaler,
        T: int,
        H: int,
        W: int
    ):
        assert raw_flux.ndim == 5, raw_flux.shape  # (B,T,2,H,W)
        assert raw_T.ndim == 5, raw_T.shape        # (B,T,1,H,W)
        assert raw_flux.shape[0] == raw_T.shape[0], (raw_flux.shape, raw_T.shape)
        assert raw_flux.shape[1] == raw_T.shape[1], (raw_flux.shape, raw_T.shape)

        self.raw_flux = raw_flux
        self.raw_T = raw_T
        self.params_list = params_list
        self.scaler = scaler
        self.T, self.H, self.W = int(T), int(H), int(W)

    def __len__(self):
        return len(self.params_list)

    def __getitem__(self, idx):
        f = self.raw_flux[idx]  # (T,2,H,W)
        f_scaled = self.scaler.forward_np(f)  # no clipping
        x0 = torch.from_numpy(f_scaled).permute(1, 0, 2, 3).float()  # (2,T,H,W)

        T_gt_np = np.asarray(self.raw_T[idx])           # (T,1,H,W) view into read-only memmap
        T_gt_np = np.ascontiguousarray(T_gt_np.copy()) # make it writable + contiguous
        T_gt = torch.from_numpy(T_gt_np).permute(1, 0, 2, 3)  # (1,T,H,W), float32 already

        cond = build_cond_from_params(self.params_list[idx], self.T, self.H, self.W)
        return x0, cond, T_gt

def collate_fn(batch):
    x0s, conds = zip(*batch)
    x0_b = torch.stack(x0s, dim=0)  # (B,2,T,H,W)

    k_b      = torch.stack([c["k"] for c in conds], dim=0)        # (B,1,H,W)
    bmask_b  = torch.stack([c["bmask"] for c in conds], dim=0)    # (B,1,H,W)
    source_b = torch.stack([c["source"] for c in conds], dim=0)   # (B,1,T,H,W)

    return x0_b, {"k": k_b, "bmask": bmask_b, "source": source_b}

def load_or_generate_heat_flux(
    H: int,
    W: int,
    T: int,
    B: int,
    data_root: str = "data/heat_conduction",
    include_T: bool = False,   # <-- NEW
):
    data_dir = os.path.join(data_root, f"vae_cache_new_physics_{H}x{W}_T{T}_B{B}")
    flux_path = os.path.join(data_dir, "raw_flux.npy")
    T_path = os.path.join(data_dir, "raw_T.npy")
    params_path = os.path.join(data_dir, "params_list.pkl")

    have_flux = os.path.exists(flux_path)
    have_params = os.path.exists(params_path)
    have_T = os.path.exists(T_path)

    if have_flux and have_params and (have_T or not include_T):
        print("Loading cached heat data (memmap)...")
        raw_flux = np.load(flux_path, mmap_mode="r")  # (B,T,2,H,W)
        with open(params_path, "rb") as f:
            params_list = pickle.load(f)

        if include_T:
            raw_T = np.load(T_path, mmap_mode="r")    # (B,T,1,H,W)
            return raw_flux, raw_T, params_list

        return raw_flux, params_list

    print("Generating heat conduction data...")
    os.makedirs(data_dir, exist_ok=True)

    if include_T:
        data, raw_flux, params_list = generate_new_heat_data(
            Nx=W, Ny=H,
            max_samples=B,
            time_steps=T,
            save_every=8,
            return_params=True,
            return_flux=True,
            return_data=True,   # <-- NEW capability
            seed=0,
        )
        raw_flux = raw_flux.astype(np.float32)
        raw_T = data[:, :, 0:1].astype(np.float32)  # (B,T,1,H,W)

        np.save(flux_path, raw_flux)
        np.save(T_path, raw_T)
        with open(params_path, "wb") as f:
            pickle.dump(params_list, f)

        raw_flux = np.load(flux_path, mmap_mode="r")
        raw_T = np.load(T_path, mmap_mode="r")
        return raw_flux, raw_T, params_list

    # include_T == False (old behavior)
    _raw_obs, raw_flux, params_list = generate_new_heat_data(
        Nx=W, Ny=H,
        max_samples=B,
        time_steps=T,
        save_every=8,
        return_params=True,
        return_flux=True,
        seed=0,
    )
    raw_flux = raw_flux.astype(np.float32)
    np.save(flux_path, raw_flux)
    with open(params_path, "wb") as f:
        pickle.dump(params_list, f)

    raw_flux = np.load(flux_path, mmap_mode="r")
    return raw_flux, params_list

def collate_fn_ldm_T(batch):
    # batch items: (x0, cond, T_gt)
    x0s, conds, Ts = zip(*batch)

    x0_b = torch.stack(x0s, dim=0)  # (B,2,T,H,W)
    T_b  = torch.stack(Ts, dim=0)   # (B,1,T,H,W)

    k_b      = torch.stack([c["k"] for c in conds], dim=0)        # (B,1,H,W)
    bmask_b  = torch.stack([c["bmask"] for c in conds], dim=0)    # (B,1,H,W)
    source_b = torch.stack([c["source"] for c in conds], dim=0)   # (B,1,T,H,W)

    cond_b = {"k": k_b, "bmask": bmask_b, "source": source_b}
    return x0_b, cond_b, T_b

def ldm_dataloader(
    raw_flux: np.ndarray,
    raw_T: np.ndarray,              # <-- NEW
    params_list: list,
    flux_scale: float,
    flux_scale_mode: str,
    T: int,
    H: int,
    W: int,
    batch_size: int,
    num_workers: int,
    shuffle: bool = True,
    pin_memory_device: Optional[str] = None,
    flux_scaler_eps: float = 1e-12,
    drop_last: bool = True,
):
    scaler = FluxScaler(mode=flux_scale_mode, scale=flux_scale, eps=flux_scaler_eps)
    ds = LDMDataset(raw_flux, raw_T, params_list, scaler=scaler, T=T, H=H, W=W)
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
        collate_fn=collate_fn_ldm_T,   # <-- IMPORTANT
    )
    return ds, dl

def vae_dataloader(
    raw_flux: np.ndarray,
    flux_scale: float,
    flux_scale_mode: str,
    T: int,
    H: int,
    W: int,
    batch_size: int,
    num_workers: int,
    shuffle: bool = True,
    drop_last: bool = True,
    flux_scaler_eps: float = 1e-12,
):
    """
    Dataloader for VAE training.
    NOTE: No clipping; uses FluxScaler(mode, scale, eps).
    """
    scaler = FluxScaler(mode=flux_scale_mode, scale=flux_scale, eps=flux_scaler_eps)

    ds = VAEDataset(raw_flux, scaler=scaler, T=T, H=H, W=W)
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