import os
import pickle
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from typing import Optional

from src.equations.heat_conduction.params_dm import generate_new_heat_data

def apply_flux_scaling(raw_flux: np.ndarray, scale: float) -> np.ndarray:
    return (raw_flux / float(scale)).astype(np.float32)

#def build_cond_from_params(params: dict, T: int, H: int, W: int) -> dict:
#    """
#    Returns:
#      maps: (3, T, H, W) float32
#    vec:  (2,) float32
#    """
#    # --- k map ---
#    k = torch.from_numpy(params["k"]).float().t()  # (H,W)
#    k_min, k_max = 5.0, 50.0
#    k_map = ((k - k_min) / (k_max - k_min)).clamp(0.0, 1.0)
#    k_map = k_map[None, None, :, :].repeat(1, T, 1, 1)  # (1,T,H,W)
#
#    # --- source map ---
#    blob = torch.from_numpy(params["_source_blob"]).float().t()  # (H,W) peak=1
#    a_out = torch.from_numpy(params["_a_out"]).float()           # (T,)
#    if a_out.numel() != T:
#        raise ValueError(f"a_out length {a_out.numel()} != T {T}")
#    a_out = a_out[:, None, None]  # (T,1,1)
#
#    dt = float(params["dt"])
#    A = float(params["init_heat"]) / dt
#    source = (A * a_out * blob[None, :, :]).unsqueeze(0)  # (1,T,H,W)
#
#    # normalize to roughly 0..1
#    dx = float(params["dx"])
#    dt_min_global = 0.8 * (dx**2 / (8.0 * k_max))
#    source_scale = 3000.0 / dt_min_global
#    source = (source / source_scale).clamp(0.0, 1.0)
#
#    # --- boundary mask ---
#    bmask = torch.zeros((1, T, H, W), dtype=torch.float32)
#    bmask[:, :, 0, :] = 1
#    bmask[:, :, -1, :] = 1
#    bmask[:, :, :, 0] = 1
#    bmask[:, :, :, -1] = 1
#
#    maps = torch.cat([k_map, source, bmask], dim=0)  # (3,T,H,W)
#
#    # --- vec conditioning ---
#    #k_max_sample = float(np.max(params["k"]))
#    #k_max_norm = k_max_sample / 50.0
#    #init_heat_norm = float(params["init_heat"]) / 3000.0
#
#    #vec = torch.tensor([k_max_norm, init_heat_norm], dtype=torch.float32)
#    return {"maps": maps}# , "vec": vec}

def build_cond_from_params(params: dict, T: int, H: int, W: int) -> dict:
    # --- k map (static) ---
    k = torch.from_numpy(params["k"]).float().t()  # (H,W)
    k_min, k_max = 5.0, 50.0
    k_map = ((k - k_min) / (k_max - k_min)).clamp(0.0, 1.0)
    k_map = k_map.unsqueeze(0)  # (1,H,W)

    # --- source map (dynamic, same as before) ---
    blob = torch.from_numpy(params["_source_blob"]).float().t()  # (H,W) peak=1
    a_out = torch.from_numpy(params["_a_out"]).float()           # (T,)
    if a_out.numel() != T:
        raise ValueError(f"a_out length {a_out.numel()} != T {T}")
    a_out = a_out[:, None, None]  # (T,1,1)

    dt = float(params["dt"])
    A = float(params["init_heat"]) / dt
    source = (A * a_out * blob[None, :, :]).unsqueeze(0)  # (1,T,H,W)

    dx = float(params["dx"])
    dt_min_global = 0.8 * (dx**2 / (8.0 * k_max))
    source_scale = 3000.0 / dt_min_global
    source = (source / source_scale).clamp(0.0, 1.0)       # (1,T,H,W)

    # --- boundary mask (static) ---
    bmask = torch.zeros((1, H, W), dtype=torch.float32)
    bmask[:, 0, :] = 1
    bmask[:, -1, :] = 1
    bmask[:, :, 0] = 1
    bmask[:, :, -1] = 1

    return {"k": k_map, "bmask": bmask, "source": source}  # (1,H,W), (1,H,W), (1,T,H,W)


class VAEDataset(Dataset):
    """
    Flux-only dataset for VAE pretraining.

    Returns per item:
      x0_flux_norm: (2, T, H, W) float32 torch
    """

    def __init__(self, raw_flux: np.ndarray, flux_scale: float, clip: float, T: int, H: int, W: int):
        assert raw_flux.ndim == 5, raw_flux.shape  # (B,T,2,H,W)
        self.raw_flux = raw_flux
        self.flux_scale = float(flux_scale)
        self.clip = float(clip)
        self.T, self.H, self.W = int(T), int(H), int(W)

    def __len__(self):
        return self.raw_flux.shape[0]

    def __getitem__(self, idx):
        f = self.raw_flux[idx]  # (T,2,H,W)
        f_norm = apply_flux_scaling(f, self.flux_scale)
        f_norm = np.clip(f_norm, -self.clip, self.clip)
        x0 = torch.from_numpy(f_norm).permute(1, 0, 2, 3).float()  # (2,T,H,W)
        return x0

class LDMDataset(Dataset):
    """
    Returns per item:
        x0_flux_norm: (2, T, H, W) float32 torch
        cond: {"maps": (3,T,H,W) torch, "vec": (2,) torch}
    """
    def __init__(self, raw_flux: np.ndarray, params_list: list, flux_scale: float, clip: float, T: int, H: int, W: int):
        assert raw_flux.ndim == 5, raw_flux.shape  # (B,T,2,H,W)
        self.raw_flux = raw_flux
        self.params_list = params_list
        self.flux_scale = float(flux_scale)
        self.clip = float(clip)
        self.T, self.H, self.W = int(T), int(H), int(W)

    def __len__(self):
        return len(self.params_list)

    def __getitem__(self, idx):
        # raw_flux: (T,2,H,W) -> normalize -> clip -> (2,T,H,W)
        f = self.raw_flux[idx]  # (T,2,H,W)
        f_norm = apply_flux_scaling(f, self.flux_scale)
        f_norm = np.clip(f_norm, -self.clip, self.clip)
        x0 = torch.from_numpy(f_norm).permute(1, 0, 2, 3).float()  # (2,T,H,W)

        cond = build_cond_from_params(self.params_list[idx], self.T, self.H, self.W)
        return x0, cond

#def collate_fn(batch):
#    """
#    Batch:
#      x0: (B,2,T,H,W)
#      maps: (B,3,T,H,W)
#      OLD: removed vec: (B,2)
#    """
#    x0s, conds = zip(*batch)
#    x0_b = torch.stack(x0s, dim=0)
#    maps_b = torch.stack([c["maps"] for c in conds], dim=0)
#    #vec_b = torch.stack([c["vec"] for c in conds], dim=0)
#    return x0_b, {"maps": maps_b}# , "vec": vec_b}

def collate_fn(batch):
    x0s, conds = zip(*batch)
    x0_b = torch.stack(x0s, dim=0)  # (B,2,T,H,W)

    k_b      = torch.stack([c["k"] for c in conds], dim=0)        # (B,1,H,W)
    bmask_b  = torch.stack([c["bmask"] for c in conds], dim=0)    # (B,1,H,W)
    source_b = torch.stack([c["source"] for c in conds], dim=0)   # (B,1,T,H,W)

    return x0_b, {"k": k_b, "bmask": bmask_b, "source": source_b}

def load_or_generate_heat_flux(H: int, W: int, T: int, B: int, data_root: str = "data/heat_conduction"):
    data_dir = os.path.join(data_root, f"vae_cache_{H}x{W}_T{T}_B{B}")
    flux_path = os.path.join(data_dir, "raw_flux.npy")
    params_path = os.path.join(data_dir, "params_list.pkl")

    if os.path.exists(flux_path) and os.path.exists(params_path):
        print("Loading cached heat data...")
        raw_flux = np.load(flux_path)  # (B,T,2,H,W)
        with open(params_path, "rb") as f:
            params_list = pickle.load(f)
    else:
        print("Generating heat conduction data...")
        _raw_obs, raw_flux, params_list = generate_new_heat_data(
            Nx=W, Ny=H, max_samples=B, return_params=True, return_flux=True
        )
        os.makedirs(data_dir, exist_ok=True)
        np.save(flux_path, raw_flux)
        with open(params_path, "wb") as f:
            pickle.dump(params_list, f)
    return raw_flux, params_list

def ldm_dataloader(
    raw_flux: np.ndarray,
    params_list: list,
    flux_scale: float,
    clip: float,
    T: int,
    H: int,
    W: int,
    batch_size: int,
    num_workers: int,
    shuffle: bool = True,
    pin_memory_device: Optional[str] = None,
):
    """Dataloader for Latent Diffusion Model training (using conditioning)."""
    ds = LDMDataset(raw_flux, params_list, flux_scale=flux_scale, clip=clip, T=T, H=H, W=W)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        pin_memory_device=pin_memory_device,
        drop_last=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
        collate_fn=collate_fn,
    )
    return ds, dl

def vae_dataloader(
    raw_flux: np.ndarray,
    flux_scale: float,
    clip: float,
    T: int,
    H: int,
    W: int,
    batch_size: int,
    num_workers: int,
    shuffle: bool = True,
    drop_last: bool = True,
):
    """Dataloader for VAE training (no conditioning)."""
    ds = VAEDataset(raw_flux, flux_scale=flux_scale, clip=clip, T=T, H=H, W=W)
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
