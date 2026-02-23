# src/data/hc_dataloader.py
import os
import pickle
import math
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from typing import Optional

from src.equations.heat_conduction.params import (
    generate_new_heat_data,
    K_MIN_ALLOWED,
    K_MAX_ALLOWED,
)

from src.data.scaling import FluxScaler

def build_cond_from_params(params: dict, T: int, H: int, W: int, debug_cond: bool = False) -> dict:
    """
    Cross-attn conditioning (STATIC):
        k:      (1,H,W) normalized 0..1
        blob:   (1,H,W) binary geometry (0/1) carries size+position
        spower: (1,)    normalized 0..1 (source power scalar)
    """
    k_np = params["k"]                 # (H,W)
    blob_mask_np = params["blob_mask"] # (H,W) binary

    k = torch.from_numpy(k_np).float()
    blob = torch.from_numpy(blob_mask_np).float()

    # --- k map normalized 0..1 ---
    k_map = ((k - K_MIN_ALLOWED) / (K_MAX_ALLOWED - K_MIN_ALLOWED)).clamp(0.0, 1.0).unsqueeze(0)  # (1,H,W)

    # --- blob geometry (binary) ---
    blob = (blob > 0).float().unsqueeze(0)  # (1,H,W)

    # --- source power scalar normalized 0..1 ---
    spower = float(params.get("source_power", 0.0))
    spower_max = float(params.get("source_power_max", max(spower, 1e-12)))
    spower_norm = np.clip(spower / spower_max, 0.0, 1.0)
    spower_t = torch.tensor([spower_norm], dtype=torch.float32)

    if debug_cond:
        print("[cond] k_map", tuple(k_map.shape), "min/max", float(k_map.min()), float(k_map.max()), "mean", float(k_map.mean()))
        print("[cond] blob", tuple(blob.shape), "sum", float(blob.sum()), "nz_frac", float((blob > 0).float().mean()))
        print("[cond] spower", tuple(spower_t.shape), "val", float(spower_t.item()))

    return {"k": k_map, "blob": blob, "spower": spower_t}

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
            cond: {"k":(1,H,W), "blob":(1,H,W), "spower":(1,)}
            T_gt: (1, T, H, W) optional (used only when physics is enabled)
    """
    def __init__(
        self,
        raw_flux: np.ndarray,
        raw_T: np.ndarray | None,
        params_list: list,
        scaler: FluxScaler,
        T: int,
        H: int,
        W: int
    ):
        assert raw_flux.ndim == 5, raw_flux.shape  # (B,T,2,H,W)
        if raw_T is not None:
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

        T_gt = None
        if self.raw_T is not None:
            # Physics ON mode (currently disabled in training script)
            T_gt_np = np.asarray(self.raw_T[idx])
            T_gt_np = np.ascontiguousarray(T_gt_np.copy())
            T_gt = torch.from_numpy(T_gt_np).permute(1, 0, 2, 3)  # (1,T,H,W)

        cond = build_cond_from_params(self.params_list[idx], self.T, self.H, self.W)
        # ---- DEBUG: verify cond differs across indices ----
        debug = (idx < 3)
        if debug:  # small spam limit
            print(f"[LDMDataset] idx={idx} x0 {tuple(x0.shape)}")
            print("  k:", tuple(cond["k"].shape), "mean", float(cond["k"].mean()))
            print("  blob:", tuple(cond["blob"].shape), "sum", float(cond["blob"].sum()))

        if T_gt is None:
            return x0, cond
        return x0, cond, T_gt

def load_or_generate_heat_flux(
    H: int,
    W: int,
    T: int,
    B: int,
    data_root: str = "data/heat_conduction",
    include_T: bool = False,
    save_every: int = 4,   # make explicit so cache is consistent if you change it later
    seed: int = 0,
    generation_chunk_size: int = 32,
):
    data_dir = os.path.join(data_root, f"vae_cache_test_new_cond_{H}x{W}_T{T}_B{B}")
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

    print("Generating heat conduction data (chunked to avoid OOM)...")
    os.makedirs(data_dir, exist_ok=True)

    chunk = max(1, int(generation_chunk_size))
    flux_mm = np.lib.format.open_memmap(
        flux_path,
        mode="w+",
        dtype=np.float32,
        shape=(B, T, 2, H, W),
    )
    T_mm = None
    if include_T:
        T_mm = np.lib.format.open_memmap(
            T_path,
            mode="w+",
            dtype=np.float32,
            shape=(B, T, 1, H, W),
        )

    params_list = []
    for start in range(0, B, chunk):
        b_chunk = min(chunk, B - start)
        end = start + b_chunk
        print(f"  chunk {start}:{end} / {B}")

        data_chunk, flux_chunk, params_chunk = generate_new_heat_data(
            Nx=W,
            Ny=H,
            max_samples=b_chunk,
            time_steps=T,
            save_every=save_every,
            return_params=True,
            return_flux=True,
            seed=seed + start,
        )

        flux_mm[start:end] = flux_chunk.astype(np.float32, copy=False)
        if include_T and T_mm is not None:
            T_mm[start:end] = data_chunk[:, :, 0:1].astype(np.float32, copy=False)

        params_list.extend(params_chunk)

        del data_chunk, flux_chunk, params_chunk

    flux_mm.flush()
    if T_mm is not None:
        T_mm.flush()

    with open(params_path, "wb") as f:
        pickle.dump(params_list, f)

    raw_flux = np.load(flux_path, mmap_mode="r")
    if include_T:
        raw_T = np.load(T_path, mmap_mode="r")
        return raw_flux, raw_T, params_list

    return raw_flux, params_list


def collate_fn_ldm_T(batch):
    has_T = (len(batch[0]) == 3)
    if has_T:
        x0s, conds, Ts = zip(*batch)
        T_b = torch.stack(Ts, dim=0)   # (B,1,T,H,W)
    else:
        x0s, conds = zip(*batch)

    x0_b = torch.stack(x0s, dim=0)  # (B,2,T,H,W)

    k_b    = torch.stack([c["k"] for c in conds], dim=0)       # (B,1,H,W)
    blob_b = torch.stack([c["blob"] for c in conds], dim=0)    # (B,1,H,W)
    sp_b   = torch.stack([c["spower"] for c in conds], dim=0)  # (B,1)

    cond_b = {"k": k_b, "blob": blob_b, "spower": sp_b}
    if has_T:
        return x0_b, cond_b, T_b
    return x0_b, cond_b

def ldm_dataloader(
    raw_flux: np.ndarray,
    raw_T: np.ndarray | None,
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
        collate_fn=collate_fn_ldm_T,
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
