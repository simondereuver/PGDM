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

def _norm01(x, lo, hi, eps=1e-12):
    return (x - lo) / (hi - lo + eps)

def build_cond_from_params(params: dict, T: int, H: int, W: int, debug_cond: bool = False) -> dict:
    """
    Returns:
      maps: (C,H,W) float32
      vec:  (D,) float32

    Channels (C):
      0: k_map          in [0,1]
      1: logk_map       in [0,1]
      2: invk_map       in [0,1]   (1/k normalized)
      3: gradk_mag      in [0,1]   (approx)
      4: blob_bin       in {0,1}
      5: blob_sdist     in [-1,1]  (signed distance / max(H,W))
      6: radial_map     in [0,1]   (distance from blob center / maxR)
      7: source_map     ~ forcing map (spower_norm * blob_norm * H*W), roughly O(1)

    Vector (D):
      [spower_norm, r_norm, mean_k, std_k, area_frac, source_density]
    """
    # ---- raw arrays ----
    k_np = np.asarray(params["k"], dtype=np.float32)                 # (H,W)
    blob_np = np.asarray(params["blob_mask"], dtype=np.float32)      # (H,W) 0/1

    # safety
    assert k_np.shape == (H, W), (k_np.shape, H, W)
    assert blob_np.shape == (H, W), (blob_np.shape, H, W)

    # ---- base maps ----
    k = torch.from_numpy(k_np).float()  # (H,W)
    blob = torch.from_numpy((blob_np > 0).astype(np.float32)).float()  # (H,W)

    # k in [0,1]
    k_map = _norm01(k, K_MIN_ALLOWED, K_MAX_ALLOWED).clamp(0.0, 1.0)  # (H,W)

    # log(k) in [0,1]
    logk = torch.log(k.clamp(min=1e-6))
    logk_lo = float(math.log(K_MIN_ALLOWED))
    logk_hi = float(math.log(K_MAX_ALLOWED))
    logk_map = _norm01(logk, logk_lo, logk_hi).clamp(0.0, 1.0)

    # 1/k in [0,1]
    invk = (1.0 / k.clamp(min=1e-6))
    invk_lo = 1.0 / float(K_MAX_ALLOWED)
    invk_hi = 1.0 / float(K_MIN_ALLOWED)
    invk_map = _norm01(invk, invk_lo, invk_hi).clamp(0.0, 1.0)

    # grad |∇k| (very cheap finite diffs), normalize by a rough cap
    # torch.gradient exists, but keep it simple:
    k_pad = torch.nn.functional.pad(k_map[None, None], (1,1,1,1), mode="replicate")[0,0]  # (H+2,W+2)
    dx = 0.5 * (k_pad[1:-1, 2:] - k_pad[1:-1, :-2])
    dy = 0.5 * (k_pad[2:, 1:-1] - k_pad[:-2, 1:-1])
    gradk_mag = torch.sqrt(dx*dx + dy*dy)
    # normalize: in practice gradk_mag is small; use a soft scale
    gradk_mag = (gradk_mag / (gradk_mag.max() + 1e-12)).clamp(0.0, 1.0)

    # ---- blob center + radius ----
    # center-of-mass (works even if later you randomize position)
    ys, xs = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    m = blob.sum().clamp(min=1.0)
    cy = (ys.float() * blob).sum() / m
    cx = (xs.float() * blob).sum() / m

    # effective radius from area (safer than trusting r_pix if you change generation)
    area = float(m.item())
    r_eff = math.sqrt(area / math.pi)  # in pixels

    # radial distance (0..1)
    dist = torch.sqrt((xs.float() - cx)**2 + (ys.float() - cy)**2)  # (H,W)
    maxR = float(torch.sqrt(torch.tensor((H-1)**2 + (W-1)**2)).item())
    radial_map = (dist / (maxR + 1e-12)).clamp(0.0, 1.0)

    # signed distance-ish: (dist - r_eff) normalized to [-1,1]
    sdist = (dist - float(r_eff)) / (maxR + 1e-12)
    blob_sdist = sdist.clamp(-1.0, 1.0)

    # ---- spower ----
    spower = float(params.get("source_power", 0.0))
    spower_max = float(params.get("source_power_max", max(spower, 1e-12)))
    spower_norm = float(np.clip(spower / (spower_max + 1e-12), 0.0, 1.0))

    # blob_norm (sums to 1) for source map

    blob_norm_np = params.get("blob_norm", None)
    if blob_norm_np is None:
        blob_norm = blob / (blob.sum() + 1e-12)
    else:
        blob_norm = torch.from_numpy(np.asarray(blob_norm_np, dtype=np.float32)).float()

    #blob_norm = blob / (blob.sum() + 1e-12)  # (H,W)

    # source map: scale so values aren’t tiny (multiply by H*W)
    #source_map = (spower_norm * blob_norm * float(H*W)).clamp(0.0, 10.0)  # (H,W)

    # ---- vector features ----
    mean_k = float(k_map.mean().item())
    std_k  = float(k_map.std().item())

    # if you stored r_pix_minmax in params:
    r_norm = 0.0
    if "blob_radius_pix" in params and "r_pix_minmax" in params:
        r = float(params["blob_radius_pix"])
        r0, r1 = params["r_pix_minmax"]
        r_norm = float(np.clip((r - r0) / (float(r1 - r0) + 1e-12), 0.0, 1.0))

    area_frac = float(area / float(H * W))
    source_density = float(spower_norm / (area_frac + 1e-12))  # strong driver of gradients

    cx, cy = params.get("source_pos_xy", (W//2, H//2))
    cx_norm = float(cx) / float(W - 1)
    cy_norm = float(cy) / float(H - 1)
    
    vec = torch.tensor(
        [spower_norm, r_norm, mean_k, std_k, area_frac, source_density, cx_norm, cy_norm],
        dtype=torch.float32
    )  # (6,)

    # ---- stack maps ----
    maps = torch.stack([
        k_map,
        logk_map,
        invk_map,
        gradk_mag,
        blob,
        blob_sdist,
        radial_map,
        #source_map,
        blob_norm,
    ], dim=0).float()  # (C,H,W)

    if debug_cond:
        print("[cond] maps", tuple(maps.shape), "vec", tuple(vec.shape))
        for i, name in enumerate(["k","logk","invk","gradk","blob","sdist","radial","source"]):
            mm = maps[i]
            print(f"  {name:>6s}: min={float(mm.min()):+.3f} max={float(mm.max()):+.3f} mean={float(mm.mean()):+.3f}")
        print("  vec:", vec.tolist())

    return {
        "maps": maps,
        "vec": vec,
        "k": k_map.unsqueeze(0),
        "orig_k": k.unsqueeze(0),
        "blob": blob.unsqueeze(0),
        "blob_norm": blob_norm.unsqueeze(0),   # add this
        "spower": torch.tensor([spower_norm], dtype=torch.float32),
        "orig_spower": torch.tensor([spower], dtype=torch.float32),
    }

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
    save_every: int = 128,   # make explicit so cache is consistent if you change it later
    seed: int = 0,
    generation_chunk_size: int = 32,
):
    data_dir = os.path.join(data_root, f"vae_cache_test_new_cond_blob_size_{H}x{W}_T{T}_B{B}")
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
        shape=(B, T, 4, H, W),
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

    maps_b = torch.stack([c["maps"] for c in conds], dim=0)  # (B,C,H,W)
    vec_b  = torch.stack([c["vec"]  for c in conds], dim=0)  # (B,D)

    # keep legacy too if you want debugging
    k_b    = torch.stack([c["k"] for c in conds], dim=0)          # (B,1,H,W)
    o_k_b = torch.stack([c["orig_k"] for c in conds], dim=0)
    blob_b = torch.stack([c["blob"] for c in conds], dim=0)       # (B,1,H,W)
    sp_b   = torch.stack([c["spower"] for c in conds], dim=0)     # (B,1)
    o_sp_b   = torch.stack([c["orig_spower"] for c in conds], dim=0)     # (B,1)
    blob_norm_b = torch.stack([c["blob_norm"] for c in conds], dim=0)

    cond_b = {"maps": maps_b, "vec": vec_b, "k": k_b, "blob": blob_b, "blob_norm": blob_norm_b, "spower": sp_b,"orig_k": o_k_b, "orig_spower": o_sp_b}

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
