from __future__ import annotations

import os
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset


class CorrectorCacheDataset(Dataset):
    """
    Lazy memmap-backed dataset for physical-space corrector training.

    Stored arrays:
      flux_pred_phys : (B, 4, T, H, W)
      flux_gt_phys   : (B, 4, T, H, W)
      raw_T          : (B, 1, T, H, W)
      cond_maps      : (B, Cmap, H, W)
      cond_vec       : (B, D)
      orig_k         : (B, 1, H, W)
      blob_norm      : (B, 1, H, W)
      orig_spower    : (B, 1)
    """

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir

        meta_path = os.path.join(cache_dir, "meta.pkl")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Missing cache metadata: {meta_path}")

        with open(meta_path, "rb") as f:
            self.meta = pickle.load(f)

        self.flux_pred_phys = np.load(os.path.join(cache_dir, "flux_pred_phys.npy"), mmap_mode="r")
        self.flux_gt_phys = np.load(os.path.join(cache_dir, "flux_gt_phys.npy"), mmap_mode="r")
        self.raw_T = np.load(os.path.join(cache_dir, "raw_T.npy"), mmap_mode="r")
        self.cond_maps = np.load(os.path.join(cache_dir, "cond_maps.npy"), mmap_mode="r")
        self.cond_vec = np.load(os.path.join(cache_dir, "cond_vec.npy"), mmap_mode="r")
        self.orig_k = np.load(os.path.join(cache_dir, "orig_k.npy"), mmap_mode="r")
        self.blob_norm = np.load(os.path.join(cache_dir, "blob_norm.npy"), mmap_mode="r")
        self.orig_spower = np.load(os.path.join(cache_dir, "orig_spower.npy"), mmap_mode="r")

        self.n = int(self.flux_pred_phys.shape[0])

    def __len__(self):
        return self.n

    def __getitem__(self, idx: int):
        flux_pred_phys = torch.from_numpy(np.asarray(self.flux_pred_phys[idx]).copy()).float()
        flux_gt_phys = torch.from_numpy(np.asarray(self.flux_gt_phys[idx]).copy()).float()
        raw_T = torch.from_numpy(np.asarray(self.raw_T[idx]).copy()).float()

        cond = {
            "maps": torch.from_numpy(np.asarray(self.cond_maps[idx]).copy()).float(),
            "vec": torch.from_numpy(np.asarray(self.cond_vec[idx]).copy()).float(),
            "orig_k": torch.from_numpy(np.asarray(self.orig_k[idx]).copy()).float(),
            "blob_norm": torch.from_numpy(np.asarray(self.blob_norm[idx]).copy()).float(),
            "orig_spower": torch.from_numpy(np.asarray(self.orig_spower[idx]).copy()).float(),
        }
        return flux_pred_phys, flux_gt_phys, cond, raw_T