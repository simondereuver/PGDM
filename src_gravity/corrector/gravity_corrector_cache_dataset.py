from __future__ import annotations

import os
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset


class GravityCorrectorCacheDataset(Dataset):
    """
    Lazy memmap-backed dataset for gravity corrector training.

    Stored arrays:
      phi_pred_phys : (B, 1, T, H, W)
      phi_gt_phys   : (B, 1, T, H, W)
      positions_gt  : (B, T, 2, 2)
      cond_maps     : (B, Cmap, H, W)
      cond_vec      : (B, D)
      masses        : (B, 2)
      init_pos      : (B, 2, 2)
      init_vel      : (B, 2, 2)
    """

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir

        meta_path = os.path.join(cache_dir, "meta.pkl")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Missing cache metadata: {meta_path}")

        with open(meta_path, "rb") as f:
            self.meta = pickle.load(f)

        self.phi_pred_phys = np.load(os.path.join(cache_dir, "phi_pred_phys.npy"), mmap_mode="r")
        self.phi_gt_phys = np.load(os.path.join(cache_dir, "phi_gt_phys.npy"), mmap_mode="r")
        self.positions_gt = np.load(os.path.join(cache_dir, "positions_gt.npy"), mmap_mode="r")
        self.cond_maps = np.load(os.path.join(cache_dir, "cond_maps.npy"), mmap_mode="r")
        self.cond_vec = np.load(os.path.join(cache_dir, "cond_vec.npy"), mmap_mode="r")
        self.masses = np.load(os.path.join(cache_dir, "masses.npy"), mmap_mode="r")
        self.init_pos = np.load(os.path.join(cache_dir, "init_pos.npy"), mmap_mode="r")
        self.init_vel = np.load(os.path.join(cache_dir, "init_vel.npy"), mmap_mode="r")

        self.n = int(self.phi_pred_phys.shape[0])

    def __len__(self):
        return self.n

    def __getitem__(self, idx: int):
        phi_pred_phys = torch.from_numpy(np.asarray(self.phi_pred_phys[idx]).copy()).float()
        phi_gt_phys = torch.from_numpy(np.asarray(self.phi_gt_phys[idx]).copy()).float()
        positions_gt = torch.from_numpy(np.asarray(self.positions_gt[idx]).copy()).float()

        cond = {
            "maps": torch.from_numpy(np.asarray(self.cond_maps[idx]).copy()).float(),
            "vec": torch.from_numpy(np.asarray(self.cond_vec[idx]).copy()).float(),
            "masses": torch.from_numpy(np.asarray(self.masses[idx]).copy()).float(),
            "init_pos": torch.from_numpy(np.asarray(self.init_pos[idx]).copy()).float(),
            "init_vel": torch.from_numpy(np.asarray(self.init_vel[idx]).copy()).float(),
        }
        return phi_pred_phys, phi_gt_phys, cond, positions_gt