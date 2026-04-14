from __future__ import annotations

import os
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.ns_face_packing import pack_uv_faces_p_valid_mask_from_obstacle_mask


class CorrectorCacheNSDataset(Dataset):
    """
    Lazy memmap-backed dataset for Navier-Stokes uv_faces_p corrector training.

    Stored arrays:
      field_pred_phys : (B, 3, T, H+1, W+1)
      field_gt_phys   : (B, 3, T, H+1, W+1)
      cond_maps       : (B, Cmap, H, W)
      cond_vec        : (B, D)
      raw_mask        : (B, 1, H, W)
      raw_sdf         : (B, 1, H, W)
      orig_u_in       : (B, 1)
      orig_mu         : (B, 1)
      orig_rho        : (B, 1)

    Returns:
      field_pred_phys, field_gt_phys, cond, valid_mask
    where:
      valid_mask: (3, H+1, W+1)
        - u_face valid on full native u-face support
        - v_face valid on full native v-face support
        - p_center valid only on fluid center cells
    """

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir

        meta_path = os.path.join(cache_dir, "meta.pkl")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Missing cache metadata: {meta_path}")

        with open(meta_path, "rb") as f:
            self.meta = pickle.load(f)

        self.field_pred_phys = np.load(os.path.join(cache_dir, "field_pred_phys.npy"), mmap_mode="r")
        self.field_gt_phys = np.load(os.path.join(cache_dir, "field_gt_phys.npy"), mmap_mode="r")
        self.cond_maps = np.load(os.path.join(cache_dir, "cond_maps.npy"), mmap_mode="r")
        self.cond_vec = np.load(os.path.join(cache_dir, "cond_vec.npy"), mmap_mode="r")
        self.raw_mask = np.load(os.path.join(cache_dir, "raw_mask.npy"), mmap_mode="r")
        self.raw_sdf = np.load(os.path.join(cache_dir, "raw_sdf.npy"), mmap_mode="r")
        self.orig_u_in = np.load(os.path.join(cache_dir, "orig_u_in.npy"), mmap_mode="r")
        self.orig_mu = np.load(os.path.join(cache_dir, "orig_mu.npy"), mmap_mode="r")
        self.orig_rho = np.load(os.path.join(cache_dir, "orig_rho.npy"), mmap_mode="r")

        self.n = int(self.field_pred_phys.shape[0])

        self.H = int(self.meta["H"])
        self.W = int(self.meta["W"])
        self.T = int(self.meta["T"])

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        field_pred_phys = torch.from_numpy(np.asarray(self.field_pred_phys[idx]).copy()).float()
        field_gt_phys = torch.from_numpy(np.asarray(self.field_gt_phys[idx]).copy()).float()

        raw_mask_np = np.asarray(self.raw_mask[idx]).copy().astype(np.uint8)   # (1,H,W)
        raw_sdf_np = np.asarray(self.raw_sdf[idx]).copy().astype(np.float32)   # (1,H,W)

        cond = {
            "maps": torch.from_numpy(np.asarray(self.cond_maps[idx]).copy()).float(),
            "vec": torch.from_numpy(np.asarray(self.cond_vec[idx]).copy()).float(),
            "raw_mask": torch.from_numpy(raw_mask_np).float(),
            "raw_sdf": torch.from_numpy(raw_sdf_np).float(),
            "orig_u_in": torch.from_numpy(np.asarray(self.orig_u_in[idx]).copy()).float(),
            "orig_mu": torch.from_numpy(np.asarray(self.orig_mu[idx]).copy()).float(),
            "orig_rho": torch.from_numpy(np.asarray(self.orig_rho[idx]).copy()).float(),
        }

        obstacle_mask = raw_mask_np[0].astype(bool)  # (H,W)
        valid_mask_np = pack_uv_faces_p_valid_mask_from_obstacle_mask(
            obstacle_mask,
            pad_to_hw=None,
            pad_multiple=None,
            dtype=np.float32,
        )  # (3,H+1,W+1)

        valid_mask = torch.from_numpy(valid_mask_np).float()
        return field_pred_phys, field_gt_phys, cond, valid_mask