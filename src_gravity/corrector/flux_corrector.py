from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def _best_num_groups(ch: int) -> int:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class ResBlock3D(nn.Module):
    def __init__(self, ch: int, dropout: float = 0.0):
        super().__init__()
        g = _best_num_groups(ch)
        self.norm1 = nn.GroupNorm(g, ch)
        self.conv1 = nn.Conv3d(ch, ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(g, ch)
        self.dropout = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv3d(ch, ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return x + h


@dataclass
class FluxCorrectorConfig:
    flux_ch: int = 4
    cond_map_ch: int = 8
    cond_vec_dim: int = 8
    vec_embed_ch: int = 16
    base_ch: int = 64
    depth: int = 6
    dropout: float = 0.0


class FluxCorrector3D(nn.Module):
    """
    Residual corrector in physical flux space.

    Input:
      flux_in_phys : (B, C, T, H, W)
      cond["maps"] : (B, Cmap, H, W)
      cond["vec"]  : (B, D)

    Output:
      flux_corr_phys : (B, C, T, H, W)

    The model predicts delta_q and returns q_in + delta_q.
    """
    def __init__(self, cfg: FluxCorrectorConfig = FluxCorrectorConfig()):
        super().__init__()
        self.cfg = cfg

        self.vec_proj = nn.Sequential(
            nn.Linear(cfg.cond_vec_dim, cfg.vec_embed_ch),
            nn.SiLU(),
            nn.Linear(cfg.vec_embed_ch, cfg.vec_embed_ch),
        )

        in_ch = cfg.flux_ch + cfg.cond_map_ch + cfg.vec_embed_ch

        self.in_conv = nn.Conv3d(in_ch, cfg.base_ch, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [ResBlock3D(cfg.base_ch, dropout=cfg.dropout) for _ in range(cfg.depth)]
        )
        self.out_norm = nn.GroupNorm(_best_num_groups(cfg.base_ch), cfg.base_ch)
        self.out_conv = nn.Conv3d(cfg.base_ch, cfg.flux_ch, kernel_size=3, padding=1)

        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def _cond_volume(self, cond: Dict[str, torch.Tensor], T: int, H: int, W: int) -> torch.Tensor:
        if "maps" not in cond or "vec" not in cond:
            raise KeyError("cond must contain 'maps' and 'vec'")

        maps = cond["maps"].float()  # (B, Cmap, H, W)
        vec = cond["vec"].float()    # (B, D)

        if maps.ndim != 4:
            raise ValueError(f"cond['maps'] must be (B,C,H,W), got {tuple(maps.shape)}")
        if vec.ndim != 2:
            raise ValueError(f"cond['vec'] must be (B,D), got {tuple(vec.shape)}")

        if maps.shape[-2:] != (H, W):
            raise ValueError(f"cond['maps'] spatial mismatch: got {tuple(maps.shape[-2:])}, expected {(H, W)}")

        maps_t = maps.unsqueeze(2).expand(-1, -1, T, -1, -1)  # (B,Cmap,T,H,W)

        vec_e = self.vec_proj(vec)  # (B, Cvec)
        vec_t = vec_e[:, :, None, None, None].expand(-1, -1, T, H, W)

        return torch.cat([maps_t, vec_t], dim=1)

    def forward(self, flux_in_phys: torch.Tensor, cond: Dict[str, torch.Tensor]) -> torch.Tensor:
        if flux_in_phys.ndim != 5:
            raise ValueError(f"flux_in_phys must be (B,C,T,H,W), got {tuple(flux_in_phys.shape)}")

        B, C, T, H, W = flux_in_phys.shape
        if C != self.cfg.flux_ch:
            raise ValueError(f"Expected C={self.cfg.flux_ch}, got C={C}")

        cond_vol = self._cond_volume(cond, T=T, H=H, W=W)
        x = torch.cat([flux_in_phys.float(), cond_vol.to(flux_in_phys.device)], dim=1)

        h = self.in_conv(x)
        for blk in self.blocks:
            h = blk(h)

        delta = self.out_conv(F.silu(self.out_norm(h)))
        return flux_in_phys + delta


@torch.no_grad()
def apply_flux_corrector(
    corrector: FluxCorrector3D,
    flux_phys: torch.Tensor,
    cond: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """
    Convenience wrapper.
    flux_phys: (B,C,T,H,W) physical flux
    """
    corrector.eval()
    return corrector(flux_phys, cond)