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
class PotentialCorrectorConfig:
    field_ch: int = 1
    cond_map_ch: int = 8
    cond_vec_dim: int = 10
    vec_embed_ch: int = 16
    base_ch: int = 64
    depth: int = 6
    dropout: float = 0.0


class PotentialCorrector3D(nn.Module):
    """
    Residual corrector in physical potential space.

    Input:
      phi_in_phys   : (B, C, T, H, W)
      cond["maps"]  : (B, Cmap, H, W)
      cond["vec"]   : (B, D)

    Output:
      phi_corr_phys : (B, C, T, H, W)

    The model predicts delta_phi and returns phi_in + delta_phi.
    """
    def __init__(self, cfg: PotentialCorrectorConfig = PotentialCorrectorConfig()):
        super().__init__()
        self.cfg = cfg

        self.vec_proj = nn.Sequential(
            nn.Linear(cfg.cond_vec_dim, cfg.vec_embed_ch),
            nn.SiLU(),
            nn.Linear(cfg.vec_embed_ch, cfg.vec_embed_ch),
        )

        in_ch = cfg.field_ch + cfg.cond_map_ch + cfg.vec_embed_ch

        self.in_conv = nn.Conv3d(in_ch, cfg.base_ch, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [ResBlock3D(cfg.base_ch, dropout=cfg.dropout) for _ in range(cfg.depth)]
        )
        self.out_norm = nn.GroupNorm(_best_num_groups(cfg.base_ch), cfg.base_ch)
        self.out_conv = nn.Conv3d(cfg.base_ch, cfg.field_ch, kernel_size=3, padding=1)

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
            raise ValueError(
                f"cond['maps'] spatial mismatch: got {tuple(maps.shape[-2:])}, expected {(H, W)}"
            )

        maps_t = maps.unsqueeze(2).expand(-1, -1, T, -1, -1)  # (B,Cmap,T,H,W)

        vec_e = self.vec_proj(vec)  # (B,Cvec)
        vec_t = vec_e[:, :, None, None, None].expand(-1, -1, T, H, W)

        return torch.cat([maps_t, vec_t], dim=1)

    def forward(self, phi_in_phys: torch.Tensor, cond: Dict[str, torch.Tensor]) -> torch.Tensor:
        if phi_in_phys.ndim != 5:
            raise ValueError(f"phi_in_phys must be (B,C,T,H,W), got {tuple(phi_in_phys.shape)}")

        B, C, T, H, W = phi_in_phys.shape
        if C != self.cfg.field_ch:
            raise ValueError(f"Expected C={self.cfg.field_ch}, got C={C}")

        cond_vol = self._cond_volume(cond, T=T, H=H, W=W)
        x = torch.cat([phi_in_phys.float(), cond_vol.to(phi_in_phys.device)], dim=1)

        h = self.in_conv(x)
        for blk in self.blocks:
            h = blk(h)

        delta = self.out_conv(F.silu(self.out_norm(h)))
        return phi_in_phys + delta


@torch.no_grad()
def apply_potential_corrector(
    corrector: PotentialCorrector3D,
    phi_phys: torch.Tensor,
    cond: Dict[str, torch.Tensor],
) -> torch.Tensor:
    corrector.eval()
    return corrector(phi_phys, cond)