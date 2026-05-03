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
class NSFieldCorrectorConfig:
    field_ch: int = 3
    cond_map_ch: int = 5
    cond_vec_dim: int = 3
    vec_embed_ch: int = 16
    base_ch: int = 64
    depth: int = 6
    dropout: float = 0.0


class NSFieldCorrector3D(nn.Module):
    """
    Residual corrector on a native common NS canvas.

    Native common canvas contract (minimal):
      input/output shape: (B, 3, T, H+1, W+1)

      ch0 = u_faces   written into [:H,   :W+1]
      ch1 = v_faces   written into [:H+1, :W]
      ch2 = p_center  written into [:H,   :W]

    Conditioning:
      cond["maps"] : (B, 5, H, W)   [mask, sdf, inflow, x_rel, y_rel]
      cond["vec"]  : (B, 3)
    """

    def __init__(self, cfg: NSFieldCorrectorConfig = NSFieldCorrectorConfig()):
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

    def _maps_to_canvas(self, maps: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
        """
        maps: (B,C,H,W) on center grid
        returns maps lifted to the native common canvas spatial size.
        """
        if maps.ndim != 4:
            raise ValueError(f"maps must be (B,C,H,W), got {tuple(maps.shape)}")

        h0, w0 = maps.shape[-2], maps.shape[-1]
        if (h0, w0) == (target_h, target_w):
            return maps

        # Common case for the native NS canvas: (H,W) -> (H+1,W+1)
        if (h0 + 1, w0 + 1) == (target_h, target_w):
            return F.pad(maps, pad=(0, 1, 0, 1), mode="replicate")

        # Fallback
        return F.interpolate(maps, size=(target_h, target_w), mode="bilinear", align_corners=False)

    def _cond_volume(self, cond: Dict[str, torch.Tensor], T: int, Hc: int, Wc: int) -> torch.Tensor:
        if "maps" not in cond or "vec" not in cond:
            raise KeyError("cond must contain 'maps' and 'vec'")

        maps = cond["maps"].float()   # (B,Cmap,H,W)
        vec = cond["vec"].float()     # (B,D)

        if maps.shape[1] != self.cfg.cond_map_ch:
            raise ValueError(
                f"cond['maps'] channel mismatch: expected {self.cfg.cond_map_ch}, got {maps.shape[1]}"
            )
        if vec.shape[1] != self.cfg.cond_vec_dim:
            raise ValueError(
                f"cond['vec'] dim mismatch: expected {self.cfg.cond_vec_dim}, got {vec.shape[1]}"
            )

        maps_canvas = self._maps_to_canvas(maps, target_h=Hc, target_w=Wc)   # (B,Cmap,Hc,Wc)
        maps_t = maps_canvas.unsqueeze(2).expand(-1, -1, T, -1, -1)          # (B,Cmap,T,Hc,Wc)

        vec_e = self.vec_proj(vec)                                            # (B,Cvec)
        vec_t = vec_e[:, :, None, None, None].expand(-1, -1, T, Hc, Wc)      # (B,Cvec,T,Hc,Wc)

        return torch.cat([maps_t, vec_t], dim=1)

    def forward(self, field_in_phys: torch.Tensor, cond: Dict[str, torch.Tensor]) -> torch.Tensor:
        if field_in_phys.ndim != 5:
            raise ValueError(f"field_in_phys must be (B,C,T,H,W), got {tuple(field_in_phys.shape)}")

        B, C, T, Hc, Wc = field_in_phys.shape
        if C != self.cfg.field_ch:
            raise ValueError(f"Expected C={self.cfg.field_ch}, got C={C}")

        cond_vol = self._cond_volume(cond, T=T, Hc=Hc, Wc=Wc).to(device=field_in_phys.device)
        x = torch.cat([field_in_phys.float(), cond_vol.float()], dim=1)

        h = self.in_conv(x)
        for blk in self.blocks:
            h = blk(h)

        delta = self.out_conv(F.silu(self.out_norm(h))).float()
        return field_in_phys.float() + delta


@torch.no_grad()
def apply_ns_field_corrector(
    corrector: NSFieldCorrector3D,
    field_phys: torch.Tensor,
    cond: Dict[str, torch.Tensor],
) -> torch.Tensor:
    corrector.eval()
    return corrector(field_phys, cond)

