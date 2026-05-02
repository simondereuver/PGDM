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


class ResBlock1D(nn.Module):
    def __init__(self, ch: int, dropout: float = 0.0):
        super().__init__()
        g = _best_num_groups(ch)
        self.norm1 = nn.GroupNorm(g, ch)
        self.conv1 = nn.Conv1d(ch, ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(g, ch)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return x + h


@dataclass
class TrajectoryCorrectorConfig:
    traj_dim: int = 4          # flattened (2 bodies, xy) per frame
    cond_map_ch: int = 2
    cond_vec_dim: int = 10
    cond_map_embed_ch: int = 32
    vec_embed_ch: int = 32
    hidden_ch: int = 128
    depth: int = 6
    dropout: float = 0.0


class TrajectoryCorrector1D(nn.Module):
    """
    Residual corrector in trajectory space.

    Input:
      traj_in     : (B, T, 2, 2)
      cond["maps"]: (B, 2, H, W)
      cond["vec"] : (B, 10)

    Output:
      traj_corr   : (B, T, 2, 2)

    The model predicts a delta trajectory and returns traj_in + delta.
    """
    def __init__(self, cfg: TrajectoryCorrectorConfig = TrajectoryCorrectorConfig()):
        super().__init__()
        self.cfg = cfg

        self.map_encoder = nn.Sequential(
            nn.Conv2d(cfg.cond_map_ch, cfg.cond_map_embed_ch, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(cfg.cond_map_embed_ch, cfg.cond_map_embed_ch, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.vec_proj = nn.Sequential(
            nn.Linear(cfg.cond_vec_dim, cfg.vec_embed_ch),
            nn.SiLU(),
            nn.Linear(cfg.vec_embed_ch, cfg.vec_embed_ch),
        )

        in_ch = cfg.traj_dim + cfg.cond_map_embed_ch + cfg.vec_embed_ch

        self.in_proj = nn.Conv1d(in_ch, cfg.hidden_ch, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [ResBlock1D(cfg.hidden_ch, dropout=cfg.dropout) for _ in range(cfg.depth)]
        )
        self.out_norm = nn.GroupNorm(_best_num_groups(cfg.hidden_ch), cfg.hidden_ch)
        self.out_proj = nn.Conv1d(cfg.hidden_ch, cfg.traj_dim, kernel_size=3, padding=1)

        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _cond_seq(self, cond: Dict[str, torch.Tensor], T: int) -> torch.Tensor:
        if "maps" not in cond or "vec" not in cond:
            raise KeyError("cond must contain 'maps' and 'vec'")

        maps = cond["maps"].float()   # (B,2,H,W)
        vec = cond["vec"].float()     # (B,10)

        if maps.ndim != 4:
            raise ValueError(f"cond['maps'] must be (B,C,H,W), got {tuple(maps.shape)}")
        if vec.ndim != 2:
            raise ValueError(f"cond['vec'] must be (B,D), got {tuple(vec.shape)}")

        map_e = self.map_encoder(maps).flatten(1)   # (B,Cm)
        vec_e = self.vec_proj(vec)                  # (B,Cv)
        cond_e = torch.cat([map_e, vec_e], dim=1)  # (B,Cm+Cv)
        return cond_e[:, :, None].expand(-1, -1, T)

    def forward(self, traj_in: torch.Tensor, cond: Dict[str, torch.Tensor]) -> torch.Tensor:
        if traj_in.ndim != 4 or traj_in.shape[-2:] != (2, 2):
            raise ValueError(f"traj_in must be (B,T,2,2), got {tuple(traj_in.shape)}")

        B, T, _, _ = traj_in.shape
        traj_seq = traj_in.reshape(B, T, 4).transpose(1, 2).contiguous()   # (B,4,T)
        cond_seq = self._cond_seq(cond, T=T)
        x = torch.cat([traj_seq.float(), cond_seq.to(traj_seq.device)], dim=1)

        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)

        delta = self.out_proj(F.silu(self.out_norm(h)))                     # (B,4,T)
        delta = delta.transpose(1, 2).reshape(B, T, 2, 2).contiguous()
        return traj_in + delta


@torch.no_grad()
def apply_trajectory_corrector(
    corrector: TrajectoryCorrector1D,
    traj_in: torch.Tensor,
    cond: Dict[str, torch.Tensor],
) -> torch.Tensor:
    corrector.eval()
    return corrector(traj_in, cond)