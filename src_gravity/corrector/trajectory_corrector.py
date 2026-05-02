from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _best_num_groups(ch: int) -> int:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


def _make_xy_grid(H: int, W: int, dx: float, device: torch.device, dtype: torch.dtype):
    ys = torch.arange(H, device=device, dtype=dtype) * float(dx)
    xs = torch.arange(W, device=device, dtype=dtype) * float(dx)
    y_grid = ys.view(1, 1, H, 1)
    x_grid = xs.view(1, 1, 1, W)
    return x_grid, y_grid


def softargmin_positions_from_phi(
    phi_seq: torch.Tensor,
    *,
    dx: float,
    beta: float = 12.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    phi_seq: (B,1,T,H,W)
    returns positions: (B,T,2)
    """
    if phi_seq.ndim != 5 or phi_seq.shape[1] != 1:
        raise ValueError(f"phi_seq must be (B,1,T,H,W), got {tuple(phi_seq.shape)}")

    B, _, T, H, W = phi_seq.shape
    phi = phi_seq[:, 0]
    scale = phi.std(dim=(-1, -2), keepdim=True).clamp_min(eps)
    logits = -float(beta) * (phi - phi.amin(dim=(-1, -2), keepdim=True)) / scale
    weights = torch.softmax(logits.reshape(B, T, H * W), dim=-1).reshape(B, T, H, W)

    x_grid, y_grid = _make_xy_grid(H, W, dx=float(dx), device=phi.device, dtype=phi.dtype)
    x_pos = (weights * x_grid).sum(dim=(-1, -2))
    y_pos = (weights * y_grid).sum(dim=(-1, -2))
    return torch.stack([x_pos, y_pos], dim=-1)


def fit_constant_velocity_torch(
    positions_xy: torch.Tensor,
    dt_saved: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    positions_xy: (B,T,2)
    dt_saved:     (B,)

    Returns:
      init_pos: (B,2)
      velocity: (B,2)
      positions_fit: (B,T,2)
    """
    if positions_xy.ndim != 3 or positions_xy.shape[-1] != 2:
        raise ValueError(f"positions_xy must be (B,T,2), got {tuple(positions_xy.shape)}")

    B, T, _ = positions_xy.shape
    t = torch.arange(T, device=positions_xy.device, dtype=positions_xy.dtype).view(1, T, 1)
    t = t * dt_saved.view(B, 1, 1)

    t_mean = t.mean(dim=1, keepdim=True)
    p_mean = positions_xy.mean(dim=1, keepdim=True)
    t_ctr = t - t_mean
    p_ctr = positions_xy - p_mean

    denom = (t_ctr * t_ctr).sum(dim=1).clamp_min(1e-8)
    vel = (t_ctr * p_ctr).sum(dim=1) / denom
    init_pos = (p_mean[:, 0] - vel * t_mean[:, 0]).contiguous()
    positions_fit = init_pos[:, None, :] + vel[:, None, :] * t
    return init_pos, vel, positions_fit


def estimate_mass_from_phi_torch(
    phi_seq: torch.Tensor,
    positions_xy: torch.Tensor,
    *,
    dx: float,
    G: float,
    softening: torch.Tensor,
) -> torch.Tensor:
    """
    Estimate a constant mass from phi and fitted positions.

    phi_seq:      (B,1,T,H,W)
    positions_xy: (B,T,2)
    softening:    (B,)
    returns mass: (B,)
    """
    if phi_seq.ndim != 5 or phi_seq.shape[1] != 1:
        raise ValueError(f"phi_seq must be (B,1,T,H,W), got {tuple(phi_seq.shape)}")
    if positions_xy.ndim != 3 or positions_xy.shape[-1] != 2:
        raise ValueError(f"positions_xy must be (B,T,2), got {tuple(positions_xy.shape)}")

    B, _, T, H, W = phi_seq.shape
    phi = phi_seq[:, 0]

    x_grid, y_grid = _make_xy_grid(H, W, dx=float(dx), device=phi.device, dtype=phi.dtype)
    px = positions_xy[:, :, 0].view(B, T, 1, 1)
    py = positions_xy[:, :, 1].view(B, T, 1, 1)
    eps2 = softening.view(B, 1, 1, 1).clamp_min(0.0).pow(2)

    basis = 1.0 / torch.sqrt((x_grid - px) ** 2 + (y_grid - py) ** 2 + eps2).clamp_min(1e-8)
    numer = -(basis * phi).sum(dim=(-1, -2, -3))
    denom = (float(G) * basis.pow(2).sum(dim=(-1, -2, -3))).clamp_min(1e-8)
    mass = (numer / denom).clamp_min(0.0)
    return mass.reshape(B, -1).mean(dim=1)


def render_single_mass_potential_torch(
    *,
    mass: torch.Tensor,
    init_pos: torch.Tensor,
    velocity: torch.Tensor,
    T: int,
    H: int,
    W: int,
    dx: float,
    dt_saved: torch.Tensor,
    G: float,
    softening: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Render a single-mass constant-velocity potential sequence.

    Returns:
      phi_seq:   (B,1,T,H,W)
      positions: (B,T,2)
    """
    B = int(mass.shape[0])
    dtype = init_pos.dtype
    device = init_pos.device

    t = torch.arange(T, device=device, dtype=dtype).view(1, T, 1) * dt_saved.view(B, 1, 1)
    positions = init_pos[:, None, :] + velocity[:, None, :] * t

    x_grid, y_grid = _make_xy_grid(H, W, dx=float(dx), device=device, dtype=dtype)
    px = positions[:, :, 0].view(B, T, 1, 1)
    py = positions[:, :, 1].view(B, T, 1, 1)
    eps2 = softening.view(B, 1, 1, 1).clamp_min(0.0).pow(2)

    r2 = (x_grid - px) ** 2 + (y_grid - py) ** 2 + eps2
    phi = -float(G) * mass.view(B, 1, 1, 1) / torch.sqrt(r2.clamp_min(1e-8))
    return phi.unsqueeze(1).contiguous(), positions.contiguous()


@torch.no_grad()
def inverse_fit_single_mass_from_phi(
    phi_seq: torch.Tensor,
    *,
    dt_saved: torch.Tensor,
    softening: torch.Tensor,
    dx: float,
    G: float,
    beta: float = 12.0,
    known_mass: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """
    Analytic inverse fit used by losses / diagnostics.

    Returns:
      positions_raw, init_pos, velocity, positions_fit, mass, phi_fit
    """
    if phi_seq.ndim != 5 or phi_seq.shape[1] != 1:
        raise ValueError(f"phi_seq must be (B,1,T,H,W), got {tuple(phi_seq.shape)}")

    B, _, T, H, W = phi_seq.shape
    positions_raw = softargmin_positions_from_phi(phi_seq.float(), dx=float(dx), beta=float(beta))
    init_pos, velocity, positions_fit = fit_constant_velocity_torch(
        positions_raw,
        dt_saved=dt_saved.float(),
    )

    if known_mass is None:
        mass = estimate_mass_from_phi_torch(
            phi_seq.float(),
            positions_fit,
            dx=float(dx),
            G=float(G),
            softening=softening.float(),
        )
    else:
        mass = known_mass.float().view(B)

    phi_fit, positions_fit_render = render_single_mass_potential_torch(
        mass=mass,
        init_pos=init_pos,
        velocity=velocity,
        T=int(T),
        H=int(H),
        W=int(W),
        dx=float(dx),
        dt_saved=dt_saved.float(),
        G=float(G),
        softening=softening.float(),
    )
    return {
        "positions_raw": positions_raw,
        "init_pos": init_pos,
        "velocity": velocity,
        "positions_fit": positions_fit_render,
        "mass": mass,
        "phi_fit": phi_fit,
    }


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
class PotentialSequenceCorrectorConfig:
    field_ch: int = 1
    cond_map_ch: int = 1
    cond_vec_dim: int = 5
    vec_embed_ch: int = 16
    base_ch: int = 64
    depth: int = 6
    dropout: float = 0.0


class PotentialSequenceCorrector(nn.Module):
    """
    Residual corrector in physical potential space.

    Input:
      phi_in_phys : (B, field_ch, T, H, W)

      cond["maps"]:
        static      -> (B, Cmap, H, W)
        time-aware  -> (B, Cmap, T, H, W)

      cond["vec"]:
        (B, D)

    Output:
      phi_corr_phys : (B, field_ch, T, H, W)

    The model predicts delta_phi and returns phi_in + delta_phi.
    """

    def __init__(self, cfg: PotentialSequenceCorrectorConfig = PotentialSequenceCorrectorConfig()):
        super().__init__()
        self.cfg = cfg

        if int(cfg.cond_vec_dim) > 0 and int(cfg.vec_embed_ch) > 0:
            self.vec_proj = nn.Sequential(
                nn.Linear(cfg.cond_vec_dim, cfg.vec_embed_ch),
                nn.SiLU(),
                nn.Linear(cfg.vec_embed_ch, cfg.vec_embed_ch),
            )
            self.vec_embed_ch = int(cfg.vec_embed_ch)
        else:
            self.vec_proj = None
            self.vec_embed_ch = 0

        in_ch = int(cfg.field_ch) + int(cfg.cond_map_ch) + int(self.vec_embed_ch)

        self.in_conv = nn.Conv3d(in_ch, cfg.base_ch, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [ResBlock3D(cfg.base_ch, dropout=cfg.dropout) for _ in range(cfg.depth)]
        )
        self.out_norm = nn.GroupNorm(_best_num_groups(cfg.base_ch), cfg.base_ch)
        self.out_conv = nn.Conv3d(cfg.base_ch, cfg.field_ch, kernel_size=3, padding=1)

        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def _maps_to_volume(
        self,
        maps: Optional[torch.Tensor],
        *,
        B: int,
        T: int,
        H: int,
        W: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        Returns (B, cond_map_ch, T, H, W)
        """
        if self.cfg.cond_map_ch <= 0:
            return torch.zeros((B, 0, T, H, W), device=device, dtype=dtype)

        if maps is None:
            return torch.zeros((B, self.cfg.cond_map_ch, T, H, W), device=device, dtype=dtype)

        maps = maps.to(device=device, dtype=dtype)

        if maps.ndim == 4:
            # static maps: (B,C,H,W)
            if maps.shape[1] != self.cfg.cond_map_ch:
                raise ValueError(
                    f"cond['maps'] channel mismatch: got {maps.shape[1]}, expected {self.cfg.cond_map_ch}"
                )
            if maps.shape[-2:] != (H, W):
                maps = F.interpolate(maps, size=(H, W), mode="area")
            return maps.unsqueeze(2).expand(-1, -1, T, -1, -1)

        if maps.ndim == 5:
            # time-aware maps: (B,C,T,H,W)
            if maps.shape[1] != self.cfg.cond_map_ch:
                raise ValueError(
                    f"cond['maps'] channel mismatch: got {maps.shape[1]}, expected {self.cfg.cond_map_ch}"
                )
            if maps.shape[2] != T or maps.shape[-2:] != (H, W):
                maps = F.interpolate(
                    maps,
                    size=(T, H, W),
                    mode="trilinear",
                    align_corners=False,
                )
            return maps

        raise ValueError(f"cond['maps'] must be 4D or 5D, got shape {tuple(maps.shape)}")

    def _vec_to_volume(
        self,
        vec: Optional[torch.Tensor],
        *,
        B: int,
        T: int,
        H: int,
        W: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        Returns (B, vec_embed_ch, T, H, W)
        """
        if self.vec_proj is None or self.cfg.cond_vec_dim <= 0:
            return torch.zeros((B, 0, T, H, W), device=device, dtype=dtype)

        if vec is None:
            vec = torch.zeros((B, self.cfg.cond_vec_dim), device=device, dtype=torch.float32)
        else:
            vec = vec.to(device=device, dtype=torch.float32)
            if vec.ndim == 1:
                vec = vec[None, :]
            if vec.shape[1] != self.cfg.cond_vec_dim:
                raise ValueError(
                    f"cond['vec'] dim mismatch: got {vec.shape[1]}, expected {self.cfg.cond_vec_dim}"
                )

        vec_e = self.vec_proj(vec).to(dtype=dtype)
        return vec_e[:, :, None, None, None].expand(-1, -1, T, H, W)

    def _cond_volume(self, cond: Dict[str, torch.Tensor] | None, T: int, H: int, W: int, B: int, device, dtype):
        maps = None if cond is None else cond.get("maps", None)
        vec = None if cond is None else cond.get("vec", None)

        maps_t = self._maps_to_volume(
            maps,
            B=B,
            T=T,
            H=H,
            W=W,
            device=device,
            dtype=dtype,
        )
        vec_t = self._vec_to_volume(
            vec,
            B=B,
            T=T,
            H=H,
            W=W,
            device=device,
            dtype=dtype,
        )

        return torch.cat([maps_t, vec_t], dim=1)

    def forward(self, phi_in_phys: torch.Tensor, cond: Dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        if phi_in_phys.ndim != 5:
            raise ValueError(f"phi_in_phys must be (B,C,T,H,W), got {tuple(phi_in_phys.shape)}")

        B, C, T, H, W = phi_in_phys.shape
        if C != self.cfg.field_ch:
            raise ValueError(f"Expected C={self.cfg.field_ch}, got C={C}")

        cond_vol = self._cond_volume(
            cond,
            T=T,
            H=H,
            W=W,
            B=B,
            device=phi_in_phys.device,
            dtype=phi_in_phys.dtype,
        )
        x = torch.cat([phi_in_phys.float(), cond_vol.to(phi_in_phys.device)], dim=1)

        h = self.in_conv(x)
        for blk in self.blocks:
            h = blk(h)

        delta = self.out_conv(F.silu(self.out_norm(h)))
        return phi_in_phys + delta


@torch.no_grad()
def apply_potential_sequence_corrector(
    corrector: PotentialSequenceCorrector,
    phi_phys: torch.Tensor,
    cond: Dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    corrector.eval()
    return corrector(phi_phys, cond)