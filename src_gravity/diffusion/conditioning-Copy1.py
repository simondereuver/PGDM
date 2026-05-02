from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


@dataclass
class AdaptedCond:
    inj_maps: Optional[torch.Tensor]
    temb_delta: Optional[torch.Tensor]
    ctx_by_res: dict[int, torch.Tensor]


def ensure_maps_shape(maps: torch.Tensor, B: int, C_expected: int) -> None:
    assert maps.ndim == 4, f"cond['maps'] must be 4D (B,C,H,W), got {tuple(maps.shape)}"
    assert maps.shape[0] == B, f"cond['maps'] batch {maps.shape[0]} != B {B}"
    assert maps.shape[1] == C_expected, f"cond['maps'] C {maps.shape[1]} != expected {C_expected}"


def ensure_vec_shape(vec: torch.Tensor, B: int, D_expected: int) -> None:
    assert vec.ndim == 2, f"cond['vec'] must be 2D (B,D), got {tuple(vec.shape)}"
    assert vec.shape[0] == B, f"cond['vec'] batch {vec.shape[0]} != B {B}"
    assert vec.shape[1] == D_expected, f"cond['vec'] D {vec.shape[1]} != expected {D_expected}"


class CondAdapter(nn.Module, ABC):
    @abstractmethod
    def forward(
        self,
        *,
        x: torch.Tensor,
        temb: torch.Tensor,
        sigma_vec: torch.Tensor,
        cond,
        ctx_resolutions: list[int],
        ctx_dim: int,
        temb_ch: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> AdaptedCond:
        raise NotImplementedError


class HCCondAdapter(CondAdapter):
    """
    Heat-conduction conditioning adapter that preserves existing UNet behavior.

    Important:
      - vec_to_temb, map_proj2d, and ctx_pos are referenced from UNet and remain
        owned by UNet attributes for checkpoint compatibility.
      - This adapter itself owns no trainable parameters.
    """

    def __init__(
        self,
        *,
        vec_to_temb: nn.Module,
        map_proj2d: nn.Module,
        ctx_pos: nn.ModuleDict,
        cond_map_channels: int,
        cond_vec_dim: int,
    ):
        super().__init__()
        self.__dict__["_vec_to_temb"] = vec_to_temb
        self.__dict__["_map_proj2d"] = map_proj2d
        self.__dict__["_ctx_pos"] = ctx_pos
        self.cond_map_channels = int(cond_map_channels)
        self.cond_vec_dim = int(cond_vec_dim)

    def forward(
        self,
        *,
        x: torch.Tensor,
        temb: torch.Tensor,
        sigma_vec: torch.Tensor,
        cond,
        ctx_resolutions: list[int],
        ctx_dim: int,
        temb_ch: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> AdaptedCond:
        B = x.shape[0]

        inj_maps: Optional[torch.Tensor] = None
        temb_delta: Optional[torch.Tensor] = None
        ctx_by_res: dict[int, torch.Tensor] = {}

        if cond is None or not isinstance(cond, dict):
            return AdaptedCond(inj_maps=inj_maps, temb_delta=temb_delta, ctx_by_res=ctx_by_res)

        vec = cond.get("vec", None)
        if vec is not None:
            vec = vec.to(device=device, dtype=torch.float32)
            if vec.ndim == 1:
                vec = vec[None, :]
            ensure_vec_shape(vec, B=B, D_expected=self.cond_vec_dim)
            temb_delta = self.__dict__["_vec_to_temb"](vec).to(dtype=temb.dtype)

        maps = cond.get("maps", None)
        if maps is None:
            return AdaptedCond(inj_maps=inj_maps, temb_delta=temb_delta, ctx_by_res=ctx_by_res)

        maps = maps.to(device=device, dtype=dtype)
        ensure_maps_shape(maps, B=B, C_expected=self.cond_map_channels)
        inj_maps = maps

        for r in ctx_resolutions:
            mr = F.interpolate(maps, size=(r, r), mode="area")
            feat = self.__dict__["_map_proj2d"](mr)

            feat5 = feat[:, :, None]
            feat5 = self.__dict__["_ctx_pos"][str(r)](feat5)
            feat2d = feat5.squeeze(2)

            ctx_by_res[r] = rearrange(feat2d, "b d h w -> b (h w) d")

        return AdaptedCond(inj_maps=inj_maps, temb_delta=temb_delta, ctx_by_res=ctx_by_res)


class NSCondAdapter(HCCondAdapter):
    """
    Navier-Stokes conditioning adapter.
    Functionally identical to HCCondAdapter, but named explicitly for NS use.
    """
    pass


class GCondAdapter(CondAdapter):
    """
    Gravity conditioning adapter.

    Compared with HCCondAdapter, this adds:
      - vec -> temb delta
      - vec -> context token(s) for cross-attention
      - global map summary token
      - sigma-dependent strengthening of conditioning at high noise

    This is intended to help the model use conditioning more strongly in the
    high-sigma regime, where from-scratch generation is hardest.
    """

    def __init__(
        self,
        *,
        vec_to_temb: nn.Module,
        map_proj2d: nn.Module,
        ctx_pos: nn.ModuleDict,
        cond_map_channels: int,
        cond_vec_dim: int,
        high_sigma_temb_gain: float = 1.5,
        high_sigma_vec_ctx_gain: float = 2.0,
        high_sigma_map_ctx_gain: float = 1.0,
    ):
        super().__init__()

        # Keep references owned by UNet for compatibility with existing structure.
        self.__dict__["_vec_to_temb"] = vec_to_temb
        self.__dict__["_map_proj2d"] = map_proj2d
        self.__dict__["_ctx_pos"] = ctx_pos

        self.cond_map_channels = int(cond_map_channels)
        self.cond_vec_dim = int(cond_vec_dim)

        # infer ctx dim from UNet's map projection
        if not hasattr(map_proj2d, "out_channels"):
            raise ValueError("map_proj2d must expose .out_channels so GCondAdapter can infer ctx_dim")
        self.ctx_dim = int(map_proj2d.out_channels)

        # trainable vec -> ctx token projection
        self.vec_to_ctx = nn.Sequential(
            nn.Linear(self.cond_vec_dim, self.ctx_dim),
            nn.SiLU(),
            nn.Linear(self.ctx_dim, self.ctx_dim),
        )

        # trainable projection for pooled map summary token
        self.map_global_proj = nn.Sequential(
            nn.Linear(self.ctx_dim, self.ctx_dim),
            nn.SiLU(),
            nn.Linear(self.ctx_dim, self.ctx_dim),
        )

        self.high_sigma_temb_gain = float(high_sigma_temb_gain)
        self.high_sigma_vec_ctx_gain = float(high_sigma_vec_ctx_gain)
        self.high_sigma_map_ctx_gain = float(high_sigma_map_ctx_gain)

    @staticmethod
    def _sigma_strength(sigma_vec: torch.Tensor) -> torch.Tensor:
        """
        Monotone strength in [0,1), small at low sigma and larger at high sigma.
        """
        s = sigma_vec.float().clamp_min(0.0)
        return (s / (1.0 + s)).unsqueeze(1)  # (B,1)

    def forward(
        self,
        *,
        x: torch.Tensor,
        temb: torch.Tensor,
        sigma_vec: torch.Tensor,
        cond,
        ctx_resolutions: list[int],
        ctx_dim: int,
        temb_ch: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> AdaptedCond:
        B = x.shape[0]

        inj_maps: Optional[torch.Tensor] = None
        temb_delta: Optional[torch.Tensor] = None
        ctx_by_res: dict[int, torch.Tensor] = {}

        if cond is None or not isinstance(cond, dict):
            return AdaptedCond(inj_maps=inj_maps, temb_delta=temb_delta, ctx_by_res=ctx_by_res)

        sigma_strength = self._sigma_strength(sigma_vec.to(device=device))  # (B,1)

        vec = cond.get("vec", None)
        vec_ctx_tok: Optional[torch.Tensor] = None
        if vec is not None:
            vec = vec.to(device=device, dtype=torch.float32)
            if vec.ndim == 1:
                vec = vec[None, :]
            ensure_vec_shape(vec, B=B, D_expected=self.cond_vec_dim)

            # vec -> temb, amplified somewhat at high sigma
            temb_scale = 1.0 + self.high_sigma_temb_gain * sigma_strength
            temb_delta = self.__dict__["_vec_to_temb"](vec).to(dtype=temb.dtype)
            temb_delta = temb_delta * temb_scale.to(dtype=temb_delta.dtype)

            # vec -> ctx token, also amplified at high sigma
            vec_ctx = self.vec_to_ctx(vec).to(device=device, dtype=dtype)  # (B,ctx_dim)
            vec_ctx_scale = 1.0 + self.high_sigma_vec_ctx_gain * sigma_strength
            vec_ctx = vec_ctx * vec_ctx_scale.to(dtype=vec_ctx.dtype)
            vec_ctx_tok = vec_ctx.unsqueeze(1)  # (B,1,ctx_dim)

        maps = cond.get("maps", None)
        if maps is None:
            # Even without maps, still provide vec ctx token to all resolutions if available.
            if vec_ctx_tok is not None:
                for r in ctx_resolutions:
                    ctx_by_res[r] = vec_ctx_tok
            return AdaptedCond(inj_maps=inj_maps, temb_delta=temb_delta, ctx_by_res=ctx_by_res)

        maps = maps.to(device=device, dtype=dtype)
        ensure_maps_shape(maps, B=B, C_expected=self.cond_map_channels)
        inj_maps = maps

        map_ctx_scale = 1.0 + self.high_sigma_map_ctx_gain * sigma_strength  # (B,1)

        for r in ctx_resolutions:
            mr = F.interpolate(maps, size=(r, r), mode="area")
            feat = self.__dict__["_map_proj2d"](mr)  # (B,ctx_dim,r,r)

            feat5 = feat[:, :, None]
            feat5 = self.__dict__["_ctx_pos"][str(r)](feat5)
            feat2d = feat5.squeeze(2)  # (B,ctx_dim,r,r)

            map_tokens = rearrange(feat2d, "b d h w -> b (h w) d")
            map_tokens = map_tokens * map_ctx_scale.unsqueeze(1).to(dtype=map_tokens.dtype)

            # Add a pooled global map token so cross-attn has easy access to global structure.
            map_global = feat2d.mean(dim=(-2, -1))  # (B,ctx_dim)
            map_global = self.map_global_proj(map_global).to(dtype=dtype).unsqueeze(1)  # (B,1,ctx_dim)

            toks = [map_global, map_tokens]
            if vec_ctx_tok is not None:
                toks.insert(0, vec_ctx_tok)

            ctx_by_res[r] = torch.cat(toks, dim=1)

        return AdaptedCond(inj_maps=inj_maps, temb_delta=temb_delta, ctx_by_res=ctx_by_res)