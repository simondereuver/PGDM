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

    Supports:
      - old static maps:      (B,C,H,W)
      - optional time-aware:  (B,C,T,H,W)

    When time_aware_map_conditioning=False, behavior stays compatible with the
    old static path.

    Important:
      - no changes to HCCondAdapter
      - old checkpoints remain loadable if you keep the same learned module
        shapes and use time_aware_map_conditioning=False
    """

    def __init__(
        self,
        *,
        vec_to_temb: nn.Module,
        map_proj2d: nn.Module,
        ctx_pos: nn.ModuleDict,
        cond_map_channels: int,
        cond_vec_dim: int,
        ctx_time_emb: nn.Embedding | None = None,
        time_aware_map_conditioning: bool = False,
        high_sigma_temb_gain: float = 1.5,
        high_sigma_vec_ctx_gain: float = 2.0,
        high_sigma_map_ctx_gain: float = 1.0,
    ):
        super().__init__()

        self.__dict__["_vec_to_temb"] = vec_to_temb
        self.__dict__["_map_proj2d"] = map_proj2d
        self.__dict__["_ctx_pos"] = ctx_pos
        self.__dict__["_ctx_time_emb"] = ctx_time_emb

        self.cond_map_channels = int(cond_map_channels)
        self.cond_vec_dim = int(cond_vec_dim)
        self.time_aware_map_conditioning = bool(time_aware_map_conditioning)

        if not hasattr(map_proj2d, "out_channels"):
            raise ValueError("map_proj2d must expose .out_channels so GCondAdapter can infer ctx_dim")
        self.ctx_dim = int(map_proj2d.out_channels)

        # Existing learned modules kept as-is.
        self.vec_to_ctx = nn.Sequential(
            nn.Linear(self.cond_vec_dim, self.ctx_dim),
            nn.SiLU(),
            nn.Linear(self.ctx_dim, self.ctx_dim),
        )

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

    def _build_static_ctx(
        self,
        *,
        maps: torch.Tensor,          # (B,C,H,W)
        ctx_resolutions: list[int],
        vec_ctx_tok: torch.Tensor | None,
        map_ctx_scale: torch.Tensor, # (B,1)
        dtype: torch.dtype,
    ) -> dict[int, torch.Tensor]:
        ctx_by_res: dict[int, torch.Tensor] = {}

        for r in ctx_resolutions:
            mr = F.interpolate(maps, size=(r, r), mode="area")
            feat = self.__dict__["_map_proj2d"](mr)  # (B,ctx_dim,r,r)

            feat5 = feat[:, :, None]
            feat5 = self.__dict__["_ctx_pos"][str(r)](feat5)
            feat2d = feat5.squeeze(2)

            map_tokens = rearrange(feat2d, "b d h w -> b (h w) d")
            map_tokens = map_tokens * map_ctx_scale.unsqueeze(1).to(dtype=map_tokens.dtype)

            map_global = feat2d.mean(dim=(-2, -1))  # (B,ctx_dim)
            map_global = self.map_global_proj(map_global).to(dtype=dtype).unsqueeze(1)

            toks = [map_global, map_tokens]
            if vec_ctx_tok is not None:
                toks.insert(0, vec_ctx_tok)

            ctx_by_res[r] = torch.cat(toks, dim=1)

        return ctx_by_res

    def _build_timeaware_ctx(
        self,
        *,
        maps: torch.Tensor,          # (B,C,T,H,W)
        ctx_resolutions: list[int],
        vec_ctx_tok: torch.Tensor | None,
        map_ctx_scale: torch.Tensor, # (B,1)
        device: torch.device,
        dtype: torch.dtype,
    ) -> dict[int, torch.Tensor]:
        ctx_by_res: dict[int, torch.Tensor] = {}

        B, C, T, H, W = maps.shape
        ctx_time_emb = self.__dict__.get("_ctx_time_emb", None)
        if ctx_time_emb is None:
            raise ValueError("time-aware map conditioning requires ctx_time_emb")

        for r in ctx_resolutions:
            # Resize spatially framewise.
            mr = rearrange(maps, "b c t h w -> (b t) c h w")
            mr = F.interpolate(mr, size=(r, r), mode="area")
            feat = self.__dict__["_map_proj2d"](mr)  # (B*T,ctx_dim,r,r)

            feat = rearrange(feat, "(b t) d h w -> b d t h w", b=B, t=T)

            # Spatial positional encoding.
            feat = self.__dict__["_ctx_pos"][str(r)](feat)

            # Add temporal embedding.
            t_idx = torch.arange(T, device=device)
            t_emb = ctx_time_emb(t_idx).to(dtype=feat.dtype)           # (T,ctx_dim)
            t_emb = rearrange(t_emb, "t d -> 1 d t 1 1")
            feat = feat + t_emb

            # Tokens from all conditioned frames.
            map_tokens = rearrange(feat, "b d t h w -> b (t h w) d")
            map_tokens = map_tokens * map_ctx_scale.unsqueeze(1).to(dtype=map_tokens.dtype)

            # Global token pooled across time and space.
            map_global = feat.mean(dim=(-3, -2, -1))  # (B,ctx_dim)
            map_global = self.map_global_proj(map_global).to(dtype=dtype).unsqueeze(1)

            toks = [map_global, map_tokens]
            if vec_ctx_tok is not None:
                toks.insert(0, vec_ctx_tok)

            ctx_by_res[r] = torch.cat(toks, dim=1)

        return ctx_by_res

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

            temb_scale = 1.0 + self.high_sigma_temb_gain * sigma_strength
            temb_delta = self.__dict__["_vec_to_temb"](vec).to(dtype=temb.dtype)
            temb_delta = temb_delta * temb_scale.to(dtype=temb_delta.dtype)

            vec_ctx = self.vec_to_ctx(vec).to(device=device, dtype=dtype)
            vec_ctx_scale = 1.0 + self.high_sigma_vec_ctx_gain * sigma_strength
            vec_ctx = vec_ctx * vec_ctx_scale.to(dtype=vec_ctx.dtype)
            vec_ctx_tok = vec_ctx.unsqueeze(1)  # (B,1,ctx_dim)

        maps = cond.get("maps", None)
        if maps is None:
            if vec_ctx_tok is not None:
                for r in ctx_resolutions:
                    ctx_by_res[r] = vec_ctx_tok
            return AdaptedCond(inj_maps=inj_maps, temb_delta=temb_delta, ctx_by_res=ctx_by_res)

        maps = maps.to(device=device, dtype=dtype)
        map_ctx_scale = 1.0 + self.high_sigma_map_ctx_gain * sigma_strength

        if maps.ndim == 4:
            assert maps.shape[0] == B, f"cond['maps'] batch {maps.shape[0]} != B {B}"
            assert maps.shape[1] == self.cond_map_channels, (
                f"cond['maps'] C {maps.shape[1]} != expected {self.cond_map_channels}"
            )
            inj_maps = maps
            ctx_by_res = self._build_static_ctx(
                maps=maps,
                ctx_resolutions=ctx_resolutions,
                vec_ctx_tok=vec_ctx_tok,
                map_ctx_scale=map_ctx_scale,
                dtype=dtype,
            )
            return AdaptedCond(inj_maps=inj_maps, temb_delta=temb_delta, ctx_by_res=ctx_by_res)

        if maps.ndim == 5:
            assert maps.shape[0] == B, f"cond['maps'] batch {maps.shape[0]} != B {B}"
            assert maps.shape[1] == self.cond_map_channels, (
                f"cond['maps'] C {maps.shape[1]} != expected {self.cond_map_channels}"
            )

            if not self.time_aware_map_conditioning:
                raise ValueError(
                    "Received time-aware cond['maps'] with shape (B,C,T,H,W), "
                    "but time_aware_map_conditioning=False in GCondAdapter."
                )

            inj_maps = maps
            ctx_by_res = self._build_timeaware_ctx(
                maps=maps,
                ctx_resolutions=ctx_resolutions,
                vec_ctx_tok=vec_ctx_tok,
                map_ctx_scale=map_ctx_scale,
                device=device,
                dtype=dtype,
            )
            return AdaptedCond(inj_maps=inj_maps, temb_delta=temb_delta, ctx_by_res=ctx_by_res)

        raise ValueError(
            f"cond['maps'] must be 4D or 5D for GCondAdapter, got shape {tuple(maps.shape)}"
        )