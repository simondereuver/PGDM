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