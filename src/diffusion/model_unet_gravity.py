from __future__ import annotations

import inspect

import torch
from torch import nn
import torch.nn.functional as F

from .unet_parts_gravity import (
    Normalize3D, Upsample3D, Downsample3D, ResnetBlock3D,
    SpatialAttnBlock, TemporalAttnBlock, CrossAttnBlock3D, PositionalEncoding
)
from .diffusion_interface_gravity import DiffusionInterface
from .conditioning_gravity import HCCondAdapter, CondAdapter


class Unet(nn.Module, DiffusionInterface):
    """
    Input:
      x     (B, in_ch, T, H, W)
      sigma (B,) or scalar tensor ()
      cond  dict with:
          maps:
            old/static:      (B, Cc, H, W)
            time-aware opt.: (B, Cc, T, H, W)
          vec:  (B, D)

    Output:
      eps_hat (B, out_ch, T, H, W)
    """

    def __init__(
        self,
        in_dim: int,
        in_ch: int,
        out_ch: int,
        attn_resolutions=(16, 8),
        channels=(128, 128, 256, 256, 256),
        temb_ch: int = 512,
        num_res_blocks: int = 2,
        dropout: float = 0.1,
        seq_len: int = 16,
        sig_embed: nn.Module | None = None,

        # conditioning
        cond_map_channels: int = 8,
        cond_vec_dim: int = 8,
        ctx_dim: int = 128,
        cond_adapter: CondAdapter | None = None,
        cond_adapter_cls: type[CondAdapter] | None = None,
        time_aware_map_conditioning: bool = False,

        debug_shapes: bool = False,
        debug_max_forwards: int = 5,
    ):
        super().__init__()
        assert len(channels) >= 2
        assert in_dim % (2 ** (len(channels) - 1)) == 0

        self.in_dim = int(in_dim)
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.channels = list(channels)
        self.temb_ch = int(temb_ch)
        self.num_res_blocks = int(num_res_blocks)
        self.attn_resolutions = set(int(r) for r in attn_resolutions)
        self.dropout = float(dropout)
        self.seq_len = int(seq_len)

        self.cond_map_channels = int(cond_map_channels)
        self.cond_vec_dim = int(cond_vec_dim)
        self.ctx_dim = int(ctx_dim)
        self.time_aware_map_conditioning = bool(time_aware_map_conditioning)

        self.input_dims = (self.in_ch, self.seq_len, self.in_dim, self.in_dim)

        self.debug_shapes = bool(debug_shapes)
        self.debug_max_forwards = int(debug_max_forwards)
        self._debug_forward_count = 0

        self.sig_embed = sig_embed
        assert self.sig_embed is not None, "Pass sig_embed=SigmaEmbedderSinCos(temb_ch) (or similar)."

        self.cond_vec_mlp = nn.Sequential(
            nn.Linear(self.cond_vec_dim, temb_ch),
            nn.SiLU(),
            nn.Linear(temb_ch, temb_ch),
        )

        bottleneck_res = in_dim // (2 ** (len(channels) - 1))
        self.ctx_resolutions = sorted(set(list(self.attn_resolutions) + [bottleneck_res]))

        self.ctx_pos = nn.ModuleDict({
            str(r): PositionalEncoding(ctx_dim, r, r) for r in self.ctx_resolutions
        })

        self.ctx_time_emb = nn.Embedding(self.seq_len, ctx_dim)
        nn.init.normal_(self.ctx_time_emb.weight, std=0.02)

        self.cond_map_proj2d = nn.Conv2d(self.cond_map_channels, ctx_dim, kernel_size=1)

        if cond_adapter is not None:
            self.cond_adapter = cond_adapter
        else:
            if cond_adapter_cls is None:
                raise ValueError(
                    "Must provide cond_adapter instance or cond_adapter_cls "
                    "(e.g. HCCondAdapter, NSCondAdapter, GCondAdapter)."
                )

            adapter_kwargs = dict(
                vec_to_temb=self.cond_vec_mlp,
                map_proj2d=self.cond_map_proj2d,
                ctx_pos=self.ctx_pos,
                cond_map_channels=self.cond_map_channels,
                cond_vec_dim=self.cond_vec_dim,
            )

            sig = inspect.signature(cond_adapter_cls.__init__)
            if "ctx_time_emb" in sig.parameters:
                adapter_kwargs["ctx_time_emb"] = self.ctx_time_emb
            if "time_aware_map_conditioning" in sig.parameters:
                adapter_kwargs["time_aware_map_conditioning"] = self.time_aware_map_conditioning

            self.cond_adapter = cond_adapter_cls(**adapter_kwargs)

        # Early map injection.
        self.conv_in = nn.Conv3d(
            in_ch + self.cond_map_channels,
            channels[0],
            kernel_size=(1, 3, 3),
            stride=1,
            padding=(0, 1, 1),
        )

        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        curr_res = self.in_dim
        curr_ch = channels[0]
        for i, next_ch in enumerate(channels):
            level_blocks = nn.ModuleList()
            for b in range(num_res_blocks):
                in_c = curr_ch if b == 0 else next_ch
                level_blocks.append(
                    ResnetBlock3D(
                        in_ch=in_c,
                        out_ch=next_ch,
                        dropout=dropout,
                        temb_channels=temb_ch,
                    )
                )

            if curr_res in self.attn_resolutions:
                level_blocks.append(
                    SpatialAttnBlock(
                        next_ch,
                        pos_emb=PositionalEncoding(next_ch, curr_res, curr_res)
                    )
                )
                level_blocks.append(
                    TemporalAttnBlock(
                        next_ch,
                        pos_emb=nn.Embedding(self.seq_len, next_ch)
                    )
                )
                level_blocks.append(CrossAttnBlock3D(next_ch, ctx_dim))

            self.down_blocks.append(level_blocks)
            curr_ch = next_ch

            if i < len(channels) - 1:
                self.downsamples.append(Downsample3D(curr_ch))
                curr_res //= 2
            else:
                self.downsamples.append(nn.Identity())

        self.mid1 = ResnetBlock3D(
            in_ch=curr_ch, out_ch=curr_ch, dropout=dropout, temb_channels=temb_ch
        )
        self.mid_spatial_attn = SpatialAttnBlock(
            curr_ch, pos_emb=PositionalEncoding(curr_ch, curr_res, curr_res)
        )
        self.mid_temporal_attn = TemporalAttnBlock(
            curr_ch, pos_emb=nn.Embedding(self.seq_len, curr_ch)
        )
        self.mid_cross_attn = CrossAttnBlock3D(curr_ch, ctx_dim)
        self.mid2 = ResnetBlock3D(
            in_ch=curr_ch, out_ch=curr_ch, dropout=dropout, temb_channels=temb_ch
        )

        self.upsamples = nn.ModuleList()
        self.up_blocks = nn.ModuleList()

        for i in reversed(range(len(channels) - 1)):
            skip_ch = channels[i]
            out_ch_level = channels[i]

            self.upsamples.append(Upsample3D(curr_ch))
            curr_res *= 2

            level_blocks = nn.ModuleList()
            level_blocks.append(
                ResnetBlock3D(
                    in_ch=curr_ch + skip_ch,
                    out_ch=out_ch_level,
                    dropout=dropout,
                    temb_channels=temb_ch,
                )
            )
            for _ in range(num_res_blocks - 1):
                level_blocks.append(
                    ResnetBlock3D(
                        in_ch=out_ch_level,
                        out_ch=out_ch_level,
                        dropout=dropout,
                        temb_channels=temb_ch,
                    )
                )

            if curr_res in self.attn_resolutions:
                level_blocks.append(
                    SpatialAttnBlock(
                        out_ch_level,
                        pos_emb=PositionalEncoding(out_ch_level, curr_res, curr_res)
                    )
                )
                level_blocks.append(
                    TemporalAttnBlock(
                        out_ch_level,
                        pos_emb=nn.Embedding(self.seq_len, out_ch_level)
                    )
                )
                level_blocks.append(CrossAttnBlock3D(out_ch_level, ctx_dim))

            self.up_blocks.append(level_blocks)
            curr_ch = out_ch_level

        self.out_layer = nn.Sequential(
            Normalize3D(curr_ch),
            nn.SiLU(),
            nn.Conv3d(curr_ch, out_ch, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1)),
        )

    def _pick_ctx(self, ctx_by_res: dict[int, torch.Tensor], curr_res: int) -> torch.Tensor | None:
        if not ctx_by_res:
            return None
        if curr_res in ctx_by_res:
            return ctx_by_res[curr_res]
        nearest = min(ctx_by_res.keys(), key=lambda r: abs(r - curr_res))
        return ctx_by_res[nearest]

    def _prepare_injection_maps(
        self,
        *,
        maps: torch.Tensor | None,
        B: int,
        T: int,
        Hx: int,
        Wx: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        Returns maps in 5D form: (B,Cc,T,H,W)
        """
        if maps is None:
            return torch.zeros(
                (B, self.cond_map_channels, T, Hx, Wx),
                device=device,
                dtype=dtype,
            )

        if maps.ndim == 4:
            # Old/static path: (B,C,H,W) -> repeat over time.
            if maps.shape[-2:] != (Hx, Wx):
                maps = F.interpolate(maps, size=(Hx, Wx), mode="area")
            maps_3d = maps[:, :, None].expand(-1, -1, T, -1, -1)
            return maps_3d

        if maps.ndim == 5:
            # New/time-aware path: (B,C,T,H,W)
            if not self.time_aware_map_conditioning:
                raise ValueError(
                    "Received time-aware cond maps (B,C,T,H,W), "
                    "but time_aware_map_conditioning=False in Unet."
                )

            if maps.shape[2] != T or maps.shape[-2:] != (Hx, Wx):
                maps = F.interpolate(
                    maps,
                    size=(T, Hx, Wx),
                    mode="trilinear",
                    align_corners=False,
                )
            return maps

        raise ValueError(f"cond maps must be 4D or 5D, got shape {tuple(maps.shape)}")

    def forward(self, x: torch.Tensor, sigma: torch.Tensor, cond: dict | None = None) -> torch.Tensor:
        """
        x: (B,in_ch,T,H,W)
        sigma: (B,) or scalar
        cond: dict with maps/vec
        """
        B = x.shape[0]
        self._debug_forward_count += 1

        if sigma.dim() == 0:
            sigma_vec = sigma[None].repeat(B)
        else:
            sigma_vec = sigma.view(B, -1)[:, 0]

        temb = self.sig_embed(B, sigma_vec)  # (B,temb_ch)

        adapted = self.cond_adapter(
            x=x,
            temb=temb,
            sigma_vec=sigma_vec,
            cond=cond,
            ctx_resolutions=self.ctx_resolutions,
            ctx_dim=self.ctx_dim,
            temb_ch=self.temb_ch,
            device=x.device,
            dtype=x.dtype,
        )

        if adapted.temb_delta is not None:
            temb = temb + adapted.temb_delta.to(dtype=temb.dtype)

        maps = adapted.inj_maps
        ctx_by_res = adapted.ctx_by_res

        Hx, Wx = x.shape[-2], x.shape[-1]
        T = x.shape[2]

        maps_3d = self._prepare_injection_maps(
            maps=maps,
            B=B,
            T=T,
            Hx=Hx,
            Wx=Wx,
            device=x.device,
            dtype=x.dtype,
        )

        x_in = torch.cat([x, maps_3d], dim=1)
        h = self.conv_in(x_in)

        skips = []
        for i, (level_blocks, down) in enumerate(zip(self.down_blocks, self.downsamples)):
            for block in level_blocks:
                if isinstance(block, CrossAttnBlock3D):
                    ctx = self._pick_ctx(ctx_by_res, h.shape[-1])
                    if ctx is not None:
                        h = block(h, ctx)
                else:
                    h = block(h, temb)

            if i < len(self.channels) - 1:
                skips.append(h)
            h = down(h)

        h = self.mid1(h, temb)
        h = self.mid_spatial_attn(h)
        h = self.mid_temporal_attn(h)
        ctx = self._pick_ctx(ctx_by_res, h.shape[-1])
        if ctx is not None:
            h = self.mid_cross_attn(h, ctx)
        h = self.mid2(h, temb)

        for up, level_blocks in zip(self.upsamples, self.up_blocks):
            h = up(h)
            skip = skips.pop()
            h = torch.cat([h, skip], dim=1)
            for block in level_blocks:
                if isinstance(block, CrossAttnBlock3D):
                    ctx = self._pick_ctx(ctx_by_res, h.shape[-1])
                    if ctx is not None:
                        h = block(h, ctx)
                else:
                    h = block(h, temb)

        out = self.out_layer(h)
        return out