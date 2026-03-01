import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

from .unet_parts import (
    Normalize3D, Upsample3D, Downsample3D, ResnetBlock3D,
    SpatialAttnBlock, TemporalAttnBlock, CrossAttnBlock3D, PositionalEncoding
)
from .diffusion_interface import DiffusionInterface


class Unet(nn.Module, DiffusionInterface):
    """
    Input:
      x     (B, in_ch, T, H, W)
      sigma (B,) or scalar tensor ()
      cond  dict with:
          maps: (B, Cc, H, W)  float
          vec:  (B, D)         float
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
        cond_map_channels: int = 8,   # maps channels
        cond_vec_dim: int = 8,        # vec dim
        ctx_dim: int = 128,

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
        self.input_dims = (self.in_ch, self.seq_len, self.in_dim, self.in_dim)

        self.debug_shapes = bool(debug_shapes)
        self.debug_max_forwards = int(debug_max_forwards)
        self._debug_forward_count = 0

        # sigma embedding
        self.sig_embed = sig_embed
        assert self.sig_embed is not None, "Pass sig_embed=SigmaEmbedderSinCos(temb_ch) (or similar)."

        # vec -> temb
        self.cond_vec_mlp = nn.Sequential(
            nn.Linear(self.cond_vec_dim, temb_ch),
            nn.SiLU(),
            nn.Linear(temb_ch, temb_ch),
        )

        # ---- ctx resolutions for cross-attn ----
        bottleneck_res = in_dim // (2 ** (len(channels) - 1))
        self.ctx_resolutions = sorted(set(list(self.attn_resolutions) + [bottleneck_res]))

        # spatial pos enc per ctx resolution
        self.ctx_pos = nn.ModuleDict({
            str(r): PositionalEncoding(ctx_dim, r, r) for r in self.ctx_resolutions
        })

        # time embedding for ctx tokens
        self.ctx_time_emb = nn.Embedding(self.seq_len, ctx_dim)
        nn.init.normal_(self.ctx_time_emb.weight, std=0.02)

        # maps -> ctx_dim (per-pixel 1x1 conv)
        self.cond_map_proj2d = nn.Conv2d(self.cond_map_channels, ctx_dim, kernel_size=1)

        # ---- EARLY MAP INJECTION: conv_in takes x + maps ----
        self.conv_in = nn.Conv3d(
            in_ch + self.cond_map_channels,
            channels[0],
            kernel_size=(1, 3, 3),
            stride=1,
            padding=(0, 1, 1),
        )

        #self.conv_in = nn.Conv3d(
        #    in_ch,
        #    channels[0],
        #    kernel_size=(1, 3, 3),
        #    stride=1,
        #    padding=(0, 1, 1),
        #)

        # down path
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
                level_blocks.append(SpatialAttnBlock(next_ch, pos_emb=PositionalEncoding(next_ch, curr_res, curr_res)))
                level_blocks.append(TemporalAttnBlock(next_ch, pos_emb=nn.Embedding(self.seq_len, next_ch)))
                level_blocks.append(CrossAttnBlock3D(next_ch, ctx_dim))

            self.down_blocks.append(level_blocks)
            curr_ch = next_ch

            if i < len(channels) - 1:
                self.downsamples.append(Downsample3D(curr_ch))
                curr_res //= 2
            else:
                self.downsamples.append(nn.Identity())

        # mid
        self.mid1 = ResnetBlock3D(in_ch=curr_ch, out_ch=curr_ch, dropout=dropout, temb_channels=temb_ch)
        self.mid_spatial_attn = SpatialAttnBlock(curr_ch, pos_emb=PositionalEncoding(curr_ch, curr_res, curr_res))
        self.mid_temporal_attn = TemporalAttnBlock(curr_ch, pos_emb=nn.Embedding(self.seq_len, curr_ch))
        self.mid_cross_attn = CrossAttnBlock3D(curr_ch, ctx_dim)
        self.mid2 = ResnetBlock3D(in_ch=curr_ch, out_ch=curr_ch, dropout=dropout, temb_channels=temb_ch)

        # up path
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
                level_blocks.append(SpatialAttnBlock(out_ch_level, pos_emb=PositionalEncoding(out_ch_level, curr_res, curr_res)))
                level_blocks.append(TemporalAttnBlock(out_ch_level, pos_emb=nn.Embedding(self.seq_len, out_ch_level)))
                level_blocks.append(CrossAttnBlock3D(out_ch_level, ctx_dim))

            self.up_blocks.append(level_blocks)
            curr_ch = out_ch_level

        self.out_layer = nn.Sequential(
            Normalize3D(curr_ch),
            nn.SiLU(),
            nn.Conv3d(curr_ch, out_ch, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1)),
        )

    # ------------------ ctx builders ------------------

    def _build_ctx_tokens_from_maps(self, *, maps: torch.Tensor) -> dict[int, torch.Tensor]:
        """
        maps: (B,C,H,W) static
        returns: dict r -> (B, r*r, ctx_dim)    # spatial-only tokens
        """
        B, C, H, W = maps.shape
        ctx_by_res = {}

        for r in self.ctx_resolutions:
            mr = F.interpolate(maps, size=(r, r), mode="area")   # (B,C,r,r)
            feat = self.cond_map_proj2d(mr)                      # (B,ctx_dim,r,r)

            # add spatial pos only (PositionalEncoding expects 5D => add T=1)
            feat5 = feat[:, :, None]                             # (B,ctx_dim,1,r,r)
            feat5 = self.ctx_pos[str(r)](feat5)                  # (B,ctx_dim,1,r,r)

            feat2d = feat5.squeeze(2)                            # (B,ctx_dim,r,r)
            ctx_by_res[r] = rearrange(feat2d, "b d h w -> b (h w) d")  # (B,r*r,ctx_dim)

        return ctx_by_res

    def _pick_ctx(self, ctx_by_res: dict[int, torch.Tensor], curr_res: int) -> torch.Tensor | None:
        if not ctx_by_res:
            return None
        if curr_res in ctx_by_res:
            return ctx_by_res[curr_res]
        nearest = min(ctx_by_res.keys(), key=lambda r: abs(r - curr_res))
        return ctx_by_res[nearest]

    # ------------------ forward ------------------

    def forward(self, x: torch.Tensor, sigma: torch.Tensor, cond: dict | None = None) -> torch.Tensor:
        """
        x: (B,in_ch,T,H,W)
        sigma: (B,) or scalar
        cond: dict with maps/vec
        """
        B = x.shape[0]
        self._debug_forward_count += 1

        # sigma -> (B,)
        if sigma.dim() == 0:
            sigma_vec = sigma[None].repeat(B)
        else:
            sigma_vec = sigma.view(B, -1)[:, 0]

        # sigma embedding
        temb = self.sig_embed(B, sigma_vec)  # (B,temb_ch)

        # parse cond
        maps = None
        cvec = None
        ctx_by_res = {}

        if cond is not None and isinstance(cond, dict):
            if "vec" in cond:
                cvec = cond["vec"].to(device=x.device, dtype=torch.float32)
                if cvec.ndim == 1:
                    cvec = cvec[None, :]
                temb = temb + self.cond_vec_mlp(cvec).to(dtype=temb.dtype)

            if "maps" in cond:
                maps = cond["maps"].to(device=x.device, dtype=x.dtype)
                assert maps.ndim == 4 and maps.shape[0] == B, f"cond['maps'] must be (B,C,H,W), got {tuple(maps.shape)}"
                assert maps.shape[1] == self.cond_map_channels, f"maps C={maps.shape[1]} != cond_map_channels={self.cond_map_channels}"
                ctx_by_res = self._build_ctx_tokens_from_maps(maps=maps)

        ## ---- EARLY INJECTION ----
        Hx, Wx = x.shape[-2], x.shape[-1]
        T = x.shape[2]
        
        if maps is None:
            maps = torch.zeros((B, self.cond_map_channels, Hx, Wx), device=x.device, dtype=x.dtype)
        else:
            # maps: (B, Cc, Hm, Wm) -> (B, Cc, Hx, Wx)
            if maps.shape[-2:] != (Hx, Wx):
                # "area" is good for continuous maps; for binary masks it becomes a soft coverage-fraction (often OK).
                maps = F.interpolate(maps, size=(Hx, Wx), mode="area")
        
        maps_3d = maps[:, :, None].expand(-1, -1, T, -1, -1)  # (B, Cc, T, Hx, Wx)
        x_in = torch.cat([x, maps_3d], dim=1)
        h = self.conv_in(x_in)
        #h = self.conv_in(x)
        # down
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

        # mid
        h = self.mid1(h, temb)
        h = self.mid_spatial_attn(h)
        h = self.mid_temporal_attn(h)
        ctx = self._pick_ctx(ctx_by_res, h.shape[-1])
        if ctx is not None:
            h = self.mid_cross_attn(h, ctx)
        h = self.mid2(h, temb)

        # up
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
