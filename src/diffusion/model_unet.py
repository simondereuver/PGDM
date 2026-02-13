"""U-Net Video Diffusion Model, this file contains the 3D U-Net architecture."""
import torch
from torch import nn
from einops import rearrange
import torch.nn.functional as F
from .unet_parts import (Normalize3D, Upsample3D, Downsample3D, ResnetBlock3D, SpatialAttnBlock, Attention, TemporalAttnBlock, CrossAttnBlock3D, PositionalEncoding)
from .diffusion_interface import DiffusionInterface

class Unet(nn.Module, DiffusionInterface):
    """
    Input:  x     (B, in_ch, T, H, W)
            sigma (B,) or scalar tensor ()
    Output: eps_hat (B, out_ch, T, H, W)

    Test different num_res_blocks, channels and temb_ch depending on VRAM and dataset complexity
    """
    def __init__(
        self,
        in_dim: int,                                    # input spatial dimension (H=W=in_dim)
        in_ch: int,                                     # 2 for (x,y) coordinates (2D fields)
        out_ch: int,                                    # usually also 2 (predict noise in x,y)
        attn_resolutions: list[int] = [16,8],           # resolutions at which to apply attention
        channels: list[int] = [128,128,256,256,256],    # [128, 256, 256, 256] etc
        temb_ch: int = 512,                             # dimension of sigma embedding
        num_res_blocks: int = 2,
        dropout: float = 0.1,
        seq_len: int = 16,                              # temporal dimension size
        sig_embed: nn.Module | None = None,             # e.g. SigmaEmbedderSinCos(temb_ch)
        cond_map_channels: int = 3,
        ctx_dim: int = 128,
        cond_pool: int = 4,
        patch_size: int = 4,
    ):
        super().__init__()
        assert len(channels) >= 2, "Minimum 2 levels required."
        assert in_dim % (2 ** (len(channels) - 1)) == 0, "in_dim must be divisible by 2^(num_levels-1)"

        self.in_dim = in_dim
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.channels = channels
        self.temb_ch = temb_ch
        self.num_res_blocks = num_res_blocks
        self.attn_resolutions = attn_resolutions
        self.dropout = dropout
        self.cond_map_channels = cond_map_channels

        self.input_dims = (in_ch, seq_len, in_dim, in_dim)

        # Embedding: sigma -> (B, temb_ch), embedd sigma is many times done rather than raw sigma, gives richer representation
        self.sig_embed = sig_embed

        # TODO: LOOK AT THIS
        #OLD CROSS ATTENTiON
        # --- CROSS ATTENTION (multi-scale ctx tokens) ---
        #self.ctx_dim = ctx_dim
        #self.cond_map_channels = cond_map_channels

        # project cond map channels -> ctx_dim
        #self.cond_map_proj = nn.Conv3d(cond_map_channels, ctx_dim, kernel_size=1)

        # which U-Net resolutions will use cross-attn?
        # include bottleneck res too (if you apply cross-attn there)
        #bottleneck_res = in_dim // (2 ** (len(channels) - 1))
        #self.ctx_resolutions = sorted(set(attn_resolutions + [bottleneck_res]))

        # per-resolution positional encoding for ctx grids
        #self.ctx_pos = nn.ModuleDict({
        #    str(r): PositionalEncoding(ctx_dim, r, r) for r in self.ctx_resolutions
        #})

        # --- NEW CROSS ATTENTION (multi-scale ctx tokens) ---
        self.ctx_dim = ctx_dim

        bottleneck_res = in_dim // (2 ** (len(channels) - 1))
        self.ctx_resolutions = sorted(set(attn_resolutions + [bottleneck_res]))

        # per-resolution positional encoding for ctx grids (SPATIAL only)
        self.ctx_pos = nn.ModuleDict({
            str(r): PositionalEncoding(ctx_dim, r, r) for r in self.ctx_resolutions
        })

        # time embedding for ctx (gives tokens time identity)
        self.seq_len = seq_len
        self.ctx_time_emb = nn.Embedding(seq_len, ctx_dim)
        nn.init.normal_(self.ctx_time_emb.weight, std=0.02)

        # separate projections (don’t mix semantics immediately)
        self.k_proj2d     = nn.Conv2d(1, ctx_dim, kernel_size=1)
        self.bmask_proj2d = nn.Conv2d(1, ctx_dim, kernel_size=1)
        self.src_proj3d   = nn.Conv3d(1, ctx_dim, kernel_size=1)

        # mix AFTER separate encoders
        self.ctx_mix = nn.Conv3d(ctx_dim * 3, ctx_dim, kernel_size=1)


        # start: go from in_ch (this is something from VAE) -> to first layer channels in Unet (channels[0])
        self.conv_in = nn.Conv3d(in_ch, channels[0], kernel_size=(1,3,3), stride=1, padding=(0,1,1))

        # downsampling
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        curr_res = self.in_dim
        curr_ch = channels[0]
        for i, next_ch in enumerate(channels):
            # at each level, apply a stack of resblocks at constant resolution
            level_blocks = nn.ModuleList()
            for block in range(num_res_blocks):
                # first block can change channels (curr_ch -> next_ch), rest keep next_ch
                in_c = curr_ch if block == 0 else next_ch
                level_blocks.append(
                        ResnetBlock3D(
                            in_ch=in_c, 
                            out_ch=next_ch, 
                            dropout=dropout, 
                            temb_channels=temb_ch)
                            )
        
            if curr_res in self.attn_resolutions:
                    level_blocks.append(SpatialAttnBlock(next_ch, pos_emb=PositionalEncoding(next_ch, curr_res, curr_res)))
                    level_blocks.append(TemporalAttnBlock(next_ch, pos_emb=nn.Embedding(seq_len, next_ch)))
                    level_blocks.append(CrossAttnBlock3D(next_ch, ctx_dim))
                    print("Adding attention at resolution ", curr_res)

            self.down_blocks.append(level_blocks)
            curr_ch = next_ch
            # downsample after each level except the last, we are now at bottleneck
            if i < len(channels) - 1:
                self.downsamples.append(Downsample3D(curr_ch))
                curr_res = curr_res // 2
            else:
                self.downsamples.append(nn.Identity())

        # bottleneck
        self.mid1 = ResnetBlock3D(
            in_ch=curr_ch, 
            out_ch=curr_ch, 
            dropout=dropout, 
            temb_channels=temb_ch
            )
        self.mid_spatial_attn = SpatialAttnBlock(curr_ch, pos_emb=PositionalEncoding(curr_ch, curr_res, curr_res))
        self.mid_temporal_attn = TemporalAttnBlock(curr_ch, pos_emb=nn.Embedding(seq_len, curr_ch))
        self.mid_cross_attn = CrossAttnBlock3D(curr_ch, ctx_dim)
        self.mid2 = ResnetBlock3D(
            in_ch=curr_ch, 
            out_ch=curr_ch, 
            dropout=dropout, 
            temb_channels=temb_ch
            )

        # Upsampling
        self.upsamples = nn.ModuleList()
        self.up_blocks = nn.ModuleList()

        # reverse channels to uppath and keep same dimensions (excluding the very last bottom level as skip)
        for i in reversed(range(len(channels) - 1)):
            skip_ch = channels[i]          # skip tensor channels at that level
            out_ch_level = channels[i]     # after merging, we return to this width

            self.upsamples.append(Upsample3D(curr_ch))
            curr_res = curr_res * 2
            # After upsample, we concat skip: (curr_ch + skip_ch)
            level_blocks = nn.ModuleList()

            # First block reduces merged channels -> out_ch_level
            level_blocks.append(
                ResnetBlock3D(
                    in_ch=curr_ch + skip_ch,
                    out_ch=out_ch_level,
                    dropout=dropout,
                    temb_channels=temb_ch,
                )
            )

            # Remaining blocks keep out_ch_level
            for _ in range(num_res_blocks - 1):
                level_blocks.append(
                    ResnetBlock3D(
                        in_ch=out_ch_level,
                        out_ch=out_ch_level,
                        dropout=dropout,
                        temb_channels=temb_ch,
                    )
                )

            if curr_res in attn_resolutions:
                    level_blocks.append(SpatialAttnBlock(out_ch_level, pos_emb=PositionalEncoding(out_ch_level, curr_res, curr_res)))
                    level_blocks.append(TemporalAttnBlock(out_ch_level, pos_emb=nn.Embedding(seq_len, out_ch_level)))
                    level_blocks.append(CrossAttnBlock3D(out_ch_level, ctx_dim))
            
            self.up_blocks.append(level_blocks)
            curr_ch = out_ch_level

        # output layer, go from curr_ch -> out_ch
        self.out_layer = nn.Sequential(
            Normalize3D(curr_ch),
            nn.SiLU(),
            nn.Conv3d(curr_ch, out_ch, kernel_size=(1,3,3), stride=1, padding=(0,1,1)),
        )

    def forward(self, x, sigma, cond=None):
        B = x.shape[0]

        # sigma -> (B,) for embedding
        if sigma.dim() == 0:
            sigma_vec = sigma.unsqueeze(0).repeat(B)
        else:
            sigma_vec = sigma.view(B, -1)[:, 0]

        assert self.sig_embed is not None, "Set sig_embed=SigmaEmbedderSinCos(temb_ch)"
        temb = self.sig_embed(B, sigma_vec)  # (B, temb_ch)

        #if cond is not None and isinstance(cond, dict) and "vec" in cond:
            #cvec = cond["vec"]
            #if not torch.is_tensor(cvec):
            #    cvec = torch.as_tensor(cvec)
            #cvec = cvec.to(device=temb.device, dtype=temb.dtype)
            #assert cvec.shape == (B, 2), f"cond['vec'] must have shape (B, 2), got {tuple(cvec.shape)}"
            #cond_vec_emb = self.cond_vec_embed(cvec)
            #temb = temb + cond_vec_emb

        #ctx_by_res = {}
        #if cond is not None and isinstance(cond, dict) and "maps" in cond:
        #    maps = cond["maps"]
        #    if not torch.is_tensor(maps):
        #        maps = torch.as_tensor(maps)
        #    maps = maps.to(device=x.device, dtype=x.dtype)
#
        #    assert maps.ndim == 5 and maps.shape[0] == B and maps.shape[1] == self.cond_map_channels, (
        #        f"cond['maps'] must have shape (B, Cc, T, H, W) with B={B} and Cc={self.cond_map_channels}, got {tuple(maps.shape)}"
        #    )
        #    ctx_by_res = self._build_ctx_tokens(maps)

        ctx_by_res = {}
        if cond is not None and isinstance(cond, dict):
            k = cond["k"].to(device=x.device, dtype=x.dtype)             # (B,1,H,W)
            bmask = cond["bmask"].to(device=x.device, dtype=x.dtype)     # (B,1,H,W)
            source = cond["source"].to(device=x.device, dtype=x.dtype)   # (B,1,T,H,W)
            ctx_by_res = self._build_ctx_tokens(k=k, bmask=bmask, source=source)

        # start
        h = self.conv_in(x)

        # downsample: skip once per level
        skips = []
        for i, (level_blocks, down) in enumerate(zip(self.down_blocks, self.downsamples)):
            for block in level_blocks:
                if isinstance(block, CrossAttnBlock3D):
                    ctx = self._pick_ctx(ctx_by_res, h.shape[-1])
                    if ctx is not None:
                        h = block(h, ctx)
                else:
                    h = block(h, temb)
            if i < len(self.channels) - 1:   # don't store bottom skip
                skips.append(h)  # one skip per level
            h = down(h)          # downsample

        # bottleneck
        h = self.mid1(h, temb)
        h = self.mid_spatial_attn(h)
        h = self.mid_temporal_attn(h)
        if ctx_by_res:
            ctx = self._pick_ctx(ctx_by_res, h.shape[-1])
            if ctx is not None:
                h = self.mid_cross_attn(h, ctx)
        h = self.mid2(h, temb)
        #if ctx_by_res:
        #    print("ctx resolutions:", sorted(ctx_by_res.keys()), "curr_res:", h.shape[-1], "ctx shape:", self._pick_ctx(ctx_by_res, h.shape[-1]).shape, "Non empty shapes means cross-attn is being fed tokens")

        # upsample: pop one skip per level
        for up, level_blocks in zip(self.upsamples, self.up_blocks):
            h = up(h)
            skip = skips.pop()  # pop corresponding skip
            h = torch.cat([h, skip], dim=1)
            for block in level_blocks:
                if isinstance(block, CrossAttnBlock3D):
                    ctx = self._pick_ctx(ctx_by_res, h.shape[-1])
                    if ctx is not None:
                        h = block(h, ctx)
                else:
                    h = block(h, temb)

        return self.out_layer(h)

    def _ctx_downsample(self, m: torch.Tensor, target_res: int) -> torch.Tensor:
        """
        m: (B, D, T, Hc, Wc) after cond_map_proj
        returns: (B, D, T, target_res, target_res)
        """
        B, D, T, Hc, Wc = m.shape
        # treat time as batch so we can use 2D interpolate
        x = m.permute(0, 2, 1, 3, 4).reshape(B * T, D, Hc, Wc)
        x = F.interpolate(x, size=(target_res, target_res), mode="area")  # stable for continuous maps
        x = x.reshape(B, T, D, target_res, target_res).permute(0, 2, 1, 3, 4)
        return x

    #def _build_ctx_tokens(self, maps: torch.Tensor) -> dict[int, torch.Tensor]:
    #    """
    #    maps: (B, Cc, T, H, W) (full-res, e.g. 128x128)
    #    returns dict: res -> ctx_tokens (B, N, ctx_dim) where N = T*res*res
    #    """
    #    # project channels first at full res
    #    m = self.cond_map_proj(maps)  # (B, ctx_dim, T, H, W)
#
    #    ctx_by_res = {}
    #    for r in self.ctx_resolutions:
    #        mr = self._ctx_downsample(m, r)              # (B, ctx_dim, T, r, r)
    #        mr = self.ctx_pos[str(r)](mr)                # add learned pos enc at that r
    #        ctx = rearrange(mr, "b d t h w -> b (t h w) d")
    #        ctx_by_res[r] = ctx
    #    return ctx_by_res

    def _build_ctx_tokens(self, *, k: torch.Tensor, bmask: torch.Tensor, source: torch.Tensor) -> dict[int, torch.Tensor]:
        # k:     (B,1,H,W)     static
        # bmask: (B,1,H,W)     static
        # source:(B,1,T,H,W)   dynamic
        ctx_by_res = {}
        B, _, T, H, W = source.shape

        for r in self.ctx_resolutions:
            k_r = self._ds_area_2d(k, r)         # (B,1,r,r)
            b_r = self._ds_bmask_2d(bmask, r)    # (B,1,r,r)
            s_r = self._ds_area_3d_time_as_batch(source, r).clamp(0.0, 1.0)  # (B,1,T,r,r)

            k_feat = self.k_proj2d(k_r)          # (B,ctx_dim,r,r)
            b_feat = self.bmask_proj2d(b_r)      # (B,ctx_dim,r,r)
            s_feat = self.src_proj3d(s_r)        # (B,ctx_dim,T,r,r)

            k_feat = k_feat[:, :, None].expand(-1, -1, T, -1, -1)
            b_feat = b_feat[:, :, None].expand(-1, -1, T, -1, -1)

            m = self.ctx_mix(torch.cat([s_feat, k_feat, b_feat], dim=1))  # (B,ctx_dim,T,r,r)

            # ---- NEW: add temporal embedding (unique per t) ----
            if T > self.ctx_time_emb.num_embeddings:
                raise ValueError(
                    f"T={T} exceeds ctx_time_emb size={self.ctx_time_emb.num_embeddings}. "
                    f"Increase seq_len in Unet(...) or use a larger embedding."
                )

            t_ids = torch.arange(T, device=m.device)                      # (T,)
            t_emb = self.ctx_time_emb(t_ids).to(dtype=m.dtype)            # (T, ctx_dim)
            t_emb = t_emb.transpose(0, 1)[None, :, :, None, None]         # (1, ctx_dim, T, 1, 1)
            m = m + t_emb                                                 # broadcast over (B,ctx_dim,T,r,r)

            # spatial pos enc (your existing learned per-(r,r) grid)
            m = self.ctx_pos[str(r)](m)

            ctx_by_res[r] = rearrange(m, "b d t h w -> b (t h w) d")       # (B, T*r*r, ctx_dim)

        return ctx_by_res

    def _ds_area_2d(self, x: torch.Tensor, r: int) -> torch.Tensor:
        # x: (B,1,H,W) -> (B,1,r,r)
        return F.interpolate(x, size=(r, r), mode="area")

    def _ds_bmask_2d(self, x: torch.Tensor, r: int) -> torch.Tensor:
        # x: (B,1,H,W) binary-ish. Prefer max-pool when divisible; else nearest.
        B, C, H, W = x.shape
        if H % r == 0 and W % r == 0:
            fh, fw = H // r, W // r
            return F.max_pool2d(x, kernel_size=(fh, fw), stride=(fh, fw))
        return F.interpolate(x, size=(r, r), mode="nearest")

    def _ds_area_3d_time_as_batch(self, x: torch.Tensor, r: int) -> torch.Tensor:
        # x: (B,1,T,H,W) -> (B,1,T,r,r)
        B, C, T, H, W = x.shape
        y = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        y = F.interpolate(y, size=(r, r), mode="area")
        y = y.reshape(B, T, C, r, r).permute(0, 2, 1, 3, 4)
        return y

    def _pick_ctx(self, ctx_by_res: dict[int, torch.Tensor], curr_res: int) -> torch.Tensor | None:
        if not ctx_by_res:
            return None
        if curr_res in ctx_by_res:
            return ctx_by_res[curr_res]
        # fallback: choose nearest resolution
        nearest = min(ctx_by_res.keys(), key=lambda r: abs(r - curr_res))
        return ctx_by_res[nearest]
