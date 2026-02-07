"""U-Net Video Diffusion Model, this file contains the 3D U-Net architecture."""
import torch
from torch import nn
from einops import rearrange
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
        ctx_dim: int = 256,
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
        #CROSS ATTENTiON
        self.cond_map_proj = nn.Conv3d(cond_map_channels, ctx_dim, kernel_size=1)
        self.cond_map_pool = nn.AvgPool3d(
            kernel_size=(1, cond_pool, cond_pool),
            stride=(1, cond_pool, cond_pool),
        )
        pooled_res = in_dim // cond_pool
        self.ctx_pos = PositionalEncoding(ctx_dim, pooled_res, pooled_res)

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

        ctx_tokens = None
        if cond is not None and isinstance(cond, dict) and "maps" in cond:
            maps = cond["maps"]
            if not torch.is_tensor(maps):
                maps = torch.as_tensor(maps)
            maps = maps.to(device=x.device, dtype=x.dtype)
            assert maps.ndim == 5 and maps.shape[0] == B and maps.shape[1] == self.cond_map_channels, (
                f"cond['maps'] must have shape (B, Cc, T, H, W) with B={B} and Cc={self.cond_map_channels}, got {tuple(maps.shape)}"
            )
            m = self.cond_map_proj(maps)
            m = self.cond_map_pool(m)
            m = self.ctx_pos(m)
            ctx_tokens = rearrange(m, "b d t h w -> b (t h w) d")

        # start
        h = self.conv_in(x)

        # downsample: skip once per level
        skips = []
        for i, (level_blocks, down) in enumerate(zip(self.down_blocks, self.downsamples)):
            for block in level_blocks:
                if isinstance(block, CrossAttnBlock3D):
                    if ctx_tokens is not None:
                        h = block(h, ctx_tokens)
                else:
                    h = block(h, temb)
            if i < len(self.channels) - 1:   # don't store bottom skip
                skips.append(h)  # one skip per level
            h = down(h)          # downsample

        # bottleneck
        h = self.mid1(h, temb)
        h = self.mid_spatial_attn(h)
        h = self.mid_temporal_attn(h)
        if ctx_tokens is not None:
            h = self.mid_cross_attn(h, ctx_tokens)
        h = self.mid2(h, temb)

        # upsample: pop one skip per level
        for up, level_blocks in zip(self.upsamples, self.up_blocks):
            h = up(h)
            skip = skips.pop()  # pop corresponding skip
            h = torch.cat([h, skip], dim=1)
            for block in level_blocks:
                if isinstance(block, CrossAttnBlock3D):
                    if ctx_tokens is not None:
                        h = block(h, ctx_tokens)
                else:
                    h = block(h, temb)

        return self.out_layer(h)
