import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

def Normalize3D(ch):
    #this relies on channels being divisible by 32
    return torch.nn.GroupNorm(num_groups=32, num_channels=ch, eps=1e-6, affine=True)

def Upsample3D(ch):
    return nn.Sequential(
        nn.Upsample(scale_factor=(1,2,2), mode='nearest'),
        torch.nn.Conv3d(ch, ch, kernel_size=(1,3,3), stride=1, padding=(0,1,1)),
    )

def Downsample3D(ch):
    return nn.Conv3d(ch, ch, kernel_size=(1,3,3), stride=(1,2,2), padding=(0,1,1))

#can be nice to test this as well
#def Downsample3D(ch):
#    return nn.Sequential(
#        nn.AvgPool3d(kernel_size=(1,2,2), stride=(1,2,2)),
#        nn.Conv3d(ch, ch, kernel_size=(1,3,3), padding=(0,1,1)),
#    )
"""
class ResnetBlock3D(nn.Module):
    #using SiLU activation here
    def __init__(self, *, in_ch, out_ch=None, conv_shortcut=False,
                 dropout, temb_channels=512):
        super().__init__()
        self.in_ch = in_ch
        out_ch = in_ch if out_ch is None else out_ch
        self.out_ch = out_ch
        self.use_conv_shortcut = conv_shortcut

        self.spatial_layer1 = nn.Sequential(
            Normalize3D(in_ch),
            nn.SiLU(),
            #spatial conv, we have video tensor (B, C, T, H, W), so kernel is (1,3,3) to only look spatially
            #and dont pad temporally (time dimension should be preserved)
            torch.nn.Conv3d(in_ch, out_ch, kernel_size=(1,3,3), stride=1, padding=(0,1,1)),
        )
        self.temb_proj = nn.Sequential(
            nn.SiLU(),
            torch.nn.Linear(temb_channels, out_ch),
        )

        #FiLM conditioning
        #self.temb_proj = nn.Sequential(
        #    nn.SiLU(),
        #    nn.Linear(temb_channels, 2 * out_ch),
        #)

        #self.temporal_layer = nn.Sequential(
        #    Normalize3D(out_ch),
        #    nn.SiLU(),
        #    torch.nn.Dropout(dropout),
            #temporal conv, we have video tensor (B, C, T, H, W), so kernel is (3,1,1) to only look temporally
        #    torch.nn.Conv3d(out_ch, out_ch, kernel_size=(3,1,1), stride=1, padding=(1,0,0)),
        #)

        self.spatial_layer2 = nn.Sequential(
            Normalize3D(out_ch),
            nn.SiLU(),
            torch.nn.Dropout(dropout),
            #spatial conv, we have video tensor (B, C, T, H, W), so kernel is (1,3,3) to only look spatially
            #and dont pad temporally (time dimension should be preserved)
            torch.nn.Conv3d(out_ch, out_ch, kernel_size=(1,3,3), stride=1, padding=(0,1,1)),
        )
        if in_ch != out_ch:
            self.shortcut = nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=1, padding=0)

    def forward(self, x, temb):
        h = x
        h = self.spatial_layer1(h)
        h = h + self.temb_proj(temb)[:, :, None, None, None] #(B, C, 1, 1, 1)

        #FiLM conditioning
        #film = self.temb_proj(temb)                       # (B, 2C)
        #scale, shift = film.chunk(2, dim=1)               # (B, C), (B, C)
        #scale = scale[:, :, None, None, None]
        #shift = shift[:, :, None, None, None]
        #h = h * (1.0 + scale) + shift

        #h = self.temporal_layer(h)
        h = self.spatial_layer2(h)
        if self.in_ch != self.out_ch:
            x = self.shortcut(x)
        #no final activation here, dont know why, its done in ResNet paper
        return x + h
"""

class ResnetBlock3D(nn.Module):
    def __init__(self, *, in_ch, out_ch=None, conv_shortcut=False,
                 dropout, temb_channels=512):
        super().__init__()
        self.in_ch = in_ch
        out_ch = in_ch if out_ch is None else out_ch
        self.out_ch = out_ch
        self.use_conv_shortcut = conv_shortcut

        # layer 1
        self.norm1 = Normalize3D(in_ch)
        self.act1  = nn.SiLU()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=(1,3,3), stride=1, padding=(0,1,1))

        # FiLM: produce (scale, shift)
        self.temb_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(temb_channels, 2 * out_ch),
        )
        # optional stability: start as identity (scale=0, shift=0)
        nn.init.zeros_(self.temb_proj[-1].weight)
        nn.init.zeros_(self.temb_proj[-1].bias)

        # layer 2
        self.norm2 = Normalize3D(out_ch)
        self.act2  = nn.SiLU()
        self.drop  = nn.Dropout(dropout)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=(1,3,3), stride=1, padding=(0,1,1))

        if in_ch != out_ch:
            self.shortcut = nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=1, padding=0)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(self.act1(self.norm1(x)))

        # scale-shift FiLM on norm2
        film = self.temb_proj(temb).to(dtype=h.dtype)          # (B, 2*out_ch)
        scale, shift = film.chunk(2, dim=1)                    # (B,out_ch), (B,out_ch)
        scale = scale[:, :, None, None, None]
        shift = shift[:, :, None, None, None]

        h = self.norm2(h)
        h = h * (1.0 + scale) + shift
        h = self.conv2(self.drop(self.act2(h)))

        return self.shortcut(x) + h
        
#Positional Embeddings
class PositionalEncoding(nn.Module):
    def __init__(self, C, H, W):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, C, 1, H, W))
        nn.init.normal_(self.pos, std=0.02)
    def forward(self, x):  # x: (B,C,T,H,W)
        return x + self.pos

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):  # x: (B, N, D)
        q, k, v = rearrange(
            self.qkv(x),
            'b n (qkv h d) -> qkv b h n d',
            qkv=3, h=self.num_heads, d=self.head_dim
        )
        out = F.scaled_dot_product_attention(q, k, v)  # (B, h, N, d)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.proj(out)

class SpatialAttnBlock(nn.Module):
    """
    Spatial self-attention per frame.
    Input/Output: (B, C, T, H, W)
    """
    def __init__(self, ch, num_heads=4, H=None, W=None, pos_emb=None):
        super().__init__()
        self.norm = Normalize3D(ch)
        self.pos_emb = pos_emb or (PositionalEncoding(ch, H, W) if H and W else None)
        self.attn = Attention(dim=ch, num_heads=num_heads)
        self.proj_out = nn.Conv3d(ch, ch, 1)

    def forward(self, x, temb=None):
        B, C, T, H, W = x.shape
        h = self.norm(x)
        if self.pos_emb is not None:
            h = self.pos_emb(h)              # (B,C,T,H,W)
        h = rearrange(h, 'b c t h w -> (b t) (h w) c')  # (BT, HW, C)
        h = self.attn(h)
        h = rearrange(h, '(b t) (h w) c -> b c t h w', b=B, t=T, h=H, w=W)
        return x + self.proj_out(h)

class TemporalAttnBlock(nn.Module):
    def __init__(self, ch, num_heads=4, pos_emb: nn.Embedding | None = None):
        super().__init__()
        self.norm = Normalize3D(ch)
        self.attn = Attention(dim=ch, num_heads=num_heads)
        self.proj_out = nn.Conv3d(ch, ch, 1)
        self.pos_emb = pos_emb  # should map (T,) -> (T, ch)

    def forward(self, x, temb=None):
        B, C, T, H, W = x.shape
        h = self.norm(x)
        h = rearrange(h, 'b c t h w -> (b h w) t c')  # (BHW, T, C)

        if self.pos_emb is not None:
            pos = self.pos_emb(torch.arange(T, device=h.device))  # (T, C)
            pos = pos.unsqueeze(0).expand(h.shape[0], -1, -1)     # (BHW, T, C)
            h = h + pos

        h = self.attn(h)
        h = rearrange(h, '(b h w) t c -> b c t h w', b=B, h=H, w=W)
        return x + self.proj_out(h)

class CrossAttnBlock3D(nn.Module):
    """
    Cross-attention on context tokens.
    x:   (B, C, T, H, W)
    ctx: (B, N, Dctx)
    """
    def __init__(self, ch, ctx_dim, num_heads=4):
        super().__init__()
        assert ch % num_heads == 0
        self.norm = Normalize3D(ch)
        self.num_heads = num_heads
        self.head_dim = ch // num_heads

        self.to_q = nn.Linear(ch, ch)
        self.to_k = nn.Linear(ctx_dim, ch)
        self.to_v = nn.Linear(ctx_dim, ch)
        self.proj_out = nn.Conv3d(ch, ch, kernel_size=1)

    def forward(self, x, ctx, temb=None):
        B, C, T, H, W = x.shape
        h = self.norm(x)

        q = rearrange(h, 'b c t h w -> b (t h w) c')
        q = self.to_q(q)
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.num_heads, d=self.head_dim)

        k = self.to_k(ctx)
        v = self.to_v(ctx)
        k = rearrange(k, 'b n (h d) -> b h n d', h=self.num_heads, d=self.head_dim)
        v = rearrange(v, 'b n (h d) -> b h n d', h=self.num_heads, d=self.head_dim)

        out = F.scaled_dot_product_attention(q, k, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = rearrange(out, 'b (t h w) c -> b c t h w', t=T, h=H, w=W)

        return x + self.proj_out(out)
