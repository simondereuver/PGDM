import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder3D(nn.Module):
    """
    Compress H,W only; keep T intact.
    Input:  (B, C, T, H, W)
    Output: mu/logvar (B, latent_dim, T, H', W')
    """
    def __init__(self, latent_dim, in_ch: int = 3, base_ch: int = 32, num_downsamples: int = 3):
        super().__init__()

        layers = []
        ch = in_ch
        for i in range(num_downsamples):
            out_ch = base_ch * (2 ** i)
            layers.append(nn.Conv3d(ch, out_ch, kernel_size=3, stride=(1, 2, 2), padding=1))
            layers.append(nn.SiLU())
            ch = out_ch
        self.conv = nn.Sequential(*layers)

        self.to_mu = nn.Conv3d(ch, latent_dim, kernel_size=1)
        self.to_logvar = nn.Conv3d(ch, latent_dim, kernel_size=1)

    def forward(self, x):
        h = self.conv(x)
        mu = self.to_mu(h)
        logvar = self.to_logvar(h)
        return mu, logvar


def reparameterize(mu, logvar):
    # stable std
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


class Decoder3D(nn.Module):
    """
    Decode latents that preserve T and upsample H,W only.
    Input:  (B, latent_dim, T, H', W')
    Output: (B, out_ch, T, H, W)
    """
    def __init__(self, latent_dim, out_ch: int = 3, base_ch: int = 32, num_upsamples: int = 3):
        super().__init__()

        layers = []
        ch = latent_dim
        for i in reversed(range(num_upsamples)):
            out_ch_i = base_ch * (2 ** i)
            layers.append(
                nn.ConvTranspose3d(
                    ch,
                    out_ch_i,
                    kernel_size=3,
                    stride=(1, 2, 2),
                    padding=1,
                    output_padding=(0, 1, 1),
                )
            )
            layers.append(nn.SiLU())
            ch = out_ch_i

        layers.append(nn.Conv3d(ch, out_ch, kernel_size=3, padding=1))
        self.deconv = nn.Sequential(*layers)

    def forward(self, z):
        return self.deconv(z)


class VAE3D(nn.Module):
    def __init__(
        self,
        latent_dim=128,
        in_ch: int = 3,
        out_ch: int = 3,
        base_ch: int = 32,
        num_downsamples: int = 3,
    ):
        super().__init__()
        self.encoder = Encoder3D(latent_dim, in_ch=in_ch, base_ch=base_ch, num_downsamples=num_downsamples)
        self.decoder = Decoder3D(latent_dim, out_ch=out_ch, base_ch=base_ch, num_upsamples=num_downsamples)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar


def vae_loss(recon_x, x, mu, logvar, beta: float = 1e-4):
    """
    Returns: (total_loss, recon_loss, kl)
    recon_loss uses mean over batch for stable magnitudes.
    """
    # Mean squared error over all elements, averaged over batch
    recon_loss = F.mse_loss(recon_x, x, reduction="mean")

    # KL per batch (mean)
    # KL = 0.5 * sum(exp(logvar) + mu^2 - 1 - logvar)
    kl = 0.5 * torch.mean(torch.exp(logvar) + mu.pow(2) - 1.0 - logvar)

    total = recon_loss + beta * kl
    return total, recon_loss, kl

def masked_channelwise_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    ch_weights: torch.Tensor | None = None,
):
    """
    pred,target: (B,C,T,H,W)
    valid_mask:  (C,H,W), (1,C,1,H,W), or (B,C,1,H,W)
    Returns:
      loss: scalar
      mse_c: (C,) channelwise masked MSE
    """
    if pred.ndim != 5 or target.ndim != 5:
        raise ValueError(f"Expected pred/target ndim=5, got {pred.ndim} and {target.ndim}")
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred={tuple(pred.shape)} vs target={tuple(target.shape)}")

    if valid_mask.ndim == 3:
        # (C,H,W) -> (1,C,1,H,W)
        mask = valid_mask.unsqueeze(0).unsqueeze(2)
    elif valid_mask.ndim == 5:
        mask = valid_mask
    else:
        raise ValueError(
            "valid_mask must have shape (C,H,W), (1,C,1,H,W), or (B,C,1,H,W); "
            f"got {tuple(valid_mask.shape)}"
        )

    mask = mask.to(device=pred.device, dtype=pred.dtype)

    try:
        mask = mask.expand_as(pred)
    except RuntimeError as e:
        raise ValueError(
            f"valid_mask with shape {tuple(mask.shape)} cannot broadcast to pred shape {tuple(pred.shape)}"
        ) from e

    denom_c = mask.sum(dim=(0, 2, 3, 4)).clamp_min(1.0)  # (C,)
    mse_c = ((pred - target).pow(2) * mask).sum(dim=(0, 2, 3, 4)) / denom_c  # (C,)

    if ch_weights is None:
        loss = mse_c.mean()
    else:
        w = ch_weights.to(device=pred.device, dtype=pred.dtype)
        if w.ndim != 1 or w.numel() != pred.shape[1]:
            raise ValueError(
                f"ch_weights must have shape ({pred.shape[1]},), got {tuple(w.shape)}"
            )
        loss = (w * mse_c).sum() / w.sum().clamp_min(1e-12)

    return loss, mse_c

def masked_vae_loss(
    recon_x,
    x,
    valid_mask,
    mu,
    logvar,
    beta: float = 1e-4,
    ch_weights: torch.Tensor | None = None,
):
    """VAE loss with channelwise-balanced masked reconstruction MSE."""
    recon_loss, _mse_c = masked_channelwise_mse(
        recon_x,
        x,
        valid_mask,
        ch_weights=ch_weights,
    )

    kl = 0.5 * torch.mean(torch.exp(logvar) + mu.pow(2) - 1.0 - logvar)

    total = recon_loss + beta * kl
    return total, recon_loss, kl