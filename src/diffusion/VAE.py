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
        # IMPORTANT: no Tanh here because your normalized values are not in [-1,1]
        # and diffusion prefers unbounded-ish latents.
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
