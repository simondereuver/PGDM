
import torch
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):
    def __init__(self,channels, num_heads=5):
        super(Attention, self).__init__()
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            batch_first=True
        )

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8,out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8,out_channels),
            nn.ReLU()
        )
    def forward(self,x):
        return self.net(x)

class VAE(nn.Module):
    def __init__(self, dim_size, hidden_size):
        super(VAE,self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(dim_size, 16,kernel_size=3),
            nn.Flatten(),
            nn.Linear(3072, 2048),
            nn.Linear(2048, 1024),
            nn.Linear(1024, hidden_size)
            )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_size, 1024),
            nn.Linear(1024, 2048),
            nn.Linear(2048, 3072),
            nn.ConvTranspose2d(3072,16,kernel_size=3),
            nn.Conv3d(16, dim_size,kernel_size=3),
            nn.Tanh()

        )
    def encode(self,x):
        return self.encoder(x)
    def decode(self,x):
        return self.decoder(x)
    def forward(self,x):
        return self.decode(self.encode(x))
    
class Encoder3D(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv3d(3, 32, kernel_size=3, stride=2, padding=1),  # 16³
            nn.Tanh(),
            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1), # 8³
            nn.Tanh(),
            nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1),# 4³
            nn.Tanh()
        )

        self.flatten = nn.Flatten()
        self.fc_mu = nn.Linear(8192, latent_dim)
        self.fc_logvar = nn.Linear(8192, latent_dim)

    def forward(self, x):
        x = self.conv(x)
        x = self.flatten(x)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar

def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std

class Decoder3D(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()

        self.fc = nn.Linear(latent_dim, 128 * 4 * 4 * 4)

        self.deconv = nn.Sequential(
            nn.ConvTranspose3d(128, 64, kernel_size=3, stride=2, padding=1), # 8³
            nn.Tanh(),
            nn.ConvTranspose3d(64, 32, kernel_size=3, stride=2, padding=1),  # 16³
            nn.Tanh(),
            nn.ConvTranspose3d(32, 3, kernel_size=3, stride=2, padding=0),   # 32³
            nn.Tanh()  # use Tanh if data ∈ [-1,1]
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 128, 4, 4, 4)
        x = self.deconv(x)
        return x

class VAE3D(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.encoder = Encoder3D(latent_dim)
        self.decoder = Decoder3D(latent_dim)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar


def vae_loss(recon_x, x, mu, logvar):
    recon_loss = F.mse_loss(recon_x, x, reduction='sum')
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl

#vae = VAE3D()
#optimizer = torch.optim.Adam(vae.parameters(), lr=1e-5)
#for _ in range(1000):
#    x = torch.rand((15,3,27,27,27))
#    x_pred, mu, logvar = vae(x)
#    loss = vae_loss(x_pred,x, mu, logvar)
#    optimizer.zero_grad()
#    loss.backward()
#    optimizer.step()
#    print(loss)
#
#
#