"""
Docstring for src.diffusion.video_diffusion
placeholder file for now
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tqdm
from Diffusion_UNet import UNet

class Diffusion():
    def __init__(self, noising_steps=1000, beta_start=1e-4, beta_end=0.02, dim = 256, device="cpu"):
        self.noising_steps = noising_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta = torch.linspace(self.beta_start,self.beta_end,self.noising_steps).to(device)
        self.dim = dim
        self.alpha = 1 - self.beta
        self.alpha_hat = torch.cumprod(self.alpha,dim=0)
        self.device = device
    def noise(self,x,t):
        """
        q(x_t|x_0) = N(x_t; sqrt(alpha) * x_0, (1-alpha) * noise) 
        x_t = sqrt(alpha) * x_0 + sqrt(1-alpha) * noise
        """
        sqrt_a = torch.sqrt(self.alpha[t])[:, None, None, None]
        sqrt_a_hat = torch.sqrt(1-self.alpha[t])[:, None, None, None]
        noise = torch.randn_like(x)
        print(sqrt_a.shape, sqrt_a_hat.shape)
        print(x.shape)
        return sqrt_a * x + sqrt_a_hat * noise, noise

    def sample_timesteps(self, n):
        return torch.randint(low=1, high=self.noising_steps, size=(n,))

    def sample(self, model, n):
        print(f"Sampling {n} new images....")
        model.eval()
        with torch.no_grad():
            x = torch.randn((n, 3, self.img_size, self.img_size)).to(self.device)
            for i in tqdm(reversed(range(1, self.noise_steps)), position=0):
                t = (torch.ones(n) * i).long().to(self.device)
                predicted_noise = model(x, t)
                alpha = self.alpha[t][:, None, None, None]
                alpha_hat = self.alpha_hat[t][:, None, None, None]
                beta = self.beta[t][:, None, None, None]
                if i > 1:
                    noise = torch.randn_like(x)
                else:
                    noise = torch.zeros_like(x)
                x = 1 / torch.sqrt(alpha) * (x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise) + torch.sqrt(beta) * noise
        model.train()
        x = (x.clamp(-1, 1) + 1) / 2
        x = (x * 255).type(torch.uint8)
        return x

def train():
    model = UNet()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    diffusion = Diffusion()
    epochs = 1000
    batch_size = 512
    for epoch in range(epochs):
        for step in range(0, 1000, batch_size):
            print(step)
            x = torch.randn((batch_size, 3, diffusion.dim, diffusion.dim)).to(diffusion.device)
            t = diffusion.sample_timesteps(batch_size).to(diffusion.device)
            x_noisy, noise = diffusion.noise(x, t)
            noise_pred = model(x_noisy, t)
            loss = F.mse_loss(noise, noise_pred)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch}: loss = {loss.item():.4f}")






if __name__ == "__main__":
    train()

#encoder = Encoder3D()
#decoder = Decoder3D()
#########Once trained load weights###########
#vae = VAE3D()
#vae.load_state_dict(torch.load("place_holder.pt"))
#encoder.load_state_dict(vae.encoder.state_dict())
#decoder.load_state_dict(vae.decoder.state_dict())