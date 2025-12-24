"""
Docstring for src.diffusion.video_diffusion
placeholder file for now
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from VAE import Encoder3D, Decoder3D, VAE3D



class Diffusion():
    def __init__(self, noising_steps=1000, beta_start=1e-4, beta_end=0.02, dim = 256, device="cpu"):
        self.noising_steps = noising_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta = torch.linspace(self.beta_start,self.beta_end,self.noising_steps).to(device)
        self.dim = dim
        self.alpha = 1 - self.beta
        self.alpha_hat = torch.cumprod(self.alpha,dim=0)
    def noise(self,x,t):
        """
        q(x_t|x_0) = N(x_t; sqrt(alpha) * x_0, (1-alpha) * noise) 
        x_t = sqrt(alpha) * x_0 + sqrt(1-alpha) * noise
        """
        sqrt_a = torch.sqrt(self.alpha[t])
        sqrt_a_hat = torch.sqrt(1-self.alpha[t])
        noise = torch.randn_like(x)
        return sqrt_a * x + sqrt_a_hat * noise, noise

if __name__ == "__main__":
    dif = Diffusion()
    print(dif.alpha.size())
    print(dif.alpha_hat.size())

#encoder = Encoder3D()
#decoder = Decoder3D()
#########Once trained load weights###########
#vae = VAE3D()
#vae.load_state_dict(torch.load("place_holder.pt"))
#encoder.load_state_dict(vae.encoder.state_dict())
#decoder.load_state_dict(vae.decoder.state_dict())