import torch
from torch import nn

def get_sigma_embeds(batch_size: int,
                       sigma: torch.Tensor,
                       *,
                       scaling_factor: float = 0.5,
                       log_scale: bool = True) -> torch.Tensor:
    if sigma.ndim == 0:
        sigma = sigma.expand(batch_size)
    else:
        if sigma.shape != (batch_size,):
            raise ValueError(f"sigma must be scalar () or shape (B,), got {tuple(sigma.shape)}")

    if log_scale:
        sigma = sigma.log()

    s = sigma[:, None] * scaling_factor 
    return torch.cat((s.sin(), s.cos()), dim=1)  

class SigmaEmbedderSinCos(nn.Module):
    def __init__(self, hidden_size: int, scaling_factor: float = 0.5, log_scale: bool = True):
        super().__init__()
        self.scaling_factor = float(scaling_factor)
        self.log_scale = bool(log_scale)

        self.net = nn.Sequential(
            nn.Linear(2, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, batch_size: int, sigma: torch.Tensor) -> torch.Tensor:
        emb = get_sigma_embeds(
            batch_size,
            sigma,
            scaling_factor=self.scaling_factor,
            log_scale=self.log_scale,
        )  
        return self.net(emb)