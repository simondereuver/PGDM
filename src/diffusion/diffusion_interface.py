"""
Diffusion model interface, here we define how models interact with the diffusion process.
Loss functions, prediction types, etc.
"""
import torch
import torch.nn.functional as F
from torch import nn
from dataclasses import dataclass
from typing import Optional, Callable, Any

def alpha(sigma):
    # sigma can be scalar or broadcastable tensor
    return 1.0 / (1.0 + sigma**2)

@dataclass
class LossConfig:
    w_data: float = 1.0
    w_physics: float = 0.0

class DiffusionInterface:
    """
    Requires:
      - self.input_dims = (C,T,H,W) or whatever
      - forward(self, x, sigma, cond=None) -> predicts eps in same shape as x
    """
    input_dims: tuple

    def rand_input(self, batchsize: int, device=None):
        dev = device if device is not None else next(self.parameters()).device
        return torch.randn((batchsize,) + self.input_dims, device=dev)

    def predict_eps(self, x, sigma, cond=None):
        # default: model predicts eps directly
        return self(x, sigma, cond=cond)

    def predict_eps_cfg(self, x, sigma, cond=None, cfg_scale: float = 0.0):
        return self.predict_eps(x, sigma, cond=cond)

    def get_loss(
        self,
        x0: torch.Tensor,
        sigma: torch.Tensor,
        eps: torch.Tensor,
        cfg: LossConfig = LossConfig(),
        physics_loss_fn: Optional[Callable[[torch.Tensor, Any], torch.Tensor]] = None,
        cond: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Eps-pred training objective + optional physics loss on x0_hat.

        physics_loss_fn(x0_hat, cond) -> scalar
        Returns (total, data_loss, phys_loss).
        """
        xt = x0 + sigma * eps
        eps_hat = self.predict_eps(xt, sigma, cond=cond)

        data_loss = F.mse_loss(eps_hat, eps)
        phys_loss = torch.tensor(0.0, device=data_loss.device)
        total = cfg.w_data * data_loss

        if cfg.w_physics > 0 and physics_loss_fn is not None:
            # x0_hat estimate for eps-pred:
            x0_hat = xt - sigma * eps_hat
            phys_loss = physics_loss_fn(x0_hat, cond)
            assert phys_loss.requires_grad, "Physics loss is detached (check for no_grad())"
            total = total + cfg.w_physics * phys_loss
        return total, data_loss, phys_loss


def _broadcast_sigma(sigma: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    sigma: (B,) or scalar (), returns broadcastable (B,1,1,...) like x.
    """
    B = x.shape[0]
    if sigma.ndim == 0:
        s = sigma.expand(B)
    else:
        s = sigma.view(B, -1)[:, 0]
    while s.ndim < x.ndim:
        s = s.unsqueeze(-1)
    return s
