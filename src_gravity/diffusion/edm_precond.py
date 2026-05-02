import torch
from torch import nn
from typing import Optional, Any, Dict

from src_gravity.diffusion.diffusion_interface import DiffusionInterface

def _broadcast_sigma(sigma: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    sigma: (B,) or scalar ()
    returns broadcastable sigma shaped like (B,1,1,1,1) to match x (B,C,T,H,W)
    """
    B = x.shape[0]
    if sigma.ndim == 0:
        s = sigma.expand(B)
    else:
        s = sigma.view(B, -1)[:, 0]
    while s.ndim < x.ndim:
        s = s.unsqueeze(-1)
    return s

class EDMPrecond(nn.Module, DiffusionInterface):
    """
    Karras/EDM preconditioning wrapper.

    Inner net is trained to output a "denoised residual" which is combined as:
      x0_hat = c_skip(σ) * x + c_out(σ) * net(c_in(σ)*x, c_noise(σ), cond)
    Then we convert to eps_hat (your training target):
      eps_hat = (x - x0_hat) / σ

    This lets you keep eps-pred training but with proper EDM conditioning strength at high σ.
    """
    def __init__(self, net: nn.Module, input_dims: tuple):
        super().__init__()
        self.net = net
        self.input_dims = input_dims  # required by DiffusionInterface.rand_input

    @staticmethod
    def _coeffs(sigma_scalar: torch.Tensor):
        """
        sigma_scalar: broadcasted (B,1,1,1,1) or compatible with x
        Return EDM coefficients.
        """
        # These assume data std ~ 1 (since you normalized latents).
        # If you ever change latent norm drastically, revisit.
        sigma2 = sigma_scalar * sigma_scalar
        denom = torch.sqrt(1.0 + sigma2)

        c_in   = 1.0 / denom
        c_skip = 1.0 / (1.0 + sigma2)
        c_out  = sigma_scalar / denom

        return c_in, c_skip, c_out

    @staticmethod
    def _c_noise(sigma_vec: torch.Tensor) -> torch.Tensor:
        """
        sigma_vec: (B,) vector (NOT broadcasted)
        EDM uses log(sigma)/4 as the "noise level" embedding input.
        """
        return 0.25 * torch.log(sigma_vec.clamp_min(1e-12))

    def forward(self, x: torch.Tensor, sigma: torch.Tensor, cond: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        B = x.shape[0]

        # sigma vector for embedding (B,)  -- MUST be positive
        if sigma.ndim == 0:
            sigma_vec = sigma.expand(B)
        else:
            sigma_vec = sigma.view(B, -1)[:, 0]

        # broadcast sigma to x dims
        sigma_b = _broadcast_sigma(sigma, x)

        c_in, c_skip, c_out = self._coeffs(sigma_b)

        # network input (scaled)
        x_in = c_in * x

        # IMPORTANT: pass sigma_vec (>=0) into your UNet (since it expects sigma, not log-sigma)
        model_out = self.net(x_in, sigma_vec, cond=cond)

        # x0 estimate (denoised)
        x0_hat = c_skip * x + c_out * model_out

        # convert to eps prediction
        eps_hat = (x - x0_hat) / sigma_b.clamp_min(1e-12)
        return eps_hat

    def predict_eps(self, x: torch.Tensor, sigma: torch.Tensor, cond: Any = None) -> torch.Tensor:
        return self.forward(x, sigma, cond=cond)