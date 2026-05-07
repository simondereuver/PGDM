import math

import torch
import numpy as np
from accelerate import Accelerator
from torch import nn
from tqdm import tqdm
from types import SimpleNamespace
from typing import Optional, Callable, Any

from src.diffusion.diffusion_interface import LossConfig

class Schedule:
    '''Diffusion noise schedules parameterized by sigma'''
    def __init__(self, sigmas: torch.FloatTensor):
        self.sigmas = sigmas

    def __getitem__(self, i) -> torch.FloatTensor:
        return self.sigmas[i]

    def __len__(self) -> int:
        return len(self.sigmas)

    def sample_sigmas(self, steps: int) -> torch.FloatTensor:
        '''Called during sampling to get a decreasing sigma schedule with a
        specified number of sampling steps:
          - Spacing is "trailing" as in Table 2 of https://arxiv.org/abs/2305.08891
                    - Includes initial sigma and terminates at sigma=0
            i.e. len(schedule.sample_sigmas(steps)) == steps + 1
        '''
        if steps <= 0:
                raise ValueError(f"steps must be > 0, got {steps}")
        indices = list((len(self) * (1 - np.arange(0, steps)/steps))
                       .round().astype(np.int64) - 1)
        sigmas = self[indices]
        return torch.cat([sigmas, sigmas.new_zeros(1)], dim=0)

    def sample_sigmas_karras(self, steps: int, rho: float = 7.0) -> torch.FloatTensor:
        """
        Karras/EDM schedule: spends more steps at high sigma.
        Returns length steps+1 and ends with 0.
        """
        if steps <= 0:
            raise ValueError(f"steps must be > 0, got {steps}")

        sigma_min = float(self.sigmas[0].item())      # logspace: [min ... max]
        sigma_max = float(self.sigmas[-1].item())

        ramp = torch.linspace(0, 1, steps, device=self.sigmas.device)
        inv_rho = 1.0 / rho
        sig = (sigma_max**inv_rho + ramp * (sigma_min**inv_rho - sigma_max**inv_rho)) ** rho
        sig = sig.to(self.sigmas)
        sigmas = torch.cat([sig, sig.new_zeros(1)], dim=0)  # append 0
        return sigmas

    def sample_batch(self, x0: torch.FloatTensor) -> torch.FloatTensor:
        '''Called during training to get a batch of randomly sampled sigma values
        '''
        batchsize = x0.shape[0]
        return self[torch.randint(len(self), (batchsize,))].to(x0)

# Simple log-linear schedule works for training many diffusion models
class ScheduleLogLinear(Schedule):
    def __init__(self, N: int, sigma_min: float=0.02, sigma_max: float=10):
        super().__init__(torch.logspace(math.log10(sigma_min), math.log10(sigma_max), N))

# Training helper functions
def generate_train_sample(batch, schedule: Schedule):
    if isinstance(batch, (tuple, list)) and len(batch) == 2:
        x0, cond = batch
    elif isinstance(batch, (tuple, list)) and len(batch) == 3:
        x0, cond, raw_T = batch
        sigma = schedule.sample_batch(x0)
        eps = torch.randn_like(x0)
        return x0, sigma, eps, cond, raw_T
    else:
        x0, cond = batch, None

    sigma = schedule.sample_batch(x0)  # (B,)
    eps = torch.randn_like(x0)
    return x0, sigma, eps, cond

def make_latent_norm_fns(per_channel, mean_c, std_c, device: torch.device):
    if per_channel:
        # mean_c/std_c may be numpy arrays (pickle) or lists; convert robustly
        mean_c_t = torch.as_tensor(mean_c, dtype=torch.float32, device=device)
        std_c_t = torch.as_tensor(std_c, dtype=torch.float32, device=device).clamp_min(1e-6)

        def norm(z_raw: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_raw.ndim - 2)  # (1,C,1,1,1)
            return (z_raw - mean_c_t.view(view)) / std_c_t.view(view)

        def unnorm(z_n: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_n.ndim - 2)
            return z_n * std_c_t.view(view) + mean_c_t.view(view)

        return norm, unnorm, "per_channel"
# Model methods
def training_loop_hc(loader, model, vae, schedule, accelerator=None, epochs=10000, lr=1e-3,
                  preprocess_batch=None, loss_cfg=None, physics_loss_fn=None,
<<<<<<< HEAD
                  channel_norm=None,
                  latent_mean_c=None,
                  latent_std_c=None,
                  x0_aux_weight: float = 0.0,
=======
                  x0_aux_weight: float = 0.0,
                  channel_weights: Optional[torch.Tensor] = None,
>>>>>>> origin
                  debug_shapes: bool = False,
                  ):
    """
    Training loop generator for diffusion models.
    Yields a SimpleNamespace with keys if return_components is True:
      loss: total loss
      data_loss: data loss component
      phys_loss: physics loss component (0 when physics disabled)
    """
    accelerator = accelerator or Accelerator()
    loss_cfg = loss_cfg or LossConfig()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    norm_lat, unnorm_lat, norm_mode = make_latent_norm_fns(channel_norm,latent_mean_c, latent_std_c, accelerator.device)

    ch_w: Optional[torch.Tensor] = None
    if channel_weights is not None:
        if channel_weights.ndim != 1:
            raise ValueError(f"channel_weights must be 1D, got shape={tuple(channel_weights.shape)}")
        ch_w = channel_weights.detach().clone().to(device=accelerator.device, dtype=torch.float32)
        ch_w = ch_w / ch_w.mean().clamp_min(1e-12)

    global_step = 0
    printed_debug_shapes = False
    for epoch in (pbar := tqdm(range(epochs), desc="Training DM model")):
        for batch in loader:
            if preprocess_batch is not None:
                batch = preprocess_batch(batch, accelerator.device)
            model.train()

            with accelerator.accumulate(model):
                optimizer.zero_grad(set_to_none=True)
                x0, sigma_vec, eps, cond, raw_T = generate_train_sample(batch, schedule)

                # broadcast sigma to x shape
                sigma_b = sigma_vec
                while sigma_b.ndim < x0.ndim:
                    sigma_b = sigma_b.unsqueeze(-1)

                # forward
                xt = x0 + sigma_b * eps

                with accelerator.autocast():
                    eps_hat = model.predict_eps(xt, sigma_vec, cond=cond)
                assert eps_hat.shape == eps.shape, f"eps_hat {eps_hat.shape} != eps {eps.shape}"

                if debug_shapes and not printed_debug_shapes:
                    print(
                        f"[training_loop shapes] x0={tuple(x0.shape)} sigma_vec={tuple(sigma_vec.shape)} "
                        f"sigma_b={tuple(sigma_b.shape)} xt={tuple(xt.shape)} eps_hat={tuple(eps_hat.shape)}"
                    )
                    printed_debug_shapes = True

<<<<<<< HEAD
                # per-sample noise loss
                mse_eps = (eps_hat - eps).pow(2).flatten(1).mean(dim=1)  # (B,)
=======
                                # per-sample noise loss
                eps_err2 = (eps_hat - eps).pow(2)
                if ch_w is not None:
                    if eps_err2.shape[1] != ch_w.numel():
                        raise ValueError(
                            f"channel_weights length {ch_w.numel()} != model channels {eps_err2.shape[1]}"
                        )
                    eps_err2 = eps_err2 * ch_w.to(dtype=eps_err2.dtype).view(
                        1,
                        -1,
                        *([1] * (eps_err2.ndim - 2)),
                    )
                mse_eps = eps_err2.flatten(1).mean(dim=1)  # (B,)
>>>>>>> origin
                data_loss = mse_eps.mean()

                # x0 auxiliary loss (OLD BEHAVIOR)
                x0_hat = xt - sigma_b * eps_hat
<<<<<<< HEAD
                mse_x0 = (x0_hat - x0).pow(2).flatten(1).mean(dim=1)  # (B,)
                x0_aux = mse_x0.mean()
                
                loss_cfg.w_physics = epoch/(epochs-100)
                if physics_loss_fn is not None and loss_cfg.w_physics > 0:
                    vae.eval()
                    x0_hat_lat = unnorm_lat(x0_hat)
                    decoded_x0_hat = vae.decoder(x0_hat_lat)   # keep graph
                    phys_loss = physics_loss_fn(decoded_x0_hat, cond, raw_T)
=======
                x0_err2 = (x0_hat - x0).pow(2)
                if ch_w is not None:
                    x0_err2 = x0_err2 * ch_w.to(dtype=x0_err2.dtype).view(
                        1,
                        -1,
                        *([1] * (x0_err2.ndim - 2)),
                    )
                mse_x0 = x0_err2.flatten(1).mean(dim=1)  # (B,)
                x0_aux = mse_x0.mean()

                # physics (if enabled)
                if physics_loss_fn is not None and loss_cfg.w_physics > 0:
                    phys_loss = physics_loss_fn(x0_hat, cond, aux={"sigma": sigma_vec, "global_step": global_step})
>>>>>>> origin
                else:
                    phys_loss = x0.new_zeros(())

                loss = (
                    loss_cfg.w_data * data_loss
                    + x0_aux_weight * x0_aux
                    + loss_cfg.w_physics * phys_loss
                )
            
                accelerator.backward(loss)
                optimizer.step()
            if accelerator.sync_gradients:
                global_step += 1

            pbar.set_postfix(loss=f"{loss.item():.4f}")
            
            yield SimpleNamespace(
                loss=loss,
                data_loss=data_loss,
                phys_loss=phys_loss,
                x0=x0,
                xt=xt,
                sigma=sigma_vec,
                eps=eps,
                cond=cond,
                batch=batch,
                global_step=global_step,
                x0_aux=x0_aux,
            )

@torch.no_grad()
def edm_heun_sampler(
    model: nn.Module,
    sigmas: torch.FloatTensor,
    xt: torch.FloatTensor,
    cond: Optional[object] = None,
    *,
    s_churn: float = 0.0,
    s_tmin: float = 0.0,
    s_tmax: float = float("inf"),
    s_noise: float = 1.0,
    debug_print: bool = False,
) -> torch.Tensor:
    """
    EDM-style sampler in sigma-space using Heun (2nd order).
    Assumes training parameterization: xt = x0 + sigma * eps, model predicts eps.

    - Model is always called with sigma_vec shape (B,)
    - Returns the final xt at sigma=0 (not a generator)
    """
    model.eval()
    device = xt.device
    B = xt.shape[0]

    # move cond
    if cond is not None:
        if isinstance(cond, dict):
            assert all(torch.is_tensor(v) and v.shape[0] == B for v in cond.values())
            cond = {k: v.to(device) for k, v in cond.items()}
        else:
            assert torch.is_tensor(cond) and cond.shape[0] == B
            cond = cond.to(device)

    if debug_print:
        print(
            f"[edm_heun_sampler] init: sigma0={float(sigmas[0]):.4f} "
            f"xt mean={xt.mean().item():+.3e} std={xt.std().item():.3e}"
        )

    for i in range(len(sigmas) - 1):
        sigma = sigmas[i].to(device)
        sigma_next = sigmas[i + 1].to(device)

        # ---- churn (optional stochasticity at high sigma) ----
        gamma = 0.0
        if s_churn > 0.0 and (s_tmin <= float(sigma) <= s_tmax):
            gamma = min(s_churn / (len(sigmas) - 1), math.sqrt(2) - 1.0)

        sigma_hat = sigma * (1.0 + gamma)

        if gamma > 0.0:
            eps = torch.randn_like(xt) * s_noise
            xt = xt + (sigma_hat**2 - sigma**2).sqrt() * eps

        # model sigma input must be (B,)
        sigma_vec = sigma_hat.expand(B)  # (B,)
        eps_hat = model.predict_eps(xt, sigma_vec, cond=cond)

        # Euler step in sigma-space: x_{next} = x + (sigma_next - sigma_hat) * eps_hat
        dt = sigma_next - sigma_hat
        x_euler = xt + dt * eps_hat

        # Heun correction (skip if sigma_next==0)
        if float(sigma_next) == 0.0:
            xt = x_euler
        else:
            sigma_next_vec = sigma_next.expand(B)  # (B,)
            eps_hat_2 = model.predict_eps(x_euler, sigma_next_vec, cond=cond)
            xt = xt + dt * 0.5 * (eps_hat + eps_hat_2)

        if debug_print and i in (0, 1, 2, 5, 10, 20, len(sigmas) - 3):
            print(
                f"[edm_heun_sampler] i={i:03d} sig={float(sigma):.4f}->{float(sigma_next):.4f} "
                f"xt std={xt.std().item():.3e}"
            )

    return xt