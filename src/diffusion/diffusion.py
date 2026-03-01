import math
from itertools import pairwise

import torch
import numpy as np
from accelerate import Accelerator
from torch import nn
from torch.utils.data import DataLoader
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
    else:
        x0, cond = batch, None

    sigma = schedule.sample_batch(x0)
    while len(sigma.shape) < len(x0.shape):
        sigma = sigma.unsqueeze(-1)
    eps = torch.randn_like(x0)
    return x0, sigma, eps, cond

# Model methods
def training_loop(loader, model, schedule, accelerator=None, epochs=10000, lr=1e-3,
                  preprocess_batch=None, loss_cfg=None, physics_loss_fn=None,
                  x0_aux_weight: float = 0.0,
                  high_sigma_weight: float = 0.0,
                  high_sigma_weight_pow: float = 2.0,
                  p_force_sigma_max: float = 0.0,
                  cond_drop_prob: float = 0.0,
                  sigma_min: float | None = None,
                  sigma_max: float | None = None,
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

    global_step = 0
    for _ in (pbar := tqdm(range(epochs), desc="Training DM model")):
        for batch in loader:
            if preprocess_batch is not None:
                batch = preprocess_batch(batch, accelerator.device)
            model.train()

            with accelerator.accumulate(model):
                optimizer.zero_grad(set_to_none=True)
                x0, sigma, eps, cond = generate_train_sample(batch, schedule)

                # ---- Ensure UNet conditioning never sees T_gt ----
                phys_fn_eff = physics_loss_fn  # what we will pass into model.get_loss

                if phys_fn_eff is not None and isinstance(cond, dict) and ("T_gt" in cond):
                    # Keep T_gt for physics only
                    T_gt = cond["T_gt"]

                    # Strip T_gt from the conditioning passed to the UNet/model
                    cond_model = {k: v for k, v in cond.items() if k != "T_gt"}

                    # Capture the original physics function ONCE (prevents recursion)
                    base_phys_fn = phys_fn_eff

                    def phys_wrapped(x0_hat_latent: torch.Tensor, cond_in: dict):
                        # cond_in is what model.get_loss passes to physics (usually the same dict you give it)
                        if cond_in is None:
                            cond_phys = {"T_gt": T_gt}
                        elif isinstance(cond_in, dict):
                            cond_phys = dict(cond_in)
                            cond_phys["T_gt"] = T_gt
                        else:
                            # If cond_in isn't a dict for some reason, just call the base fn
                            return base_phys_fn(x0_hat_latent, cond_in)

                        return base_phys_fn(x0_hat_latent, cond_phys)

                    cond = cond_model
                    phys_fn_eff = phys_wrapped

                # ----- choose sigma_min/max from schedule if not given -----
                sig_min = float(schedule.sigmas[0].item()) if sigma_min is None else float(sigma_min)
                sig_max = float(schedule.sigmas[-1].item()) if sigma_max is None else float(sigma_max)

                # ----- optionally force some samples to sigma_max -----
                B = x0.shape[0]
                sigma_flat = sigma.view(B, -1)[:, 0]  # (B,)
                if p_force_sigma_max > 0.0:
                    u = torch.rand_like(sigma_flat)
                    sigma_flat = torch.where(u < p_force_sigma_max,
                                            torch.full_like(sigma_flat, sig_max),
                                            sigma_flat)

                # broadcast sigma to x shape
                sigma_b = sigma_flat
                while sigma_b.ndim < x0.ndim:
                    sigma_b = sigma_b.unsqueeze(-1)

                # ----- optional cond dropout (CFG robustness) -----
                if cond_drop_prob > 0.0 and isinstance(cond, dict):
                    if float(torch.rand((), device=x0.device)) < cond_drop_prob:
                        cond = {k: torch.zeros_like(v) for k, v in cond.items()}

                # forward
                xt = x0 + sigma_b * eps

                with accelerator.autocast():
                    eps_hat = model.predict_eps(xt, sigma_b, cond=cond)
                # per-sample noise loss
                mse_eps = (eps_hat - eps).pow(2).flatten(1).mean(dim=1)  # (B,)

                # sigma weighting (same idea as overfit)
                if high_sigma_weight > 0.0:
                    sigma_norm = ((sigma_flat - sig_min) / (sig_max - sig_min + 1e-12)).clamp(0.0, 1.0)
                    sigma_w = 1.0 + high_sigma_weight * torch.pow(sigma_norm, high_sigma_weight_pow)
                else:
                    sigma_w = torch.ones_like(mse_eps)

                data_loss = (sigma_w * mse_eps).mean()

                # x0 auxiliary
                x0_hat = xt - sigma_b * eps_hat
                mse_x0 = (x0_hat - x0).pow(2).flatten(1).mean(dim=1)
                x0_aux = (sigma_w * mse_x0).mean()

                # physics (if enabled)
                if phys_fn_eff is not None:
                    phys_loss = phys_fn_eff(x0_hat, cond)  # NOTE: if you normalize latents, wrap physics to unnormalize
                else:
                    phys_loss = x0.new_zeros(())

                loss = loss_cfg.w_data * data_loss + x0_aux_weight * x0_aux + loss_cfg.w_physics * phys_loss
            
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
                sigma=sigma_b,   # not the pre-forced sigma
                eps=eps,
                cond=cond,
                batch=batch,
                global_step=global_step,
                x0_aux=x0_aux,
            )

# Sampling function
# TODO: add intermediate steps (scarce datapoints, add intermediate outputs to enrich a sequence)
@torch.no_grad()
def samples(model      : nn.Module,
            sigmas     : torch.FloatTensor,
            gam        : float = 1.,
            mu         : float = 0.,
            batchsize  : int = 1,
            xt         : Optional[torch.FloatTensor] = None,
            accelerator: Optional[Accelerator] = None,
            cond       : Optional[object] = None):
    model.eval()
    accelerator = accelerator or Accelerator()
    xt = model.rand_input(batchsize).to(accelerator.device) * sigmas[0] if xt is None else xt
    print(f"[samples] init: sigma0={float(sigmas[0]):.4f} xt mean={xt.mean().item():+.3e} std={xt.std().item():.3e}")
    if cond is not None:
        if isinstance(cond, dict):
            assert all(v.shape[0] == xt.shape[0] for v in cond.values())
            cond = {k: v.to(xt.device) for k, v in cond.items()}
        else:
            assert cond.shape[0] == xt.shape[0]
            cond = cond.to(xt.device)
    eps = None
    for i, (sig, sig_prev) in enumerate(pairwise(sigmas)):
        eps_prev = eps
        eps = model.predict_eps(xt, sig.to(xt), cond=cond)
        eps_av = eps * gam + eps_prev * (1-gam) if i > 0 else eps

        sig_p = (sig_prev/sig**mu)**(1/(1-mu))
        eta = (sig_prev**2 - sig_p**2).sqrt()
        xt = xt - (sig - sig_p) * eps_av + eta * model.rand_input(xt.shape[0]).to(xt)
        if i in (0, 1, 2, 5, 10, 20, len(sigmas)-3):
            print(f"[samples] i={i:03d} sig={float(sig):.4f} -> {float(sig_prev):.4f} xt std={xt.std().item():.3e}")
        yield xt

@torch.no_grad()
def samples_edm_heun(
    model: nn.Module,
    sigmas: torch.FloatTensor,
    batchsize: int = 1,
    xt: Optional[torch.FloatTensor] = None,
    accelerator: Optional[Accelerator] = None,
    cond: Optional[object] = None,
    # EDM churn params (set s_churn=0 for deterministic)
    s_churn: float = 0.0,
    s_tmin: float = 0.0,
    s_tmax: float = float("inf"),
    s_noise: float = 1.0,
    debug_print: bool = True,
):
    """
    EDM-style sampler in sigma-space using Heun (2nd order).
    Assumes training parameterization: xt = x0 + sigma * eps, model predicts eps.
    """
    model.eval()
    accelerator = accelerator or Accelerator()
    device = accelerator.device

    # init
    if xt is None:
        xt = model.rand_input(batchsize).to(device) * sigmas[0].to(device)
    else:
        xt = xt.to(device)

    if debug_print:
        print(f"[samples] init: sigma0={float(sigmas[0]):.4f} xt mean={xt.mean().item():+.3e} std={xt.std().item():.3e}")

    # move cond
    if cond is not None:
        if isinstance(cond, dict):
            assert all(v.shape[0] == xt.shape[0] for v in cond.values())
            cond = {k: v.to(device) for k, v in cond.items()}
        else:
            assert cond.shape[0] == xt.shape[0]
            cond = cond.to(device)

    B = xt.shape[0]

    # iterate sigma -> sigma_next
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

        # model sigma input: broadcast to xt dims
        sigma_in = sigma_hat.expand(B)
        while sigma_in.ndim < xt.ndim:
            sigma_in = sigma_in.unsqueeze(-1)

        eps_hat = model.predict_eps(xt, sigma_in, cond=cond)

        # Euler step in sigma-space: x_{next} = x + (sigma_next - sigma_hat) * eps_hat
        dt = sigma_next - sigma_hat
        x_euler = xt + dt * eps_hat

        # Heun correction (skip if sigma_next==0 to avoid weird embeddings at 0)
        if float(sigma_next) == 0.0:
            xt = x_euler
        else:
            sigma_next_in = sigma_next.expand(B)
            while sigma_next_in.ndim < xt.ndim:
                sigma_next_in = sigma_next_in.unsqueeze(-1)

            eps_hat_2 = model.predict_eps(x_euler, sigma_next_in, cond=cond)
            xt = xt + dt * 0.5 * (eps_hat + eps_hat_2)

        if debug_print and i in (0, 1, 2, 5, 10, 20, len(sigmas) - 3):
            print(f"[samples] i={i:03d} sig={float(sigma):.4f} -> {float(sigma_next):.4f} xt std={xt.std().item():.3e}")

        yield xt