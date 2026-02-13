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
          - Includes initial and final sigmas
            i.e. len(schedule.sample_sigmas(steps)) == steps + 1
        '''
        indices = list((len(self) * (1 - np.arange(0, steps)/steps))
                       .round().astype(np.int64) - 1)
        return self[indices + [0]]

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
def training_loop(loader      : DataLoader,
                  model       : nn.Module,
                  schedule    : Schedule,
                  accelerator : Optional[Accelerator] = None,
                  epochs      : int = 10000,
                  lr          : float = 1e-3,
                  preprocess_batch: Optional[Callable[[Any, torch.device], Any]] = None,
                  loss_cfg    : Optional[LossConfig] = None,
                  physics_loss_fn: Optional[Callable[[torch.Tensor, Any], torch.Tensor]] = None,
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

                loss, data_loss, phys_loss = model.get_loss(
                    x0,
                    sigma,
                    eps,
                    cond=cond,
                    cfg=loss_cfg,
                    physics_loss_fn=phys_fn_eff,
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
                sigma=sigma,
                eps=eps,
                cond=cond,
                batch=batch,
                global_step=global_step,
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
        yield xt
