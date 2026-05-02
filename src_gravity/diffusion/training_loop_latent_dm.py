from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn
from accelerate import Accelerator

from src_gravity.diffusion.diffusion_interface import LossConfig


def generate_train_sample(batch, schedule):
    if isinstance(batch, (tuple, list)) and len(batch) == 3:
        x0, cond, aux = batch
        sigma = schedule.sample_batch(x0)
        eps = torch.randn_like(x0)
        return x0, sigma, eps, cond, aux
    if isinstance(batch, (tuple, list)) and len(batch) == 2:
        x0, cond = batch
        sigma = schedule.sample_batch(x0)
        eps = torch.randn_like(x0)
        return x0, sigma, eps, cond
    x0, cond = batch, None
    sigma = schedule.sample_batch(x0)
    eps = torch.randn_like(x0)
    return x0, sigma, eps, cond


def make_latent_norm_fns(per_channel, mean_c, std_c, device: torch.device):
    if per_channel:
        mean_c_t = torch.as_tensor(mean_c, dtype=torch.float32, device=device)
        std_c_t = torch.as_tensor(std_c, dtype=torch.float32, device=device).clamp_min(1e-6)

        def norm(z_raw: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_raw.ndim - 2)
            return (z_raw - mean_c_t.view(view)) / std_c_t.view(view)

        def unnorm(z_n: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_n.ndim - 2)
            return z_n * std_c_t.view(view) + mean_c_t.view(view)

        return norm, unnorm, "per_channel"

    global_mean = float(mean_c)
    global_std = float(max(std_c, 1e-6))

    def norm(z_raw: torch.Tensor) -> torch.Tensor:
        return (z_raw - global_mean) / global_std

    def unnorm(z_n: torch.Tensor) -> torch.Tensor:
        return z_n * global_std + global_mean

    return norm, unnorm, "global"


@torch.no_grad()
def update_ema_(ema_model: nn.Module, src_model: nn.Module, decay: float) -> None:
    """
    ema <- decay * ema + (1 - decay) * src
    Buffers are copied directly.
    """
    ema_params = dict(ema_model.named_parameters())
    src_params = dict(src_model.named_parameters())

    for name, src_p in src_params.items():
        ema_p = ema_params[name]
        ema_p.data.mul_(decay).add_(src_p.data.to(device=ema_p.device, dtype=ema_p.dtype), alpha=1.0 - decay)

    ema_buffers = dict(ema_model.named_buffers())
    src_buffers = dict(src_model.named_buffers())
    for name, src_b in src_buffers.items():
        if name in ema_buffers:
            ema_buffers[name].data.copy_(src_b.data.to(device=ema_buffers[name].device, dtype=ema_buffers[name].dtype))


def training_loop_latent_dm(
    loader,
    model,
    vae,
    schedule,
    accelerator=None,
    epochs: int = 100,
    lr: float = 1e-4,
    preprocess_batch=None,
    loss_cfg=None,
    physics_loss_fn=None,
    channel_norm=True,
    latent_mean_c=None,
    latent_std_c=None,
    x0_aux_weight: float = 0.0,
    debug_shapes: bool = False,
    ema_model: nn.Module | None = None,
    ema_decay: float = 0.9995,
):
    accelerator = accelerator or Accelerator()
    loss_cfg = loss_cfg or LossConfig()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)

    _norm_lat, unnorm_lat, _norm_mode = make_latent_norm_fns(
        channel_norm,
        latent_mean_c,
        latent_std_c,
        accelerator.device,
    )

    global_step = 0
    printed_debug_shapes = False

    optimizer.zero_grad(set_to_none=True)

    for epoch in range(int(epochs)):
        for batch in loader:
            if preprocess_batch is not None:
                batch = preprocess_batch(batch, accelerator.device)

            model.train()

            with accelerator.accumulate(model):
                x0, sigma_vec, eps, cond, aux = generate_train_sample(batch, schedule)

                sigma_b = sigma_vec
                while sigma_b.ndim < x0.ndim:
                    sigma_b = sigma_b.unsqueeze(-1)

                xt = x0 + sigma_b * eps

                with accelerator.autocast():
                    eps_hat = model.predict_eps(xt, sigma_vec, cond=cond)

                assert eps_hat.shape == eps.shape, f"eps_hat {eps_hat.shape} != eps {eps.shape}"

                if debug_shapes and not printed_debug_shapes:
                    print(
                        f"[training_loop_latent_dm] x0={tuple(x0.shape)} "
                        f"sigma_vec={tuple(sigma_vec.shape)} "
                        f"xt={tuple(xt.shape)} eps_hat={tuple(eps_hat.shape)}"
                    )
                    printed_debug_shapes = True

                data_loss = (eps_hat - eps).pow(2).flatten(1).mean(dim=1).mean()

                x0_hat = xt - sigma_b * eps_hat
                x0_aux = (x0_hat - x0).pow(2).flatten(1).mean(dim=1).mean()

                if physics_loss_fn is not None and float(loss_cfg.w_physics) > 0.0:
                    vae.eval()
                    x0_hat_lat = unnorm_lat(x0_hat)
                    decoded_x0_hat = vae.decoder(x0_hat_lat)
                    phys_loss = physics_loss_fn(decoded_x0_hat, cond, aux)
                else:
                    phys_loss = x0.new_zeros(())

                loss = (
                    float(loss_cfg.w_data) * data_loss
                    + float(x0_aux_weight) * x0_aux
                    + float(loss_cfg.w_physics) * phys_loss
                )

                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                if ema_model is not None:
                    src_model = accelerator.unwrap_model(model) if hasattr(accelerator, "unwrap_model") else model
                    update_ema_(ema_model, src_model, decay=float(ema_decay))

            yield SimpleNamespace(
                epoch=epoch,
                loss=loss,
                data_loss=data_loss,
                phys_loss=phys_loss,
                x0=x0,
                xt=xt,
                sigma=sigma_vec,
                eps=eps,
                cond=cond,
                aux=aux,
                batch=batch,
                global_step=global_step,
                x0_aux=x0_aux,
            )