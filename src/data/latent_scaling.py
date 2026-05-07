from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch


@dataclass(frozen=True)
class LatentNormStats:
    global_mean: float
    global_std: float
    mean_c: np.ndarray
    std_c: np.ndarray
    batches_used: int
    latent_shape: tuple[int, ...] | None
    std_min: float
    std_p50: float
    std_max: float


@torch.no_grad()
def estimate_latent_norm_stats(
    dl,
    encode_fn: Callable,
    device,
    n_batches: int = 200,
) -> LatentNormStats:
    """
    Estimate normalization stats for the exact latent tensor fed to the UNet.

    Args:
        dl: iterable of batches
        encode_fn: callable(batch) -> latent tensor
        device: torch device where latents should reside
        n_batches: max number of batches to consume from dl

    Returns:
      LatentNormStats(global_mean, global_std, mean_c, std_c, batches_used, latent_shape, std_min, std_p50, std_max)
    """
    if not isinstance(device, torch.device):
        device = torch.device(device)

    tot_n = 0
    tot_sum = 0.0
    tot_sumsq = 0.0

    sum_c = None
    sumsq_c = None
    n_c = 0

    used = 0
    latent_shape = None

    it = iter(dl)
    for _ in range(int(n_batches)):
        try:
            batch = next(it)
        except StopIteration:
            break

        used += 1
        z = encode_fn(batch)
        if not torch.is_tensor(z):
            raise TypeError("encode_fn(batch) must return a tensor")

        z = z.float()

        if z.ndim < 2:
            raise ValueError(f"Unexpected latent tensor shape: {tuple(z.shape)}")

        if latent_shape is None:
            latent_shape = tuple(z.shape)
        else:
            if z.shape[1] != latent_shape[1]:
                raise ValueError(
                    f"Latent channel dimension changed across batches: {latent_shape[1]} -> {z.shape[1]}"
                )

        tot_sum += float(z.sum().double().cpu())
        tot_sumsq += float((z * z).sum().double().cpu())
        tot_n += z.numel()

        dims = (0,) + tuple(range(2, z.ndim))
        z_sum_c = z.sum(dim=dims).double().cpu()
        z_sumsq_c = (z * z).sum(dim=dims).double().cpu()

        if sum_c is None:
            sum_c = z_sum_c.clone()
            sumsq_c = z_sumsq_c.clone()
        else:
            sum_c += z_sum_c
            sumsq_c += z_sumsq_c

        trailing = int(np.prod(z.shape[2:])) if z.ndim > 2 else 1
        n_c += int(z.shape[0]) * trailing

    if sum_c is None or sumsq_c is None:
        raise RuntimeError("No batches were consumed while estimating latent normalization stats")

    global_mean = tot_sum / max(tot_n, 1)
    global_var = tot_sumsq / max(tot_n, 1) - global_mean * global_mean
    global_std = float(max(global_var, 1e-12) ** 0.5)

    mean_c = (sum_c / max(n_c, 1)).numpy().astype(np.float32)
    var_c = (sumsq_c / max(n_c, 1) - (sum_c / max(n_c, 1)) ** 2).numpy()
    std_c = np.sqrt(np.maximum(var_c, 1e-12)).astype(np.float32)

    return LatentNormStats(
        global_mean=float(global_mean),
        global_std=float(global_std),
        mean_c=mean_c,
        std_c=std_c,
        batches_used=int(used),
        latent_shape=latent_shape,
        std_min=float(std_c.min()),
        std_p50=float(np.median(std_c)),
        std_max=float(std_c.max()),
    )
