from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class GravityCorrectorLossBreakdown:
    poisson: torch.Tensor
    mean_penalty: torch.Tensor
    smooth_time: torch.Tensor
    total: torch.Tensor


def periodic_laplacian_2d(u: torch.Tensor, dx: float) -> torch.Tensor:
    """
    u: (..., H, W)
    returns discrete periodic 5-point Laplacian with same shape.
    """
    return (
        torch.roll(u, shifts=+1, dims=-1)
        + torch.roll(u, shifts=-1, dims=-1)
        + torch.roll(u, shifts=+1, dims=-2)
        + torch.roll(u, shifts=-1, dims=-2)
        - 4.0 * u
    ) / (float(dx) ** 2)


def gravity_poisson_residual_phys(
    phi_phys: torch.Tensor,
    rho_phys: torch.Tensor,
    dx: float,
    G: float,
) -> torch.Tensor:
    """
    Residual of the discrete periodic Poisson equation:

        lap(phi) - 4*pi*G*(rho - mean(rho))
    """
    rho_centered = rho_phys - rho_phys.mean(dim=(-2, -1), keepdim=True)
    return periodic_laplacian_2d(phi_phys, dx=float(dx)) - (4.0 * math.pi * float(G)) * rho_centered


def make_gravity_corrector_physics_loss(
    dx: float,
    G: float = 1.0,
    w_poisson: float = 1.0,
    w_mean: float = 1e-4,
    w_smooth_time: float = 0.0,
    return_breakdown: bool = False,
):
    """
    Physics loss for the gravity corrector in PHYSICAL potential space.

    Inputs:
      phi_corr_phys : (B,1,T,H,W) or (B,T,H,W)
      cond          : unused currently, kept for API compatibility
      rho_gt        : (B,1,T,H,W) or (B,T,H,W)
    """
    def loss_fn(phi_corr_phys: torch.Tensor, cond: dict, rho_gt: torch.Tensor):
        if phi_corr_phys.ndim == 5:
            if phi_corr_phys.shape[1] != 1:
                raise ValueError(
                    f"phi_corr_phys must have channel dim 1, got shape={tuple(phi_corr_phys.shape)}"
                )
            phi = phi_corr_phys[:, 0].float()  # (B,T,H,W)
        elif phi_corr_phys.ndim == 4:
            phi = phi_corr_phys.float()
        else:
            raise ValueError(f"Unsupported phi_corr_phys shape={tuple(phi_corr_phys.shape)}")

        if rho_gt.ndim == 5:
            if rho_gt.shape[1] != 1:
                raise ValueError(f"rho_gt must have channel dim 1, got shape={tuple(rho_gt.shape)}")
            rho = rho_gt[:, 0].float()  # (B,T,H,W)
        elif rho_gt.ndim == 4:
            rho = rho_gt.float()
        else:
            raise ValueError(f"Unsupported rho_gt shape={tuple(rho_gt.shape)}")

        resid = gravity_poisson_residual_phys(phi, rho, dx=float(dx), G=float(G))
        loss_poisson = resid.pow(2).mean()

        mean_penalty = phi.mean(dim=(-2, -1)).pow(2).mean()

        smooth_time = phi.new_zeros(())
        if w_smooth_time > 0.0 and phi.shape[1] > 1:
            smooth_time = (phi[:, 1:] - phi[:, :-1]).pow(2).mean()

        total = (
            float(w_poisson) * loss_poisson
            + float(w_mean) * mean_penalty
            + float(w_smooth_time) * smooth_time
        )

        if return_breakdown:
            return GravityCorrectorLossBreakdown(
                poisson=loss_poisson,
                mean_penalty=mean_penalty,
                smooth_time=smooth_time,
                total=total,
            )
        return total

    return loss_fn