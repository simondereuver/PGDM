from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from src.data.gravity_scaling import PotentialScaler

from dataclasses import dataclass

import torch

from src.data.gravity_scaling import PotentialScaler


@dataclass
class GravityPotentialLossBreakdown:
    phi: torch.Tensor
    grad: torch.Tensor
    total: torch.Tensor


def build_newtonian_potential_from_positions(
    positions_xy: torch.Tensor,   # (B,T,2,2)
    masses: torch.Tensor,         # (B,2)
    *,
    H: int,
    W: int,
    dx: float,
    G: float = 1.0,
    potential_softening: float = 0.0,
) -> torch.Tensor:
    """
    Build phi_target(x,y,t) = -sum_i G m_i / |r-r_i|
    """
    device = positions_xy.device
    dtype = positions_xy.dtype
    B, T, _, _ = positions_xy.shape

    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype) * float(dx),
        torch.arange(W, device=device, dtype=dtype) * float(dx),
        indexing="ij",
    )
    xs = xs[None, None, :, :]  # (1,1,H,W)
    ys = ys[None, None, :, :]

    phi = torch.zeros((B, T, H, W), device=device, dtype=dtype)
    eps2 = float(potential_softening) ** 2

    for i in range(2):
        px = positions_xy[:, :, i, 0][:, :, None, None]
        py = positions_xy[:, :, i, 1][:, :, None, None]
        mi = masses[:, i][:, None, None, None]

        r = torch.sqrt((xs - px) ** 2 + (ys - py) ** 2 + eps2).clamp_min(1e-6)
        phi = phi - float(G) * mi / r

    return phi


def spatial_grads(u: torch.Tensor, dx: float) -> tuple[torch.Tensor, torch.Tensor]:
    """
    u: (B,T,H,W)
    """
    du_dy = (torch.roll(u, shifts=-1, dims=-2) - torch.roll(u, shifts=+1, dims=-2)) / (2.0 * float(dx))
    du_dx = (torch.roll(u, shifts=-1, dims=-1) - torch.roll(u, shifts=+1, dims=-1)) / (2.0 * float(dx))
    return du_dx, du_dy


def make_gravity_potential_loss(
    scaler: PotentialScaler,
    dx: float,
    G: float = 1.0,
    w_phi: float = 1.0,
    w_grad: float = 0.1,
    potential_softening: float = 0.0,
    return_breakdown: bool = False,
):
    """
    Physics-aware loss for the direct Newtonian potential:

        phi(x,y,t) = -sum_i G m_i / |r-r_i(t)|

    Inputs to returned loss:
      decoded_x0_hat: (B,1,T,H,W) in transformed space
      cond: must contain masses (B,2)
      positions_gt: (B,T,2,2)
    """

    def loss_fn(decoded_x0_hat: torch.Tensor, cond: dict, positions_gt: torch.Tensor):
        phi_trans = decoded_x0_hat[:, 0]               # (B,T,H,W)
        phi_pred = scaler.inverse_torch(phi_trans)     # (B,T,H,W)

        masses = cond["masses"].float().to(phi_pred.device)  # (B,2)
        positions_gt_ = positions_gt.float().to(phi_pred.device)  # (B,T,2,2)

        B, T, H, W = phi_pred.shape
        phi_target = build_newtonian_potential_from_positions(
            positions_xy=positions_gt_,
            masses=masses,
            H=H,
            W=W,
            dx=float(dx),
            G=float(G),
            potential_softening=float(potential_softening),
        )

        loss_phi = (phi_pred - phi_target).pow(2).mean()

        loss_grad = phi_pred.new_zeros(())
        if w_grad > 0.0:
            gx_p, gy_p = spatial_grads(phi_pred, dx=float(dx))
            gx_t, gy_t = spatial_grads(phi_target, dx=float(dx))
            loss_grad = (gx_p - gx_t).pow(2).mean() + (gy_p - gy_t).pow(2).mean()

        total = float(w_phi) * loss_phi + float(w_grad) * loss_grad

        if return_breakdown:
            return GravityPotentialLossBreakdown(
                phi=loss_phi,
                grad=loss_grad,
                total=total,
            )
        return total

    return loss_fn

@dataclass
class GravityPhysicsLossBreakdown:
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


def gravity_physics_residual(
    phi_phys: torch.Tensor,
    rho_phys: torch.Tensor,
    dx: float,
    G: float,
) -> torch.Tensor:
    """
    Return the periodic Poisson residual:

        lap(phi) - 4*pi*G*(rho - mean(rho))
    """
    rho_centered = rho_phys - rho_phys.mean(dim=(-2, -1), keepdim=True)
    return periodic_laplacian_2d(phi_phys, dx=float(dx)) - (4.0 * math.pi * float(G)) * rho_centered


def make_gravity_physics_loss(
    scaler: PotentialScaler,
    dx: float,
    G: float = 1.0,
    w_poisson: float = 1.0,
    w_mean: float = 1e-4,
    w_smooth_time: float = 0.0,
    return_breakdown: bool = False,
):
    """
    Physics-aware loss for gravity sequences.

    Assumptions:
      - decoded_x0_hat contains channels [phi, phi_dot, phi_ddot] in transformed space.
      - channel 0 is the physical potential after inverse scaling.
      - rho_gt is the mass-density field in physical units with shape (B,1,T,H,W).
      - the target field was generated by the same discrete periodic Poisson operator,
        so this residual is exact up to model/decoder error.
    """

    def loss_fn(decoded_x0_hat: torch.Tensor, cond: dict, rho_gt: torch.Tensor):
        # decoded_x0_hat: (B,C,T,H,W), with C>=1
        phi_trans = decoded_x0_hat[:, 0]  # (B,T,H,W)
        phi_phys = scaler.inverse_torch(phi_trans)

        rho_phys = rho_gt[:, 0]  # (B,T,H,W)
        resid = gravity_physics_residual(phi_phys, rho_phys, dx=float(dx), G=float(G))
        loss_poisson = resid.pow(2).mean()

        mean_penalty = phi_phys.mean(dim=(-2, -1)).pow(2).mean()

        smooth_time = phi_phys.new_zeros(())
        if w_smooth_time > 0.0 and phi_phys.shape[1] > 1:
            smooth_time = (phi_phys[:, 1:] - phi_phys[:, :-1]).pow(2).mean()

        total = float(w_poisson) * loss_poisson + float(w_mean) * mean_penalty + float(w_smooth_time) * smooth_time

        if return_breakdown:
            return GravityPhysicsLossBreakdown(
                poisson=loss_poisson,
                mean_penalty=mean_penalty,
                smooth_time=smooth_time,
                total=total,
            )
        return total

    return loss_fn
