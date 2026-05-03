from __future__ import annotations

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
    Build
        phi_target(x,y,t) = -sum_i G m_i / sqrt((x-x_i)^2 + (y-y_i)^2 + eps^2)
    """
    device = positions_xy.device
    dtype = positions_xy.dtype
    B, T, _, _ = positions_xy.shape

    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype) * float(dx),
        torch.arange(W, device=device, dtype=dtype) * float(dx),
        indexing="ij",
    )
    xs = xs[None, None, :, :]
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


def _gravity_potential_loss_core(
    phi_pred: torch.Tensor,       # (B,T,H,W), already physical units
    masses: torch.Tensor,         # (B,2)
    positions_gt: torch.Tensor,   # (B,T,2,2)
    *,
    dx: float,
    G: float,
    w_phi: float,
    w_grad: float,
    potential_softening: float,
    return_breakdown: bool,
):
    B, T, H, W = phi_pred.shape

    phi_target = build_newtonian_potential_from_positions(
        positions_xy=positions_gt,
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
        return GravityPotentialLossBreakdown(phi=loss_phi, grad=loss_grad, total=total)
    return total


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
    Transformed-space version.
    Input to returned loss:
      decoded_x0_hat: (B,1,T,H,W) in transformed space
      cond["masses"]: (B,2)
      positions_gt:   (B,T,2,2)
    """
    def loss_fn(decoded_x0_hat: torch.Tensor, cond: dict, positions_gt: torch.Tensor):
        phi_trans = decoded_x0_hat[:, 0]               # (B,T,H,W)
        phi_pred = scaler.inverse_torch(phi_trans)     # (B,T,H,W)

        masses = cond["masses"].float().to(phi_pred.device)
        positions_gt_ = positions_gt.float().to(phi_pred.device)

        return _gravity_potential_loss_core(
            phi_pred=phi_pred,
            masses=masses,
            positions_gt=positions_gt_,
            dx=float(dx),
            G=float(G),
            w_phi=float(w_phi),
            w_grad=float(w_grad),
            potential_softening=float(potential_softening),
            return_breakdown=bool(return_breakdown),
        )

    return loss_fn


def make_gravity_potential_loss_phys(
    dx: float,
    G: float = 1.0,
    w_phi: float = 1.0,
    w_grad: float = 0.1,
    potential_softening: float = 0.0,
    return_breakdown: bool = False,
):
    """
    Physical-space version for the corrector.
    Input to returned loss:
      phi_phys:       (B,1,T,H,W) in physical units
      cond["masses"]: (B,2)
      positions_gt:   (B,T,2,2)
    """
    def loss_fn(phi_phys: torch.Tensor, cond: dict, positions_gt: torch.Tensor):
        if phi_phys.ndim != 5 or phi_phys.shape[1] != 1:
            raise ValueError(f"phi_phys must be (B,1,T,H,W), got {tuple(phi_phys.shape)}")

        phi_pred = phi_phys[:, 0]  # (B,T,H,W)
        masses = cond["masses"].float().to(phi_pred.device)
        positions_gt_ = positions_gt.float().to(phi_pred.device)

        return _gravity_potential_loss_core(
            phi_pred=phi_pred,
            masses=masses,
            positions_gt=positions_gt_,
            dx=float(dx),
            G=float(G),
            w_phi=float(w_phi),
            w_grad=float(w_grad),
            potential_softening=float(potential_softening),
            return_breakdown=bool(return_breakdown),
        )

    return loss_fn