from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .trajectory_corrector import (
    fit_constant_velocity_torch,
    render_single_mass_potential_torch,
    softargmin_positions_from_phi,
)


@dataclass
class SingleMassPotentialCorrectorLossBreakdown:
    sup: torch.Tensor
    stay: torch.Tensor
    poisson: torch.Tensor
    law: torch.Tensor
    bc: torch.Tensor
    smooth: torch.Tensor
    traj_recon: torch.Tensor
    phi_recon: torch.Tensor
    total: torch.Tensor


def _normalize_positions(positions_xy: torch.Tensor, *, H: int, W: int, dx: float) -> torch.Tensor:
    x_scale = max((W - 1) * float(dx), 1e-6)
    y_scale = max((H - 1) * float(dx), 1e-6)
    return torch.stack([positions_xy[..., 0] / x_scale, positions_xy[..., 1] / y_scale], dim=-1)


def _normalize_velocity(velocity_xy: torch.Tensor, *, speed_scale: float) -> torch.Tensor:
    return velocity_xy / max(float(speed_scale), 1e-6)


def _laplacian_5pt(phi_seq: torch.Tensor, dx: float) -> torch.Tensor:
    """
    phi_seq: (B,1,T,H,W)
    Returns full-sized tensor with interior 5-point Laplacian and zeros on the border.
    """
    if phi_seq.ndim != 5 or phi_seq.shape[1] != 1:
        raise ValueError(f"phi_seq must be (B,1,T,H,W), got {tuple(phi_seq.shape)}")

    lap = torch.zeros_like(phi_seq)
    c = phi_seq[:, :, :, 1:-1, 1:-1]
    lap[:, :, :, 1:-1, 1:-1] = (
        phi_seq[:, :, :, 1:-1, 2:]
        + phi_seq[:, :, :, 1:-1, :-2]
        + phi_seq[:, :, :, 2:, 1:-1]
        + phi_seq[:, :, :, :-2, 1:-1]
        - 4.0 * c
    ) / (float(dx) ** 2)
    return lap


def _boundary_mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Compare boundary values only for (B,1,T,H,W).
    """
    if a.shape != b.shape:
        raise ValueError(f"boundary tensors must have same shape, got {tuple(a.shape)} vs {tuple(b.shape)}")

    loss = a.new_zeros(())
    loss = loss + F.mse_loss(a[:, :, :, 0, :], b[:, :, :, 0, :])
    loss = loss + F.mse_loss(a[:, :, :, -1, :], b[:, :, :, -1, :])
    loss = loss + F.mse_loss(a[:, :, :, :, 0], b[:, :, :, :, 0])
    loss = loss + F.mse_loss(a[:, :, :, :, -1], b[:, :, :, :, -1])
    return 0.25 * loss


def _smoothness_loss(x: torch.Tensor) -> torch.Tensor:
    """
    x: (B,1,T,H,W)
    """
    loss = x.new_zeros(())
    if x.shape[2] > 1:
        loss = loss + (x[:, :, 1:] - x[:, :, :-1]).pow(2).mean()
    loss = loss + (x[:, :, :, 1:, :] - x[:, :, :, :-1, :]).pow(2).mean()
    loss = loss + (x[:, :, :, :, 1:] - x[:, :, :, :, :-1]).pow(2).mean()
    return loss


def _differentiable_inverse_fit_single_mass_from_phi(
    phi_seq: torch.Tensor,
    *,
    dt_saved: torch.Tensor,
    softening: torch.Tensor,
    dx: float,
    G: float,
    beta: float,
    known_mass: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """
    Differentiable inverse fit used only as an auxiliary self-consistency signal.
    The dominant physics supervision should come from the GT source trajectory.
    """
    if phi_seq.ndim != 5 or phi_seq.shape[1] != 1:
        raise ValueError(f"phi_seq must be (B,1,T,H,W), got {tuple(phi_seq.shape)}")

    B, _, T, H, W = phi_seq.shape
    positions_raw = softargmin_positions_from_phi(phi_seq, dx=float(dx), beta=float(beta))
    init_pos, velocity, _ = fit_constant_velocity_torch(positions_raw, dt_saved=dt_saved)
    phi_fit, positions_fit = render_single_mass_potential_torch(
        mass=known_mass.view(B),
        init_pos=init_pos,
        velocity=velocity,
        T=int(T),
        H=int(H),
        W=int(W),
        dx=float(dx),
        dt_saved=dt_saved,
        G=float(G),
        softening=softening,
    )
    return {
        "positions_raw": positions_raw,
        "init_pos": init_pos,
        "velocity": velocity,
        "positions_fit": positions_fit,
        "phi_fit": phi_fit,
    }


def make_single_mass_potential_corrector_loss(
    *,
    H: int,
    W: int,
    dx: float,
    speed_scale: float,
    G: float = 1.0,
    beta: float = 12.0,
    w_sup: float = 0.05,
    w_stay: float = 0.005,
    w_phys: float = 1.0,
    w_pde: float = 1.0,
    w_law: float = 2.0,
    w_bc: float = 1e-2,
    w_smooth: float = 0.0,
    w_traj_recon: float = 0.25,
    w_phi_recon: float = 0.25,
    use_condition_mass: bool = True,
    return_breakdown: bool = False,
):
    """
    Forward, GT-trajectory-dominant gravity loss.

    This version is intentionally closer to the heat pipeline:
      predict phi
      use the known GT source trajectory (init_pos + velocity) to build a law target
      compute field / PDE / BC losses against that forward target
      keep inverse-fit losses only as smaller auxiliary self-consistency terms

    L_total = w_sup * L_sup + w_stay * L_stay + w_phys * L_phys

    L_phys  = w_pde * L_poisson
            + w_law * L_law
            + w_bc * L_bc
            + w_smooth * L_smooth
            + w_traj_recon * L_traj_recon
            + w_phi_recon * L_phi_recon

    Term meanings
    -------------
    L_sup:
        corrected phi vs cached GT phi
    L_stay:
        corrected phi vs raw DM phi
    L_poisson:
        Laplacian(corrected phi) vs Laplacian(phi rendered from GT source motion)
    L_law:
        corrected phi vs phi rendered from GT source motion
    L_bc:
        boundary consistency against the GT law field
    L_smooth:
        spatiotemporal smoothness regularizer on corrected phi
    L_traj_recon:
        auxiliary inverse-fit trajectory/velocity vs GT trajectory/velocity
    L_phi_recon:
        auxiliary inverse-fit rendered phi vs GT law field
    """

    def loss_fn(
        phi_corr_phys: torch.Tensor,
        cond: dict,
        phi_gt: torch.Tensor,
        positions_gt: torch.Tensor,
    ):
        if phi_corr_phys.ndim != 5 or phi_corr_phys.shape[1] != 1:
            raise ValueError(f"phi_corr_phys must be (B,1,T,H,W), got {tuple(phi_corr_phys.shape)}")
        if phi_gt.ndim != 5 or phi_gt.shape[1] != 1:
            raise ValueError(f"phi_gt must be (B,1,T,H,W), got {tuple(phi_gt.shape)}")
        if positions_gt.ndim != 3 or positions_gt.shape[-1] != 2:
            raise ValueError(f"positions_gt must be (B,T,2), got {tuple(positions_gt.shape)}")
        for k in ("phi_in", "dt_saved", "softening", "mass", "init_pos", "init_vel"):
            if k not in cond:
                raise KeyError(f"cond must contain '{k}'")

        phi_corr = phi_corr_phys.float()
        phi_gt_f = phi_gt.float()
        phi_in = cond["phi_in"].float()
        dt_saved = cond["dt_saved"].float()
        softening = cond["softening"].float()
        mass_gt = cond["mass"].float().view(-1)
        init_pos_gt = cond["init_pos"].float()
        vel_gt = cond["init_vel"].float()
        positions_gt_f = positions_gt.float()

        sup = F.mse_loss(phi_corr, phi_gt_f)
        stay = F.mse_loss(phi_corr, phi_in)

        # Dominant forward teacher: GT source trajectory rendered through the known law.
        # This uses the same world-state variables that generated the sequence.
        phi_gt_law, positions_gt_law = render_single_mass_potential_torch(
            mass=mass_gt,
            init_pos=init_pos_gt,
            velocity=vel_gt,
            T=int(phi_corr.shape[2]),
            H=int(H),
            W=int(W),
            dx=float(dx),
            dt_saved=dt_saved,
            G=float(G),
            softening=softening,
        )

        # Forward, heat-like physics terms: compare predicted field directly to the
        # GT law field and its Poisson/Laplacian structure.
        lap_corr = _laplacian_5pt(phi_corr, dx=float(dx))
        lap_gt = _laplacian_5pt(phi_gt_law, dx=float(dx))
        poisson = F.mse_loss(lap_corr[:, :, :, 1:-1, 1:-1], lap_gt[:, :, :, 1:-1, 1:-1])
        law = F.mse_loss(phi_corr, phi_gt_law)
        bc = _boundary_mse(phi_corr, phi_gt_law)
        smooth = _smoothness_loss(phi_corr)

        # Smaller auxiliary inverse/self-consistency branch.
        fit = _differentiable_inverse_fit_single_mass_from_phi(
            phi_corr,
            dt_saved=dt_saved,
            softening=softening,
            dx=float(dx),
            G=float(G),
            beta=float(beta),
            known_mass=mass_gt if bool(use_condition_mass) else mass_gt,
        )

        pos_fit_n = _normalize_positions(fit["positions_fit"], H=int(H), W=int(W), dx=float(dx))
        pos_gt_n = _normalize_positions(positions_gt_f, H=int(H), W=int(W), dx=float(dx))
        vel_fit_n = _normalize_velocity(fit["velocity"], speed_scale=float(speed_scale))
        vel_gt_n = _normalize_velocity(vel_gt, speed_scale=float(speed_scale))
        traj_recon = F.mse_loss(pos_fit_n, pos_gt_n) + F.mse_loss(vel_fit_n, vel_gt_n)

        # Auxiliary field reconstruction from the inverse-fitted trajectory.
        phi_recon = F.mse_loss(fit["phi_fit"], phi_gt_law)

        phys = (
            float(w_pde) * poisson
            + float(w_law) * law
            + float(w_bc) * bc
            + float(w_smooth) * smooth
            + float(w_traj_recon) * traj_recon
            + float(w_phi_recon) * phi_recon
        )
        total = float(w_sup) * sup + float(w_stay) * stay + float(w_phys) * phys

        if return_breakdown:
            return SingleMassPotentialCorrectorLossBreakdown(
                sup=sup,
                stay=stay,
                poisson=poisson,
                law=law,
                bc=bc,
                smooth=smooth,
                traj_recon=traj_recon,
                phi_recon=phi_recon,
                total=total,
            )
        return total

    return loss_fn
