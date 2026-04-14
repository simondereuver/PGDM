from __future__ import annotations

import argparse
import os
import pickle
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.corrector.corrector_cache_ns_dataset import CorrectorCacheNSDataset
from src.corrector.ns_field_corrector import NSFieldCorrector3D, NSFieldCorrectorConfig


# -----------------------------------------------------------------------------
# Generic masked losses
# -----------------------------------------------------------------------------

def masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """
    pred,target: (B,C,T,H,W)
    valid_mask:  (B,C,H,W) or (B,C,1,H,W) or (C,H,W)
    """
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred={tuple(pred.shape)} vs target={tuple(target.shape)}")

    if valid_mask.ndim == 3:
        mask = valid_mask.unsqueeze(0).unsqueeze(2)   # (1,C,1,H,W)
    elif valid_mask.ndim == 4:
        mask = valid_mask.unsqueeze(2)                # (B,C,1,H,W)
    elif valid_mask.ndim == 5:
        mask = valid_mask
    else:
        raise ValueError(f"Unsupported valid_mask shape: {tuple(valid_mask.shape)}")

    mask = mask.to(device=pred.device, dtype=pred.dtype)
    mask = mask.expand_as(pred)

    denom = mask.sum().clamp_min(1.0)
    return (((pred - target) ** 2) * mask).sum() / denom


def masked_mean_sq(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    x: arbitrary shape
    mask: broadcastable to x, bool or float
    """
    if mask.dtype == torch.bool:
        mask_f = mask.to(device=x.device, dtype=x.dtype)
    else:
        mask_f = mask.to(device=x.device, dtype=x.dtype)

    mask_f = mask_f.expand_as(x)
    denom = mask_f.sum().clamp_min(1.0)
    return ((x ** 2) * mask_f).sum() / denom


# -----------------------------------------------------------------------------
# Native NS canvas utilities
# -----------------------------------------------------------------------------

def unpack_native_canvas(
    field_phys: torch.Tensor,
    H: int,
    W: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    field_phys: (B,3,T,H+1,W+1)
    returns:
      u_faces:  (B,T,H,W+1)
      v_faces:  (B,T,H+1,W)
      p_center: (B,T,H,W)
    """
    if field_phys.ndim != 5:
        raise ValueError(f"field_phys must be (B,C,T,H,W), got {tuple(field_phys.shape)}")
    if field_phys.shape[1] != 3:
        raise ValueError(f"Expected 3 channels, got {field_phys.shape[1]}")

    u = field_phys[:, 0, :, :H, :W + 1]
    v = field_phys[:, 1, :, :H + 1, :W]
    p = field_phys[:, 2, :, :H, :W]
    return u, v, p


def faces_to_centers_torch(u: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    uc = 0.5 * (u[..., :-1] + u[..., 1:])           # (B,T,H,W)
    vc = 0.5 * (v[..., :-1, :] + v[..., 1:, :])    # (B,T,H,W)
    return uc, vc


def div_mac_torch(u: torch.Tensor, v: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    return (u[..., 1:] - u[..., :-1]) / dx + (v[..., 1:, :] - v[..., :-1, :]) / dy


def grad_x_center(q: torch.Tensor, dx: float) -> torch.Tensor:
    out = torch.zeros_like(q)
    out[..., 1:-1] = (q[..., 2:] - q[..., :-2]) / (2.0 * dx)
    out[..., 0] = (q[..., 1] - q[..., 0]) / dx
    out[..., -1] = (q[..., -1] - q[..., -2]) / dx
    return out


def grad_y_center(q: torch.Tensor, dy: float) -> torch.Tensor:
    out = torch.zeros_like(q)
    out[..., 1:-1, :] = (q[..., 2:, :] - q[..., :-2, :]) / (2.0 * dy)
    out[..., 0, :] = (q[..., 1, :] - q[..., 0, :]) / dy
    out[..., -1, :] = (q[..., -1, :] - q[..., -2, :]) / dy
    return out


def laplace_center(q: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    out = torch.zeros_like(q)
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    out[..., 1:-1, 1:-1] = (
        (q[..., 1:-1, 2:] - 2.0 * q[..., 1:-1, 1:-1] + q[..., 1:-1, :-2]) * inv_dx2
        + (q[..., 2:, 1:-1] - 2.0 * q[..., 1:-1, 1:-1] + q[..., :-2, 1:-1]) * inv_dy2
    )
    return out


def center_obstacle_mask_to_face_solid_masks_torch(mask_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    mask_c: (B,H,W) bool, True = obstacle
    returns:
      solid_u: (B,H,W+1)
      solid_v: (B,H+1,W)
    """
    if mask_c.ndim != 3:
        raise ValueError(f"mask_c must be (B,H,W), got {tuple(mask_c.shape)}")

    B, H, W = mask_c.shape
    solid_u = torch.zeros((B, H, W + 1), dtype=torch.bool, device=mask_c.device)
    solid_v = torch.zeros((B, H + 1, W), dtype=torch.bool, device=mask_c.device)

    if W > 1:
        solid_u[:, :, 1:W] = mask_c[:, :, :-1] | mask_c[:, :, 1:]
    solid_u[:, :, 0] = mask_c[:, :, 0]
    solid_u[:, :, W] = mask_c[:, :, W - 1]

    if H > 1:
        solid_v[:, 1:H, :] = mask_c[:, :-1, :] | mask_c[:, 1:, :]
    solid_v[:, 0, :] = mask_c[:, 0, :]
    solid_v[:, H, :] = mask_c[:, H - 1, :]

    return solid_u, solid_v


# -----------------------------------------------------------------------------
# Masks and derived NS quantities
# -----------------------------------------------------------------------------

def compute_safe_center_mask(
    cond: dict,
    *,
    dx: float,
    dy: float,
    obs_margin_cells: float = 1.5,
) -> torch.Tensor:
    """
    Returns:
      safe_center: (B,H,W) bool
    """
    raw_mask = cond["raw_mask"].float()
    raw_sdf = cond["raw_sdf"].float()

    B = raw_mask.shape[0]
    H = raw_mask.shape[-2]
    W = raw_mask.shape[-1]

    fluid = ~raw_mask[:, 0].bool()
    sdf = raw_sdf[:, 0]

    interior = torch.zeros((B, H, W), dtype=torch.bool, device=raw_mask.device)
    if H > 2 and W > 2:
        interior[:, 1:-1, 1:-1] = True

    sdf_margin = float(obs_margin_cells) * max(float(dx), float(dy))
    safe_center = fluid & interior & (sdf > sdf_margin)
    return safe_center


def compute_ns_core_fields(
    field_phys: torch.Tensor,
    cond: dict,
    *,
    dx: float,
    dy: float,
) -> dict[str, torch.Tensor]:
    """
    Computes center-grid quantities used by SR, derivative losses, and spectral losses.
    """
    field_phys = field_phys.float()

    raw_mask = cond["raw_mask"].float()
    B = field_phys.shape[0]
    H = raw_mask.shape[-2]
    W = raw_mask.shape[-1]

    rho = cond["orig_rho"].float().view(B, 1, 1, 1).clamp_min(1e-12)

    u_faces, v_faces, p = unpack_native_canvas(field_phys, H=H, W=W)
    u, v = faces_to_centers_torch(u_faces, v_faces)

    dudx = grad_x_center(u, dx)
    dudy = grad_y_center(u, dy)
    dvdx = grad_x_center(v, dx)
    dvdy = grad_y_center(v, dy)

    dpdx = grad_x_center(p, dx)
    dpdy = grad_y_center(p, dy)

    lap_u = laplace_center(u, dx, dy)
    lap_v = laplace_center(v, dx, dy)

    omega = dvdx - dudy

    return {
        "u_faces": u_faces,
        "v_faces": v_faces,
        "p": p,
        "u": u,
        "v": v,
        "dudx": dudx,
        "dudy": dudy,
        "dvdx": dvdx,
        "dvdy": dvdy,
        "dpdx": dpdx,
        "dpdy": dpdy,
        "pgrad_x": dpdx / rho,
        "pgrad_y": dpdy / rho,
        "lap_u": lap_u,
        "lap_v": lap_v,
        "omega": omega,
    }


def compute_equation_library_terms(
    field_phys: torch.Tensor,
    cond: dict,
    *,
    dx: float,
    dy: float,
    equation: str,
) -> dict[str, torch.Tensor]:
    """
    Returns the 4 library terms used by SR for either u_t or v_t.

    u-equation:
      x0 = -(u * u_x)
      x1 = -(v * u_y)
      x2 = -(p_x / rho)
      x3 = lap_u

    v-equation:
      x0 = -(u * v_x)
      x1 = -(v * v_y)
      x2 = -(p_y / rho)
      x3 = lap_v
    """
    eq = str(equation).lower()
    core = compute_ns_core_fields(field_phys, cond, dx=dx, dy=dy)

    if eq == "u":
        return {
            "x0": -(core["u"] * core["dudx"]),
            "x1": -(core["v"] * core["dudy"]),
            "x2": -(core["pgrad_x"]),
            "x3": core["lap_u"],
        }
    if eq == "v":
        return {
            "x0": -(core["u"] * core["dvdx"]),
            "x1": -(core["v"] * core["dvdy"]),
            "x2": -(core["pgrad_y"]),
            "x3": core["lap_v"],
        }

    raise ValueError(f"Unknown equation '{equation}', expected 'u' or 'v'")


# -----------------------------------------------------------------------------
# New SR-aware losses
# -----------------------------------------------------------------------------

def compute_sr_feature_loss(
    field_pred_phys: torch.Tensor,
    field_gt_phys: torch.Tensor,
    cond: dict,
    *,
    dx: float,
    dy: float,
    equation: str = "v",
    obs_margin_cells: float = 1.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Matches the exact library terms fed to symbolic regression.
    """
    safe_center = compute_safe_center_mask(cond, dx=dx, dy=dy, obs_margin_cells=obs_margin_cells)
    T = field_pred_phys.shape[2]
    safe_center_t = safe_center[:, None, :, :].expand(-1, T, -1, -1)

    pred_terms = compute_equation_library_terms(field_pred_phys, cond, dx=dx, dy=dy, equation=equation)
    gt_terms = compute_equation_library_terms(field_gt_phys, cond, dx=dx, dy=dy, equation=equation)

    losses = {}
    for k in ("x0", "x1", "x2", "x3"):
        losses[k] = masked_mean_sq(pred_terms[k] - gt_terms[k], safe_center_t)

    total = (
        1.0 * losses["x0"]
        + 1.0 * losses["x1"]
        + 1.0 * losses["x2"]
        + 1.0 * losses["x3"]
    )
    return total, losses


def compute_ns_derivative_loss(
    field_pred_phys: torch.Tensor,
    field_gt_phys: torch.Tensor,
    cond: dict,
    *,
    dx: float,
    dy: float,
    equation: str = "v",
    obs_margin_cells: float = 1.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Matches PDE-relevant state/derivative quantities on the center grid.
    """
    eq = str(equation).lower()
    safe_center = compute_safe_center_mask(cond, dx=dx, dy=dy, obs_margin_cells=obs_margin_cells)
    T = field_pred_phys.shape[2]
    safe_center_t = safe_center[:, None, :, :].expand(-1, T, -1, -1)

    pred = compute_ns_core_fields(field_pred_phys, cond, dx=dx, dy=dy)
    gt = compute_ns_core_fields(field_gt_phys, cond, dx=dx, dy=dy)

    if eq == "u":
        losses = {
            "state": masked_mean_sq(pred["u"] - gt["u"], safe_center_t),
            "grad_x": masked_mean_sq(pred["dudx"] - gt["dudx"], safe_center_t),
            "grad_y": masked_mean_sq(pred["dudy"] - gt["dudy"], safe_center_t),
            "lap": masked_mean_sq(pred["lap_u"] - gt["lap_u"], safe_center_t),
            "pgrad": masked_mean_sq(pred["pgrad_x"] - gt["pgrad_x"], safe_center_t),
            "vort": masked_mean_sq(pred["omega"] - gt["omega"], safe_center_t),
        }
    elif eq == "v":
        losses = {
            "state": masked_mean_sq(pred["v"] - gt["v"], safe_center_t),
            "grad_x": masked_mean_sq(pred["dvdx"] - gt["dvdx"], safe_center_t),
            "grad_y": masked_mean_sq(pred["dvdy"] - gt["dvdy"], safe_center_t),
            "lap": masked_mean_sq(pred["lap_v"] - gt["lap_v"], safe_center_t),
            "pgrad": masked_mean_sq(pred["pgrad_y"] - gt["pgrad_y"], safe_center_t),
            "vort": masked_mean_sq(pred["omega"] - gt["omega"], safe_center_t),
        }
    else:
        raise ValueError(f"Unknown equation '{equation}', expected 'u' or 'v'")

    total = (
        1.0 * losses["state"]
        + 1.0 * losses["grad_x"]
        + 1.0 * losses["grad_y"]
        + 1.5 * losses["lap"]
        + 1.5 * losses["pgrad"]
        + 1.0 * losses["vort"]
    )
    return total, losses


def masked_zero_mean_unit_rms(
    x: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Zero-center and normalize to unit RMS inside the masked region.
    This makes the Fourier loss focus on spatial/structural content rather than
    being dominated by absolute magnitude differences. Magnitude is already
    handled by pointwise feature loss.
    """
    mask_f = mask.to(device=x.device, dtype=x.dtype).expand_as(x)
    denom = mask_f.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)

    mean = (x * mask_f).sum(dim=(-2, -1), keepdim=True) / denom
    xc = (x - mean) * mask_f

    rms = (xc.pow(2).sum(dim=(-2, -1), keepdim=True) / denom).clamp_min(eps).sqrt()
    return xc / rms


def hann2d(h: int, w: int, device, dtype) -> torch.Tensor:
    wy = torch.hann_window(h, periodic=False, device=device, dtype=dtype)
    wx = torch.hann_window(w, periodic=False, device=device, dtype=dtype)
    return wy[:, None] * wx[None, :]


def masked_spectral_mse(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    Fourier-domain loss on masked center-grid quantities.

    Steps:
      1) zero-mean + unit-RMS normalize inside mask
      2) apply Hann window to reduce FFT edge artefacts
      3) compare both complex FFT coefficients and log-magnitude spectra

    This is intentionally complementary to pointwise feature loss.
    """
    pred_n = masked_zero_mean_unit_rms(pred.float(), mask)
    gt_n = masked_zero_mean_unit_rms(gt.float(), mask)

    win = hann2d(pred_n.shape[-2], pred_n.shape[-1], pred_n.device, pred_n.dtype)
    pred_w = pred_n * win
    gt_w = gt_n * win

    pred_fft = torch.fft.rfft2(pred_w, dim=(-2, -1), norm="ortho")
    gt_fft = torch.fft.rfft2(gt_w, dim=(-2, -1), norm="ortho")

    diff = pred_fft - gt_fft
    loss_complex = diff.real.pow(2).mean() + diff.imag.pow(2).mean()

    pred_logmag = torch.log1p(pred_fft.abs())
    gt_logmag = torch.log1p(gt_fft.abs())
    loss_logmag = (pred_logmag - gt_logmag).pow(2).mean()

    return 0.5 * loss_complex + 0.5 * loss_logmag

def compute_ns_spectral_loss(
    field_pred_phys: torch.Tensor,
    field_gt_phys: torch.Tensor,
    cond: dict,
    *,
    dx: float,
    dy: float,
    equation: str = "v",
    obs_margin_cells: float = 1.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    HC-style Fourier loss, but for Navier-Stokes SR readiness.

    Instead of matching raw state spectra, this matches the spectra of the exact
    symbolic-regression library terms:

      x0, x1, x2, x3

    and also the PDE RHS reconstructed from those terms:

      rhs = x0 + x1 + x2 + nu * x3

    This is much closer to the downstream objective than state-spectrum loss.
    """
    safe_center = compute_safe_center_mask(
        cond,
        dx=dx,
        dy=dy,
        obs_margin_cells=obs_margin_cells,
    )
    T = field_pred_phys.shape[2]
    safe_center_t = safe_center[:, None, :, :].expand(-1, T, -1, -1)

    pred_terms = compute_equation_library_terms(
        field_pred_phys,
        cond,
        dx=dx,
        dy=dy,
        equation=equation,
    )
    gt_terms = compute_equation_library_terms(
        field_gt_phys,
        cond,
        dx=dx,
        dy=dy,
        equation=equation,
    )

    B = field_pred_phys.shape[0]
    nu = (
        cond["orig_mu"].float()
        / cond["orig_rho"].float().clamp_min(1e-12)
    ).view(B, 1, 1, 1)

    rhs_pred = pred_terms["x0"] + pred_terms["x1"] + pred_terms["x2"] + nu * pred_terms["x3"]
    rhs_gt = gt_terms["x0"] + gt_terms["x1"] + gt_terms["x2"] + nu * gt_terms["x3"]

    losses = {
        "x0": masked_spectral_mse(pred_terms["x0"], gt_terms["x0"], safe_center_t),
        "x1": masked_spectral_mse(pred_terms["x1"], gt_terms["x1"], safe_center_t),
        "x2": masked_spectral_mse(pred_terms["x2"], gt_terms["x2"], safe_center_t),
        "x3": masked_spectral_mse(pred_terms["x3"], gt_terms["x3"], safe_center_t),
        "rhs": masked_spectral_mse(rhs_pred, rhs_gt, safe_center_t),
    }

    term_mean = 0.25 * (
        losses["x0"] + losses["x1"] + losses["x2"] + losses["x3"]
    )

    total = 0.5 * term_mean + 0.5 * losses["rhs"]
    return total, losses


# -----------------------------------------------------------------------------
# Physics losses already present
# -----------------------------------------------------------------------------

def compute_ns_physics_terms(
    field_phys: torch.Tensor,
    cond: dict,
    *,
    dx: float,
    dy: float,
    dt_frame: float,
    obs_margin_cells: float = 1.5,
) -> dict[str, torch.Tensor]:
    field_phys = field_phys.float()

    raw_mask = cond["raw_mask"].float()
    raw_sdf = cond["raw_sdf"].float()
    maps = cond["maps"].float()
    mu = cond["orig_mu"].float()
    rho = cond["orig_rho"].float()

    B = field_phys.shape[0]
    H = raw_mask.shape[-2]
    W = raw_mask.shape[-1]
    T = field_phys.shape[2]

    u, v, p = unpack_native_canvas(field_phys, H=H, W=W)

    fluid = ~raw_mask[:, 0].bool()
    sdf = raw_sdf[:, 0]

    div = div_mac_torch(u, v, dx=dx, dy=dy)
    div_mask = fluid[:, None, :, :].expand(-1, T, -1, -1)
    loss_div = masked_mean_sq(div, div_mask)

    uc, vc = faces_to_centers_torch(u, v)

    if T >= 3:
        uc_mid = uc[:, 1:-1]
        vc_mid = vc[:, 1:-1]
        p_mid = p[:, 1:-1]

        du_dt = (uc[:, 2:] - uc[:, :-2]) / (2.0 * dt_frame)
        dv_dt = (vc[:, 2:] - vc[:, :-2]) / (2.0 * dt_frame)

        dudx = grad_x_center(uc_mid, dx)
        dudy = grad_y_center(uc_mid, dy)
        dvdx = grad_x_center(vc_mid, dx)
        dvdy = grad_y_center(vc_mid, dy)

        dpdx = grad_x_center(p_mid, dx)
        dpdy = grad_y_center(p_mid, dy)

        lap_u = laplace_center(uc_mid, dx, dy)
        lap_v = laplace_center(vc_mid, dx, dy)

        rho_b = rho.view(B, 1, 1, 1).clamp_min(1e-12)
        nu_b = (mu / rho.clamp_min(1e-12)).view(B, 1, 1, 1)

        res_u = du_dt + uc_mid * dudx + vc_mid * dudy + dpdx / rho_b - nu_b * lap_u
        res_v = dv_dt + uc_mid * dvdx + vc_mid * dvdy + dpdy / rho_b - nu_b * lap_v

        interior = torch.zeros((B, H, W), dtype=torch.bool, device=field_phys.device)
        if H > 2 and W > 2:
            interior[:, 1:-1, 1:-1] = True

        sdf_margin = float(obs_margin_cells) * max(float(dx), float(dy))
        safe_center = fluid & interior & (sdf > sdf_margin)
        safe_center_t = safe_center[:, None, :, :].expand(-1, T - 2, -1, -1)

        loss_mom_u = masked_mean_sq(res_u, safe_center_t)
        loss_mom_v = masked_mean_sq(res_v, safe_center_t)
        loss_mom = 0.5 * (loss_mom_u + loss_mom_v)
    else:
        loss_mom = field_phys.new_zeros(())

    inflow_profile = maps[:, 2, :, 0].clone()
    if inflow_profile.shape[1] >= 1:
        inflow_profile[:, 0] = 0.0
        inflow_profile[:, -1] = 0.0

    inflow_target_u = inflow_profile[:, None, :]
    loss_bc_inflow_u = torch.mean((u[:, :, :, 0] - inflow_target_u) ** 2)
    loss_bc_inflow_v = torch.mean(v[:, :, :, 0] ** 2)

    loss_bc_walls = 0.25 * (
        torch.mean(u[:, :, 0, :] ** 2)
        + torch.mean(u[:, :, -1, :] ** 2)
        + torch.mean(v[:, :, 0, :] ** 2)
        + torch.mean(v[:, :, -1, :] ** 2)
    )

    solid_u, solid_v = center_obstacle_mask_to_face_solid_masks_torch(raw_mask[:, 0].bool())
    solid_u_t = solid_u[:, None, :, :].expand(-1, T, -1, -1)
    solid_v_t = solid_v[:, None, :, :].expand(-1, T, -1, -1)

    loss_bc_obstacle_u = masked_mean_sq(u, solid_u_t)
    loss_bc_obstacle_v = masked_mean_sq(v, solid_v_t)

    loss_bc = (
        loss_bc_inflow_u
        + loss_bc_inflow_v
        + loss_bc_walls
        + loss_bc_obstacle_u
        + loss_bc_obstacle_v
    ) / 5.0

    fluid_t = fluid[:, None, :, :].expand(-1, T, -1, -1).to(dtype=p.dtype)
    fluid_count = fluid_t.sum(dim=(-2, -1)).clamp_min(1.0)
    p_mean = (p * fluid_t).sum(dim=(-2, -1)) / fluid_count
    loss_p_gauge = torch.mean(p_mean ** 2)

    solid_t = raw_mask[:, 0].bool()[:, None, :, :].expand(-1, T, -1, -1)
    loss_p_solid = masked_mean_sq(p, solid_t)

    return {
        "div": loss_div,
        "mom": loss_mom,
        "bc": loss_bc,
        "bc_inflow_u": loss_bc_inflow_u,
        "bc_inflow_v": loss_bc_inflow_v,
        "bc_walls": loss_bc_walls,
        "bc_obstacle_u": loss_bc_obstacle_u,
        "bc_obstacle_v": loss_bc_obstacle_v,
        "p_gauge": loss_p_gauge,
        "p_solid": loss_p_solid,
    }


def combine_physics_terms(
    terms: dict[str, torch.Tensor],
    *,
    w_div: float,
    w_mom: float,
    w_bc: float,
    w_p_gauge: float,
    w_p_solid: float,
) -> torch.Tensor:
    return (
        float(w_div) * terms["div"]
        + float(w_mom) * terms["mom"]
        + float(w_bc) * terms["bc"]
        + float(w_p_gauge) * terms["p_gauge"]
        + float(w_p_solid) * terms["p_solid"]
    )


@torch.no_grad()
def evaluate(
    model: NSFieldCorrector3D,
    loader: DataLoader,
    *,
    device: torch.device,
    amp_enabled: bool,
    dx: float,
    dy: float,
    dt_frame: float,
    sr_target_eq: str,
    obs_margin_cells: float,
    w_sup: float,
    w_stay: float,
    w_phys: float,
    w_feat: float,
    w_deriv: float,
    w_spec: float,
    w_div: float,
    w_mom: float,
    w_bc: float,
    w_p_gauge: float,
    w_p_solid: float,
    max_batches: int = 32,
):
    model.eval()

    sums = {
        "loss": 0.0,
        "sup": 0.0,
        "stay": 0.0,
        "phys": 0.0,
        "feat": 0.0,
        "feat_x0": 0.0,
        "feat_x1": 0.0,
        "feat_x2": 0.0,
        "feat_x3": 0.0,
        "deriv": 0.0,
        "deriv_state": 0.0,
        "deriv_grad_x": 0.0,
        "deriv_grad_y": 0.0,
        "deriv_lap": 0.0,
        "deriv_pgrad": 0.0,
        "deriv_vort": 0.0,
        "spec": 0.0,
        "spec_x0": 0.0,
        "spec_x1": 0.0,
        "spec_x2": 0.0,
        "spec_x3": 0.0,
        "spec_rhs": 0.0,
        "div": 0.0,
        "mom": 0.0,
        "bc": 0.0,
        "p_gauge": 0.0,
        "p_solid": 0.0,
    }
    n = 0

    def amp_context():
        return torch.autocast(device_type="cuda", dtype=torch.float16) if amp_enabled else nullcontext()

    for bidx, batch in enumerate(loader):
        if bidx >= max_batches:
            break

        field_pred_phys, field_gt_phys, cond, valid_mask = batch
        field_pred_phys = field_pred_phys.to(device, non_blocking=True)
        field_gt_phys = field_gt_phys.to(device, non_blocking=True)
        valid_mask = valid_mask.to(device, non_blocking=True)
        cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}

        with amp_context():
            field_corr_phys = model(field_pred_phys, cond)
        field_corr_phys = field_corr_phys.float()

        sup = masked_mse(field_corr_phys, field_gt_phys, valid_mask)
        stay = masked_mse(field_corr_phys, field_pred_phys, valid_mask)

        phys_terms = compute_ns_physics_terms(
            field_corr_phys,
            cond,
            dx=dx,
            dy=dy,
            dt_frame=dt_frame,
            obs_margin_cells=obs_margin_cells,
        )
        phys = combine_physics_terms(
            phys_terms,
            w_div=w_div,
            w_mom=w_mom,
            w_bc=w_bc,
            w_p_gauge=w_p_gauge,
            w_p_solid=w_p_solid,
        )

        feat, feat_terms = compute_sr_feature_loss(
            field_corr_phys,
            field_gt_phys,
            cond,
            dx=dx,
            dy=dy,
            equation=sr_target_eq,
            obs_margin_cells=obs_margin_cells,
        )

        deriv, deriv_terms = compute_ns_derivative_loss(
            field_corr_phys,
            field_gt_phys,
            cond,
            dx=dx,
            dy=dy,
            equation=sr_target_eq,
            obs_margin_cells=obs_margin_cells,
        )

        spec, spec_terms = compute_ns_spectral_loss(
            field_corr_phys,
            field_gt_phys,
            cond,
            dx=dx,
            dy=dy,
            equation=sr_target_eq,
            obs_margin_cells=obs_margin_cells,
        )

        loss = (
            float(w_sup) * sup
            + float(w_stay) * stay
            + float(w_phys) * phys
            + float(w_feat) * feat
            + float(w_deriv) * deriv
            + float(w_spec) * spec
        )

        sums["loss"] += float(loss.detach().cpu())
        sums["sup"] += float(sup.detach().cpu())
        sums["stay"] += float(stay.detach().cpu())

        sums["phys"] += float(phys.detach().cpu())
        sums["div"] += float(phys_terms["div"].detach().cpu())
        sums["mom"] += float(phys_terms["mom"].detach().cpu())
        sums["bc"] += float(phys_terms["bc"].detach().cpu())
        sums["p_gauge"] += float(phys_terms["p_gauge"].detach().cpu())
        sums["p_solid"] += float(phys_terms["p_solid"].detach().cpu())

        sums["feat"] += float(feat.detach().cpu())
        sums["feat_x0"] += float(feat_terms["x0"].detach().cpu())
        sums["feat_x1"] += float(feat_terms["x1"].detach().cpu())
        sums["feat_x2"] += float(feat_terms["x2"].detach().cpu())
        sums["feat_x3"] += float(feat_terms["x3"].detach().cpu())

        sums["deriv"] += float(deriv.detach().cpu())
        sums["deriv_state"] += float(deriv_terms["state"].detach().cpu())
        sums["deriv_grad_x"] += float(deriv_terms["grad_x"].detach().cpu())
        sums["deriv_grad_y"] += float(deriv_terms["grad_y"].detach().cpu())
        sums["deriv_lap"] += float(deriv_terms["lap"].detach().cpu())
        sums["deriv_pgrad"] += float(deriv_terms["pgrad"].detach().cpu())
        sums["deriv_vort"] += float(deriv_terms["vort"].detach().cpu())

        sums["spec"] += float(spec.detach().cpu())
        sums["spec_x0"] += float(spec_terms["x0"].detach().cpu())
        sums["spec_x1"] += float(spec_terms["x1"].detach().cpu())
        sums["spec_x2"] += float(spec_terms["x2"].detach().cpu())
        sums["spec_x3"] += float(spec_terms["x3"].detach().cpu())
        sums["spec_rhs"] += float(spec_terms["rhs"].detach().cpu())

        n += 1

    if n == 0:
        return {k: 0.0 for k in sums}

    return {k: v / n for k, v in sums.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--base_ch", type=int, default=32)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.0)

    ap.add_argument("--sr_target_eq", type=str, default="v", choices=["u", "v"])

    ap.add_argument("--w_sup", type=float, default=1.0)
    ap.add_argument("--w_stay", type=float, default=0.0)
    ap.add_argument("--w_phys", type=float, default=0.05)
    ap.add_argument("--w_feat", type=float, default=1.0)
    ap.add_argument("--w_deriv", type=float, default=0.5)
    ap.add_argument("--w_spec", type=float, default=0.25)

    ap.add_argument("--w_div", type=float, default=1.0)
    ap.add_argument("--w_mom", type=float, default=0.05)
    ap.add_argument("--w_bc", type=float, default=0.25)
    ap.add_argument("--w_p_gauge", type=float, default=0.02)
    ap.add_argument("--w_p_solid", type=float, default=0.02)

    ap.add_argument("--obs_margin_cells", type=float, default=1.5)
    ap.add_argument("--val_batches", type=int, default=32)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = torch.cuda.is_available()

    print("Arguments:")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")

    print("Running:", __file__)
    print("Using device:", device)

    dataset = CorrectorCacheNSDataset(args.cache_dir)
    with open(os.path.join(args.cache_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    splits_path = os.path.join(args.cache_dir, "splits.npz")
    if not os.path.exists(splits_path):
        raise FileNotFoundError(f"Missing splits file: {splits_path}")

    splits = np.load(splits_path)
    idx_train = splits["train"]
    idx_val = splits["val"]

    print("Setting up data loaders...")
    train_ds = Subset(dataset, idx_train.tolist())
    val_ds = Subset(dataset, idx_val.tolist())

    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
    )

    sample = dataset[0]
    _, _, cond0, _ = sample
    cond_map_ch = int(cond0["maps"].shape[0])
    cond_vec_dim = int(cond0["vec"].shape[0])

    model_cfg = NSFieldCorrectorConfig(
        field_ch=3,
        cond_map_ch=cond_map_ch,
        cond_vec_dim=cond_vec_dim,
        vec_embed_ch=16,
        base_ch=args.base_ch,
        depth=args.depth,
        dropout=args.dropout,
    )
    model = NSFieldCorrector3D(model_cfg).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    def amp_context():
        return torch.autocast(device_type="cuda", dtype=torch.float16) if amp_enabled else nullcontext()

    dx = float(meta["dx"])
    dy = float(meta["dy"])
    dt_frame = float(meta["dt_frame"])

    if not args.out_dir:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.out_dir = os.path.join("checkpoints", "ns_field_corrector", run_id)
    os.makedirs(args.out_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=os.path.join(args.out_dir, "tb"))
    best_val = float("inf")
    global_step = 0

    print("Starting training...")

    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_dl, desc=f"Epoch {epoch:03d}", dynamic_ncols=True, mininterval=0.5)

        for batch in pbar:
            field_pred_phys, field_gt_phys, cond, valid_mask = batch
            field_pred_phys = field_pred_phys.to(device, non_blocking=True)
            field_gt_phys = field_gt_phys.to(device, non_blocking=True)
            valid_mask = valid_mask.to(device, non_blocking=True)
            cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}

            optimizer.zero_grad(set_to_none=True)

            with amp_context():
                field_corr_phys = model(field_pred_phys, cond)
            field_corr_phys = field_corr_phys.float()

            sup = masked_mse(field_corr_phys, field_gt_phys, valid_mask)
            stay = masked_mse(field_corr_phys, field_pred_phys, valid_mask)

            phys_terms = compute_ns_physics_terms(
                field_corr_phys,
                cond,
                dx=dx,
                dy=dy,
                dt_frame=dt_frame,
                obs_margin_cells=float(args.obs_margin_cells),
            )
            phys = combine_physics_terms(
                phys_terms,
                w_div=float(args.w_div),
                w_mom=float(args.w_mom),
                w_bc=float(args.w_bc),
                w_p_gauge=float(args.w_p_gauge),
                w_p_solid=float(args.w_p_solid),
            )

            feat, feat_terms = compute_sr_feature_loss(
                field_corr_phys,
                field_gt_phys,
                cond,
                dx=dx,
                dy=dy,
                equation=str(args.sr_target_eq),
                obs_margin_cells=float(args.obs_margin_cells),
            )

            deriv, deriv_terms = compute_ns_derivative_loss(
                field_corr_phys,
                field_gt_phys,
                cond,
                dx=dx,
                dy=dy,
                equation=str(args.sr_target_eq),
                obs_margin_cells=float(args.obs_margin_cells),
            )

            spec, spec_terms = compute_ns_spectral_loss(
                field_corr_phys,
                field_gt_phys,
                cond,
                dx=dx,
                dy=dy,
                equation=str(args.sr_target_eq),
                obs_margin_cells=float(args.obs_margin_cells),
            )

            loss = (
                float(args.w_sup) * sup
                + float(args.w_stay) * stay
                + float(args.w_phys) * phys
                + float(args.w_feat) * feat
                + float(args.w_deriv) * deriv
                + float(args.w_spec) * spec
            )

            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()

            writer.add_scalar("train/loss_total", float(loss.detach().cpu()), global_step)
            writer.add_scalar("train/loss_sup", float(sup.detach().cpu()), global_step)
            writer.add_scalar("train/loss_stay", float(stay.detach().cpu()), global_step)

            writer.add_scalar("train/loss_phys", float(phys.detach().cpu()), global_step)
            writer.add_scalar("train/phys_div", float(phys_terms["div"].detach().cpu()), global_step)
            writer.add_scalar("train/phys_mom", float(phys_terms["mom"].detach().cpu()), global_step)
            writer.add_scalar("train/phys_bc", float(phys_terms["bc"].detach().cpu()), global_step)
            writer.add_scalar("train/phys_p_gauge", float(phys_terms["p_gauge"].detach().cpu()), global_step)
            writer.add_scalar("train/phys_p_solid", float(phys_terms["p_solid"].detach().cpu()), global_step)

            writer.add_scalar("train/loss_feat", float(feat.detach().cpu()), global_step)
            writer.add_scalar("train/feat_x0", float(feat_terms["x0"].detach().cpu()), global_step)
            writer.add_scalar("train/feat_x1", float(feat_terms["x1"].detach().cpu()), global_step)
            writer.add_scalar("train/feat_x2", float(feat_terms["x2"].detach().cpu()), global_step)
            writer.add_scalar("train/feat_x3", float(feat_terms["x3"].detach().cpu()), global_step)

            writer.add_scalar("train/loss_deriv", float(deriv.detach().cpu()), global_step)
            writer.add_scalar("train/deriv_state", float(deriv_terms["state"].detach().cpu()), global_step)
            writer.add_scalar("train/deriv_grad_x", float(deriv_terms["grad_x"].detach().cpu()), global_step)
            writer.add_scalar("train/deriv_grad_y", float(deriv_terms["grad_y"].detach().cpu()), global_step)
            writer.add_scalar("train/deriv_lap", float(deriv_terms["lap"].detach().cpu()), global_step)
            writer.add_scalar("train/deriv_pgrad", float(deriv_terms["pgrad"].detach().cpu()), global_step)
            writer.add_scalar("train/deriv_vort", float(deriv_terms["vort"].detach().cpu()), global_step)

            writer.add_scalar("train/loss_spec", float(spec.detach().cpu()), global_step)
            writer.add_scalar("train/spec_x0", float(spec_terms["x0"].detach().cpu()), global_step)
            writer.add_scalar("train/spec_x1", float(spec_terms["x1"].detach().cpu()), global_step)
            writer.add_scalar("train/spec_x2", float(spec_terms["x2"].detach().cpu()), global_step)
            writer.add_scalar("train/spec_x3", float(spec_terms["x3"].detach().cpu()), global_step)
            writer.add_scalar("train/spec_rhs", float(spec_terms["rhs"].detach().cpu()), global_step)

            pbar.set_postfix(
                loss=float(loss.detach().cpu()),
                sup=float(sup.detach().cpu()),
                feat=float(feat.detach().cpu()),
                spec=float(spec.detach().cpu()),
            )
            global_step += 1

        val_metrics = evaluate(
            model=model,
            loader=val_dl,
            device=device,
            amp_enabled=amp_enabled,
            dx=dx,
            dy=dy,
            dt_frame=dt_frame,
            sr_target_eq=str(args.sr_target_eq),
            obs_margin_cells=float(args.obs_margin_cells),
            w_sup=float(args.w_sup),
            w_stay=float(args.w_stay),
            w_phys=float(args.w_phys),
            w_feat=float(args.w_feat),
            w_deriv=float(args.w_deriv),
            w_spec=float(args.w_spec),
            w_div=float(args.w_div),
            w_mom=float(args.w_mom),
            w_bc=float(args.w_bc),
            w_p_gauge=float(args.w_p_gauge),
            w_p_solid=float(args.w_p_solid),
            max_batches=int(args.val_batches),
        )

        for k, v in val_metrics.items():
            writer.add_scalar(f"val/{k}", v, epoch)

        print(
            f"[epoch {epoch:03d}] "
            f"val_total={val_metrics['loss']:.6f} "
            f"val_sup={val_metrics['sup']:.6f} "
            f"val_feat={val_metrics['feat']:.6f} "
            f"val_deriv={val_metrics['deriv']:.6f} "
            f"val_spec={val_metrics['spec']:.6f} "
            f"val_phys={val_metrics['phys']:.6f} "
            f"(div={val_metrics['div']:.6f}, mom={val_metrics['mom']:.6f}, bc={val_metrics['bc']:.6f})"
        )

        ckpt = {
            "state_dict": model.state_dict(),
            "model_cfg": asdict(model_cfg),
            "cache_dir": args.cache_dir,
            "epoch": epoch,
            "global_step": global_step,
            "val_metrics": val_metrics,
            "weights": {
                "sr_target_eq": str(args.sr_target_eq),
                "w_sup": float(args.w_sup),
                "w_stay": float(args.w_stay),
                "w_phys": float(args.w_phys),
                "w_feat": float(args.w_feat),
                "w_deriv": float(args.w_deriv),
                "w_spec": float(args.w_spec),
                "w_div": float(args.w_div),
                "w_mom": float(args.w_mom),
                "w_bc": float(args.w_bc),
                "w_p_gauge": float(args.w_p_gauge),
                "w_p_solid": float(args.w_p_solid),
                "obs_margin_cells": float(args.obs_margin_cells),
            },
            "meta": meta,
        }

        torch.save(ckpt, os.path.join(args.out_dir, "corrector_last.pt"))

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(ckpt, os.path.join(args.out_dir, "corrector_best.pt"))
            print("[save]", os.path.join(args.out_dir, "corrector_best.pt"))

    writer.close()
    print("[done] saved to", args.out_dir)


if __name__ == "__main__":
    main()