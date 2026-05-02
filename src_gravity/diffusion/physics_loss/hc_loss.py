from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------

@dataclass
class HeatConductionLossConfig:
    flux_scale: float
    flux_transform_mode: str = "asinh"
    flux_scaler_eps: float = 1e-12

    dx: float = 1.0
    dt_saved: float = 1.0
    save_every: int = 1

    w_pde: float = 1.0
    w_fourier: float = 1.0
    w_bc: float = 1e-2
    w_smooth: float = 0.0

    # new: train on the same loop you evaluate
    w_t_recon: float = 0.0
    w_fourier_recon: float = 0.0
    recon_bc: str = "neumann"


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------

def _inverse_flux_transform(
    flux_trans: torch.Tensor,
    *,
    mode: str,
    scale: float,
    eps: float,
) -> torch.Tensor:
    mode = str(mode).lower()
    denom = float(scale) + float(eps)

    if mode in {"linear", "std"}:
        return flux_trans * denom
    if mode == "asinh":
        return torch.sinh(flux_trans) * denom

    raise ValueError(f"Unknown flux_transform_mode: {mode}")


def _get_temperature(raw_T: torch.Tensor) -> torch.Tensor:
    """
    Accept either:
      raw_T: (B,1,T,H,W)  <- current dataloader output
      raw_T: (B,T,1,H,W)
    Returns:
      T: (B,T,H,W)
    """
    if raw_T.ndim != 5:
        raise ValueError(f"raw_T must have 5 dims, got shape={tuple(raw_T.shape)}")

    if raw_T.shape[1] == 1:
        return raw_T[:, 0].float()

    if raw_T.shape[2] == 1:
        return raw_T[:, :, 0].float()

    raise ValueError(
        f"raw_T must have singleton channel dim at axis 1 or 2, got shape={tuple(raw_T.shape)}"
    )


def _get_k_physical(cond: dict) -> torch.Tensor:
    """
    Expected:
      cond['orig_k']: (B,1,H,W) in physical units
    Returns:
      k: (B,H,W)
    """
    if "orig_k" not in cond:
        raise KeyError("cond['orig_k'] is required for heat physics loss")

    k = cond["orig_k"].float()
    if k.ndim != 4:
        raise ValueError(f"cond['orig_k'] must be (B,1,H,W) or (B,H,W), got {tuple(k.shape)}")

    if k.shape[1] == 1:
        return k[:, 0]

    # tolerate (B,H,W,?) is not supported
    raise ValueError(f"cond['orig_k'] must have channel dim = 1, got {tuple(k.shape)}")


def _get_blob_norm(cond: dict) -> torch.Tensor:
    """
    Prefer explicit cond['blob_norm'] if present.
    Otherwise use the last conditioning map, which in your current pipeline is blob_norm.
    Fallback: normalize cond['blob'] if needed.
    Returns:
      blob_norm: (B,H,W), sums to ~1 per sample
    """
    if "blob_norm" in cond:
        x = cond["blob_norm"].float()
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"cond['blob_norm'] must be (B,1,H,W), got {tuple(x.shape)}")
        return x[:, 0]

    if "maps" in cond:
        maps = cond["maps"].float()
        if maps.ndim != 4:
            raise ValueError(f"cond['maps'] must be (B,C,H,W), got {tuple(maps.shape)}")
        if maps.shape[1] < 1:
            raise ValueError("cond['maps'] has no channels")
        # In your build_cond_from_params(), the last map is blob_norm.
        return maps[:, -1]

    if "blob" in cond:
        blob = cond["blob"].float()
        if blob.ndim != 4 or blob.shape[1] != 1:
            raise ValueError(f"cond['blob'] must be (B,1,H,W), got {tuple(blob.shape)}")
        blob = blob[:, 0]
        return blob / blob.sum(dim=(-1, -2), keepdim=True).clamp_min(1e-12)

    raise KeyError("Need one of cond['blob_norm'], cond['maps'], or cond['blob']")


def _get_source_power(cond: dict) -> torch.Tensor:
    """
    Expected:
      cond['orig_spower']: (B,1) in physical units
    Returns:
      spower: (B,)
    """
    if "orig_spower" not in cond:
        raise KeyError("cond['orig_spower'] is required for heat physics loss")

    sp = cond["orig_spower"].float()
    if sp.ndim == 2 and sp.shape[1] == 1:
        return sp[:, 0]

    if sp.ndim == 1:
        return sp

    raise ValueError(f"cond['orig_spower'] must be (B,1) or (B,), got {tuple(sp.shape)}")


def _get_time_amplitudes(cond: dict, B: int, T: int, device, dtype) -> torch.Tensor:
    """
    Optional source time profile.
    If unavailable, defaults to constant 1.0 over time, which matches your
    current generator setup:
        params['source_time_mode'] = 'constant'
        params['source_continuous'] = True
    """
    if "a_out" not in cond:
        return torch.ones((B, T), device=device, dtype=dtype)

    a = cond["a_out"].to(device=device, dtype=dtype)

    if a.ndim == 1:
        if a.shape[0] != T:
            raise ValueError(f"cond['a_out'] has wrong length: expected {T}, got {a.shape[0]}")
        return a[None].expand(B, -1)

    if a.ndim == 2:
        if a.shape != (B, T):
            raise ValueError(f"cond['a_out'] must be (B,T), got {tuple(a.shape)}")
        return a

    raise ValueError(f"Unsupported cond['a_out'] shape: {tuple(a.shape)}")


def _build_source(cond: dict, T_steps: int, device, dtype) -> torch.Tensor:
    """
    Reconstruct the physical source used by the solver:
        source(x,t) = source_power * a(t) * blob_norm(x)
    Returns:
      source: (B,T,H,W)
    """
    blob_norm = _get_blob_norm(cond).to(device=device, dtype=dtype)   # (B,H,W)
    spower = _get_source_power(cond).to(device=device, dtype=dtype)   # (B,)
    amps = _get_time_amplitudes(cond, B=blob_norm.shape[0], T=T_steps, device=device, dtype=dtype)  # (B,T)

    source_map = spower[:, None, None] * blob_norm                    # (B,H,W)
    source = source_map[:, None] * amps[:, :, None, None]             # (B,T,H,W)
    return source


def _harmonic_mean(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return (2.0 * a * b) / (a + b + eps)


def _smoothness_loss(x: torch.Tensor) -> torch.Tensor:
    """
    x: (B,C,T,H,W)
    """
    d_t = x[:, :, 1:] - x[:, :, :-1] if x.shape[2] > 1 else x.new_zeros(())
    d_h = x[:, :, :, 1:, :] - x[:, :, :, :-1, :]
    d_w = x[:, :, :, :, 1:] - x[:, :, :, :, :-1]

    loss = x.new_zeros(())
    if isinstance(d_t, torch.Tensor) and d_t.ndim > 0:
        loss = loss + d_t.pow(2).mean()
    loss = loss + d_h.pow(2).mean() + d_w.pow(2).mean()
    return loss


# -----------------------------------------------------------------------------
# Solver-consistent targets
# -----------------------------------------------------------------------------

def _solver_face_flux_targets_from_T(
    T_prev: torch.Tensor,   # (B,Tm1,H,W)
    k_cc: torch.Tensor,     # (B,H,W)
    dx: float,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build exact solver-consistent face-flux targets from saved temperature and k.

    IMPORTANT ALIGNMENT:
      In your generator, saved flux[t] is computed from the state BEFORE saved T[t].
      Therefore:
        flux[:, 1:] aligns with T[:, :-1]

    So if T_prev = T[:, :-1], the returned targets align with predicted flux[:, 1:].

    Returns interior faces only:
      qx_p_tgt, qx_m_tgt, qy_p_tgt, qy_m_tgt : (B,Tm1,H-2,W-2)
    """
    dx = float(dx)

    Tc  = T_prev[:, :, 1:-1, 1:-1]
    Txp = T_prev[:, :, 1:-1, 2:]
    Txm = T_prev[:, :, 1:-1, :-2]
    Typ = T_prev[:, :, 2:, 1:-1]
    Tym = T_prev[:, :, :-2, 1:-1]

    kc   = k_cc[:, None, 1:-1, 1:-1]
    k_xp = k_cc[:, None, 1:-1, 2:]
    k_xm = k_cc[:, None, 1:-1, :-2]
    k_yp = k_cc[:, None, 2:, 1:-1]
    k_ym = k_cc[:, None, :-2, 1:-1]

    kxp = _harmonic_mean(kc, k_xp, eps=eps)
    kxm = _harmonic_mean(kc, k_xm, eps=eps)
    kyp = _harmonic_mean(kc, k_yp, eps=eps)
    kym = _harmonic_mean(kc, k_ym, eps=eps)

    qx_p_tgt = -kxp * (Txp - Tc) / dx
    qx_m_tgt = -kxm * (Tc - Txm) / dx
    qy_p_tgt = -kyp * (Typ - Tc) / dx
    qy_m_tgt = -kym * (Tc - Tym) / dx

    return qx_p_tgt, qx_m_tgt, qy_p_tgt, qy_m_tgt


def _div_from_faces(
    qx_p: torch.Tensor,
    qx_m: torch.Tensor,
    qy_p: torch.Tensor,
    qy_m: torch.Tensor,
    dx: float,
) -> torch.Tensor:
    """
    Exact solver divergence:
      div_q = -(qx_p - qx_m + qy_p - qy_m) / dx
    Inputs are interior-only face fluxes:
      (B,T,H-2,W-2)
    """
    return -(qx_p - qx_m + qy_p - qy_m) / float(dx)


def _faces_from_cell_center(
    qx_cc: torch.Tensor,    # (B,T,H,W)
    qy_cc: torch.Tensor,    # (B,T,H,W)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Approximate face fluxes from cell-centered fluxes by neighbor averaging.
    This is only a fallback for 2-channel flux models.
    Returns interior-only faces:
      (B,T,H-2,W-2)
    """
    qx_c = qx_cc[:, :, 1:-1, 1:-1]
    qx_r = qx_cc[:, :, 1:-1, 2:]
    qx_l = qx_cc[:, :, 1:-1, :-2]

    qy_c = qy_cc[:, :, 1:-1, 1:-1]
    qy_u = qy_cc[:, :, 2:, 1:-1]
    qy_d = qy_cc[:, :, :-2, 1:-1]

    qx_p = 0.5 * (qx_c + qx_r)
    qx_m = 0.5 * (qx_l + qx_c)
    qy_p = 0.5 * (qy_c + qy_u)
    qy_m = 0.5 * (qy_d + qy_c)

    return qx_p, qx_m, qy_p, qy_m

def _estimate_initial_temperature_from_first_flux(
    T1: torch.Tensor,       # (B,H,W) = first saved temperature, i.e. after flux[0] update
    qx_p0: torch.Tensor,    # (B,H,W)
    qx_m0: torch.Tensor,    # (B,H,W)
    qy_p0: torch.Tensor,    # (B,H,W)
    qy_m0: torch.Tensor,    # (B,H,W)
    source0: torch.Tensor,  # (B,H,W)
    *,
    dt: float,
    dx: float,
    bc: str = "neumann",
) -> torch.Tensor:
    """
    Estimate the pre-step temperature T0 from the first saved temperature T1:

        T1 = T0 + dt * (div_q0 + source0)

    so

        T0 = T1 - dt * (div_q0 + source0)

    This is exact for your solver when save_every == 1.
    """
    Iy = slice(1, -1)
    Ix = slice(1, -1)

    div_q0 = torch.zeros_like(T1)
    div_q0[:, Iy, Ix] = -(
        qx_p0[:, Iy, Ix] - qx_m0[:, Iy, Ix]
        + qy_p0[:, Iy, Ix] - qy_m0[:, Iy, Ix]
    ) / float(dx)

    T0 = T1.clone()
    T0[:, Iy, Ix] = T1[:, Iy, Ix] - float(dt) * (div_q0[:, Iy, Ix] + source0[:, Iy, Ix])

    if bc == "neumann":
        T0[:, 0, :] = T0[:, 1, :]
        T0[:, -1, :] = T0[:, -2, :]
        T0[:, :, 0] = T0[:, :, 1]
        T0[:, :, -1] = T0[:, :, -2]

    return T0


def _reconstruct_temperature_from_face_fluxes(
    qx_p: torch.Tensor,     # (B,T,H,W)
    qx_m: torch.Tensor,     # (B,T,H,W)
    qy_p: torch.Tensor,     # (B,T,H,W)
    qy_m: torch.Tensor,     # (B,T,H,W)
    T0: torch.Tensor,       # (B,H,W)
    source: torch.Tensor,   # (B,T,H,W)
    *,
    dt: float,
    dx: float,
    bc: str = "neumann",
) -> torch.Tensor:
    """
    Differentiable version of reconstruct_from_flux_faces().

    Returns:
      T_recon: (B,T,H,W)
    """
    B, T_steps, H, W = qx_p.shape
    Iy = slice(1, -1)
    Ix = slice(1, -1)

    T_prev = T0
    T_out = []

    for t in range(T_steps):
        div_q = torch.zeros_like(T_prev)
        div_q[:, Iy, Ix] = -(
            qx_p[:, t, Iy, Ix] - qx_m[:, t, Iy, Ix]
            + qy_p[:, t, Iy, Ix] - qy_m[:, t, Iy, Ix]
        ) / float(dx)

        T_new = T_prev.clone()
        T_new[:, Iy, Ix] = T_prev[:, Iy, Ix] + float(dt) * (
            div_q[:, Iy, Ix] + source[:, t, Iy, Ix]
        )

        if bc == "neumann":
            T_new[:, 0, :] = T_new[:, 1, :]
            T_new[:, -1, :] = T_new[:, -2, :]
            T_new[:, :, 0] = T_new[:, :, 1]
            T_new[:, :, -1] = T_new[:, :, -2]

        T_out.append(T_new)
        T_prev = T_new

    return torch.stack(T_out, dim=1)  # (B,T,H,W)
# -----------------------------------------------------------------------------
# Boundary losses
# -----------------------------------------------------------------------------

def _boundary_loss_faces(
    qx_p: torch.Tensor,     # (B,T,H,W)
    qx_m: torch.Tensor,     # (B,T,H,W)
    qy_p: torch.Tensor,     # (B,T,H,W)
    qy_m: torch.Tensor,     # (B,T,H,W)
) -> torch.Tensor:
    """
    Insulated boundary in your solver means zero normal flux at the outer boundary.
    For face fluxes, the normal components are:
      left   -> qx_m[..., :, 0]
      right  -> qx_p[..., :, -1]
      top    -> qy_m[..., 0, :]
      bottom -> qy_p[..., -1, :]
    """
    return (
        qx_m[:, :, :, 0].pow(2).mean()
        + qx_p[:, :, :, -1].pow(2).mean()
        + qy_m[:, :, 0, :].pow(2).mean()
        + qy_p[:, :, -1, :].pow(2).mean()
    )


def _boundary_loss_cell_center(
    qx_cc: torch.Tensor,    # (B,T,H,W)
    qy_cc: torch.Tensor,    # (B,T,H,W)
) -> torch.Tensor:
    """
    Fallback BC loss for 2-channel cell-centered flux predictions.
    """
    return (
        qx_cc[:, :, :, 0].pow(2).mean()
        + qx_cc[:, :, :, -1].pow(2).mean()
        + qy_cc[:, :, 0, :].pow(2).mean()
        + qy_cc[:, :, -1, :].pow(2).mean()
    )


# -----------------------------------------------------------------------------
# Main factory
# -----------------------------------------------------------------------------

def make_hc_physics_loss(
    flux_scale: float,
    *,
    flux_transform_mode: str = "asinh",
    flux_scaler_eps: float = 1e-12,
    dx: float = 1.0,
    dt_saved: float = 1.0,
    save_every: int = 1,
    w_pde: float = 1.0,
    w_fourier: float = 0.1,
    w_bc: float = 1e-2,
    w_smooth: float = 0.0,
    w_t_recon: float = 0.0,
    w_fourier_recon: float = 0.0,
    recon_bc: str = "neumann",
) -> Callable[[torch.Tensor, dict, torch.Tensor], torch.Tensor]:
    """
    Returns:
      physics_loss_fn(flux_pred_trans, cond, raw_T) -> scalar

    Expected inputs
    ---------------
    flux_pred_trans:
      (B,C,T,H,W) in transformed space, directly from the VAE decoder.
      Supported:
        C >= 4 : interpreted as [qx_p, qx_m, qy_p, qy_m]  (preferred)
        C >= 2 : interpreted as [qx_cc, qy_cc]            (fallback)

    cond:
      must contain:
        cond['orig_k']       : (B,1,H,W)
        cond['orig_spower']  : (B,1)
      and one of:
        cond['blob_norm']    : (B,1,H,W)
        cond['maps']         : last channel is blob_norm
        cond['blob']         : fallback, normalized internally

      optional:
        cond['a_out']        : (B,T) or (T,) source time amplitudes

    raw_T:
      (B,1,T,H,W) or (B,T,1,H,W)

    Notes
    -----
    - The PDE-in-time term is only exact when save_every == 1.
      If save_every > 1, this function disables the PDE term automatically.
    - With 4-channel face fluxes, the PDE and Fourier terms are solver-consistent.
    - With 2-channel cell-centered fluxes, the PDE term uses an approximate
      face reconstruction by neighbor averaging.
    """
    cfg = HeatConductionLossConfig(
        flux_scale=flux_scale,
        flux_transform_mode=flux_transform_mode,
        flux_scaler_eps=flux_scaler_eps,
        dx=dx,
        dt_saved=dt_saved,
        save_every=save_every,
        w_pde=w_pde,
        w_fourier=w_fourier,
        w_bc=w_bc,
        w_smooth=w_smooth,
        w_t_recon=w_t_recon,
        w_fourier_recon=w_fourier_recon,
        recon_bc=recon_bc,
    )

    def physics_loss_fn(
        flux_pred_trans: torch.Tensor,
        cond: dict,
        raw_T: torch.Tensor,
    ) -> torch.Tensor:
        if flux_pred_trans.ndim != 5:
            raise ValueError(
                f"flux_pred_trans must be (B,C,T,H,W), got {tuple(flux_pred_trans.shape)}"
            )

        flux_phys = _inverse_flux_transform(
            flux_pred_trans.float(),
            mode=cfg.flux_transform_mode,
            scale=cfg.flux_scale,
            eps=cfg.flux_scaler_eps,
        )

        B, C, T_steps, H, W = flux_phys.shape

        T = _get_temperature(raw_T).to(device=flux_phys.device, dtype=flux_phys.dtype)  # (B,T,H,W)
        if T.shape != (B, T_steps, H, W):
            raise ValueError(
                f"Temperature shape mismatch: flux has {(B, T_steps, H, W)} "
                f"but raw_T gives {tuple(T.shape)}"
            )

        k_cc = _get_k_physical(cond).to(device=flux_phys.device, dtype=flux_phys.dtype)  # (B,H,W)
        if k_cc.shape != (B, H, W):
            raise ValueError(f"k shape mismatch: expected {(B, H, W)}, got {tuple(k_cc.shape)}")

        source = _build_source(cond, T_steps=T_steps, device=flux_phys.device, dtype=flux_phys.dtype)  # (B,T,H,W)

        loss = flux_phys.sum() * 0.0

        if cfg.w_smooth > 0:
            loss = loss + float(cfg.w_smooth) * _smoothness_loss(flux_phys)

        # ------------------------------------------------------------------
        # Preferred mode: 4 face-flux channels
        # ------------------------------------------------------------------
        if C >= 4:
            qx_p = flux_phys[:, 0]   # (B,T,H,W)
            qx_m = flux_phys[:, 1]
            qy_p = flux_phys[:, 2]
            qy_m = flux_phys[:, 3]

            if cfg.w_bc > 0:
                loss = loss + float(cfg.w_bc) * _boundary_loss_faces(qx_p, qx_m, qy_p, qy_m)

            if T_steps >= 2:
                # Align predicted flux[:,1:] with T[:, :-1]
                qx_p_pred = qx_p[:, 1:, 1:-1, 1:-1]
                qx_m_pred = qx_m[:, 1:, 1:-1, 1:-1]
                qy_p_pred = qy_p[:, 1:, 1:-1, 1:-1]
                qy_m_pred = qy_m[:, 1:, 1:-1, 1:-1]

                qx_p_tgt, qx_m_tgt, qy_p_tgt, qy_m_tgt = _solver_face_flux_targets_from_T(
                    T_prev=T[:, :-1],
                    k_cc=k_cc,
                    dx=cfg.dx,
                )

                if cfg.w_fourier > 0:
                    loss_fourier = (
                        (qx_p_pred - qx_p_tgt).pow(2).mean()
                        + (qx_m_pred - qx_m_tgt).pow(2).mean()
                        + (qy_p_pred - qy_p_tgt).pow(2).mean()
                        + (qy_m_pred - qy_m_tgt).pow(2).mean()
                    ) / 4.0
                    loss = loss + float(cfg.w_fourier) * loss_fourier

                # PDE term is only exact if saved every single solver step.
                if cfg.w_pde > 0 and int(cfg.save_every) == 1:
                    dTdt = (T[:, 1:] - T[:, :-1]) / float(cfg.dt_saved)      # (B,T-1,H,W)
                    div_q = _div_from_faces(
                        qx_p_pred, qx_m_pred, qy_p_pred, qy_m_pred, dx=cfg.dx
                    )                                                        # (B,T-1,H-2,W-2)

                    rhs = div_q + source[:, 1:, 1:-1, 1:-1]
                    loss_pde = (dTdt[:, :, 1:-1, 1:-1] - rhs).pow(2).mean()
                    loss = loss + float(cfg.w_pde) * loss_pde
                        # --------------------------------------------------------------
            # New: reconstruct T from predicted flux and train on that loop.
            # Exact only when save_every == 1.
            # --------------------------------------------------------------
            if (cfg.w_t_recon > 0 or cfg.w_fourier_recon > 0) and int(cfg.save_every) == 1:
                # Estimate initial temperature from first saved T and first predicted flux
                T0_est = _estimate_initial_temperature_from_first_flux(
                    T1=T[:, 0],
                    qx_p0=qx_p[:, 0],
                    qx_m0=qx_m[:, 0],
                    qy_p0=qy_p[:, 0],
                    qy_m0=qy_m[:, 0],
                    source0=source[:, 0],
                    dt=cfg.dt_saved,
                    dx=cfg.dx,
                    bc=cfg.recon_bc,
                )

                # Reconstruct the whole saved temperature trajectory from predicted flux
                T_recon = _reconstruct_temperature_from_face_fluxes(
                    qx_p=qx_p,
                    qx_m=qx_m,
                    qy_p=qy_p,
                    qy_m=qy_m,
                    T0=T0_est,
                    source=source,
                    dt=cfg.dt_saved,
                    dx=cfg.dx,
                    bc=cfg.recon_bc,
                )  # (B,T,H,W)

                # t=0 is trivial by construction, so supervise from t>=1
                if cfg.w_t_recon > 0 and T_steps > 1:
                    loss_t_recon = (T_recon[:, 1:] - T[:, 1:]).pow(2).mean()
                    loss = loss + float(cfg.w_t_recon) * loss_t_recon

                # Fourier consistency using reconstructed temperature, not GT temperature
                if cfg.w_fourier_recon > 0 and T_steps > 1:
                    qx_p_rec_tgt, qx_m_rec_tgt, qy_p_rec_tgt, qy_m_rec_tgt = _solver_face_flux_targets_from_T(
                        T_prev=T_recon[:, :-1],
                        k_cc=k_cc,
                        dx=cfg.dx,
                    )

                    loss_fourier_recon = (
                        (qx_p_pred - qx_p_rec_tgt).pow(2).mean()
                        + (qx_m_pred - qx_m_rec_tgt).pow(2).mean()
                        + (qy_p_pred - qy_p_rec_tgt).pow(2).mean()
                        + (qy_m_pred - qy_m_rec_tgt).pow(2).mean()
                    ) / 4.0

                    loss = loss + float(cfg.w_fourier_recon) * loss_fourier_recon
            return loss

        # ------------------------------------------------------------------
        # Fallback mode: 2 cell-centered flux channels
        # ------------------------------------------------------------------
        if C >= 2:
            qx_cc = flux_phys[:, 0]   # (B,T,H,W)
            qy_cc = flux_phys[:, 1]

            if cfg.w_bc > 0:
                loss = loss + float(cfg.w_bc) * _boundary_loss_cell_center(qx_cc, qy_cc)

            if T_steps >= 2:
                # Compare predicted q_cc[:,1:] to solver-consistent target from T[:, :-1]
                qx_p_tgt, qx_m_tgt, qy_p_tgt, qy_m_tgt = _solver_face_flux_targets_from_T(
                    T_prev=T[:, :-1],
                    k_cc=k_cc,
                    dx=cfg.dx,
                )
                qx_cc_tgt = 0.5 * (qx_p_tgt + qx_m_tgt)
                qy_cc_tgt = 0.5 * (qy_p_tgt + qy_m_tgt)

                qx_cc_pred = qx_cc[:, 1:, 1:-1, 1:-1]
                qy_cc_pred = qy_cc[:, 1:, 1:-1, 1:-1]

                if cfg.w_fourier > 0:
                    loss_fourier = (
                        (qx_cc_pred - qx_cc_tgt).pow(2).mean()
                        + (qy_cc_pred - qy_cc_tgt).pow(2).mean()
                    ) / 2.0
                    loss = loss + float(cfg.w_fourier) * loss_fourier

                if cfg.w_pde > 0 and int(cfg.save_every) == 1:
                    qx_p_hat, qx_m_hat, qy_p_hat, qy_m_hat = _faces_from_cell_center(
                        qx_cc[:, 1:], qy_cc[:, 1:]
                    )  # (B,T-1,H-2,W-2)

                    div_q = _div_from_faces(qx_p_hat, qx_m_hat, qy_p_hat, qy_m_hat, dx=cfg.dx)
                    rhs = div_q + source[:, 1:, 1:-1, 1:-1]
                    dTdt = (T[:, 1:] - T[:, :-1]) / float(cfg.dt_saved)

                    loss_pde = (dTdt[:, :, 1:-1, 1:-1] - rhs).pow(2).mean()
                    loss = loss + float(cfg.w_pde) * loss_pde

            return loss

        raise ValueError(
            f"Need at least 2 output channels for flux, got C={C}. "
            f"Expected 4 face channels or 2 cell-centered channels."
        )

    return physics_loss_fn