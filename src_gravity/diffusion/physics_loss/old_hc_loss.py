# src/diffusion/physics_loss/hc_loss.py
import torch
from torch.amp import autocast
import torch.nn.functional as F

def compute_div_q(q, dx=1.0):
    """
    Compute divergence of heat flux ∇·q for a tensor with shape [B, T, 2, H, W]

    Parameters
    ----------
    q : torch.Tensor
        Heat flux tensor [B, T, 2, H, W] where
        q[:, :, 0] = qx
        q[:, :, 1] = qy
    dx : float
        Grid spacing

    Returns
    -------
    div_q : torch.Tensor
        Divergence tensor [B, T, H, W]
    """

    qx = q[:, :, 0]
    qy = q[:, :, 1]

    div_q = torch.zeros_like(qx)

    # central differences
    div_q[..., 1:-1, 1:-1] = (
        (qx[..., 1:-1, 2:] - qx[..., 1:-1, :-2]) +
        (qy[..., 2:, 1:-1] - qy[..., :-2, 1:-1])
    ) / (2.0 * dx)

    # Neumann BCs
    div_q[..., 0, :]  = div_q[..., 1, :]
    div_q[..., -1, :] = div_q[..., -2, :]
    div_q[..., :, 0]  = div_q[..., :, 1]
    div_q[..., :, -1] = div_q[..., :, -2]

    return div_q

    return div_q
def calc_T_loss(T, S, q, dt, rho_c=1.0):
    """
    Explicit temperature update for batched tensors.

    Parameters
    ----------
    T : torch.Tensor [B,T,H,W]
    S : torch.Tensor [B,T,H,W]
    q : torch.Tensor [B,T,2,H,W]
    """

    div_q = compute_div_q(q)

    return T + dt * (S - div_q) / rho_c
    
def calc_sum_T_loss(T, S, q, dt, rho_c=1.0):
    """
    Explicit temperature update for batched tensors.

    Parameters
    ----------
    T : torch.Tensor [B,T,H,W]
    S : torch.Tensor [B,T,H,W]
    q : torch.Tensor [B,T,2,H,W]
    """

    div_q = compute_div_q(q)
    T = torch.sum((T + dt * (S - div_q) / rho_c),dim=1)
    
    return 

def heat_pde_loss(T, q, S, dx=1.0, dt=1.0, rho_c=1.0):
    """
    Local heat equation residual loss

    T : [B,1,T,H,W] temperature
    q : [B,2,T,H,W] flux (qx,qy)
    S : [B,1,H,W]   heat source
    """

    B, _, Nt, H, W = T.shape

    # remove channel dim
    T = T.squeeze(1)         # [B,T,H,W]
    S = S.squeeze(1)         # [B,H,W]

    # split flux
    qx = q[:,0]              # [B,T,H,W]
    qy = q[:,1]              # [B,T,H,W]

    # divergence of q
    div_q = torch.zeros_like(qx)

    div_q[:,:,:,1:-1] += (qx[:,:,:,2:] - qx[:,:,:,:-2])/(2*dx)
    div_q[:,:,1:-1,:] += (qy[:,:,2:,:] - qy[:,:,:-2,:])/(2*dx)

    # expand source across time
    S = S.unsqueeze(1).repeat(1, Nt, 1, 1)  # [B,T,H,W]

    # physics RHS
    rhs = (-div_q + S) / rho_c

    # predicted update
    T_next_pred = T[:, :-1] + dt * rhs[:, :-1]

    # actual next temperature
    T_next_true = T[:, 1:]

    residual = T_next_true - T_next_pred

    return torch.mean(residual**2)

def energy_conservation_loss(T, q, S, dx=1.0, dt=1.0, rho_c=1.0):
    """
    Energy conservation loss.

    T : [B,1,T,H,W] temperature
    q : [B,2,T,H,W] heat flux (qx,qy)
    S : [B,1,H,W]   heat source
    """

    B, _, Nt, H, W = T.shape

    # -----------------------------
    # temperature energy
    # -----------------------------
    T = T.squeeze(1)                # [B,T,H,W]

    energy = rho_c * T.sum(dim=(-1, -2)) * dx * dx   # [B,T]

    # dE/dt
    dE_dt = (energy[:, 1:] - energy[:, :-1]) / dt    # [B,T-1]

    # -----------------------------
    # source term
    # -----------------------------
    S = S.squeeze(1)                # [B,H,W]

    source_energy = S.sum(dim=(-1, -2)) * dx * dx    # [B]

    # broadcast to time
    source_energy = source_energy.unsqueeze(1).repeat(1, Nt-1)  # [B,T-1]

    # -----------------------------
    # boundary flux
    # -----------------------------
    qx = q[:, 0]                    # [B,T,H,W]
    qy = q[:, 1]                    # [B,T,H,W]

    top = qy[:, :, 0, :].sum(-1) * dx
    bottom = -qy[:, :, -1, :].sum(-1) * dx

    left = qx[:, :, :, 0].sum(-1) * dx
    right = -qx[:, :, :, -1].sum(-1) * dx

    boundary_flux = top + bottom + left + right     # [B,T]

    boundary_flux = boundary_flux[:, :-1]           # [B,T-1]

    # -----------------------------
    # residual
    # -----------------------------
    residual = dE_dt - (source_energy - boundary_flux)

    return torch.mean(residual ** 2)
def ddx(f, dx=1.0):
    # f: (B, C, H, W)
    return (F.pad(f, (0, 0, 0, 0))[..., :, 2:] - 
            F.pad(f, (0, 0, 0, 0))[..., :, :-2]) / (2 * dx)

def ddy(f, dy=1.0):
    return (F.pad(f, (0, 0, 0, 0))[..., 2:, :] - 
            F.pad(f, (0, 0, 0, 0))[..., :-2, :]) / (2 * dy)

def central_diff_x(f, dx=1.0):
    return (f[..., 2:] - f[..., :-2]) / (2 * dx)

def central_diff_y(f, dy=1.0):
    return (f[..., 2:, :] - f[..., :-2, :]) / (2 * dy)

def divergence_loss(q, source, dx=1.0, dy=1.0):
    qx, qy = q[:, 0:1], q[:, 1:2]

    div_q = (
        central_diff_x(qx, dx)[..., 1:-1, :] +
        central_diff_y(qy, dy)[..., :, 1:-1]
    )
    src = source[..., 1:-1, 1:-1]
    #print("div_q mean:", div_q.mean().item())
    #print("div_q std:", div_q.std().item())
    #print("src mean:", src.mean().item())
    #print("src std:", src.std().item())
    #print("residual std:", (div_q - src).std().item())
    return torch.mean((div_q - src) ** 2)

def curl_loss(q, dx=1.0, dy=1.0):
    qx, qy = q[:, 0:1], q[:, 1:2]

    curl = (
        central_diff_x(qy, dx)[..., 1:-1, :] -
        central_diff_y(qx, dy)[..., :, 1:-1]
    )

    return torch.mean(curl ** 2)

def interface_loss(q, k, threshold=0.1):
    # detect interfaces
    grad_kx = torch.abs(central_diff_x(k))
    grad_ky = torch.abs(central_diff_y(k))

    interface_mask = (
        grad_kx[..., 1:-1, :] + grad_ky[..., :, 1:-1]
    ) > threshold

    qx_jump = central_diff_x(q[:, 0:1])[..., 1:-1, :]
    qy_jump = central_diff_y(q[:, 1:2])[..., :, 1:-1]

    jump = qx_jump ** 2 + qy_jump ** 2

    return torch.mean(jump * interface_mask.float())

def source_alignment_loss(q, source, dx=1.0, dy=1.0):
    grad_sx = central_diff_x(source, dx)[..., 1:-1, :]
    grad_sy = central_diff_y(source, dy)[..., :, 1:-1]

    qx = q[:, 0:1][..., 1:-1, 1:-1]
    qy = q[:, 1:2][..., 1:-1, 1:-1]

    cross = qx * grad_sy - qy * grad_sx
    return torch.mean(cross ** 2)

def flux_magnitude_loss(q):
    return torch.mean(q ** 2)

def calc_t_loss(q,source,T):
    next_t = calc_T_loss(T, source, q, dt, rho_c=1.0)

    return F.mse_loss(T,next_t)
def calc_total_t_loss(q,source,T):
    next_T = calc_T_loss(T)
    T = torch.sum(T,dim=1)
    return loss
def physics_loss(q, k, source,
                 T=None,
                 next_T=None,
                 w_div=1.0,
                 w_curl=0.1,
                 w_energy=0.1,
                 w_interface=0.01,
                 w_align=0.01):

    loss = 0.0
    #print(w_div * divergence_loss(q, source))
    #print(w_curl * curl_loss(q))
    loss += w_div * divergence_loss(q, source)
    loss += w_curl * curl_loss(q)
    #loss += calc_t_loss(q, source, T, next_T)
    loss += heat_pde_loss(T,q,source)
    if w_interface > 0:
        loss += w_interface * interface_loss(q, k)

    if w_align > 0:
        loss += w_align * source_alignment_loss(q, source)

    #loss += w_mag * flux_magnitude_loss(q)

    return loss
# -------------------------
# Helpers
# -------------------------
def _soft_clip(x: torch.Tensor, clip: float) -> torch.Tensor:
    c = float(clip)
    return c * torch.tanh(x / c)


def _inverse_flux_transform(
    flux_trans: torch.Tensor,
    *,
    mode: str,
    scale: float,
    eps: float,
) -> torch.Tensor:
    m = str(mode).lower()
    denom = float(scale) + float(eps)
    if m in {"linear", "std"}:
        return flux_trans * denom
    elif m == "asinh":
        return torch.sinh(flux_trans) * denom
    else:
        raise ValueError(f"Unknown flux_transform_mode: {mode} (use 'asinh'|'linear'|'std')")


def _bc_loss_outer(flux_cc: torch.Tensor, band: int = 1) -> torch.Tensor:
    """
    Penalize normal component of *cell-centered* flux on outer boundary.
    flux_cc: (B,2,T,H,W)
    """
    f = flux_cc.float()
    qx, qy = f[:, 0], f[:, 1]  # (B,T,H,W)
    b = max(1, int(band))
    top = (qy[:, :, :b, :] ** 2).mean()
    bottom = (qy[:, :, -b:, :] ** 2).mean()
    left = (qx[:, :, :, :b] ** 2).mean()
    right = (qx[:, :, :, -b:] ** 2).mean()
    return top + bottom + left + right


def _dTdt_forward(T: torch.Tensor, dt: float) -> torch.Tensor:
    """
    Forward time derivative:
      dTdt[t] = (T[t+1]-T[t]) / dt
    T: (B,T,H,W)
    returns: (B,T-1,H,W)
    """
    return (T[:, 1:] - T[:, :-1]) / float(dt)


def _masked_mse(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    x, mask same shape. mask in {0,1} (or weights).
    """
    num = (x.pow(2) * mask).sum()
    den = mask.sum().clamp_min(1.0)
    return num / den


def _smooth_loss(flux_cc: torch.Tensor) -> torch.Tensor:
    f = flux_cc.float()
    dW = f[..., 1:] - f[..., :-1]
    dH = f[..., 1:, :] - f[..., :-1, :]
    return (dW.pow(2).mean() + dH.pow(2).mean())


def _harmonic_mean(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    # a,b same shape
    return (2.0 * a * b) / (a + b + eps)


def _solver_fourier_targets_from_T(
    T: torch.Tensor,          # (B,T,H,W)
    k_cc: torch.Tensor,       # (B,H,W)   (cell-centered k, physical units)
    dx: float,
    eps: float = 1e-12,
):
    """
    Build solver-consistent *cell-centered* flux targets from T and k,
    matching your solver's:
        qx_p = -kxp*(T(i,j+1)-T(i,j))/dx
        qx_m = -kxm*(T(i,j)-T(i,j-1))/dx
        qx_cc = 0.5*(qx_p + qx_m)
    Same for y.

    Returns:
      qx_cc_tgt, qy_cc_tgt: (B,T,H-2,W-2) on interior
      qx_p, qx_m, qy_p, qy_m: (B,T,H-2,W-2) interior faces adjacent to each cell
    """
    B, TT, H, W = T.shape
    dx = float(dx)

    # Interior indices (match solver Iy=slice(1,-1), Ix=slice(1,-1))
    # We'll compute everything on (H-2,W-2) representing cell centers i=1..H-2, j=1..W-2
    Tc  = T[:, :, 1:-1, 1:-1]
    Txp = T[:, :, 1:-1, 2:]
    Txm = T[:, :, 1:-1, :-2]
    Typ = T[:, :, 2:, 1:-1]
    Tym = T[:, :, :-2, 1:-1]

    kc  = k_cc[:, 1:-1, 1:-1]
    kxp = k_cc[:, 1:-1, 2:]
    kxm = k_cc[:, 1:-1, :-2]
    kyp = k_cc[:, 2:, 1:-1]
    kym = k_cc[:, :-2, 1:-1]

    kx_p = _harmonic_mean(kc, kxp, eps=eps)  # (B,H-2,W-2)
    kx_m = _harmonic_mean(kc, kxm, eps=eps)
    ky_p = _harmonic_mean(kc, kyp, eps=eps)
    ky_m = _harmonic_mean(kc, kym, eps=eps)

    # Expand k over time
    kx_p_t = kx_p[:, None].expand(B, TT, H - 2, W - 2)
    kx_m_t = kx_m[:, None].expand(B, TT, H - 2, W - 2)
    ky_p_t = ky_p[:, None].expand(B, TT, H - 2, W - 2)
    ky_m_t = ky_m[:, None].expand(B, TT, H - 2, W - 2)

    qx_p = -kx_p_t * (Txp - Tc) / dx
    qx_m = -kx_m_t * (Tc - Txm) / dx
    qy_p = -ky_p_t * (Typ - Tc) / dx
    qy_m = -ky_m_t * (Tc - Tym) / dx

    qx_cc_tgt = 0.5 * (qx_p + qx_m)
    qy_cc_tgt = 0.5 * (qy_p + qy_m)

    return qx_cc_tgt, qy_cc_tgt, qx_p, qx_m, qy_p, qy_m


def _faces_from_cellcenter_q(
    qx_cc: torch.Tensor,  # (B,T,H,W)
    qy_cc: torch.Tensor,  # (B,T,H,W)
):
    """
    Approximate face fluxes from cell-centered flux by neighbor averaging.
    This is the only consistent option without predicting faces.

    Returns faces on interior cells (H-2,W-2):
      qx_p_hat, qx_m_hat, qy_p_hat, qy_m_hat : (B,T,H-2,W-2)

    Interpretation:
      - qx_p_hat corresponds to face between (i,j) and (i,j+1), approximated by avg of cell centers j and j+1.
      - qx_m_hat corresponds to face between (i,j-1) and (i,j), avg of j and j-1.
    """
    # Slice interior cell centers
    qx_c = qx_cc[:, :, 1:-1, 1:-1]
    qy_c = qy_cc[:, :, 1:-1, 1:-1]

    # Neighbor cell centers in +x and -x directions (still aligned to interior cell indices)
    qx_r = qx_cc[:, :, 1:-1, 2:]     # cell (i,j+1)
    qx_l = qx_cc[:, :, 1:-1, :-2]    # cell (i,j-1)

    qy_u = qy_cc[:, :, 2:, 1:-1]     # cell (i+1,j)
    qy_d = qy_cc[:, :, :-2, 1:-1]    # cell (i-1,j)

    qx_p_hat = 0.5 * (qx_c + qx_r)
    qx_m_hat = 0.5 * (qx_l + qx_c)
    qy_p_hat = 0.5 * (qy_c + qy_u)
    qy_m_hat = 0.5 * (qy_d + qy_c)

    return qx_p_hat, qx_m_hat, qy_p_hat, qy_m_hat


def _div_from_faces(
    qx_p: torch.Tensor,  # (B,T,H-2,W-2)
    qx_m: torch.Tensor,  # (B,T,H-2,W-2)
    qy_p: torch.Tensor,  # (B,T,H-2,W-2)
    qy_m: torch.Tensor,  # (B,T,H-2,W-2)
    dx: float,
):
    """
    Match solver's divergence:
      div_q = -(qx_p - qx_m + qy_p - qy_m) / dx
    Returns (B,T,H-2,W-2)
    """
    dx = float(dx)
    return -(qx_p - qx_m + qy_p - qy_m) / dx


# ------------------------
# Main factory (solver-consistent PINN-style loss)
# ------------------------
def hc_physics_loss(
    decoder,
    flux_scale: float,
    *,
    flux_transform_mode: str = "std",
    flux_scaler_eps: float = 1e-12,
    dx: float = 1.0,
    dt_saved: float = 1.0,
    clip: float | None = None,
    # weights
    w_bc: float = 1.0,
    w_pde: float = 0.1,
    w_fourier: float = 0.1,
    w_smooth: float = 0.0,
    band: int = 1,
    decode_fp32: bool = True,
    latent_clip: float | None = 3.0,
    latent_soft_clip: bool = True,
    debug_nan: bool = True,
    # normalization constants (keep consistent with your dataloader)
    K_MIN: float = 5.0,
    K_MAX: float = 30.0,
    SOURCE_POWER_MAX: float = 500.0,
):
    """
    Returns physics_loss_fn(x0_hat_latent, cond) -> scalar.

    cond must include:
      - k:      (B,1,H,W) normalized 0..1
      - bmask:  (B,1,H,W) boundary=1 interior=0
      - source: (B,1,T,H,W) normalized 0..1 (by SOURCE_POWER_MAX)
      - T_gt:   (B,1,T,H,W) temperature in solver units (NOT normalized)
    """
    mode = str(flux_transform_mode).lower()
    scale = float(flux_scale)
    eps = float(flux_scaler_eps)

    dt_saved = float(dt_saved)
    dx = float(dx)

    def physics_loss_fn(x0_hat_latent: torch.Tensor, cond: dict, aux: dict | None = None) -> torch.Tensor:
        # ---- latent clip for decoder stability ----
        if latent_clip is not None:
            if latent_soft_clip:
                x0_hat_latent = _soft_clip(x0_hat_latent, float(latent_clip))
            else:
                x0_hat_latent = x0_hat_latent.clamp(-float(latent_clip), float(latent_clip))

        # ---- decode flux (transformed space) ----
        dev_type = "cuda" if x0_hat_latent.is_cuda else "cpu"
        if decode_fp32:
            with autocast(device_type=dev_type, enabled=False):
                flux_trans = decoder(x0_hat_latent.float())
        else:
            with autocast(device_type=dev_type, enabled=(dev_type == "cuda")):
                flux_trans = decoder(x0_hat_latent)

        flux_trans = flux_trans[:, :2].float()  # (B,2,T,H,W)

        # ---- invert transform -> physical cell-centered flux ----
        flux_cc = _inverse_flux_transform(flux_trans, mode=mode, scale=scale, eps=eps).float()  # (B,2,T,H,W)
        if clip is not None:
            flux_cc = flux_cc.clamp(-float(clip), float(clip))

        # ---- unpack cond ----
        bmask = cond["bmask"].float()  # (B,1,H,W)
        interior_hw = (1.0 - bmask).clamp(0.0, 1.0)  # (B,1,H,W)

        T_gt = cond["T_gt"].float()[:, 0]  # (B,T,H,W)

        source = (cond["source"].float() * float(SOURCE_POWER_MAX))[:, 0]  # (B,T,H,W)

        k_norm = cond["k"].float()[:, 0]  # (B,H,W) normalized
        k_cc = float(K_MIN) + k_norm * (float(K_MAX) - float(K_MIN))  # (B,H,W) physical

        # ---- predicted cell-centered components ----
        qx_cc = flux_cc[:, 0]  # (B,T,H,W)
        qy_cc = flux_cc[:, 1]  # (B,T,H,W)

        # ---- interior mask (H-2,W-2) expanded over time ----
        m_hw = interior_hw[:, :, 1:-1, 1:-1]  # (B,1,H-2,W-2)
        m_hw_t = m_hw[:, 0][:, None]  # (B,1,H-2,W-2) -> will expand

        # =====================================================================
        # Fourier residual (SOLVER-CONSISTENT)
        #   Compare predicted q_cc to target q_cc(T_gt,k) defined by solver discretization.
        # =====================================================================
        qx_tgt, qy_tgt, _, _, _, _ = _solver_fourier_targets_from_T(T_gt, k_cc, dx=dx, eps=1e-12)  # (B,T,H-2,W-2)

        qx_i = qx_cc[:, :, 1:-1, 1:-1]
        qy_i = qy_cc[:, :, 1:-1, 1:-1]

        r_fx = qx_i - qx_tgt
        r_fy = qy_i - qy_tgt
        r_f2 = r_fx.pow(2) + r_fy.pow(2)

        m_f = m_hw_t.expand_as(r_f2)
        L_fourier = (r_f2 * m_f).sum() / m_f.sum().clamp_min(1.0) if w_fourier > 0 else (r_f2.sum() * 0.0)

        # =====================================================================
        # PDE residual (SOLVER-CONSISTENT FORM)
        #   Solver update uses div from faces: div_q = -(qx_p-qx_m+qy_p-qy_m)/dx
        #   We reconstruct faces from predicted cell-centered q via neighbor averaging.
        #   Then enforce: dTdt - (div_q + source) = 0  (matches solver: T_{n+1}=T_n+dt*(div_q+source))
        # =====================================================================
        dTdt = _dTdt_forward(T_gt, dt_saved)  # (B,T-1,H,W)
        dTdt_i = dTdt[:, :, 1:-1, 1:-1]       # (B,T-1,H-2,W-2)

        qx_p_hat, qx_m_hat, qy_p_hat, qy_m_hat = _faces_from_cellcenter_q(qx_cc, qy_cc)  # (B,T,H-2,W-2)
        div_hat = _div_from_faces(qx_p_hat, qx_m_hat, qy_p_hat, qy_m_hat, dx=dx)         # (B,T,H-2,W-2)
        div_hat_i = div_hat[:, :-1]  # align to T-1

        src_i = source[:, :-1, 1:-1, 1:-1]  # (B,T-1,H-2,W-2)

        m_pde = m_hw_t.expand_as(dTdt_i)
        r_pde = dTdt_i - (div_hat_i + src_i)
        L_pde = _masked_mse(r_pde, m_pde) if w_pde > 0 else (r_pde.sum() * 0.0)

        # =====================================================================
        # BC + smooth
        # =====================================================================
        L = flux_cc.sum() * 0.0
        if w_bc > 0:
            L = L + float(w_bc) * _bc_loss_outer(flux_cc, band=band)
        if w_pde > 0:
            L = L + float(w_pde) * L_pde
        if w_fourier > 0:
            L = L + float(w_fourier) * L_fourier
        if w_smooth > 0:
            L = L + float(w_smooth) * _smooth_loss(flux_cc)

        if debug_nan and (not torch.isfinite(L)):
            raise RuntimeError(
                f"NaN/Inf physics loss. "
                f"bc={float(_bc_loss_outer(flux_cc, band=band).detach()):.3e} "
                f"pde={float(L_pde.detach()):.3e} "
                f"fourier={float(L_fourier.detach()):.3e} "
                f"flux_trans finite={torch.isfinite(flux_trans).all().item()}"
            )

        return L

    return physics_loss_fn

def fourier_loss(q_hat:torch.Tensor, params):
    grad = torch.grad(params)
    q_x = torch.square(q_hat)
    q_x = torch.square(q_hat)
    loss = torch.square(torch.square())
    return loss


import torch
import torch.nn.functional as F
def _inverse_flux_transform(flux_trans, *, mode, scale, eps):
    mode = str(mode).lower()
    denom = float(scale) + float(eps)
    if mode in {"linear", "std"}:
        return flux_trans * denom
    elif mode == "asinh":
        return torch.sinh(flux_trans) * denom
    else:
        raise ValueError(mode)

def hc_physics_loss_faces(
    flux_scale: float,
    *,
    flux_transform_mode: str = "asinh",
    flux_scaler_eps: float = 1e-12,
    dx: float = 1.0,
    dt_saved: float = 1.0,
    w_pde: float = 1.0,
    w_bc: float = 1e-2,
    save_every: int = 1,
):
    """
    Expects:
      flux_pred_trans: (B,4,T,H,W)  -> [qx_p, qx_m, qy_p, qy_m] in transformed space
      cond["orig_k"]:   (B,1,H,W)
      cond["maps"][:, -1]: blob_norm  (B,H,W)
      cond["orig_spower"]: (B,1)
      raw_T: (B,1,T,H,W)
    """

    def loss_fn(flux_pred_trans: torch.Tensor, cond: dict, raw_T: torch.Tensor) -> torch.Tensor:
        flux_faces = _inverse_flux_transform(
            flux_pred_trans[:, :4].float(),
            mode=flux_transform_mode,
            scale=flux_scale,
            eps=flux_scaler_eps,
        )  # (B,4,T,H,W)

        qx_p = flux_faces[:, 0]   # (B,T,H,W)
        qx_m = flux_faces[:, 1]
        qy_p = flux_faces[:, 2]
        qy_m = flux_faces[:, 3]

        T = raw_T[:, 0].float()   # (B,T,H,W)

        # exact source used by solver: source_power * blob_norm
        blob_norm = cond["maps"][:, -1].float()       # (B,H,W)
        spower = cond["orig_spower"][:, 0].float()    # (B,)
        source_map = spower[:, None, None] * blob_norm   # (B,H,W)

        # current generator uses constant source over time
        source = source_map[:, None].expand(-1, T.shape[1], -1, -1)  # (B,T,H,W)

        # exact solver divergence from face fluxes
        div_q = -(qx_p - qx_m + qy_p - qy_m) / float(dx)  # (B,T,H,W)

        loss = qx_p.sum() * 0.0

        # PDE term is only exact if save_every == 1
        if w_pde > 0:
            if save_every == 1:
                # q[t] advances T[t-1] -> T[t], so align with T differences
                dT = (T[:, 1:] - T[:, :-1]) / float(dt_saved)       # (B,T-1,H,W)
                rhs = div_q[:, 1:] + source[:, 1:]                  # (B,T-1,H,W)

                loss_pde = F.mse_loss(
                    dT[:, :, 1:-1, 1:-1],
                    rhs[:, :, 1:-1, 1:-1],
                )
                loss = loss + w_pde * loss_pde

        if w_bc > 0:
            # insulated boundaries: normal face flux should be ~0
            loss_bc = (
                qx_m[:, :, :, 0].pow(2).mean() +
                qx_p[:, :, :, -1].pow(2).mean() +
                qy_m[:, :, 0, :].pow(2).mean() +
                qy_p[:, :, -1, :].pow(2).mean()
            )
            loss = loss + w_bc * loss_bc

        return loss

    return loss_fn