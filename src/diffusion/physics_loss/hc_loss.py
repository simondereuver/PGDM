# src/diffusion/physics_loss/hc_loss.py
import torch
from torch.amp import autocast

# BC(F): boundary compliance
def _bc_loss(flux: torch.Tensor, band: int = 1) -> torch.Tensor:
    """
    flux: (B,2,T,H,W) or (B,C,T,H,W) uses channels 0,1 as (qx,qy)
    Computes in fp32.
    """
    f = flux.float()
    qx, qy = f[:, 0], f[:, 1]  # (B,T,H,W)
    b = max(1, int(band))
    return (
        (qy[:, :, :b, :] ** 2).mean() + (qy[:, :, -b:, :] ** 2).mean() +
        (qx[:, :, :, :b] ** 2).mean() + (qx[:, :, :, -b:] ** 2).mean()
    )

# Divergence/Continuity: || div(q) ||^2 (P1)
def _div_loss(flux: torch.Tensor, dx: float, mask: torch.Tensor | None = None) -> torch.Tensor:
    """
    Centered-diff divergence on interior; computes in fp32.
    mask: (B,T,H,W) optional; applied on interior.
    """
    f = flux.float()
    qx, qy = f[:, 0], f[:, 1]  # (B,T,H,W)

    dqx_dx = (qx[:, :, 1:-1, 2:] - qx[:, :, 1:-1, :-2]) / (2.0 * dx)
    dqy_dy = (qy[:, :, 2:, 1:-1] - qy[:, :, :-2, 1:-1]) / (2.0 * dx)
    div = dqx_dx + dqy_dy  # (B,T,H-2,W-2)

    if mask is not None:
        m = mask.float()[:, :, 1:-1, 1:-1]
        return ((div * m) ** 2).mean()
    return (div ** 2).mean()


# Spec(F): FFT-based high-frequency penalty
def _spec_loss_fft(
    flux: torch.Tensor,
    *,
    hf_power: float = 2.0,
    hf_frac: float = 0.35,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    A practical Spec(F) penalty:
      - FFT over spatial dims (H,W)
      - Penalize high-frequency energy relative to total energy

    hf_frac: fraction of max radial frequency above which we count as "high".
             0.35..0.5 is a reasonable starting range.
    hf_power: exponent on radial weighting (>=1). Larger -> stronger penalty on very high freq.
    """
    f = flux.float()  # (B,2,T,H,W)
    B, C, T, H, W = f.shape

    # FFT over spatial dims
    Fk = torch.fft.rfft2(f, dim=(-2, -1), norm="ortho")  # (B,2,T,H,W//2+1) complex
    P = (Fk.real**2 + Fk.imag**2)  # power spectrum, same shape, fp32

    # Build radial frequency grid for rfft2 output
    fy = torch.fft.fftfreq(H, d=1.0, device=f.device, dtype=torch.float32)  # (H,)
    fx = torch.fft.rfftfreq(W, d=1.0, device=f.device, dtype=torch.float32)  # (W//2+1,)
    # radius in frequency space
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)  # (H, W//2+1)

    rmax = r.max().clamp_min(eps)
    r_norm = r / rmax  # 0..1
    hf_mask = (r_norm >= float(hf_frac)).to(P.dtype)  # (H, W//2+1)

    # Optional radial weighting to push down very high freq more
    w = (r_norm ** float(hf_power)) * hf_mask  # (H, W//2+1)

    # Broadcast to (B,2,T,H,W//2+1)
    w = w[None, None, None, :, :]

    hf_energy = (P * w).sum(dim=(-2, -1))          # (B,2,T)
    total_energy = P.sum(dim=(-2, -1)).clamp_min(eps)  # (B,2,T)

    ratio = hf_energy / total_energy  # (B,2,T)
    return ratio.mean()


# (Optional) Smoothness proxy (cheap Spec)
def _smooth_loss(flux: torch.Tensor) -> torch.Tensor:
    """
    Cheap spatial gradient penalty (Spec proxy). Computes in fp32.
    """
    f = flux.float()
    dW = f[..., 1:] - f[..., :-1]     # along W
    dH = f[..., 1:, :] - f[..., :-1, :]  # along H
    return (dW.pow(2).mean() + dH.pow(2).mean())

# Curl(q/k) integrability (optional, not in paper, dont use for now)
# def _curl_q_over_k_loss_fp32(flux: torch.Tensor, k: torch.Tensor, dx: float, eps: float = 1e-12) -> torch.Tensor:
#     f = flux.float()
#     qx, qy = f[:, 0], f[:, 1]  # (B,T,H,W)
#     invk = 1.0 / (k.float() + eps)      # (B,H,W)
#     vx = qx * invk[:, None]             # (B,T,H,W)
#     vy = qy * invk[:, None]
#     dvy_dx = (vy[:, :, 1:-1, 2:]   - vy[:, :, 1:-1, :-2]) / (2.0 * dx)
#     dvx_dy = (vx[:, :, 2:,   1:-1] - vx[:, :, :-2,  1:-1]) / (2.0 * dx)
#     curl = dvy_dx - dvx_dy
#     return (curl ** 2).mean()

def hc_physics_loss(
    decoder,
    flux_scale: float,
    *,
    dx: float = 1.0,
    k_min: float = 5.0,
    k_max: float = 50.0,
    clip: float | None = None,
    w_bc: float = 1.0,
    w_div: float = 0.1,
    # w_curl: float = 0.1,  # (optional, not in paper)
    w_spec: float = 0.0,     # FFT Spec(F) (paper-aligned)
    w_smooth: float = 0.0,   # optional cheap proxy
    band: int = 1,
    # Spec settings
    spec_hf_frac: float = 0.35,
    spec_hf_power: float = 2.0,
):
    """
    Paper-aligned penalties for P1 (heat flux):
      - BC(F): boundary normal flux ~ 0
      - Divergence/Continuity: ||div(q)||^2
      - Spec(F): spectral high-frequency penalty (FFT-based)

    Notes:
      - Decoder runs under autocast to save memory.
      - Loss terms are computed in fp32 to keep them stable.
      - Curl(q/k) is left commented out (not listed in paper).
    """
    def physics_loss_fn(x0_hat_latent, cond: dict):
        # Decode with autocast for speed/memory
        with autocast(device_type="cuda"):
            flux_norm = decoder(x0_hat_latent)  # (B,2,T,H,W) normalized

        flux = flux_norm[:, :2] * float(flux_scale)
        if clip is not None:
            flux = flux.clamp(-float(clip), float(clip))

        # cond["maps"]: (B,3,T,H,W)
        maps = cond["maps"]
        # k normalized 0..1 repeated over time; take t=0 -> (B,H,W)
        k_map_norm = maps[:, 0, 0]  # (B,H,W)
        k = k_map_norm * (float(k_max) - float(k_min)) + float(k_min)

        # boundary mask (B,T,H,W)
        bmask = maps[:, 2] if maps.shape[1] > 2 else None

        # Accumulate losses as a tensor on correct device/dtype
        L = flux.sum() * 0.0

        if w_bc > 0:
            L = L + w_bc * _bc_loss(flux, band=band)
        if w_div > 0:
            L = L + w_div * _div_loss(flux, dx=dx, mask=bmask)

        # Optional curl integrability (not in paper)
        # if w_curl > 0:
        #     L = L + w_curl * _curl_q_over_k_loss_fp32(flux, k=k, dx=dx)

        # Spec(F) from paper: FFT-based high-frequency energy ratio
        if w_spec > 0:
            L = L + w_spec * _spec_loss_fft(
                flux,
                hf_frac=spec_hf_frac,
                hf_power=spec_hf_power,
            )

        # Optional cheaper proxy (can be used instead of or in addition to FFT Spec)
        if w_smooth > 0:
            L = L + w_smooth * _smooth_loss(flux)

        return L

    return physics_loss_fn
