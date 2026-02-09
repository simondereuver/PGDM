# src/diffusion/physics_loss/hc_loss.py
import torch
from torch.amp import autocast


# -------------------------
# BC(F): boundary compliance
# -------------------------
def _bc_loss(flux: torch.Tensor, band: int = 1) -> torch.Tensor:
    """
    flux: (B,2,T,H,W) or (B,C,T,H,W), uses channels 0,1 as (qx,qy)
    Computes in fp32.
    """
    f = flux.float()
    qx, qy = f[:, 0], f[:, 1]  # (B,T,H,W)
    b = max(1, int(band))
    return (
        (qy[:, :, :b, :] ** 2).mean() + (qy[:, :, -b:, :] ** 2).mean() +
        (qx[:, :, :, :b] ** 2).mean() + (qx[:, :, :, -b:] ** 2).mean()
    )


# -------------------------------
# P1: Divergence/Continuity loss
# -------------------------------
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


# -------------------------
# Spec(F): stable FFT loss
# -------------------------
def _spec_loss_fft(
    flux: torch.Tensor,
    *,
    hf_power: float = 2.0,
    hf_frac: float = 0.35,
    eps: float = 1e-12,
    use_ratio: bool = False,   # keep False for stability
) -> torch.Tensor:
    """
    Stable Spec(F) penalty:
      - FFT over spatial dims (H,W)
      - Penalize weighted high-frequency energy.

    If use_ratio=True, returns hf_energy / total_energy (more sensitive, can be unstable early).
    """
    f = flux.float()  # (B,2,T,H,W)
    _, _, _, H, W = f.shape

    # FFT over spatial dims
    Fk = torch.fft.rfft2(f, dim=(-2, -1), norm="ortho")  # complex
    P = (Fk.real**2 + Fk.imag**2)                        # power spectrum fp32

    # Radial frequency grid for rfft2 output
    fy = torch.fft.fftfreq(H, d=1.0, device=f.device, dtype=torch.float32)   # (H,)
    fx = torch.fft.rfftfreq(W, d=1.0, device=f.device, dtype=torch.float32)  # (W//2+1,)
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)                       # (H, W//2+1)

    rmax = r.max().clamp_min(eps)
    r_norm = r / rmax
    hf_mask = (r_norm >= float(hf_frac)).to(P.dtype)
    w = (r_norm ** float(hf_power)) * hf_mask
    w = w[None, None, None, :, :]  # broadcast to (B,2,T,H,W//2+1)

    hf_energy = (P * w).mean()  # scalar

    if not use_ratio:
        return hf_energy

    total_energy = P.mean().clamp_min(eps)
    return hf_energy / total_energy


# -----------------------------
# Optional smoothness proxy loss
# -----------------------------
def _smooth_loss(flux: torch.Tensor) -> torch.Tensor:
    f = flux.float()
    dW = f[..., 1:] - f[..., :-1]
    dH = f[..., 1:, :] - f[..., :-1, :]
    return (dW.pow(2).mean() + dH.pow(2).mean())


# ------------------------
# Main factory (call this)
# ------------------------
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
    w_spec: float = 0.0,
    w_smooth: float = 0.0,
    band: int = 1,
    spec_hf_frac: float = 0.35,
    spec_hf_power: float = 2.0,
    spec_use_ratio: bool = False,     # keep False early
    decode_fp32: bool = True,         # IMPORTANT for stability
    latent_clip: float | None = 3.0,  # keep latent within VAE support
    debug_nan: bool = True,
):
    """
    Paper-ish penalties:
      - BC(F)
      - ||div(q)||^2
      - Spec(F) via FFT (stable weighted HF energy; ratio optional)
      - optional smoothness proxy

    Key stability features:
      - decode_fp32=True runs VAE decoder in fp32 even if training is fp16
      - latent_clip clamps x0_hat_latent before decode
      - spec_use_ratio=False avoids unstable hf/total ratios early
    """

    def physics_loss_fn(x0_hat_latent: torch.Tensor, cond: dict) -> torch.Tensor:
        # keep x0_hat inside VAE latent support
        if latent_clip is not None:
            x0_hat_latent = x0_hat_latent.clamp(-float(latent_clip), float(latent_clip))

        # decode (must allow grads to flow to x0_hat_latent!)
        if decode_fp32:
            with autocast(device_type="cuda", enabled=False):
                flux_norm = decoder(x0_hat_latent.float())
        else:
            with autocast(device_type="cuda"):
                flux_norm = decoder(x0_hat_latent)

        flux = flux_norm[:, :2] * float(flux_scale)
        if clip is not None:
            flux = flux.clamp(-float(clip), float(clip))

        maps = cond["maps"]  # (B,3,T,H,W)
        bmask = maps[:, 2] if maps.shape[1] > 2 else None  # (B,T,H,W)

        L = flux.sum() * 0.0
        if w_bc > 0:
            L = L + w_bc * _bc_loss(flux, band=band)
        if w_div > 0:
            L = L + w_div * _div_loss(flux, dx=dx, mask=bmask)
        if w_spec > 0:
            L = L + w_spec * _spec_loss_fft(
                flux, hf_frac=spec_hf_frac, hf_power=spec_hf_power, use_ratio=spec_use_ratio
            )
        if w_smooth > 0:
            L = L + w_smooth * _smooth_loss(flux)

        if debug_nan and (not torch.isfinite(L)):
            # detach only for printing to avoid autograd warnings
            Lbc = _bc_loss(flux, band=band).detach()
            Ldv = _div_loss(flux, dx=dx, mask=bmask).detach() if w_div > 0 else Lbc.new_tensor(0.0)
            Lsp = _spec_loss_fft(flux, hf_frac=spec_hf_frac, hf_power=spec_hf_power,
                                 use_ratio=spec_use_ratio).detach() if w_spec > 0 else Lbc.new_tensor(0.0)
            raise RuntimeError(
                f"NaN/Inf physics: bc={float(Lbc):.3e} div={float(Ldv):.3e} spec={float(Lsp):.3e} "
                f"flux_norm finite={torch.isfinite(flux_norm).all().item()}"
            )

        return L

    return physics_loss_fn
