# src/diffusion/physics_loss/hc_loss.py
import torch
import torch.nn.functional as F
from torch.amp import autocast


# -------------------------
# Helpers
# -------------------------
def _soft_clip(x: torch.Tensor, clip: float) -> torch.Tensor:
    # Smooth alternative to clamp; keeps gradients nicer near limits.
    c = float(clip)
    return c * torch.tanh(x / c)


# -------------------------
# BC(F): boundary compliance (outer rectangular boundary)
# -------------------------
def _bc_loss_outer(flux: torch.Tensor, band: int = 1) -> torch.Tensor:
    """
    Penalize normal component of flux on outer boundary.
    flux: (B,2,T,H,W) where channels 0,1 are (qx,qy)
    """
    f = flux.float()
    qx, qy = f[:, 0], f[:, 1]  # (B,T,H,W)
    b = max(1, int(band))

    # top/bottom => normal is ±y => penalize qy
    top    = (qy[:, :, :b, :] ** 2).mean()
    bottom = (qy[:, :, -b:, :] ** 2).mean()

    # left/right => normal is ±x => penalize qx
    left   = (qx[:, :, :, :b] ** 2).mean()
    right  = (qx[:, :, :, -b:] ** 2).mean()

    return top + bottom + left + right


# -------------------------------
# P1: Divergence/Continuity loss
# -------------------------------
def _div_loss_centered(flux: torch.Tensor, dx: float, mask: torch.Tensor | None = None) -> torch.Tensor:
    """
    Centered divergence on interior:
      div = dqx/dx + dqy/dy computed on (1:-1,1:-1)
    flux: (B,2,T,H,W)
    mask:
      - None, or
      - (B,1,H,W) or (B,H,W) or (B,T,H,W)
      Mask is applied on the SAME interior grid as div.
    """
    f = flux.float()
    qx, qy = f[:, 0], f[:, 1]  # (B,T,H,W)

    # interior divergence (B,T,H-2,W-2)
    dqx_dx = (qx[:, :, 1:-1, 2:] - qx[:, :, 1:-1, :-2]) / (2.0 * dx)
    dqy_dy = (qy[:, :, 2:, 1:-1] - qy[:, :, :-2, 1:-1]) / (2.0 * dx)
    div = dqx_dx + dqy_dy

    if mask is None:
        return (div ** 2).mean()

    m = mask.float()
    # accept (B,1,H,W)
    if m.ndim == 4 and m.shape[1] == 1:
        m = m[:, 0]  # (B,H,W)
    # accept (B,H,W)
    if m.ndim == 3:
        m = m[:, None].expand(m.shape[0], div.shape[1], m.shape[1], m.shape[2])  # (B,T,H,W)

    # now m should be (B,T,H,W)
    m = m[:, :, 1:-1, 1:-1]  # align to div grid
    return ((div * m) ** 2).mean()


# -------------------------
# Spec(F): stable FFT loss
# -------------------------
def _spec_loss_fft(
    flux: torch.Tensor,
    *,
    hf_power: float = 2.0,
    hf_frac: float = 0.35,
    eps: float = 1e-12,
    use_ratio: bool = False,
    use_log1p: bool = True,
) -> torch.Tensor:
    """
    Penalize weighted high-frequency energy of the flux.
    Returns a scalar.
    """
    f = flux.float()  # (B,2,T,H,W)
    B, C, T, H, W = f.shape

    Fk = torch.fft.rfft2(f, dim=(-2, -1), norm="ortho")
    P = (Fk.real ** 2 + Fk.imag ** 2)  # (B,2,T,H,W//2+1)

    fy = torch.fft.fftfreq(H, d=1.0, device=f.device, dtype=torch.float32)
    fx = torch.fft.rfftfreq(W, d=1.0, device=f.device, dtype=torch.float32)
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)  # (H, W//2+1)

    rmax = r.max().clamp_min(eps)
    r_norm = r / rmax

    hf_mask = (r_norm >= float(hf_frac)).to(P.dtype)
    w = (r_norm ** float(hf_power)) * hf_mask
    w = w[None, None, None, :, :]  # (1,1,1,H,W//2+1)

    # per-sample energies (B,)
    hf_energy = (P * w).mean(dim=(1, 2, 3, 4))
    if use_ratio:
        total_energy = P.mean(dim=(1, 2, 3, 4)).clamp_min(eps)
        out = hf_energy / total_energy
    else:
        out = hf_energy

    if use_log1p:
        out = torch.log1p(out)

    return out.mean()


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
    clip: float | None = None,
    # weights inside the physics term
    w_bc: float = 1.0,
    w_div: float = 0.1,
    w_spec: float = 0.0,
    w_smooth: float = 0.0,
    band: int = 1,
    spec_hf_frac: float = 0.35,
    spec_hf_power: float = 2.0,
    spec_use_ratio: bool = False,
    spec_use_log1p: bool = True,
    decode_fp32: bool = True,
    latent_clip: float | None = 3.0,
    latent_soft_clip: bool = True,   # prefer soft clip
    debug_nan: bool = True,
    # how to handle divergence masking:
    # - "none": no mask (recommended if only outer boundary exists)
    # - "invert_bmask": uses (1 - bmask) as interior mask
    div_mask_mode: str = "invert_bmask",
):
    """
    Returns physics_loss_fn(x0_hat_latent, cond) -> scalar.

    Notes:
    - Boundary compliance matches paper concept: normal flux ~ 0 on rigid boundaries. :contentReference[oaicite:4]{index=4}
    - Divergence penalty is a generic prior from the paper's guidance form, but for heat flux
      div(q) is not strictly 0 when sources/∂tT exist — keep weight small if used. :contentReference[oaicite:5]{index=5}
    """

    def physics_loss_fn(x0_hat_latent: torch.Tensor, cond: dict) -> torch.Tensor:
        # ---- keep x0_hat within VAE latent support (prevents decoder blowups -> NaNs) ----
        if latent_clip is not None:
            if latent_soft_clip:
                x0_hat_latent = _soft_clip(x0_hat_latent, float(latent_clip))
            else:
                x0_hat_latent = x0_hat_latent.clamp(-float(latent_clip), float(latent_clip))

        # ---- decode with grads (fp32 decode is a big stability win under fp16 training) ----
        dev_type = "cuda" if x0_hat_latent.is_cuda else "cpu"
        if decode_fp32:
            with autocast(device_type=dev_type, enabled=False):
                flux_norm = decoder(x0_hat_latent.float())
        else:
            with autocast(device_type=dev_type, enabled=(dev_type == "cuda")):
                flux_norm = decoder(x0_hat_latent)

        # keep only (qx,qy)
        flux = flux_norm[:, :2].float() * float(flux_scale)

        # clamp physical flux magnitude BEFORE FFT to avoid huge spectra
        if clip is not None:
            flux = flux.clamp(-float(clip), float(clip))

        # ---- build divergence mask if requested ----
        bmask = cond.get("bmask", None)  # your current: (B,1,H,W) boundary=1, interior=0
        div_mask = None
        if div_mask_mode == "invert_bmask" and bmask is not None:
            # interior=1, boundary=0
            div_mask = (1.0 - bmask.float()).clamp(0.0, 1.0)
        elif div_mask_mode == "none":
            div_mask = None

        # ---- compute losses ----
        L = flux.sum() * 0.0

        if w_bc > 0:
            L = L + w_bc * _bc_loss_outer(flux, band=band)

        if w_div > 0:
            L = L + w_div * _div_loss_centered(flux, dx=dx, mask=div_mask)

        if w_spec > 0:
            L = L + w_spec * _spec_loss_fft(
                flux,
                hf_frac=spec_hf_frac,
                hf_power=spec_hf_power,
                use_ratio=spec_use_ratio,
                use_log1p=spec_use_log1p,
            )

        if w_smooth > 0:
            L = L + w_smooth * _smooth_loss(flux)

        if debug_nan and (not torch.isfinite(L)):
            # component-wise debug (detach for safe printing)
            Lbc = _bc_loss_outer(flux, band=band).detach()
            Ldv = _div_loss_centered(flux, dx=dx, mask=div_mask).detach() if w_div > 0 else Lbc.new_tensor(0.0)
            Lsp = _spec_loss_fft(
                flux,
                hf_frac=spec_hf_frac,
                hf_power=spec_hf_power,
                use_ratio=spec_use_ratio,
                use_log1p=spec_use_log1p,
            ).detach() if w_spec > 0 else Lbc.new_tensor(0.0)

            raise RuntimeError(
                f"NaN/Inf physics: bc={float(Lbc):.3e} div={float(Ldv):.3e} spec={float(Lsp):.3e} "
                f"flux_norm finite={torch.isfinite(flux_norm).all().item()}"
            )

        return L

    return physics_loss_fn
