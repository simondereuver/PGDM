import torch
import torch.nn.functional as F
from torch.amp import autocast

def _bc_loss_from_flux(flux: torch.Tensor, cond: dict, dx: float = 1.0) -> torch.Tensor:
    qx = flux[:, 0]  # (B,T,H,W)
    qy = flux[:, 1]
    bmask = cond["maps"][:, 2]  # (B,T,H,W)

    top = qy[:, :, 0, :]
    bottom = qy[:, :, -1, :]
    left = qx[:, :, :, 0]
    right = qx[:, :, :, -1]
    bc_loss = (top**2 + bottom**2 + left**2 + right**2).mean()

    div_q = torch.zeros_like(qx)
    div_q[:, :, :, 1:-1] += (qx[:, :, :, 1:-1] - qx[:, :, :, :-2]) / dx
    div_q[:, :, :, :-1] += (qx[:, :, :, 1:] - qx[:, :, :, :-1]) / dx
    div_q[:, :, 1:-1, :] += (qy[:, :, 1:-1, :] - qy[:, :, :-2, :]) / dx
    div_q[:, :, :-1, :] += (qy[:, :, 1:, :] - qy[:, :, :-1, :]) / dx
    div_loss = (div_q * bmask).pow(2).mean()
    return bc_loss + 0.1 * div_loss

def _curl_loss_from_flux(flux: torch.Tensor, cond: dict, k_min: float, k_max: float) -> torch.Tensor:
    qx = flux[:, 0]
    qy = flux[:, 1]
    k_map_norm = cond["maps"][:, 0]
    k = k_map_norm * (float(k_max) - float(k_min)) + float(k_min)

    kqx = k * qx
    kqy = k * qy

    d_kqy_dx = kqy[:, :, :, 1:] - kqy[:, :, :, :-1]
    d_kqx_dy = kqx[:, :, 1:, :] - kqx[:, :, :-1, :]
    # Pad width/right for d_kqy_dx and height/bottom for d_kqx_dy to restore shapes
    d_kqy_dx = F.pad(d_kqy_dx, (0, 1, 0, 0), mode="replicate")
    d_kqx_dy = F.pad(d_kqx_dy, (0, 0, 0, 1), mode="replicate")
    curl = d_kqy_dx - d_kqx_dy
    return (curl ** 2).mean()

def heat_loss_conduction(
    decoder,
    flux_scale: float,
    clip: float | None = None,
    dx: float = 1.0,
    k_min: float = 5.0,
    k_max: float = 50.0,
    w_boundary: float = 1.0,
    w_curl: float = 0.1,
):
    """
    Combine boundary/divergence penalty with curl penalty. Adjust weights as needed.
    Decodes latents once, then computes both terms to avoid double decoder calls.
    """

    def physics_loss_fn(x0_hat_latent, cond):
        # Decode once; use autocast to reduce memory on decoder
        with torch.no_grad(), autocast(device_type="cuda"):
            flux_norm = decoder(x0_hat_latent)  # (B,2,T,H,W)
        flux = flux_norm * float(flux_scale)
        if clip is not None:
            flux = torch.clamp(flux, -float(clip), float(clip))

        loss_b = _bc_loss_from_flux(flux, cond, dx=dx)
        loss_c = _curl_loss_from_flux(flux, cond, k_min=k_min, k_max=k_max)
        return w_boundary * loss_b + w_curl * loss_c

    return physics_loss_fn