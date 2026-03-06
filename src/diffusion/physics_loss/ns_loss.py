import torch
import torch.nn.functional as F
from torch.amp import autocast


def _dilate_mask(mask: torch.Tensor, iters: int) -> torch.Tensor:
    """
    mask: (B,1,H,W) in [0,1], where 1 means obstacle/solid.
    """
    out = mask.float().clamp(0.0, 1.0)
    n = max(0, int(iters))
    for _ in range(n):
        out = F.max_pool2d(out, kernel_size=3, stride=1, padding=1)
    return out.clamp(0.0, 1.0)


def _spectral_hf_loss(f: torch.Tensor) -> torch.Tensor:
    """
    f: (B,2,T,H,W) in physical units.
    Penalize high spatial frequencies via weighted rFFT energy.
    """
    B, C, T, H, W = f.shape
    ff = torch.fft.rfft2(f, dim=(-2, -1), norm="ortho")
    power = ff.real.pow(2) + ff.imag.pow(2)

    fy = torch.fft.fftfreq(H, d=1.0, device=f.device, dtype=f.dtype).abs().view(1, 1, 1, H, 1)
    fx = torch.fft.rfftfreq(W, d=1.0, device=f.device, dtype=f.dtype).abs().view(1, 1, 1, 1, W // 2 + 1)
    w = torch.sqrt(fx * fx + fy * fy)
    w = w / w.amax().clamp_min(1e-12)

    return (w * power).mean()


def _smoothness_l2(f: torch.Tensor) -> torch.Tensor:
    """
    f: (B,2,T,H,W)
    """
    dx = f[..., :, 1:] - f[..., :, :-1]
    dy = f[..., 1:, :] - f[..., :-1, :]
    return dx.pow(2).mean() + dy.pow(2).mean()


def _masked_mean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    num = (x * w).sum()
    den = w.sum().clamp_min(1.0)
    return num / den


def ns_force_guidance_loss(
    decoder,
    unnorm_latent_fn,
    inv_transform_fn,
    *,
    w_bc: float = 1.0,
    w_spec: float = 0.1,
    w_smooth: float = 0.0,
    w_div: float = 0.0,
    obstacle_dilate: int = 2,
    sigma_phys_max: float = 1.0,
    ignore_t0: bool = True,
    decode_fp32: bool = True,
    debug_nan: bool = True,
    dx: float | None = None,
    dy: float | None = None,
):
    """
    Returns physics_loss_fn(z_hat_n, cond, aux=None) -> scalar.

    cond["maps"]: (B,Cc,H,W), channel 0 is solid obstacle mask (1=solid).
    aux["sigma"]: (B,), used for low-sigma gating.
    """

    sigma_phys_max = float(sigma_phys_max)

    def physics_loss_fn(z_hat_n: torch.Tensor, cond: dict, aux: dict | None = None) -> torch.Tensor:
        if cond is None or "maps" not in cond:
            return z_hat_n.new_zeros(())

        maps = cond["maps"].float()
        mask = maps[:, 0:1].clamp(0.0, 1.0)
        band = _dilate_mask(mask, obstacle_dilate)
        fluid = (1.0 - band).clamp(0.0, 1.0)

        z_raw = unnorm_latent_fn(z_hat_n)

        dev_type = "cuda" if z_hat_n.is_cuda else "cpu"
        if decode_fp32:
            with autocast(device_type=dev_type, enabled=False):
                f_trans = decoder(z_raw.float())
        else:
            f_trans = decoder(z_raw)

        f_trans = f_trans[:, :2].float()
        f_phys = inv_transform_fn(f_trans).float()

        fx = f_phys[:, 0]
        fy = f_phys[:, 1]

        if ignore_t0 and fx.shape[1] > 1:
            fx = fx[:, 1:]
            fy = fy[:, 1:]
            f_phys = f_phys[:, :, 1:]

        band_t = band[:, 0].unsqueeze(1).expand(-1, fx.shape[1], -1, -1)    # (B,T,H,W)
        fluid_t = fluid[:, 0].unsqueeze(1).expand(-1, fx.shape[1], -1, -1)  # (B,T,H,W)

        l_bc = _masked_mean(fx.pow(2) + fy.pow(2), band_t)
        l_spec = _spectral_hf_loss(f_phys)

        if w_smooth > 0.0:
            l_smooth = _smoothness_l2(f_phys)
        else:
            l_smooth = z_hat_n.new_zeros(())

        if w_div > 0.0:
            _, _, _, H, W = f_phys.shape
            dx_val = float(dx) if dx is not None else (4.0 / float(W))
            dy_val = float(dy) if dy is not None else (1.0 / float(H))

            dfx_dx = (fx[:, :, :, 1:] - fx[:, :, :, :-1]) / dx_val
            dfy_dy = (fy[:, :, 1:, :] - fy[:, :, :-1, :]) / dy_val
            divf = dfx_dx[:, :, :-1, :] + dfy_dy[:, :, :, :-1]

            fluid_div = fluid_t[:, :, :-1, :-1]
            l_div = _masked_mean(divf.pow(2), fluid_div)
        else:
            l_div = z_hat_n.new_zeros(())

        total = (
            float(w_bc) * l_bc
            + float(w_spec) * l_spec
            + float(w_smooth) * l_smooth
            + float(w_div) * l_div
        )

        gate = z_hat_n.new_tensor(1.0)
        if aux is not None and isinstance(aux, dict) and ("sigma" in aux) and (aux["sigma"] is not None):
            sigma = aux["sigma"]
            gate = (sigma <= sigma_phys_max).float().mean()

        out = total * gate

        if debug_nan:
            tensors = {
                "bc": l_bc,
                "spec": l_spec,
                "smooth": l_smooth,
                "div": l_div,
                "gate": gate,
                "total": total,
                "out": out,
            }
            bad = {k: v for k, v in tensors.items() if not torch.isfinite(v).all()}
            if bad:
                step = None
                if aux is not None and isinstance(aux, dict):
                    step = aux.get("global_step", None)
                msg = (
                    "NS physics loss produced non-finite value"
                    f" at global_step={step}: "
                    f"bc={float(l_bc.detach().cpu())}, "
                    f"spec={float(l_spec.detach().cpu())}, "
                    f"smooth={float(l_smooth.detach().cpu())}, "
                    f"div={float(l_div.detach().cpu())}, "
                    f"gate={float(gate.detach().cpu())}, "
                    f"total={float(total.detach().cpu())}, "
                    f"out={float(out.detach().cpu())}"
                )
                raise RuntimeError(msg)

        return out

    return physics_loss_fn
