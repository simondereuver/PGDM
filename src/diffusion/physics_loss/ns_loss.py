"""Loss and feature utilities for NS field-corrector training."""

from __future__ import annotations

import torch


def masked_mse(pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred={tuple(pred.shape)} vs target={tuple(target.shape)}")

    if valid_mask.ndim == 3:
        mask = valid_mask.unsqueeze(0).unsqueeze(2)
    elif valid_mask.ndim == 4:
        mask = valid_mask.unsqueeze(2)
    elif valid_mask.ndim == 5:
        mask = valid_mask
    else:
        raise ValueError(f"Unsupported valid_mask shape: {tuple(valid_mask.shape)}")

    mask = mask.to(device=pred.device, dtype=pred.dtype).expand_as(pred)
    denom = mask.sum().clamp_min(1.0)
    return (((pred - target) ** 2) * mask).sum() / denom


def masked_mean_sq(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.to(device=x.device, dtype=x.dtype).expand_as(x)
    denom = mask_f.sum().clamp_min(1.0)
    return ((x ** 2) * mask_f).sum() / denom


def unpack_native_canvas(field_phys: torch.Tensor, H: int, W: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if field_phys.ndim != 5:
        raise ValueError(f"field_phys must be (B,C,T,H,W), got {tuple(field_phys.shape)}")
    if field_phys.shape[1] != 3:
        raise ValueError(f"Expected 3 channels, got {field_phys.shape[1]}")

    u = field_phys[:, 0, :, :H, : W + 1]
    v = field_phys[:, 1, :, : H + 1, :W]
    p = field_phys[:, 2, :, :H, :W]
    return u, v, p


def faces_to_centers_torch(u: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    uc = 0.5 * (u[..., :-1] + u[..., 1:])
    vc = 0.5 * (v[..., :-1, :] + v[..., 1:, :])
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
    if mask_c.ndim != 3:
        raise ValueError(f"mask_c must be (B,H,W), got {tuple(mask_c.shape)}")

    bsz, h, w = mask_c.shape
    solid_u = torch.zeros((bsz, h, w + 1), dtype=torch.bool, device=mask_c.device)
    solid_v = torch.zeros((bsz, h + 1, w), dtype=torch.bool, device=mask_c.device)

    if w > 1:
        solid_u[:, :, 1:w] = mask_c[:, :, :-1] | mask_c[:, :, 1:]
    solid_u[:, :, 0] = mask_c[:, :, 0]
    solid_u[:, :, w] = mask_c[:, :, w - 1]

    if h > 1:
        solid_v[:, 1:h, :] = mask_c[:, :-1, :] | mask_c[:, 1:, :]
    solid_v[:, 0, :] = mask_c[:, 0, :]
    solid_v[:, h, :] = mask_c[:, h - 1, :]

    return solid_u, solid_v


def compute_safe_center_mask(cond: dict, *, dx: float, dy: float, obs_margin_cells: float = 1.5) -> torch.Tensor:
    raw_mask = cond["raw_mask"].float()
    raw_sdf = cond["raw_sdf"].float()

    bsz = raw_mask.shape[0]
    h = raw_mask.shape[-2]
    w = raw_mask.shape[-1]

    fluid = ~raw_mask[:, 0].bool()
    sdf = raw_sdf[:, 0]

    interior = torch.zeros((bsz, h, w), dtype=torch.bool, device=raw_mask.device)
    if h > 2 and w > 2:
        interior[:, 1:-1, 1:-1] = True

    sdf_margin = float(obs_margin_cells) * max(float(dx), float(dy))
    return fluid & interior & (sdf > sdf_margin)


def compute_ns_core_fields(field_phys: torch.Tensor, cond: dict, *, dx: float, dy: float) -> dict[str, torch.Tensor]:
    field_phys = field_phys.float()
    raw_mask = cond["raw_mask"].float()
    bsz = field_phys.shape[0]
    h = raw_mask.shape[-2]
    w = raw_mask.shape[-1]

    rho = cond["orig_rho"].float().view(bsz, 1, 1, 1).clamp_min(1e-12)

    u_faces, v_faces, p = unpack_native_canvas(field_phys, H=h, W=w)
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
    safe_center = compute_safe_center_mask(cond, dx=dx, dy=dy, obs_margin_cells=obs_margin_cells)
    t = field_pred_phys.shape[2]
    safe_center_t = safe_center[:, None, :, :].expand(-1, t, -1, -1)

    pred_terms = compute_equation_library_terms(field_pred_phys, cond, dx=dx, dy=dy, equation=equation)
    gt_terms = compute_equation_library_terms(field_gt_phys, cond, dx=dx, dy=dy, equation=equation)

    losses = {}
    for k in ("x0", "x1", "x2", "x3"):
        losses[k] = masked_mean_sq(pred_terms[k] - gt_terms[k], safe_center_t)

    total = losses["x0"] + losses["x1"] + losses["x2"] + losses["x3"]
    return total, losses


def masked_log_rms(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mask_f = mask.to(device=x.device, dtype=x.dtype).expand_as(x)
    denom = mask_f.sum(dim=(-2, -1)).clamp_min(1.0)
    ms = ((x ** 2) * mask_f).sum(dim=(-2, -1)) / denom
    return 0.5 * torch.log(ms.clamp_min(eps))


def compute_sr_amplitude_calibration_loss(
    field_pred_phys: torch.Tensor,
    field_gt_phys: torch.Tensor,
    cond: dict,
    *,
    dx: float,
    dy: float,
    equation: str = "v",
    obs_margin_cells: float = 1.5,
    wx0: float = 1.0,
    wx1: float = 0.0,
    wx2: float = 1.0,
    wx3: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    safe_center = compute_safe_center_mask(cond, dx=dx, dy=dy, obs_margin_cells=obs_margin_cells)
    t = field_pred_phys.shape[2]
    safe_center_t = safe_center[:, None, :, :].expand(-1, t, -1, -1)

    pred_terms = compute_equation_library_terms(field_pred_phys, cond, dx=dx, dy=dy, equation=equation)
    gt_terms = compute_equation_library_terms(field_gt_phys, cond, dx=dx, dy=dy, equation=equation)

    losses = {}
    for k in ("x0", "x1", "x2", "x3"):
        pred_log_rms = masked_log_rms(pred_terms[k], safe_center_t)
        gt_log_rms = masked_log_rms(gt_terms[k], safe_center_t)
        losses[k] = torch.mean((pred_log_rms - gt_log_rms) ** 2)

    total = (
        float(wx0) * losses["x0"]
        + float(wx1) * losses["x1"]
        + float(wx2) * losses["x2"]
        + float(wx3) * losses["x3"]
    )
    return total, losses


def _masked_pearson_corr(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mask_f = mask.to(device=x.device, dtype=x.dtype).expand_as(x)
    n = mask_f.sum(dim=(-3, -2, -1)).clamp_min(1.0)

    mean_x = (x * mask_f).sum(dim=(-3, -2, -1)) / n
    mean_y = (y * mask_f).sum(dim=(-3, -2, -1)) / n

    xc = (x - mean_x[:, None, None, None]) * mask_f
    yc = (y - mean_y[:, None, None, None]) * mask_f

    cov = (xc * yc).sum(dim=(-3, -2, -1)) / n
    var_x = (xc * xc).sum(dim=(-3, -2, -1)) / n
    var_y = (yc * yc).sum(dim=(-3, -2, -1)) / n

    return cov / (torch.sqrt(var_x * var_y).clamp_min(eps))


def compute_sr_correlation_loss(
    field_pred_phys: torch.Tensor,
    field_gt_phys: torch.Tensor,
    cond: dict,
    *,
    dx: float,
    dy: float,
    dt_frame: float,
    equation: str = "v",
    obs_margin_cells: float = 1.5,
    wx0: float = 1.0,
    wx1: float = 1.0,
    wx2: float = 1.0,
    wx3: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    t = field_pred_phys.shape[2]
    z = field_pred_phys.new_zeros(())
    losses = {"x0": z, "x1": z, "x2": z, "x3": z}

    if t < 3:
        total = (
            float(wx0) * losses["x0"]
            + float(wx1) * losses["x1"]
            + float(wx2) * losses["x2"]
            + float(wx3) * losses["x3"]
        )
        return total, losses

    eq = str(equation).lower()
    if eq not in ("u", "v"):
        raise ValueError(f"Unknown equation '{equation}', expected 'u' or 'v'")

    safe_center = compute_safe_center_mask(cond, dx=dx, dy=dy, obs_margin_cells=obs_margin_cells)
    safe_center_t = safe_center[:, None, :, :].expand(-1, t - 2, -1, -1)

    pred_terms = compute_equation_library_terms(field_pred_phys, cond, dx=dx, dy=dy, equation=eq)
    gt_terms = compute_equation_library_terms(field_gt_phys, cond, dx=dx, dy=dy, equation=eq)
    pred_core = compute_ns_core_fields(field_pred_phys, cond, dx=dx, dy=dy)
    gt_core = compute_ns_core_fields(field_gt_phys, cond, dx=dx, dy=dy)

    state_key = "u" if eq == "u" else "v"
    y_pred = (pred_core[state_key][:, 2:] - pred_core[state_key][:, :-2]) / (2.0 * float(dt_frame))
    y_gt = (gt_core[state_key][:, 2:] - gt_core[state_key][:, :-2]) / (2.0 * float(dt_frame))

    pred_corr = {
        "x0": _masked_pearson_corr(pred_terms["x0"][:, 1:-1], y_pred, safe_center_t),
        "x1": _masked_pearson_corr(pred_terms["x1"][:, 1:-1], y_pred, safe_center_t),
        "x2": _masked_pearson_corr(pred_terms["x2"][:, 1:-1], y_pred, safe_center_t),
        "x3": _masked_pearson_corr(pred_terms["x3"][:, 1:-1], y_pred, safe_center_t),
    }
    gt_corr = {
        "x0": _masked_pearson_corr(gt_terms["x0"][:, 1:-1], y_gt, safe_center_t),
        "x1": _masked_pearson_corr(gt_terms["x1"][:, 1:-1], y_gt, safe_center_t),
        "x2": _masked_pearson_corr(gt_terms["x2"][:, 1:-1], y_gt, safe_center_t),
        "x3": _masked_pearson_corr(gt_terms["x3"][:, 1:-1], y_gt, safe_center_t),
    }

    for k in ("x0", "x1", "x2", "x3"):
        losses[k] = torch.mean((pred_corr[k] - gt_corr[k]) ** 2)

    total = (
        float(wx0) * losses["x0"]
        + float(wx1) * losses["x1"]
        + float(wx2) * losses["x2"]
        + float(wx3) * losses["x3"]
    )
    return total, losses


def _fit_masked_linear_coefficients(
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    x3: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    *,
    ridge: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = y.shape[0]
    coeffs = y.new_zeros((bsz, 5))
    valid = torch.zeros((bsz,), dtype=torch.bool, device=y.device)
    mask_b = mask.to(device=y.device, dtype=torch.bool).expand_as(y)

    for b in range(bsz):
        mb = mask_b[b].reshape(-1)
        n = int(mb.sum().item())
        if n < 8:
            continue

        yb = y[b].reshape(-1)[mb]
        x0b = x0[b].reshape(-1)[mb]
        x1b = x1[b].reshape(-1)[mb]
        x2b = x2[b].reshape(-1)[mb]
        x3b = x3[b].reshape(-1)[mb]

        a = torch.stack([torch.ones_like(yb), x0b, x1b, x2b, x3b], dim=1)
        ata = a.T @ a
        rhs = a.T @ yb

        reg = torch.eye(5, device=a.device, dtype=a.dtype) * float(ridge)
        reg[0, 0] = 0.0

        try:
            coef = torch.linalg.solve(ata + reg, rhs)
        except RuntimeError:
            coef = torch.linalg.pinv(ata + reg) @ rhs

        coeffs[b] = coef
        valid[b] = True

    return coeffs, valid


def compute_sr_coefficient_loss(
    field_pred_phys: torch.Tensor,
    field_gt_phys: torch.Tensor,
    cond: dict,
    *,
    dx: float,
    dy: float,
    dt_frame: float,
    equation: str = "v",
    obs_margin_cells: float = 1.5,
    ridge: float = 1e-5,
    wc: float = 1.0,
    wx0: float = 1.0,
    wx1: float = 1.0,
    wx2: float = 1.0,
    wx3: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    t = field_pred_phys.shape[2]
    losses = {
        "c": field_pred_phys.new_zeros(()),
        "x0": field_pred_phys.new_zeros(()),
        "x1": field_pred_phys.new_zeros(()),
        "x2": field_pred_phys.new_zeros(()),
        "x3": field_pred_phys.new_zeros(()),
    }

    if t < 3:
        total = (
            float(wc) * losses["c"]
            + float(wx0) * losses["x0"]
            + float(wx1) * losses["x1"]
            + float(wx2) * losses["x2"]
            + float(wx3) * losses["x3"]
        )
        return total, losses

    eq = str(equation).lower()
    if eq not in ("u", "v"):
        raise ValueError(f"Unknown equation '{equation}', expected 'u' or 'v'")

    safe_center = compute_safe_center_mask(cond, dx=dx, dy=dy, obs_margin_cells=obs_margin_cells)
    safe_center_t = safe_center[:, None, :, :].expand(-1, t - 2, -1, -1)

    pred_terms = compute_equation_library_terms(field_pred_phys, cond, dx=dx, dy=dy, equation=eq)
    gt_terms = compute_equation_library_terms(field_gt_phys, cond, dx=dx, dy=dy, equation=eq)
    pred_core = compute_ns_core_fields(field_pred_phys, cond, dx=dx, dy=dy)
    gt_core = compute_ns_core_fields(field_gt_phys, cond, dx=dx, dy=dy)

    state_key = "u" if eq == "u" else "v"
    y_pred = (pred_core[state_key][:, 2:] - pred_core[state_key][:, :-2]) / (2.0 * float(dt_frame))
    y_gt = (gt_core[state_key][:, 2:] - gt_core[state_key][:, :-2]) / (2.0 * float(dt_frame))

    pred_coef, pred_ok = _fit_masked_linear_coefficients(
        pred_terms["x0"][:, 1:-1],
        pred_terms["x1"][:, 1:-1],
        pred_terms["x2"][:, 1:-1],
        pred_terms["x3"][:, 1:-1],
        y_pred,
        safe_center_t,
        ridge=float(ridge),
    )
    gt_coef, gt_ok = _fit_masked_linear_coefficients(
        gt_terms["x0"][:, 1:-1],
        gt_terms["x1"][:, 1:-1],
        gt_terms["x2"][:, 1:-1],
        gt_terms["x3"][:, 1:-1],
        y_gt,
        safe_center_t,
        ridge=float(ridge),
    )

    valid = pred_ok & gt_ok
    if bool(valid.any()):
        diff = pred_coef[valid] - gt_coef[valid]
        losses["c"] = torch.mean(diff[:, 0] ** 2)
        losses["x0"] = torch.mean(diff[:, 1] ** 2)
        losses["x1"] = torch.mean(diff[:, 2] ** 2)
        losses["x2"] = torch.mean(diff[:, 3] ** 2)
        losses["x3"] = torch.mean(diff[:, 4] ** 2)

    total = (
        float(wc) * losses["c"]
        + float(wx0) * losses["x0"]
        + float(wx1) * losses["x1"]
        + float(wx2) * losses["x2"]
        + float(wx3) * losses["x3"]
    )
    return total, losses


def masked_zero_mean_unit_rms(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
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


def masked_spectral_mse(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred_n = masked_zero_mean_unit_rms(pred.float(), mask)
    gt_n = masked_zero_mean_unit_rms(gt.float(), mask)

    win = hann2d(pred_n.shape[-2], pred_n.shape[-1], pred_n.device, pred_n.dtype)
    pred_fft = torch.fft.rfft2(pred_n * win, dim=(-2, -1), norm="ortho")
    gt_fft = torch.fft.rfft2(gt_n * win, dim=(-2, -1), norm="ortho")

    diff = pred_fft - gt_fft
    loss_complex = diff.real.pow(2).mean() + diff.imag.pow(2).mean()
    loss_logmag = (torch.log1p(pred_fft.abs()) - torch.log1p(gt_fft.abs())).pow(2).mean()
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
    safe_center = compute_safe_center_mask(cond, dx=dx, dy=dy, obs_margin_cells=obs_margin_cells)
    t = field_pred_phys.shape[2]
    safe_center_t = safe_center[:, None, :, :].expand(-1, t, -1, -1)

    pred_terms = compute_equation_library_terms(field_pred_phys, cond, dx=dx, dy=dy, equation=equation)
    gt_terms = compute_equation_library_terms(field_gt_phys, cond, dx=dx, dy=dy, equation=equation)

    bsz = field_pred_phys.shape[0]
    nu = (cond["orig_mu"].float() / cond["orig_rho"].float().clamp_min(1e-12)).view(bsz, 1, 1, 1)

    rhs_pred = pred_terms["x0"] + pred_terms["x1"] + pred_terms["x2"] + nu * pred_terms["x3"]
    rhs_gt = gt_terms["x0"] + gt_terms["x1"] + gt_terms["x2"] + nu * gt_terms["x3"]

    losses = {
        "x0": masked_spectral_mse(pred_terms["x0"], gt_terms["x0"], safe_center_t),
        "x1": masked_spectral_mse(pred_terms["x1"], gt_terms["x1"], safe_center_t),
        "x2": masked_spectral_mse(pred_terms["x2"], gt_terms["x2"], safe_center_t),
        "x3": masked_spectral_mse(pred_terms["x3"], gt_terms["x3"], safe_center_t),
        "rhs": masked_spectral_mse(rhs_pred, rhs_gt, safe_center_t),
    }

    term_mean = 0.25 * (losses["x0"] + losses["x1"] + losses["x2"] + losses["x3"])
    total = 0.5 * term_mean + 0.5 * losses["rhs"]
    return total, losses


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

    bsz = field_phys.shape[0]
    h = raw_mask.shape[-2]
    w = raw_mask.shape[-1]
    t = field_phys.shape[2]

    u, v, p = unpack_native_canvas(field_phys, H=h, W=w)

    fluid = ~raw_mask[:, 0].bool()
    sdf = raw_sdf[:, 0]

    div = div_mac_torch(u, v, dx=dx, dy=dy)
    div_mask = fluid[:, None, :, :].expand(-1, t, -1, -1)
    loss_div = masked_mean_sq(div, div_mask)

    uc, vc = faces_to_centers_torch(u, v)

    if t >= 3:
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

        rho_b = rho.view(bsz, 1, 1, 1).clamp_min(1e-12)
        nu_b = (mu / rho.clamp_min(1e-12)).view(bsz, 1, 1, 1)

        res_u = du_dt + uc_mid * dudx + vc_mid * dudy + dpdx / rho_b - nu_b * lap_u
        res_v = dv_dt + uc_mid * dvdx + vc_mid * dvdy + dpdy / rho_b - nu_b * lap_v

        interior = torch.zeros((bsz, h, w), dtype=torch.bool, device=field_phys.device)
        if h > 2 and w > 2:
            interior[:, 1:-1, 1:-1] = True

        sdf_margin = float(obs_margin_cells) * max(float(dx), float(dy))
        safe_center = fluid & interior & (sdf > sdf_margin)
        safe_center_t = safe_center[:, None, :, :].expand(-1, t - 2, -1, -1)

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
    solid_u_t = solid_u[:, None, :, :].expand(-1, t, -1, -1)
    solid_v_t = solid_v[:, None, :, :].expand(-1, t, -1, -1)

    loss_bc_obstacle_u = masked_mean_sq(u, solid_u_t)
    loss_bc_obstacle_v = masked_mean_sq(v, solid_v_t)

    loss_bc = (
        loss_bc_inflow_u
        + loss_bc_inflow_v
        + loss_bc_walls
        + loss_bc_obstacle_u
        + loss_bc_obstacle_v
    ) / 5.0

    fluid_t = fluid[:, None, :, :].expand(-1, t, -1, -1).to(dtype=p.dtype)
    fluid_count = fluid_t.sum(dim=(-2, -1)).clamp_min(1.0)
    p_mean = (p * fluid_t).sum(dim=(-2, -1)) / fluid_count
    loss_p_gauge = torch.mean(p_mean ** 2)

    solid_t = raw_mask[:, 0].bool()[:, None, :, :].expand(-1, t, -1, -1)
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
