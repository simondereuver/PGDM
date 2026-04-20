import numpy as np
import torch
from dataclasses import dataclass

from ..common_utils.experiment_utils import set_all_seeds
from src.data.ns_dataloader import build_cond_from_params_ns
from src.diffusion.diffusion import edm_heun_sampler
from src.corrector.ns_field_corrector import NSFieldCorrector3D, NSFieldCorrectorConfig

from .ns_dm_utils import (
    DMBundle,
    karras_sigmas,
    inverse_transform_tensor,
    adapt_cond_to_model_dims,
)

# ============================================================
# Corrector loading and application
# ============================================================

@dataclass
class CorrectorBundle:
    device: torch.device
    ckpt_path: str
    model: NSFieldCorrector3D


def load_corrector_bundle(corrector_ckpt_path: str, device: torch.device) -> CorrectorBundle:
    ckpt = torch.load(corrector_ckpt_path, map_location="cpu", weights_only=False)

    if "model_cfg" not in ckpt:
        raise KeyError("Corrector checkpoint missing 'model_cfg'")
    if "state_dict" not in ckpt:
        raise KeyError("Corrector checkpoint missing 'state_dict'")

    model_cfg = NSFieldCorrectorConfig(**ckpt["model_cfg"])
    model = NSFieldCorrector3D(model_cfg).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return CorrectorBundle(device=device, ckpt_path=corrector_ckpt_path, model=model)


def packed_uv_faces_p_bcthw_to_native_canvas(
    x_packed: torch.Tensor,   # (B,3,T,Hp,Wp)
    H: int,
    W: int,
) -> torch.Tensor:
    """
    Returns native common canvas (B,3,T,H+1,W+1):
      ch0 = u_faces in [:H,:W+1]
      ch1 = v_faces in [:H+1,:W]
      ch2 = p_center in [:H,:W]
    """
    if x_packed.ndim != 5 or x_packed.shape[1] != 3:
        raise ValueError(f"Expected x_packed (B,3,T,Hp,Wp), got {tuple(x_packed.shape)}")

    B, _, T, Hp, Wp = x_packed.shape
    if Hp < (H + 1) or Wp < (W + 1):
        raise ValueError(
            f"Packed tensor too small for native canvas: got {(Hp, Wp)}, need at least {(H + 1, W + 1)}"
        )

    out = x_packed.new_zeros((B, 3, T, H + 1, W + 1))
    out[:, 0, :, :H,   :W + 1] = x_packed[:, 0, :, :H,   :W + 1]
    out[:, 1, :, :H+1, :W    ] = x_packed[:, 1, :, :H+1, :W    ]
    out[:, 2, :, :H,   :W    ] = x_packed[:, 2, :, :H,   :W    ]
    return out


def native_canvas_to_packed_like(
    field_native: torch.Tensor,   # (B,3,T,H+1,W+1)
    like_packed: torch.Tensor,    # (B,3,T,Hp,Wp)
    H: int,
    W: int,
) -> torch.Tensor:
    out = torch.zeros_like(like_packed)
    out[:, 0, :, :H,   :W + 1] = field_native[:, 0, :, :H,   :W + 1]
    out[:, 1, :, :H+1, :W    ] = field_native[:, 1, :, :H+1, :W    ]
    out[:, 2, :, :H,   :W    ] = field_native[:, 2, :, :H,   :W    ]
    return out


def canonicalize_pressure_in_native_canvas(
    field_native: torch.Tensor,  # (B,3,T,H+1,W+1)
    obstacle_mask: torch.Tensor, # (B,H,W) bool, True=solid
    H: int,
    W: int,
) -> torch.Tensor:
    """
    Enforce the same pressure convention used in your data path:
      - pressure is only meaningful on fluid center cells
      - pressure has zero mean over fluid cells per frame
      - pressure is zero in solid cells
    """
    if field_native.ndim != 5 or field_native.shape[1] != 3:
        raise ValueError(f"Expected field_native (B,3,T,H+1,W+1), got {tuple(field_native.shape)}")

    p = field_native[:, 2, :, :H, :W]  # (B,T,H,W)
    fluid = (~obstacle_mask).unsqueeze(1).expand_as(p)  # (B,T,H,W)
    fluid_f = fluid.to(dtype=p.dtype)

    fluid_count = fluid_f.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
    p_mean = (p * fluid_f).sum(dim=(-2, -1), keepdim=True) / fluid_count
    p = torch.where(fluid, p - p_mean, torch.zeros_like(p))

    out = field_native.clone()
    out[:, 2, :, :H, :W] = p
    return out


# ============================================================
# Synthetic generation helpers
# ============================================================

def generate_synthetic_packed_sequence_pair(
    bundle: DMBundle,
    corrector_bundle: CorrectorBundle,
    *,
    params: dict,
    mask: np.ndarray,  # (1,H,W) or (H,W)
    sdf: np.ndarray,   # (1,H,W) or (H,W)
    steps: int,
    rho: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      raw_packed_phys:       (T,3,Hp,Wp)
      corrected_packed_phys: (T,3,Hp,Wp)
    """
    if bundle.field_kind != "uv_faces_p":
        raise ValueError(
            f"This script expects DM field_kind='uv_faces_p', got '{bundle.field_kind}'"
        )

    set_all_seeds(seed)

    device = bundle.device
    mask_1hw = np.asarray(mask, dtype=np.float32)
    sdf_1hw = np.asarray(sdf, dtype=np.float32)

    cond_np = build_cond_from_params_ns(params, mask=mask_1hw, sdf=sdf_1hw)
    cond_base = {
        "maps": cond_np["maps"].unsqueeze(0).to(device),
        "vec": cond_np["vec"].unsqueeze(0).to(device),
    }

    cond_dm = adapt_cond_to_model_dims(
        cond_base,
        cond_map_channels=int(bundle.cond_map_channels),
        cond_vec_dim=int(bundle.cond_vec_dim),
    )

    cond_corr = adapt_cond_to_model_dims(
        cond_base,
        cond_map_channels=int(corrector_bundle.model.cfg.cond_map_ch),
        cond_vec_dim=int(corrector_bundle.model.cfg.cond_vec_dim),
    )

    sigmas_gen = karras_sigmas(
        sigma_min=bundle.sigma_min,
        sigma_max=bundle.sigma_max,
        steps=int(steps),
        rho=float(rho),
        device=device,
    )

    if bundle.face_pack_pad_to_hw is not None:
        H_actual = int(bundle.face_pack_pad_to_hw[0])
        W_actual = int(bundle.face_pack_pad_to_hw[1])
    else:
        H_actual, W_actual = bundle.H, bundle.W

    latent_c = int(bundle.model.input_dims[0])
    latent_t = int(bundle.model.input_dims[1])
    latent_h = int(bundle.model.input_dims[2])
    latent_w = int(bundle.model.input_dims[3])
    z_shape = (1, latent_c, latent_t, latent_h, latent_w)
    xt0 = torch.randn(z_shape, device=device) * sigmas_gen[0]

    with torch.no_grad():
        z_gen = edm_heun_sampler(
            model=bundle.model,
            sigmas=sigmas_gen,
            xt=xt0,
            cond=cond_dm,
        )
        z_gen_raw = bundle.unnorm_lat(z_gen)
        x_gen_trans = bundle.vae.decoder(z_gen_raw).float()  # (1,3,T,Hp,Wp)
        x_gen_phys = inverse_transform_tensor(
            x_gen_trans,
            mode=str(bundle.scaler_meta["mode"]).lower(),
            scale_t=bundle.scale_t,
            eps=float(bundle.scaler_meta["eps"]),
        )

        field_native = packed_uv_faces_p_bcthw_to_native_canvas(
            x_gen_phys,
            H=bundle.H,
            W=bundle.W,
        )
        field_corr = corrector_bundle.model(field_native, cond_corr)

        obstacle_mask_t = torch.as_tensor(mask_1hw[0].astype(bool), device=device).unsqueeze(0)  # (1,H,W)
        field_corr = canonicalize_pressure_in_native_canvas(
            field_corr,
            obstacle_mask=obstacle_mask_t,
            H=bundle.H,
            W=bundle.W,
        )
        x_corr_phys = native_canvas_to_packed_like(
            field_corr,
            like_packed=x_gen_phys,
            H=bundle.H,
            W=bundle.W,
        )

    raw_out = (
        x_gen_phys[0]
        .detach()
        .cpu()
        .numpy()
        .transpose(1, 0, 2, 3)
        .astype(np.float32)
    )
    corr_out = (
        x_corr_phys[0]
        .detach()
        .cpu()
        .numpy()
        .transpose(1, 0, 2, 3)
        .astype(np.float32)
    )
    return raw_out, corr_out

