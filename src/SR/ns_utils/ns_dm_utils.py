import numpy as np
import torch
from dataclasses import dataclass
from typing import Any

from src.diffusion.VAE import VAE3D
from src.diffusion.model_unet import Unet
from src.diffusion.conditioning import NSCondAdapter
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.data.ns_dataloader import FieldScaler

# ============================================================
# DM loading / synthetic generation
# ============================================================

def _first_present(d: dict, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def load_field_scaler_from_ckpt(ckpt: dict) -> tuple[FieldScaler, dict]:
    mode = _first_present(
        ckpt,
        "field_transform_mode",
        "flux_transform_mode",
        "flux_scale_mode",
        default="asinh",
    )
    mode = str(mode).lower()

    scale = _first_present(
        ckpt,
        "field_scale",
        "field_scales",
        "flux_scale",
        default=None,
    )
    if scale is None:
        raise KeyError(
            "Checkpoint missing field scale. Expected one of: "
            "field_scale | field_scales | flux_scale"
        )

    scale = np.asarray(scale, dtype=np.float32)
    if scale.ndim == 0:
        scale = scale.reshape(1)

    eps = float(_first_present(
        ckpt,
        "field_scaler_eps",
        "flux_scaler_eps",
        default=1e-12,
    ))

    scale_est_mode = _first_present(
        ckpt,
        "scale_est_mode",
        "flux_scale_est_mode",
        default="p99",
    )
    scale_est_mode = str(scale_est_mode).lower()

    scaler = FieldScaler(mode=mode, scale=scale, eps=eps)
    meta = {
        "mode": mode,
        "scale": scale.astype(np.float32),
        "eps": eps,
        "scale_est_mode": scale_est_mode,
    }
    return scaler, meta


def make_latent_norm_fns(dm: dict, device: torch.device):
    ln = dm.get("latent_norm", None)
    if ln is None:
        raise KeyError("DM checkpoint missing latent_norm")

    mode = ln.get("mode", "global")
    if mode == "per_channel":
        mean_c = torch.as_tensor(
            ln["per_channel"]["mean_c"], dtype=torch.float32, device=device
        )
        std_c = torch.as_tensor(
            ln["per_channel"]["std_c"], dtype=torch.float32, device=device
        ).clamp_min(1e-6)

        def norm(z_raw: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_raw.ndim - 2)
            return (z_raw - mean_c.view(view)) / std_c.view(view)

        def unnorm(z_n: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_n.ndim - 2)
            return z_n * std_c.view(view) + mean_c.view(view)

        return norm, unnorm, "per_channel"

    g = ln["global"]
    mean = float(g["mean"])
    std = max(float(g["std"]), 1e-6)

    def norm(z_raw: torch.Tensor) -> torch.Tensor:
        return (z_raw - mean) / std

    def unnorm(z_n: torch.Tensor) -> torch.Tensor:
        return z_n * std + mean

    return norm, unnorm, "global"


def infer_ns_cond_dims_from_ckpt(dm_ckpt: dict) -> tuple[int, int]:
    cond_meta = dm_ckpt.get("conditioning", {})
    c_map = cond_meta.get("cond_map_channels", None)
    c_vec = cond_meta.get("cond_vec_dim", None)
    if c_map is not None and c_vec is not None:
        return int(c_map), int(c_vec)

    sd = dm_ckpt.get("state_dict", {})

    c_map = None
    w_map = sd.get("net.cond_map_proj2d.weight", None)
    if isinstance(w_map, torch.Tensor) and w_map.ndim == 4:
        c_map = int(w_map.shape[1])

    c_vec = None
    w_vec = sd.get("net.cond_vec_mlp.0.weight", None)
    if isinstance(w_vec, torch.Tensor) and w_vec.ndim == 2:
        c_vec = int(w_vec.shape[1])

    if c_map is None:
        c_map = 5
    if c_vec is None:
        c_vec = 3
    return int(c_map), int(c_vec)


def infer_vae_arch_from_ckpt(ckpt: dict) -> dict:
    """
    Infer VAE architecture from checkpoint metadata, with state_dict fallbacks.
    """
    sd = ckpt.get("state_dict", {})

    latent_dim = ckpt.get("latent_dim", None)
    if latent_dim is None and "encoder.to_mu.weight" in sd:
        latent_dim = int(sd["encoder.to_mu.weight"].shape[0])
    if latent_dim is None:
        raise KeyError("Could not infer latent_dim from VAE checkpoint")

    in_ch = ckpt.get("in_ch", None)
    if in_ch is None and "encoder.enc.0.weight" in sd:
        in_ch = int(sd["encoder.enc.0.weight"].shape[1])
    if in_ch is None and "encoder.conv.0.weight" in sd:
        in_ch = int(sd["encoder.conv.0.weight"].shape[1])
    if in_ch is None:
        raise KeyError("Could not infer in_ch from VAE checkpoint")

    out_ch = ckpt.get("out_ch", None)
    if out_ch is None and "decoder.dec.4.weight" in sd:
        out_ch = int(sd["decoder.dec.4.weight"].shape[0])
    if out_ch is None:
        out_ch = int(in_ch)

    base_ch = ckpt.get("base_ch", None)
    if base_ch is None and "encoder.conv.0.weight" in sd:
        base_ch = int(sd["encoder.conv.0.weight"].shape[0])
    if base_ch is None:
        base_ch = 32

    num_downsamples = ckpt.get("num_downsamples", None)
    if num_downsamples is None:
        enc_conv_ws = [k for k in sd.keys() if k.startswith("encoder.conv") and k.endswith(".weight")]
        if enc_conv_ws:
            num_downsamples = int(len(enc_conv_ws))
        else:
            num_downsamples = 2

    return {
        "latent_dim": int(latent_dim),
        "in_ch": int(in_ch),
        "out_ch": int(out_ch),
        "base_ch": int(base_ch),
        "num_downsamples": int(num_downsamples),
    }


def infer_unet_channels_from_dm_ckpt(dm_ckpt: dict) -> list[int]:
    """
    Infer UNet stage channels from checkpoint state_dict.
    Falls back to legacy defaults if inference fails.
    """
    sd = dm_ckpt.get("state_dict", {})

    out: list[int] = []
    i = 0
    while True:
        k = f"net.down_blocks.{i}.0.conv2.weight"
        w = sd.get(k, None)
        if not isinstance(w, torch.Tensor):
            break
        out.append(int(w.shape[0]))
        i += 1

    if out:
        return out

    return [96, 128, 128, 256]


def adapt_cond_to_model_dims(
    cond: dict[str, torch.Tensor],
    *,
    cond_map_channels: int,
    cond_vec_dim: int,
) -> dict[str, torch.Tensor]:
    out = {k: v for k, v in cond.items()}

    maps = out.get("maps", None)
    if maps is not None:
        cm = int(maps.shape[1])
        if cm > cond_map_channels:
            maps = maps[:, :cond_map_channels]
        elif cm < cond_map_channels:
            pad = torch.zeros(
                maps.shape[0],
                cond_map_channels - cm,
                maps.shape[2],
                maps.shape[3],
                dtype=maps.dtype,
                device=maps.device,
            )
            maps = torch.cat([maps, pad], dim=1)
        out["maps"] = maps

    vec = out.get("vec", None)
    if vec is not None:
        cv = int(vec.shape[1])
        if cv > cond_vec_dim:
            vec = vec[:, :cond_vec_dim]
        elif cv < cond_vec_dim:
            pad = torch.zeros(vec.shape[0], cond_vec_dim - cv, dtype=vec.dtype, device=vec.device)
            vec = torch.cat([vec, pad], dim=1)
        out["vec"] = vec

    return out


def karras_sigmas(
    sigma_min: float,
    sigma_max: float,
    steps: int,
    rho: float,
    device: torch.device,
) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be > 0")
    ramp = torch.linspace(0, 1, steps, device=device)
    inv_rho = 1.0 / rho
    sig = (sigma_max ** inv_rho + ramp * (sigma_min ** inv_rho - sigma_max ** inv_rho)) ** rho
    return torch.cat([sig, sig.new_zeros(1)], dim=0)


def inverse_transform_tensor(
    x_trans: torch.Tensor,
    *,
    mode: str,
    scale_t: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    scale_t = scale_t.to(device=x_trans.device, dtype=x_trans.dtype)

    if scale_t.ndim == 0:
        scale_view = scale_t.view(1, 1, 1, 1, 1)
    else:
        if scale_t.numel() != x_trans.shape[1]:
            raise ValueError(
                f"scale channels {scale_t.numel()} != x_trans channels {x_trans.shape[1]}"
            )
        scale_view = scale_t.view(1, x_trans.shape[1], 1, 1, 1)

    denom = scale_view + float(eps)

    if mode in {"linear", "std"}:
        return x_trans * denom
    if mode == "asinh":
        return torch.sinh(x_trans) * denom

    raise ValueError(f"Unknown scaler mode: {mode}")


@dataclass
class DMBundle:
    device: torch.device
    dm_ckpt_path: str
    field_kind: str
    cache_name: str
    scaler_meta: dict
    scale_t: torch.Tensor
    vae: VAE3D
    model: EDMPrecond
    norm_lat: Any
    unnorm_lat: Any
    H: int
    W: int
    T: int
    sigma_min: float
    sigma_max: float
    face_pack_pad_to_hw: tuple[int, int] | None
    face_pack_pad_multiple: int | None
    split_path: str | None
    cond_map_channels: int
    cond_vec_dim: int


def load_dm_bundle(dm_ckpt_path: str, device: torch.device) -> DMBundle:
    dm = torch.load(dm_ckpt_path, map_location="cpu", weights_only=False)
    vae_ckpt_path = dm["vae_ckpt"]
    vae_raw = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)

    scaler_meta = dm.get("field_scaler", None)
    if scaler_meta is not None and "mode" in scaler_meta and "scale" in scaler_meta:
        scaler_meta = {
            "mode": str(scaler_meta["mode"]).lower(),
            "scale": np.asarray(scaler_meta["scale"], dtype=np.float32),
            "eps": float(scaler_meta["eps"]),
            "scale_est_mode": str(scaler_meta.get("scale_est_mode", "unknown")),
        }
    else:
        _, scaler_meta = load_field_scaler_from_ckpt(vae_raw)

    field_kind = str(dm.get("field_kind", vae_raw.get("field_kind", "uvp_obs"))).lower()
    cache_name = str(dm.get("cache_name", vae_raw.get("cache_name", "")))

    H = int(dm.get("H", vae_raw.get("H", 128)))
    W = int(dm.get("W", vae_raw.get("W", 128)))
    T = int(dm.get("T", vae_raw.get("T", 32)))

    face_pack_pad_to_hw = dm.get("face_pack_pad_to_hw", vae_raw.get("face_pack_pad_to_hw", None))
    if face_pack_pad_to_hw is not None:
        face_pack_pad_to_hw = tuple(int(x) for x in face_pack_pad_to_hw)

    face_pack_pad_multiple = dm.get("face_pack_pad_multiple", vae_raw.get("face_pack_pad_multiple", None))
    if face_pack_pad_multiple is not None:
        face_pack_pad_multiple = int(face_pack_pad_multiple)

    vae_arch = infer_vae_arch_from_ckpt(vae_raw)

    vae = VAE3D(
        latent_dim=vae_arch["latent_dim"],
        in_ch=vae_arch["in_ch"],
        out_ch=vae_arch["out_ch"],
        base_ch=vae_arch["base_ch"],
        num_downsamples=vae_arch["num_downsamples"],
    ).to(device)
    vae.load_state_dict(vae_raw["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    if field_kind in {"uv_faces", "uv_faces_p"}:
        raw_input_hw = dm.get("raw_input_hw", None)
        if raw_input_hw is not None:
            H_actual, W_actual = int(raw_input_hw[0]), int(raw_input_hw[1])
        else:
            if face_pack_pad_to_hw is None:
                raise ValueError("Packed face model missing raw_input_hw and face_pack_pad_to_hw")
            H_actual, W_actual = int(face_pack_pad_to_hw[0]), int(face_pack_pad_to_hw[1])
    else:
        H_actual, W_actual = H, W

    H_lat = H_actual // 4
    W_lat = W_actual // 4

    temb_ch = 512
    sig_embed = SigmaEmbedderSinCos(temb_ch)

    attn_resolutions = [20, 10, 5]

    cond_map_channels, cond_vec_dim = infer_ns_cond_dims_from_ckpt(dm)

    edm_input_dims = tuple(dm.get("edm", {}).get("input_dims", (vae_arch["latent_dim"], T, H_lat, W_lat)))
    latent_dim = int(edm_input_dims[0])

    unet_channels = infer_unet_channels_from_dm_ckpt(dm)

    unet = Unet(
        in_dim=H_lat,
        in_ch=latent_dim,
        out_ch=latent_dim,
        seq_len=T,
        temb_ch=temb_ch,
        sig_embed=sig_embed,
        channels=unet_channels,
        attn_resolutions=attn_resolutions,
        num_res_blocks=1,
        dropout=0.1,
        cond_map_channels=cond_map_channels,
        cond_vec_dim=cond_vec_dim,
        cond_adapter_cls=NSCondAdapter,
    ).to(device)

    model = EDMPrecond(net=unet, input_dims=edm_input_dims).to(device)
    model.load_state_dict(dm["state_dict"], strict=True)
    model.eval()

    norm_lat, unnorm_lat, _ = make_latent_norm_fns(dm, device)

    sigma_min = float(dm["schedule"]["sigma_min"])
    sigma_max = float(dm["schedule"]["sigma_max"])

    scale_t = torch.as_tensor(
        np.asarray(scaler_meta["scale"], dtype=np.float32),
        dtype=torch.float32,
        device=device,
    )

    split_path = dm.get("split", {}).get("path", None)

    return DMBundle(
        device=device,
        dm_ckpt_path=dm_ckpt_path,
        field_kind=field_kind,
        cache_name=cache_name,
        scaler_meta=scaler_meta,
        scale_t=scale_t,
        vae=vae,
        model=model,
        norm_lat=norm_lat,
        unnorm_lat=unnorm_lat,
        H=H,
        W=W,
        T=T,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        face_pack_pad_to_hw=face_pack_pad_to_hw,
        face_pack_pad_multiple=face_pack_pad_multiple,
        split_path=split_path,
        cond_map_channels=int(cond_map_channels),
        cond_vec_dim=int(cond_vec_dim),
    )