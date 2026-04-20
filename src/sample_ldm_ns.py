# src/sample_ldm_ns.py
import argparse
import json
import os
from datetime import datetime
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data.ns_dataloader import (
    load_or_generate_ns_data,
    NSLDMDataset,
    FieldScaler,
    collate_fn_ns_ldm,
)
from src.diffusion.VAE import VAE3D
from src.diffusion.model_unet import Unet
from src.diffusion.conditioning import NSCondAdapter
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.diffusion import edm_heun_sampler

from src.data.ns_face_packing import (
    build_face_valid_masks,
    pack_uv_faces_p_valid_mask_from_obstacle_mask,
)

def make_eval_mask(
    *,
    field_kind: str,
    H: int,
    W: int,
    pad_to_hw,
    pad_multiple,
    in_ch: int,
    device: torch.device,
):
    if field_kind == "uv_faces":
        valid_np = build_face_valid_masks(
            H,
            W,
            pad_to_hw=pad_to_hw,
            pad_multiple=pad_multiple,
            dtype=np.float32,
        )
    elif field_kind == "uv_faces_p":
        # sample-specific obstacle masking is required; build this inside the loop
        return None
    else:
        return None

    valid_t = torch.from_numpy(valid_np).to(device=device, dtype=torch.float32)
    if valid_t.shape[0] != in_ch:
        raise ValueError(f"valid mask channels {valid_t.shape[0]} != input channels {in_ch}")
    return valid_t

def compute_masked_metrics(
    pred: torch.Tensor,   # (B,C,T,H,W)
    target: torch.Tensor, # (B,C,T,H,W)
    *,
    valid_mask: torch.Tensor | None,  # (C,H,W) or None
    channel_names: list[str],
) -> dict:
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: pred={pred.shape} target={target.shape}")

    B, C, T, H, W = pred.shape

    if valid_mask is None:
        w = torch.ones((1, C, 1, H, W), device=pred.device, dtype=pred.dtype)
    else:
        w = valid_mask.to(device=pred.device, dtype=pred.dtype).unsqueeze(0).unsqueeze(2)  # (1,C,1,H,W)

    w = w.expand(B, C, T, H, W)
    diff = pred - target

    denom = w.sum().clamp_min(1.0)
    mse = ((diff ** 2) * w).sum() / denom
    mae = (diff.abs() * w).sum() / denom

    out = {
        "mse": float(mse.detach().cpu()),
        "mae": float(mae.detach().cpu()),
    }

    for c, name in enumerate(channel_names):
        wc = w[:, c:c+1]
        dc = diff[:, c:c+1]
        denom_c = wc.sum().clamp_min(1.0)
        mse_c = ((dc ** 2) * wc).sum() / denom_c
        mae_c = (dc.abs() * wc).sum() / denom_c
        out[f"mse_{name}"] = float(mse_c.detach().cpu())
        out[f"mae_{name}"] = float(mae_c.detach().cpu())

    return out

CHANNEL_NAMES_DEFAULT = [
    "u",
    "v",
    "p",
]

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

def load_dm_state_dict(model: torch.nn.Module, state_dict: dict):
    model.load_state_dict(state_dict, strict=True)
    print("[load_state_dict] loaded current EDM model keys")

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

def assert_cond_ok(cond: Dict[str, torch.Tensor], cond_map_channels: int, cond_vec_dim: int):
    assert "maps" in cond and "vec" in cond, f"cond keys={list(cond.keys())}"
    assert cond["maps"].ndim == 4, cond["maps"].shape
    assert cond["vec"].ndim == 2, cond["vec"].shape
    assert cond["maps"].shape[1] == cond_map_channels, (cond["maps"].shape, cond_map_channels)
    assert cond["vec"].shape[1] == cond_vec_dim, (cond["vec"].shape, cond_vec_dim)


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


def adapt_cond_to_dims(cond: Dict[str, torch.Tensor], cond_map_channels: int, cond_vec_dim: int) -> Dict[str, torch.Tensor]:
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

def to_np_tchw(x: torch.Tensor) -> np.ndarray:
    # (1,C,T,H,W) -> (T,C,H,W)
    return (
        x[0]
        .detach()
        .cpu()
        .numpy()
        .transpose(1, 0, 2, 3)
        .astype(np.float32)
    )

def choose_indices(
    pool: np.ndarray,
    n: int,
    seed: int,
) -> list[int]:
    rng = np.random.default_rng(seed)
    pool = np.asarray(pool, dtype=np.int64)
    if len(pool) == 0:
        raise RuntimeError("Index pool is empty")
    n = min(int(n), len(pool))
    return rng.choice(pool, size=n, replace=False).tolist()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dm_ckpt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="")

    ap.add_argument("--data_root", type=str, default="data/ns2d")
    ap.add_argument("--cache_name", type=str, default="")
    ap.add_argument("--B", type=int, default=4096)
    ap.add_argument("--H", type=int, default=128)
    ap.add_argument("--W", type=int, default=128)
    ap.add_argument("--T", type=int, default=32)

    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--rho", type=float, default=7.0)
    ap.add_argument("--sigma_recon", type=float, default=1.0)

    ap.add_argument("--generation_chunk_size", type=int, default=8)
    ap.add_argument("--use_multiprocessing", action="store_true")

    args = ap.parse_args()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    dm = torch.load(args.dm_ckpt, map_location="cpu", weights_only=False)

    if not args.out_dir:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.out_dir = os.path.join("outputs", "dm_ns_samples", run_id)
    os.makedirs(args.out_dir, exist_ok=True)

    vae_ckpt_path = dm["vae_ckpt"]
    vae_raw = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)

    scaler_meta = dm.get("field_scaler", None)
    if scaler_meta is not None and "mode" in scaler_meta and "scale" in scaler_meta:
        scaler = FieldScaler(
            mode=str(scaler_meta["mode"]).lower(),
            scale=np.asarray(scaler_meta["scale"], dtype=np.float32),
            eps=float(scaler_meta["eps"]),
        )
        scaler_meta = {
            "mode": str(scaler_meta["mode"]).lower(),
            "scale": np.asarray(scaler_meta["scale"], dtype=np.float32),
            "eps": float(scaler_meta["eps"]),
            "scale_est_mode": str(scaler_meta.get("scale_est_mode", "unknown")),
        }
    else:
        scaler, scaler_meta = load_field_scaler_from_ckpt(vae_raw)

    print(
        "[field_scaler] "
        f"mode={scaler_meta['mode']} "
        f"scale={scaler_meta['scale'].tolist()} "
        f"eps={scaler_meta['eps']:.1e}"
    )

    cache_name = (
        args.cache_name
        or dm.get("cache_name", "")
        or vae_raw.get("cache_name", "")
        or "ns_uvp_obs_v1"
    )

    FIELD_KIND = str(dm.get("field_kind", vae_raw.get("field_kind", "uvp_obs"))).lower()

    FACE_PACK_PAD_TO_HW = dm.get("face_pack_pad_to_hw", vae_raw.get("face_pack_pad_to_hw", None))
    if FACE_PACK_PAD_TO_HW is not None:
        FACE_PACK_PAD_TO_HW = tuple(int(x) for x in FACE_PACK_PAD_TO_HW)

    FACE_PACK_PAD_MULTIPLE = dm.get("face_pack_pad_multiple", vae_raw.get("face_pack_pad_multiple", None))
    if FACE_PACK_PAD_MULTIPLE is not None:
        FACE_PACK_PAD_MULTIPLE = int(FACE_PACK_PAD_MULTIPLE)

    raw_x, raw_mask, raw_sdf, params_list = load_or_generate_ns_data(
        data_root=args.data_root,
        B=args.B,
        T=args.T,
        H=args.H,
        W=args.W,
        cache_name=cache_name,
        field_kind=FIELD_KIND,
        face_pack_pad_to_hw=FACE_PACK_PAD_TO_HW,
        face_pack_pad_multiple=FACE_PACK_PAD_MULTIPLE,
        generation_chunk_size=args.generation_chunk_size,
        seed=0,
        use_multiprocessing=bool(args.use_multiprocessing),
    )

    raw_x = raw_x[: args.B]
    raw_mask = raw_mask[: args.B]
    raw_sdf = raw_sdf[: args.B]
    params_list = params_list[: args.B]

    base_ds = NSLDMDataset(
        raw_x=raw_x,
        raw_mask=raw_mask,
        raw_sdf=raw_sdf,
        params_list=params_list,
        scaler=scaler,
    )

    pool = np.arange(len(base_ds), dtype=np.int64)
    split_path = dm.get("split", {}).get("path", "")

    if args.split != "all" and split_path and os.path.exists(split_path):
        zsplit = np.load(split_path)
        pool = np.asarray(zsplit[args.split], dtype=np.int64)
        print(f"[split] using {args.split} split from {split_path} (n={len(pool)})")
    else:
        print(f"[split] using full dataset pool (n={len(pool)})")

    pick = choose_indices(pool=pool, n=args.n, seed=args.seed)
    print("[pick]", pick)

    def get_one(idx: int):
        dl = DataLoader(
            Subset(base_ds, [int(idx)]),
            batch_size=1,
            shuffle=False,
            collate_fn=collate_fn_ns_ldm,
        )
        x0_uvp_trans, cond = next(iter(dl))
        x0_uvp_trans = x0_uvp_trans.to(device)
        cond = {k: v.to(device) for k, v in cond.items()}
        return x0_uvp_trans, cond

    x_probe, cond_probe = get_one(pick[0])

    in_ch = int(x_probe.shape[1])
    data_cond_map_channels = int(cond_probe["maps"].shape[1])
    data_cond_vec_dim = int(cond_probe["vec"].shape[1])
    cond_map_channels, cond_vec_dim = infer_ns_cond_dims_from_ckpt(dm)

    static_eval_valid_mask = make_eval_mask(
        field_kind=FIELD_KIND,
        H=args.H,
        W=args.W,
        pad_to_hw=FACE_PACK_PAD_TO_HW,
        pad_multiple=FACE_PACK_PAD_MULTIPLE,
        in_ch=in_ch,
        device=device,
    )

    print(
        f"[probe] in_ch={in_ch} "
        f"data_cond_map_channels={data_cond_map_channels} "
        f"data_cond_vec_dim={data_cond_vec_dim} "
        f"model_cond_map_channels={cond_map_channels} "
        f"model_cond_vec_dim={cond_vec_dim}"
    )

    vae = VAE3D(
        latent_dim=64,
        in_ch=in_ch,
        out_ch=in_ch,
        base_ch=32,
        num_downsamples=2,
    ).to(device)
    vae.load_state_dict(vae_raw["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    if FIELD_KIND in {"uv_faces", "uv_faces_p"}:
        H_actual = int(raw_x.shape[-2])
        W_actual = int(raw_x.shape[-1])
    else:
        H_actual = int(args.H)
        W_actual = int(args.W)

    H_lat = H_actual // 4
    W_lat = W_actual // 4
    temb_ch = 512
    sig_embed = SigmaEmbedderSinCos(temb_ch)
    
    attn_resolutions = []
    if H_lat >= 16:
        attn_resolutions.append(16)
    if H_lat >= 8:
        attn_resolutions.append(8)
    
    unet = Unet(
        in_dim=H_lat,
        in_ch=64,
        out_ch=64,
        seq_len=args.T,
        temb_ch=temb_ch,
        sig_embed=sig_embed,
        channels=[64, 128, 128, 128],
        attn_resolutions=[20,10,5],
        num_res_blocks=1,
        dropout=0.1,
        cond_map_channels=cond_map_channels,
        cond_vec_dim=cond_vec_dim,
        cond_adapter_cls=NSCondAdapter,
    ).to(device)

    edm_input_dims = tuple(dm.get("edm", {}).get("input_dims", (64, args.T, H_lat, W_lat)))
    model = EDMPrecond(net=unet, input_dims=edm_input_dims).to(device)
    load_dm_state_dict(model=model, state_dict=dm["state_dict"])
    model.eval()

    norm_lat, unnorm_lat, norm_mode = make_latent_norm_fns(dm, device)
    print("[latent_norm] mode:", norm_mode)

    sigma_min = float(dm["schedule"]["sigma_min"])
    sigma_max = float(dm["schedule"]["sigma_max"])
    sigmas_gen = karras_sigmas(
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        steps=int(args.steps),
        rho=float(args.rho),
        device=device,
    )

    scale_t = torch.as_tensor(
        np.asarray(scaler_meta["scale"], dtype=np.float32),
        dtype=torch.float32,
        device=device,
    )
    inv_mode = str(scaler_meta["mode"]).lower()
    inv_eps = float(scaler_meta["eps"])

    channel_names = dm.get("channel_names", vae_raw.get("field_channel_names", CHANNEL_NAMES_DEFAULT))
    channel_names = [str(x) for x in channel_names]

    manifest = {"items": []}

    for j, idx in enumerate(pick):
        x0_uvp_trans, cond = get_one(idx)
        cond = adapt_cond_to_dims(cond, cond_map_channels=cond_map_channels, cond_vec_dim=cond_vec_dim)
        assert_cond_ok(cond, cond_map_channels=cond_map_channels, cond_vec_dim=cond_vec_dim)

        meta = params_list[int(idx)]
        real_index = int(idx)
        if FIELD_KIND == "uv_faces_p":
            sample_eval_valid_mask = torch.from_numpy(
                pack_uv_faces_p_valid_mask_from_obstacle_mask(
                    raw_mask[real_index, 0].astype(bool),
                    pad_to_hw=FACE_PACK_PAD_TO_HW,
                    pad_multiple=FACE_PACK_PAD_MULTIPLE,
                    dtype=np.float32,
                )
            ).to(device=device, dtype=torch.float32)
        else:
            sample_eval_valid_mask = static_eval_valid_mask
        dt_frame = float(meta.get("dt_frame", meta.get("dt_saved", 1.0)))
        save_stride = int(meta.get("save_stride", -1))

        with torch.no_grad():
            mu, _ = vae.encoder(x0_uvp_trans)
            z0_raw = mu.float()

        z0 = norm_lat(z0_raw)

        # -------- generation from pure noise --------
        xt0 = torch.randn_like(z0) * sigmas_gen[0]
        z_gen = edm_heun_sampler(
            model=model,
            sigmas=sigmas_gen,
            xt=xt0,
            cond=cond,
        )
        z_gen_raw = unnorm_lat(z_gen)

        with torch.no_grad():
            x_gen_trans = vae.decoder(z_gen_raw).float()

        x_gt_phys = inverse_transform_tensor(
            x0_uvp_trans, mode=inv_mode, scale_t=scale_t, eps=inv_eps
        )
        x_gen_phys = inverse_transform_tensor(
            x_gen_trans, mode=inv_mode, scale_t=scale_t, eps=inv_eps
        )

        gen_metrics_trans = compute_masked_metrics(
            x_gen_trans, x0_uvp_trans,
            valid_mask=sample_eval_valid_mask,
            channel_names=channel_names,
        )
        gen_metrics_phys = compute_masked_metrics(
            x_gen_phys, x_gt_phys,
            valid_mask=sample_eval_valid_mask,
            channel_names=channel_names,
        )

        print(f"[gen phys] idx={real_index} mse={gen_metrics_phys['mse']:.6e} mae={gen_metrics_phys['mae']:.6e}")

        out_gen = f"gen_idx{real_index:05d}_{j:03d}.npz"
        np.savez_compressed(
            os.path.join(args.out_dir, out_gen),
            x_gt_trans=to_np_tchw(x0_uvp_trans),
            x_pred_trans=to_np_tchw(x_gen_trans),
            x_gt_phys=to_np_tchw(x_gt_phys),
            x_pred_phys=to_np_tchw(x_gen_phys),
            uvp_gt_trans=to_np_tchw(x0_uvp_trans),   # keep for compatibility for now
            uvp_pred_trans=to_np_tchw(x_gen_trans),
            uvp_gt_phys=to_np_tchw(x_gt_phys),
            uvp_pred_phys=to_np_tchw(x_gen_phys),
            mask=raw_mask[real_index].astype(np.uint8),
            sdf=raw_sdf[real_index].astype(np.float32),
            real_index=real_index,
            dt_frame=dt_frame,
            save_stride=save_stride,
            mode="gen",
            sigma_max=float(sigma_max),
            steps=int(args.steps),
            rho=float(args.rho),
            channel_names=np.asarray(channel_names),
        )
        print("[save]", os.path.join(args.out_dir, out_gen))
        manifest["items"].append({
            "npz": out_gen,
            "real_index": real_index,
            "dt_frame": dt_frame,
            "save_stride": save_stride,
            "mode": "gen",
            "sigma_max": float(sigma_max),
            "steps": int(args.steps),
            "rho": float(args.rho),
            "metrics_trans": gen_metrics_trans,
            "metrics_phys": gen_metrics_phys,
        })

        # -------- reconstruction --------
        sigma_recon = float(args.sigma_recon)
        sigmas_recon = karras_sigmas(
            sigma_min=sigma_min,
            sigma_max=sigma_recon,
            steps=int(args.steps),
            rho=float(args.rho),
            device=device,
        )

        eps = torch.randn_like(z0)
        xt_recon0 = z0 + sigmas_recon[0] * eps

        z_rec = edm_heun_sampler(
            model=model,
            sigmas=sigmas_recon,
            xt=xt_recon0,
            cond=cond,
        )
        z_rec_raw = unnorm_lat(z_rec)

        with torch.no_grad():
            x_rec_trans = vae.decoder(z_rec_raw).float()

        x_rec_phys = inverse_transform_tensor(
            x_rec_trans, mode=inv_mode, scale_t=scale_t, eps=inv_eps
        )

        rec_metrics_trans = compute_masked_metrics(
            x_rec_trans, x0_uvp_trans,
            valid_mask=sample_eval_valid_mask,
            channel_names=channel_names,
        )
        rec_metrics_phys = compute_masked_metrics(
            x_rec_phys, x_gt_phys,
            valid_mask=sample_eval_valid_mask,
            channel_names=channel_names,
        )

        print(f"[rec phys] idx={real_index} mse={rec_metrics_phys['mse']:.6e} mae={rec_metrics_phys['mae']:.6e}")

        out_rec = f"recon_idx{real_index:05d}_{j:03d}_sig{sigma_recon:g}.npz"
        np.savez_compressed(
            os.path.join(args.out_dir, out_rec),
            x_gt_trans=to_np_tchw(x0_uvp_trans),
            x_pred_trans=to_np_tchw(x_rec_trans),
            x_gt_phys=to_np_tchw(x_gt_phys),
            x_pred_phys=to_np_tchw(x_rec_phys),
            uvp_gt_trans=to_np_tchw(x0_uvp_trans),   # keep for compatibility for now
            uvp_pred_trans=to_np_tchw(x_rec_trans),
            uvp_gt_phys=to_np_tchw(x_gt_phys),
            uvp_pred_phys=to_np_tchw(x_rec_phys),
            mask=raw_mask[real_index].astype(np.uint8),
            sdf=raw_sdf[real_index].astype(np.float32),
            real_index=real_index,
            dt_frame=dt_frame,
            save_stride=save_stride,
            mode="recon",
            sigma_used=float(sigma_recon),
            sigma_max=float(sigma_max),
            steps=int(args.steps),
            rho=float(args.rho),
            channel_names=np.asarray(channel_names),
        )
        print("[save]", os.path.join(args.out_dir, out_rec))
        manifest["items"].append({
            "npz": out_rec,
            "real_index": real_index,
            "dt_frame": dt_frame,
            "save_stride": save_stride,
            "mode": "recon",
            "sigma_used": float(sigma_recon),
            "sigma_max": float(sigma_max),
            "steps": int(args.steps),
            "rho": float(args.rho),
            "metrics_trans": rec_metrics_trans,
            "metrics_phys": rec_metrics_phys,
        })

    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("[done] wrote", os.path.join(args.out_dir, "manifest.json"))

if __name__ == "__main__":
    main()