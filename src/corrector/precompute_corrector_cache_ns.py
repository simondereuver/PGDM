from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.ns_dataloader import (
    load_or_generate_ns_data,
    NSLDMDataset,
    FieldScaler,
    collate_fn_ns_ldm,
)
from src.diffusion.VAE import VAE3D
from src.diffusion.model_unet import Unet
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.conditioning import NSCondAdapter
from src.diffusion.diffusion import edm_heun_sampler


def load_field_scaler_from_ckpt(ckpt: dict) -> tuple[FieldScaler, dict]:
    if "field_scaler" in ckpt:
        m = ckpt["field_scaler"]
        scaler = FieldScaler(
            mode=str(m["mode"]).lower(),
            scale=np.asarray(m["scale"], dtype=np.float32),
            eps=float(m["eps"]),
        )
        return scaler, {
            "mode": str(m["mode"]).lower(),
            "scale": np.asarray(m["scale"], dtype=np.float32),
            "eps": float(m["eps"]),
            "scale_est_mode": str(m.get("scale_est_mode", "p99")).lower(),
        }

    if "field_scales" not in ckpt:
        raise KeyError("Checkpoint missing field scaling metadata")

    scaler = FieldScaler(
        mode=str(ckpt.get("field_transform_mode", "asinh")).lower(),
        scale=np.asarray(ckpt["field_scales"], dtype=np.float32),
        eps=float(ckpt.get("field_scaler_eps", 1e-12)),
    )
    return scaler, {
        "mode": scaler.mode,
        "scale": np.asarray(scaler.scale, dtype=np.float32),
        "eps": float(scaler.eps),
        "scale_est_mode": str(ckpt.get("scale_est_mode", "p99")).lower(),
    }


def inverse_field_transform_torch(
    x_trans: torch.Tensor,
    *,
    mode: str,
    scale: np.ndarray,
    eps: float,
) -> torch.Tensor:
    mode = str(mode).lower()
    scale_t = torch.as_tensor(scale, dtype=x_trans.dtype, device=x_trans.device).view(1, -1, 1, 1, 1)
    denom = scale_t + float(eps)

    if mode in {"linear", "std"}:
        return x_trans * denom
    if mode == "asinh":
        return torch.sinh(x_trans) * denom
    raise ValueError(f"Unknown field transform mode: {mode}")


def make_latent_unnorm_fn(dm_ckpt: dict, device: torch.device):
    ln = dm_ckpt["latent_norm"]
    mode = str(ln["mode"]).lower()

    if mode == "per_channel":
        mean_c = torch.as_tensor(ln["per_channel"]["mean_c"], dtype=torch.float32, device=device)
        std_c = torch.as_tensor(ln["per_channel"]["std_c"], dtype=torch.float32, device=device).clamp_min(1e-6)

        def unnorm(z_n: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_n.ndim - 2)
            return z_n * std_c.view(view) + mean_c.view(view)

        return unnorm

    mean = float(ln["global"]["mean"])
    std = max(float(ln["global"]["std"]), 1e-6)

    def unnorm(z_n: torch.Tensor) -> torch.Tensor:
        return z_n * std + mean

    return unnorm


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


def adapt_cond_to_dims(cond: dict[str, torch.Tensor], cond_map_channels: int, cond_vec_dim: int) -> dict[str, torch.Tensor]:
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


def karras_sigmas(sigma_min: float, sigma_max: float, steps: int, rho: float, device) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be > 0")
    ramp = torch.linspace(0, 1, steps, device=device)
    inv_rho = 1.0 / rho
    sig = (sigma_max ** inv_rho + ramp * (sigma_min ** inv_rho - sigma_max ** inv_rho)) ** rho
    return torch.cat([sig, sig.new_zeros(1)], dim=0)


def build_dm(dm_ckpt_path: str, device: torch.device):
    dm_ckpt = torch.load(dm_ckpt_path, map_location="cpu", weights_only=False)

    field_kind = str(dm_ckpt.get("field_kind", "uv_faces_p")).lower()
    if field_kind != "uv_faces_p":
        raise ValueError(
            f"This precompute script currently supports field_kind='uv_faces_p' only, got '{field_kind}'"
        )

    T = int(dm_ckpt["T"])
    input_dims = tuple(dm_ckpt["edm"]["input_dims"])   # (latent_dim, T, H_lat, W_lat)
    latent_dim = int(input_dims[0])
    latent_hw = int(input_dims[2])
    cond_map_channels, cond_vec_dim = infer_ns_cond_dims_from_ckpt(dm_ckpt)
    unet_channels = infer_unet_channels_from_dm_ckpt(dm_ckpt)

    sig_embed = SigmaEmbedderSinCos(512)
    unet = Unet(
        in_dim=latent_hw,
        in_ch=latent_dim,
        out_ch=latent_dim,
        seq_len=T,
        temb_ch=512,
        sig_embed=sig_embed,
        channels=unet_channels,
        attn_resolutions=[20, 10, 5],
        num_res_blocks=1,
        dropout=0.1,
        cond_map_channels=cond_map_channels,
        cond_vec_dim=cond_vec_dim,
        cond_adapter_cls=NSCondAdapter,
    ).to(device)

    model = EDMPrecond(
        net=unet,
        input_dims=input_dims,
    ).to(device)

    model.load_state_dict(dm_ckpt["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return model, dm_ckpt


def build_vae(vae_ckpt_path: str, device: torch.device):
    vae_ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)

    field_kind = str(vae_ckpt.get("field_kind", "uv_faces_p")).lower()
    if field_kind != "uv_faces_p":
        raise ValueError(
            f"This precompute script currently expects a uv_faces_p VAE checkpoint, got '{field_kind}'"
        )

    vae_arch = infer_vae_arch_from_ckpt(vae_ckpt)
    vae = VAE3D(
        latent_dim=vae_arch["latent_dim"],
        in_ch=vae_arch["in_ch"],
        out_ch=vae_arch["out_ch"],
        base_ch=vae_arch["base_ch"],
        num_downsamples=vae_arch["num_downsamples"],
    ).to(device)
    vae.load_state_dict(vae_ckpt["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    return vae, vae_ckpt


def packed_uv_faces_p_bcthw_to_native_canvas(
    x_bcthw: torch.Tensor,
    H: int,
    W: int,
) -> torch.Tensor:
    """
    x_bcthw: (B,3,T,Hp,Wp) packed uv_faces_p in physical space
    returns: (B,3,T,H+1,W+1) native common canvas
      ch0 = u_faces in [:H,:W+1]
      ch1 = v_faces in [:H+1,:W]
      ch2 = p_center in [:H,:W]
    """
    if x_bcthw.ndim != 5:
        raise ValueError(f"x_bcthw must be (B,C,T,H,W), got {tuple(x_bcthw.shape)}")
    if x_bcthw.shape[1] != 3:
        raise ValueError(f"Expected 3 channels for uv_faces_p, got {x_bcthw.shape[1]}")

    B, C, T, Hp, Wp = x_bcthw.shape
    if Hp < (H + 1) or Wp < (W + 1):
        raise ValueError(
            f"Packed canvas too small: got {(Hp, Wp)}, need at least {(H + 1, W + 1)}"
        )

    xt = x_bcthw.permute(0, 2, 1, 3, 4).contiguous()  # (B,T,3,Hp,Wp)

    u_faces = xt[:, :, 0, :H, :W + 1]      # (B,T,H,W+1)
    v_faces = xt[:, :, 1, :H + 1, :W]      # (B,T,H+1,W)
    p_center = xt[:, :, 2, :H, :W]         # (B,T,H,W)

    out = torch.zeros((B, T, 3, H + 1, W + 1), dtype=x_bcthw.dtype, device=x_bcthw.device)
    out[:, :, 0, :H, :W + 1] = u_faces
    out[:, :, 1, :H + 1, :W] = v_faces
    out[:, :, 2, :H, :W] = p_center

    return out.permute(0, 2, 1, 3, 4).contiguous()    # (B,3,T,H+1,W+1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dm_ckpt", type=str, default="checkpoints/unet3d_ns_lat64_20260417-054400.pt")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--B", type=int, default=4096)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--karras_rho", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=8)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running:", __file__)
    print("Using device:", device)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass

    model, dm_ckpt = build_dm(args.dm_ckpt, device=device)
    cond_map_channels, cond_vec_dim = infer_ns_cond_dims_from_ckpt(dm_ckpt)

    vae_ckpt_path = dm_ckpt["vae_ckpt"]
    vae, vae_ckpt = build_vae(vae_ckpt_path, device=device)

    scaler, scaler_meta = load_field_scaler_from_ckpt(dm_ckpt if "field_scaler" in dm_ckpt else vae_ckpt)
    latent_unnorm = make_latent_unnorm_fn(dm_ckpt, device=device)

    H = int(dm_ckpt["H"])
    W = int(dm_ckpt["W"])
    T = int(dm_ckpt["T"])
    field_kind = str(dm_ckpt.get("field_kind", "uv_faces_p")).lower()
    if field_kind != "uv_faces_p":
        raise ValueError(f"Expected field_kind='uv_faces_p', got '{field_kind}'")

    B_full = int(dm_ckpt["split"]["n"])
    B_data = min(int(args.B), B_full)

    cache_name = str(dm_ckpt.get("cache_name", "ns_uv_faces_p"))
    face_pack_pad_to_hw = dm_ckpt.get("face_pack_pad_to_hw", None)
    if face_pack_pad_to_hw is not None:
        face_pack_pad_to_hw = (int(face_pack_pad_to_hw[0]), int(face_pack_pad_to_hw[1]))
    face_pack_pad_multiple = dm_ckpt.get("face_pack_pad_multiple", None)
    if face_pack_pad_multiple is not None:
        face_pack_pad_multiple = int(face_pack_pad_multiple)

    raw_x, raw_mask, raw_sdf, params_list = load_or_generate_ns_data(
        data_root="data/ns2d",
        B=B_full,
        T=T,
        H=H,
        W=W,
        cache_name=cache_name,
        field_kind=field_kind,
        face_pack_pad_to_hw=face_pack_pad_to_hw,
        face_pack_pad_multiple=face_pack_pad_multiple,
        generation_chunk_size=8,
        seed=0,
        use_multiprocessing=False,
    )

    raw_x = raw_x[:B_data]
    raw_mask = raw_mask[:B_data]
    raw_sdf = raw_sdf[:B_data]
    params_list = params_list[:B_data]

    base_ds = NSLDMDataset(
        raw_x=raw_x,
        raw_mask=raw_mask,
        raw_sdf=raw_sdf,
        params_list=params_list,
        scaler=scaler,
    )

    dl = DataLoader(
        base_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
        collate_fn=collate_fn_ns_ldm,
    )

    os.makedirs(args.out_dir, exist_ok=True)

    field_pred_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "field_pred_phys.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 3, T, H + 1, W + 1),
    )
    field_gt_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "field_gt_phys.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 3, T, H + 1, W + 1),
    )
    cond_maps_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "cond_maps.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, cond_map_channels, H, W),
    )
    cond_vec_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "cond_vec.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, cond_vec_dim),
    )
    raw_mask_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "raw_mask.npy"),
        mode="w+",
        dtype=np.uint8,
        shape=(B_data, 1, H, W),
    )
    raw_sdf_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "raw_sdf.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 1, H, W),
    )
    orig_u_in_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "orig_u_in.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 1),
    )
    orig_mu_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "orig_mu.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 1),
    )
    orig_rho_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "orig_rho.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 1),
    )

    sigmas = karras_sigmas(
        sigma_min=float(dm_ckpt["schedule"]["sigma_min"]),
        sigma_max=float(dm_ckpt["schedule"]["sigma_max"]),
        steps=int(args.steps),
        rho=float(args.karras_rho),
        device=device,
    )

    split_path = str(dm_ckpt["split"]["path"])
    if not os.path.exists(split_path):
        raise FileNotFoundError(f"Missing split file referenced by DM ckpt: {split_path}")

    zsplit = np.load(split_path)
    train_idx = zsplit["train"]
    val_idx = zsplit["val"]
    test_idx = zsplit["test"]

    train_idx = train_idx[train_idx < B_data]
    val_idx = val_idx[val_idx < B_data]
    test_idx = test_idx[test_idx < B_data]

    np.savez(
        os.path.join(args.out_dir, "splits.npz"),
        train=train_idx,
        val=val_idx,
        test=test_idx,
    )

    cursor = 0
    latent_input_dims = tuple(dm_ckpt["edm"]["input_dims"])  # (latent_dim,T,H_lat,W_lat)

    with torch.no_grad():
        for batch_idx, batch in enumerate(dl):
            x0_trans, cond = batch
            bsz = x0_trans.shape[0]

            x0_trans = x0_trans.to(device, non_blocking=True)
            cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}
            cond = adapt_cond_to_dims(cond, cond_map_channels=cond_map_channels, cond_vec_dim=cond_vec_dim)

            xt0 = torch.randn((bsz, *latent_input_dims), device=device) * sigmas[0]
            z_gen = edm_heun_sampler(
                model=model,
                sigmas=sigmas,
                xt=xt0,
                cond=cond,
            )
            z_gen_raw = latent_unnorm(z_gen)
            x_pred_trans = vae.decoder(z_gen_raw).float()  # (B,3,T,Hp,Wp)

            x_pred_phys_packed = inverse_field_transform_torch(
                x_pred_trans,
                mode=scaler_meta["mode"],
                scale=scaler_meta["scale"],
                eps=scaler_meta["eps"],
            )
            x_gt_phys_packed = inverse_field_transform_torch(
                x0_trans,
                mode=scaler_meta["mode"],
                scale=scaler_meta["scale"],
                eps=scaler_meta["eps"],
            )

            field_pred_phys = packed_uv_faces_p_bcthw_to_native_canvas(x_pred_phys_packed, H=H, W=W)
            field_gt_phys = packed_uv_faces_p_bcthw_to_native_canvas(x_gt_phys_packed, H=H, W=W)

            sl = slice(cursor, cursor + bsz)
            field_pred_mm[sl] = field_pred_phys.detach().cpu().numpy().astype(np.float32)
            field_gt_mm[sl] = field_gt_phys.detach().cpu().numpy().astype(np.float32)
            cond_maps_mm[sl] = cond["maps"].detach().cpu().numpy().astype(np.float32)
            cond_vec_mm[sl] = cond["vec"].detach().cpu().numpy().astype(np.float32)
            raw_mask_mm[sl] = raw_mask[cursor:cursor + bsz].astype(np.uint8)
            raw_sdf_mm[sl] = raw_sdf[cursor:cursor + bsz].astype(np.float32)

            params_chunk = params_list[cursor:cursor + bsz]
            orig_u_in_mm[sl, 0] = np.asarray([float(p.get("u_in_max", 1.0)) for p in params_chunk], dtype=np.float32)
            orig_mu_mm[sl, 0] = np.asarray([float(p.get("mu", 1.0e-3)) for p in params_chunk], dtype=np.float32)
            orig_rho_mm[sl, 0] = np.asarray([float(p.get("rho", 1.0)) for p in params_chunk], dtype=np.float32)

            cursor += bsz
            print(f"[cache] {cursor}/{B_data}")

            del x0_trans, cond, xt0, z_gen, z_gen_raw, x_pred_trans
            del x_pred_phys_packed, x_gt_phys_packed, field_pred_phys, field_gt_phys
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    field_pred_mm.flush()
    field_gt_mm.flush()
    cond_maps_mm.flush()
    cond_vec_mm.flush()
    raw_mask_mm.flush()
    raw_sdf_mm.flush()
    orig_u_in_mm.flush()
    orig_mu_mm.flush()
    orig_rho_mm.flush()

    with open(os.path.join(args.out_dir, "meta.pkl"), "wb") as f:
        pickle.dump(
            {
                "B": B_data,
                "H": H,
                "W": W,
                "T": T,
                "field_kind": field_kind,
                "native_canvas_hw": (H + 1, W + 1),
                "steps": int(args.steps),
                "karras_rho": float(args.karras_rho),
                "dm_ckpt": args.dm_ckpt,
                "vae_ckpt": vae_ckpt_path,
                "scaler_meta": scaler_meta,
                "dx": float(params_list[0].get("dx", 1.0 / W)),
                "dy": float(params_list[0].get("dy", 1.0 / H)),
                "dt_frame": float(params_list[0].get("dt_frame", 1.0)),
                "dt_base": float(params_list[0].get("dt_base", 1.0)),
                "save_stride": int(params_list[0].get("save_stride", 1)),
                "lx": float(params_list[0].get("lx", 4.0)),
                "ly": float(params_list[0].get("ly", 1.0)),
                "cache_name": cache_name,
                "face_pack_pad_to_hw": face_pack_pad_to_hw,
                "face_pack_pad_multiple": face_pack_pad_multiple,
                "cond_map_channels": int(cond_map_channels),
                "cond_vec_dim": int(cond_vec_dim),
            },
            f,
        )

    print("[done] cache written to", args.out_dir)


if __name__ == "__main__":
    main()