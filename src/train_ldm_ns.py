# src/train_ldm_ns.py
import os
import argparse
import numpy as np
import torch
from accelerate import Accelerator
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, Subset

from src.data.ns_dataloader import (
    load_or_generate_ns_data,
    NSLDMDataset,
    FieldScaler,
    collate_fn_ns_ldm,
    NS_COND_MAP_NAMES,
    NS_COND_VEC_NAMES,
)
from src.data.latent_scaling import estimate_latent_norm_stats

from src.diffusion.VAE import VAE3D
from src.diffusion.model_unet import Unet
from src.diffusion.conditioning import NSCondAdapter
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.diffusion import training_loop, ScheduleLogLinear, edm_heun_sampler
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.diffusion_interface import LossConfig

from src.training_analytics.cond_probe import (
    compute_cond_sensitivity_metrics_sigma_binned,
    compute_collapse_metrics_sigma_binned,
)


def infer_vae_arch_from_ckpt(ckpt: dict) -> dict:
    """
    Infer VAE architecture from checkpoint metadata, with safe fallbacks from state_dict.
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
        # NS VAE variants in this repo use same in/out channel count.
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


@torch.no_grad()
def validate_recon_subset(
    *,
    model,
    vae,
    loader,
    device,
    inv_transform_fn,
    latent_mean_c_t,
    latent_std_c_t,
    latent_mean,
    latent_std,
    use_per_channel_norm: bool,
    sigma_min: float,
    sigma_recon: float = 1.0,
    steps: int = 40,
    rho: float = 7.0,
    max_batches: int = 4,
    channel_names: list[str] | None = None,
):
    def norm_lat(z_raw: torch.Tensor) -> torch.Tensor:
        if use_per_channel_norm:
            view = (1, -1) + (1,) * (z_raw.ndim - 2)
            return (z_raw - latent_mean_c_t.view(view)) / latent_std_c_t.view(view)
        return (z_raw - float(latent_mean)) / float(latent_std)

    def unnorm_lat(z_n: torch.Tensor) -> torch.Tensor:
        if use_per_channel_norm:
            view = (1, -1) + (1,) * (z_n.ndim - 2)
            return z_n * latent_std_c_t.view(view) + latent_mean_c_t.view(view)
        return z_n * float(latent_std) + float(latent_mean)

    def karras_sigmas(sigma_min: float, sigma_max: float, steps: int, rho: float, device):
        ramp = torch.linspace(0, 1, steps, device=device)
        inv_rho = 1.0 / rho
        sig = (sigma_max ** inv_rho + ramp * (sigma_min ** inv_rho - sigma_max ** inv_rho)) ** rho
        return torch.cat([sig, sig.new_zeros(1)], dim=0)
    
    if channel_names is None:
        channel_names = [f"ch{i}" for i in range(ch_mse.shape[0])]
    
    sigmas = karras_sigmas(float(sigma_min), float(sigma_recon), int(steps), float(rho), device)

    metrics_all = []
    for bi, (x0_trans, cond) in enumerate(loader):
        if bi >= max_batches:
            break

        x0_trans = x0_trans.to(device, non_blocking=True)
        cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}

        mu, _ = vae.encoder(x0_trans)
        z0 = norm_lat(mu.float())

        eps = torch.randn_like(z0)
        xt0 = z0 + sigmas[0] * eps
        z_rec = edm_heun_sampler(model=model, sigmas=sigmas, xt=xt0, cond=cond)

        x_rec_trans = vae.decoder(unnorm_lat(z_rec)).float()

        x_gt_phys = inv_transform_fn(x0_trans)
        x_rec_phys = inv_transform_fn(x_rec_trans)

        diff = x_rec_phys - x_gt_phys
        mse = float(torch.mean(diff ** 2).detach().cpu())
        mae = float(torch.mean(torch.abs(diff)).detach().cpu())
        ch_mse = torch.mean(diff ** 2, dim=(0, 2, 3, 4)).detach().cpu().numpy()
        metrics = {
            "mse": mse,
            "mae": mae,
        }
        for ci, cname in enumerate(channel_names):
            metrics[f"mse_{cname}"] = float(ch_mse[ci])
        metrics_all.append(metrics)

    if not metrics_all:
        return {}

    keys = sorted(metrics_all[0].keys())
    out = {}
    for k in keys:
        vals = [float(m[k]) for m in metrics_all if k in m and np.isfinite(m[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out

def make_or_load_split_indices(
    *,
    n: int,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    seed: int = 42,
    save_path: str | None = None,
):
    assert 0 < train_frac < 1
    assert 0 < val_frac < 1
    assert train_frac + val_frac < 1

    if save_path is not None and os.path.exists(save_path):
        z = np.load(save_path)
        return z["train"], z["val"], z["test"]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)

    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    idx_train = perm[:n_train]
    idx_val = perm[n_train:n_train + n_val]
    idx_test = perm[n_train + n_val:]

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savez(save_path, train=idx_train, val=idx_val, test=idx_test)

    return idx_train, idx_val, idx_test


def load_field_scaler_from_vae_ckpt(ckpt: dict) -> tuple[FieldScaler, dict]:
    """
    Returns:
      scaler: FieldScaler(mode, scale, eps)
      meta: dict for logging/saving
    """
    def _first_present(*keys, default=None):
        for k in keys:
            if k in ckpt and ckpt[k] is not None:
                return ckpt[k]
        return default

    # mode key
    mode = _first_present("field_transform_mode", "flux_transform_mode", "flux_scale_mode", default="asinh")
    mode = str(mode).lower()

    # scale key
    scale = _first_present("field_scale", "field_scales", "flux_scale", default=None)
    if scale is None:
        raise KeyError(
            "NS VAE checkpoint missing scale. Expected one of: "
            "field_scale | field_scales | flux_scale"
        )

    scale = np.asarray(scale, dtype=np.float32)
    if scale.ndim == 0:
        # allow scalar, but NS should usually be (3,)
        scale = scale.reshape(1)

    eps = float(_first_present("field_scaler_eps", "flux_scaler_eps", default=1e-12))

    scale_est_mode = _first_present(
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


def make_subset_loader(
    base_ds,
    indices: np.ndarray,
    *,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    drop_last: bool,
):
    subset = Subset(base_ds, indices.tolist())
    dl = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
        collate_fn=collate_fn_ns_ldm,
    )
    return subset, dl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae_ckpt", type=str, default="checkpoints/vae_ns/20260414-212918/vae_ns_last.pt")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--x0_aux_weight", type=float, default=0.5)
    ap.add_argument("--ch_w_u", type=float, default=1.0)
    ap.add_argument("--ch_w_v", type=float, default=1.0)
    ap.add_argument("--ch_w_p", type=float, default=2.5)
    ap.add_argument("--cond_probe_every", type=int, default=500)
    ap.add_argument("--unet_base_ch", type=int, default=64)
    ap.add_argument("--unet_multipliers", type=str, default="1,2,2,2")
    ap.add_argument("--unet_dropout", type=float, default=0.1)
    args = ap.parse_args()

    # ------------------
    # Data config
    # ------------------
    H = W = 128
    T = 32
    B = 4096
    train_B = 4096

    TRAIN_FRAC = 0.8
    VAL_FRAC = 0.1
    SPLIT_SEED = 42

    FIELD_KIND = "uv_faces_p"
    channel_names = ["u_face", "v_face", "p_center"]

    FACE_PACK_PAD_TO_HW = (160, 160)
    FACE_PACK_PAD_MULTIPLE = None

    # latent normalization
    USE_PER_CHANNEL_NORM = True
    LAT_NORM_BATCHES = 200

    # cond probe
    COND_PROBE_EVERY = int(args.cond_probe_every)
    COND_PROBE_BATCH_CAP = 32

    PHYS_W_TARGET = 0.15
    PHYS_WARMUP_STEPS = 5000
    SIGMA_PHYS_MAX = 2.0
    X0_AUX_WEIGHT = float(args.x0_aux_weight)

    epochs = int(args.epochs)

    if not (
        abs(float(args.ch_w_u) - 1.0) < 1e-12
        and abs(float(args.ch_w_v) - 1.0) < 1e-12
        and abs(float(args.ch_w_p) - 1.0) < 1e-12
    ):
        print(
            "[warn] --ch_w_u/--ch_w_v/--ch_w_p are physical-space channel weights, "
            "but train_ldm_ns optimizes latent channels. These flags are ignored in latent training."
        )

    # Load/generate active NS DM dataset (uv_faces_p only).
    cache_name = "ns_uv_faces_p_pad160_varnu_re080_250_u055_090_r075_105_ss1"

    raw_x, raw_mask, raw_sdf, params_list = load_or_generate_ns_data(
        data_root="data/ns2d",
        B=B,
        T=T,
        H=H,
        W=W,
        cache_name=cache_name,
        field_kind=FIELD_KIND,
        face_pack_pad_to_hw=FACE_PACK_PAD_TO_HW,
        face_pack_pad_multiple=FACE_PACK_PAD_MULTIPLE,
        generation_chunk_size=8,
        seed=0,
        use_multiprocessing=True,
    )

    raw_x = raw_x[:train_B]
    raw_mask = raw_mask[:train_B]
    raw_sdf = raw_sdf[:train_B]
    params_list = params_list[:train_B]

    split_path = os.path.join(
        "data",
        "ns2d",
        "splits",
        f"splits_{cache_name}_{H}x{W}_T{T}_B{train_B}_seed{SPLIT_SEED}.npz",
    )
    idx_train, idx_val, idx_test = make_or_load_split_indices(
        n=train_B,
        train_frac=TRAIN_FRAC,
        val_frac=VAL_FRAC,
        seed=SPLIT_SEED,
        save_path=split_path,
    )
    print(f"[Split] train={len(idx_train)} val={len(idx_val)} test={len(idx_test)}")
    print(f"[Split] path={split_path}")

    # ------------------
    # Load NS VAE + scaler
    # ------------------
    vae_ckpt_path = args.vae_ckpt
    assert os.path.exists(vae_ckpt_path), f"Missing VAE checkpoint: {vae_ckpt_path}"
    ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)

    scaler, scaler_meta = load_field_scaler_from_vae_ckpt(ckpt)
    print(
        "[NS VAE ckpt] "
        f"mode={scaler_meta['mode']} "
        f"scale={scaler_meta['scale'].tolist()} "
        f"scale_est={scaler_meta['scale_est_mode']} "
        f"eps={scaler_meta['eps']:.1e}"
    )

    # ------------------
    # Device / perf knobs
    # ------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device, "| num gpu:", torch.cuda.device_count())

    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print("Enabled TF32 for matmul/cudnn")
        except Exception:
            pass

    vae_arch = infer_vae_arch_from_ckpt(ckpt)
    print(
        "[NS VAE arch] "
        f"latent_dim={vae_arch['latent_dim']} in_ch={vae_arch['in_ch']} out_ch={vae_arch['out_ch']} "
        f"base_ch={vae_arch['base_ch']} num_downsamples={vae_arch['num_downsamples']}"
    )

    vae = VAE3D(
        latent_dim=vae_arch["latent_dim"],
        in_ch=vae_arch["in_ch"],
        out_ch=vae_arch["out_ch"],
        base_ch=vae_arch["base_ch"],
        num_downsamples=vae_arch["num_downsamples"],
    ).to(device)
    vae.load_state_dict(ckpt["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    # ------------------
    # Dataset + loaders
    # ------------------
    batch_size = int(args.batch_size)
    num_workers = int(args.num_workers)
    print(f"Using batch_size={batch_size} num_workers={num_workers}")
    base_ds = NSLDMDataset(
        raw_x=raw_x,
        raw_mask=raw_mask,
        raw_sdf=raw_sdf,
        params_list=params_list,
        scaler=scaler,
    )

    x_probe, cond_probe = base_ds[int(idx_train[0])]
    cond_map_channels = int(cond_probe["maps"].shape[0])
    cond_vec_dim = int(cond_probe["vec"].shape[0])
    print(
        f"[probe] in_ch={int(x_probe.shape[0])} "
        f"cond_map_channels={cond_map_channels} "
        f"cond_vec_dim={cond_vec_dim}"
    )

    train_ds, train_dl = make_subset_loader(
        base_ds, idx_train,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        drop_last=True,
    )
    val_ds, val_dl = make_subset_loader(
        base_ds, idx_val,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        drop_last=False,
    )
    test_ds, test_dl = make_subset_loader(
        base_ds, idx_test,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        drop_last=False,
    )

    # ------------------
    # Latent norm stats
    # ------------------
    def _encode_latents(batch):
        x0_uvp_trans, _cond = batch
        x0_uvp_trans = x0_uvp_trans.to(device, non_blocking=True)
        mu, _ = vae.encoder(x0_uvp_trans)
        return mu.float()

    latent_stats = estimate_latent_norm_stats(
        dl=train_dl,
        encode_fn=_encode_latents,
        device=device,
        n_batches=LAT_NORM_BATCHES,
    )

    latent_mean = latent_stats.global_mean
    latent_std = max(latent_stats.global_std, 1e-6)
    latent_mean_c = latent_stats.mean_c
    latent_std_c = np.maximum(latent_stats.std_c, 1e-6)

    latent_mean_c_t = torch.from_numpy(latent_mean_c).to(device)
    latent_std_c_t = torch.from_numpy(latent_std_c).to(device)

    print(
        f"[latent norm] batches_used={latent_stats.batches_used} latent_shape={latent_stats.latent_shape} "
        f"global mean={latent_mean:+.3e} std={latent_std:.6f} "
        f"per-ch std: min={latent_stats.std_min:.6f} p50={latent_stats.std_p50:.6f} max={latent_stats.std_max:.6f}"
    )

    # ------------------
    # UNet in latent space
    # ------------------
    # Derive latent spatial size from packed input dimensions.
    H_actual = raw_x.shape[-2]
    W_actual = raw_x.shape[-1]
    if H_actual != W_actual:
        raise ValueError(
            f"Packed face tensor must be square for UNet; "
            f"got spatial shape {H_actual} x {W_actual}"
        )
    # VAE has num_downsamples=2, so latent is 1/4 of input.
    H_lat = H_actual // 4
    W_lat = W_actual // 4
    
    latent_dim = int(vae_arch["latent_dim"])
    temb_ch = 512
    sig_embed = SigmaEmbedderSinCos(temb_ch)

    unet_multipliers = [int(x.strip()) for x in str(args.unet_multipliers).split(",") if x.strip()]
    if not unet_multipliers:
        raise ValueError("--unet_multipliers must contain at least one integer")
    if any(m <= 0 for m in unet_multipliers):
        raise ValueError("--unet_multipliers must be positive integers")

    channels = [int(args.unet_base_ch) * m for m in unet_multipliers]
    res = H_lat
    pyramid = [res]
    for _ in range(len(channels) - 1):
        res //= 2
        pyramid.append(res)

    # for H_lat=40 -> [40, 20, 10, 5]
    attn_resolutions = [r for r in pyramid if r <= 20]
    # likely [20, 10, 5]

    # NS conditioning dims are inferred from the dataset probe.
    unet = Unet(
        in_dim=H_lat,
        in_ch=latent_dim,
        out_ch=latent_dim,
        seq_len=T,
        temb_ch=temb_ch,
        sig_embed=sig_embed,
        channels=[128,128,192,256],
        attn_resolutions=[20,10,5],
        num_res_blocks=1,
        dropout=float(args.unet_dropout),
        cond_map_channels=cond_map_channels,
        cond_vec_dim=cond_vec_dim,
        cond_adapter_cls=NSCondAdapter,
    ).to(device)

    model = EDMPrecond(
        net=unet,
        input_dims=(latent_dim, T, H_lat, W_lat),
    ).to(device)

    SIGMA_MIN = 0.02
    SIGMA_MAX = 10.0
    schedule = ScheduleLogLinear(N=1000, sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX)

    LATENT_STATS_LOG = {}

    def preprocess_batch(batch, device_):
        x0_uvp_trans, cond = batch

        x0_uvp_trans = x0_uvp_trans.to(device_, non_blocking=True)
        cond = {k: v.to(device_, non_blocking=True) for k, v in cond.items()}

        with torch.no_grad():
            mu, _ = vae.encoder(x0_uvp_trans)
            z_raw = mu.float()

        if USE_PER_CHANNEL_NORM:
            view = (1, -1) + (1,) * (z_raw.ndim - 2)  # (1,C,1,1,1)
            z = (z_raw - latent_mean_c_t.view(view)) / latent_std_c_t.view(view)
        else:
            z = (z_raw - latent_mean) / latent_std

        LATENT_STATS_LOG["z_std_n"] = float(z.std().detach().cpu())
        return z, cond

    def unnorm_latent_fn(z_n: torch.Tensor) -> torch.Tensor:
        if USE_PER_CHANNEL_NORM:
            view = (1, -1) + (1,) * (z_n.ndim - 2)
            return z_n * latent_std_c_t.view(view).to(dtype=z_n.dtype) + latent_mean_c_t.view(view).to(dtype=z_n.dtype)
        return z_n * float(latent_std) + float(latent_mean)

    scale_arr = np.asarray(scaler_meta["scale"], dtype=np.float32)
    scale_t = torch.from_numpy(scale_arr).to(device=device)
    inv_mode = str(scaler_meta["mode"]).lower()
    inv_eps = float(scaler_meta["eps"])

    def inv_transform_fn(x_trans: torch.Tensor) -> torch.Tensor:
        if scale_t.ndim == 0:
            scale_view = scale_t.view(1, 1, 1, 1, 1).to(dtype=x_trans.dtype, device=x_trans.device)
        elif scale_t.numel() == x_trans.shape[1]:
            scale_view = scale_t.view(1, x_trans.shape[1], 1, 1, 1).to(dtype=x_trans.dtype, device=x_trans.device)
        else:
            scale_view = scale_t.reshape(1, -1, 1, 1, 1).to(dtype=x_trans.dtype, device=x_trans.device)
            if scale_view.shape[1] != x_trans.shape[1]:
                raise ValueError(f"scale channels {scale_view.shape[1]} != x_trans channels {x_trans.shape[1]}")

        denom = scale_view + float(inv_eps)
        if inv_mode in {"linear", "std"}:
            return x_trans * denom
        if inv_mode == "asinh":
            return torch.sinh(x_trans) * denom
        raise ValueError(f"Unknown NS scaler mode: {inv_mode}")

    # ------------------
    # Training setup
    # ------------------
    accelerator = Accelerator(mixed_precision="fp16", gradient_accumulation_steps=2)

    physics_fn = None
    print("[physics] active NS path uses decode/eval diagnostics; no closure physics loss is attached")
    loss_cfg = LossConfig(w_data=1.0, w_physics=0.0)

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join("runs", "dm_ns", run_id)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    writer.add_text(
        "hparams",
        (
            f"H={H}, W={W}, T={T}, B={B}, train_B={train_B}, "
            f"split=({len(idx_train)}/{len(idx_val)}/{len(idx_test)}), seed={SPLIT_SEED}, "
            f"batch_size={batch_size}, num_workers={num_workers}, "
            f"field_mode={scaler_meta['mode']}, field_scale={scaler_meta['scale'].tolist()}, eps={scaler_meta['eps']:.1e}, "
            f"w_data={loss_cfg.w_data}, w_physics_target={PHYS_W_TARGET}, w_warmup_steps={PHYS_WARMUP_STEPS}, sigma_phys_max={SIGMA_PHYS_MAX}, "
            f"epochs={epochs}, "
            f"latent_norm={'per_channel' if USE_PER_CHANNEL_NORM else 'global'} "
            f"(batches={latent_stats.batches_used})"
        ),
    )

    writer.add_scalar("train/w_physics", loss_cfg.w_physics, 0)

    steps_per_epoch = len(train_dl)
    batch_seen = 0

    loop = training_loop(
        loader=train_dl,
        model=model,
        schedule=schedule,
        epochs=epochs,
        lr=float(args.lr),
        preprocess_batch=preprocess_batch,
        accelerator=accelerator,
        loss_cfg=loss_cfg,
        physics_loss_fn=physics_fn,
        x0_aux_weight=X0_AUX_WEIGHT,
    )

    try:
        for st in loop:
            warmup_frac = min(1.0, float(st.global_step) / float(max(1, PHYS_WARMUP_STEPS)))
            loss_cfg.w_physics = float(PHYS_W_TARGET) * warmup_frac

            writer.add_scalar("train/loss_total", float(st.loss.detach().cpu()), st.global_step)
            writer.add_scalar("train/loss_data", float(st.data_loss.detach().cpu()), st.global_step)
            writer.add_scalar("train/loss_physics", float(st.phys_loss.detach().cpu()), st.global_step)
            writer.add_scalar("latent/z_std_n", LATENT_STATS_LOG.get("z_std_n", 0.0), st.global_step)
            writer.add_scalar("train/w_physics", loss_cfg.w_physics, st.global_step)

            if st.global_step % COND_PROBE_EVERY == 0:
                data_contrib = float((loss_cfg.w_data * st.data_loss).detach().cpu())
                phys_contrib = float((loss_cfg.w_physics * st.phys_loss).detach().cpu())
                ratio = phys_contrib / (data_contrib + 1e-12)

                print(
                    f"[LOSS step={st.global_step}] "
                    f"w_ph={loss_cfg.w_physics:.4f} "
                    f"data={float(st.data_loss.detach().cpu()):.4e} "
                    f"phys={float(st.phys_loss.detach().cpu()):.4e} "
                    f"data_contrib={data_contrib:.4e} "
                    f"phys_contrib={phys_contrib:.4e} "
                    f"phys/data={ratio:.3f}"
                )
            if (
                COND_PROBE_EVERY > 0
                and isinstance(st.cond, dict)
                and (st.global_step % COND_PROBE_EVERY == 0)
            ):
                metrics = compute_cond_sensitivity_metrics_sigma_binned(
                    model=model,
                    xt=st.xt,
                    sigma=st.sigma,
                    cond=st.cond,
                    eval_batch_cap=COND_PROBE_BATCH_CAP,
                    sigma_min=SIGMA_MIN,
                    sigma_max=SIGMA_MAX,
                )
                collapse = compute_collapse_metrics_sigma_binned(
                    model=model,
                    xt=st.xt,
                    sigma=st.sigma,
                    cond=st.cond,
                    eval_batch_cap=COND_PROBE_BATCH_CAP,
                    sigma_min=SIGMA_MIN,
                    sigma_max=SIGMA_MAX,
                )

                sb = metrics["sigma_batch"]
                print(
                    f"[COND PROBE step={st.global_step}] "
                    f"sigma(min/p50/max)={sb['min']:.3e}/{sb['p50']:.3e}/{sb['max']:.3e}"
                )
                for bin_name, m in collapse["bins"].items():
                    print(
                        f"  [COLLAPSE {bin_name}] "
                        f"x0_std={m['x0_std']:.3e} mean|x0|={m['x0_absmean']:.3e} "
                        f"eps_shortcut_rel={m['eps_shortcut_rel']:.3e}"
                    )
                for bin_name, m in metrics["bins"].items():
                    print(
                        f"  [{bin_name}] eval_b={int(m['eval_b'])} "
                        f"sigma(mean|min|max)={m['sigma_mean']:.3e}|{m['sigma_min']:.3e}|{m['sigma_max']:.3e} | "
                        f"eps rel(all): shuf={m['eps_rel_all_shuf']:.3e} zero={m['eps_rel_all_zero']:.3e} | "
                        f"x0  rel(all): shuf={m['x0_rel_all_shuf']:.3e} zero={m['x0_rel_all_zero']:.3e} | "
                        f"eps rel(maps): shuf={m['eps_rel_maps_shuf']:.3e} zero={m['eps_rel_maps_zero']:.3e} | "
                        f"eps rel(vec): shuf={m['eps_rel_vec_shuf']:.3e} zero={m['eps_rel_vec_zero']:.3e}"
                    )

            batch_seen += 1
            if (batch_seen % steps_per_epoch) == 0:
                writer.add_scalar("train/w_physics", loss_cfg.w_physics, st.global_step)

    finally:
        writer.close()

    # Save DM ckpt with field-specific metadata
    os.makedirs("checkpoints", exist_ok=True)
    ckpt_out = f"checkpoints/unet3d_ns_lat{latent_dim}_{run_id}.pt"

    # Build checkpoint dict with common fields
    ckpt_dict = {
        "state_dict": model.state_dict(),
        "edm": {"input_dims": tuple(model.input_dims)},
        "vae_ckpt": vae_ckpt_path,
        "field_scaler": scaler_meta,
        "field_kind": FIELD_KIND,
        "split": {
            "path": split_path,
            "seed": SPLIT_SEED,
            "train_frac": TRAIN_FRAC,
            "val_frac": VAL_FRAC,
            "n": train_B,
        },
        "H": int(H),
        "W": int(W),
        "T": int(T),
        "schedule": {
            "type": "loglinear",
            "N": 1000,
            "sigma_min": float(SIGMA_MIN),
            "sigma_max": float(SIGMA_MAX),
        },
        "latent_norm": {
            "mode": "per_channel" if USE_PER_CHANNEL_NORM else "global",
            "batches_used": int(latent_stats.batches_used),
            "latent_shape": tuple(latent_stats.latent_shape) if latent_stats.latent_shape is not None else None,
            "global": {"mean": float(latent_mean), "std": float(latent_std)},
            "per_channel": {"mean_c": latent_mean_c.astype(np.float32), "std_c": latent_std_c.astype(np.float32)},
        },
        "conditioning": {
            "cond_map_channels": int(cond_map_channels),
            "cond_vec_dim": int(cond_vec_dim),
            "map_channel_names": list(NS_COND_MAP_NAMES),
            "vec_feature_names": list(NS_COND_VEC_NAMES),
        },
    }

    ckpt_dict.update({
        "cache_name": cache_name,
        "channel_names": channel_names,
        "face_pack_pad_to_hw": FACE_PACK_PAD_TO_HW,
        "face_pack_pad_multiple": FACE_PACK_PAD_MULTIPLE,
        "raw_input_hw": (int(H_actual), int(W_actual)),
    })

    torch.save(ckpt_dict, ckpt_out)
    print("Saved:", ckpt_out)
    print("[Note] val_dl and test_dl are ready for evaluation scripts.")


if __name__ == "__main__":
    main()