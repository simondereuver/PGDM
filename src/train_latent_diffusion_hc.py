import os
import numpy as np
import torch
import torch.multiprocessing as mp
from accelerate import Accelerator
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

from src.data.hc_dataloader import load_or_generate_heat_flux, ldm_dataloader
from src.diffusion.VAE import VAE3D
from src.diffusion.model_unet import Unet
from src.diffusion.diffusion import training_loop, ScheduleLogLinear
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.physics_loss.hc_loss import hc_physics_loss
from src.diffusion.diffusion_interface import LossConfig

def main():
    # Avoid /dev/shm exhaustion on multi-worker dataloaders
    #mp.set_sharing_strategy("file_system")

    # Data config
    H = W = 128
    T = 32
    B = 4096
    train_B = 4096

    # MUST match VAE training
    CLIP = 10.0

    raw_flux, params_list = load_or_generate_heat_flux(H=H, W=W, T=T, B=B)

    # Subset, depending on how many samples we want to train on
    raw_flux = raw_flux[:train_B]
    params_list = params_list[:train_B]

    vae_ckpt = "checkpoints/vae3d_heat_flux_lat64.pt"
    assert os.path.exists(vae_ckpt), f"Missing VAE checkpoint: {vae_ckpt}"
    ckpt = torch.load(vae_ckpt, map_location="cpu")
    flux_scale = float(ckpt["flux_scale"])
    flux_scale_mode = ckpt.get("flux_scale_mode", "std")
    print(f"[VAE ckpt] flux_scale={flux_scale:.6e} mode={flux_scale_mode} clip={CLIP}")

    # Quick sanity check
    #print(f"[Flux] raw min/max/std: {raw_flux.min():.3e} {raw_flux.max():.3e} {raw_flux.std():.3e}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("num gpu available", torch.cuda.device_count())

    # Backend speed knobs
    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            print("Enabled TF32 for matmul")
        except AttributeError:
            print("allow_tf32 not supported on this CUDA version")
            pass

    vae = VAE3D(latent_dim=64, in_ch=2, out_ch=2, base_ch=32, num_downsamples=2).to(device)
    vae.load_state_dict(ckpt["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    # Dataset / Loader
    batch_size = 16
    num_workers = 8  # tune dataloader throughput

    ds, dl = ldm_dataloader(
        raw_flux=raw_flux,
        params_list=params_list,
        flux_scale=flux_scale,
        clip=CLIP,
        T=T,
        H=H,
        W=W,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
    )

    # UNet on latents
    H_lat = H // 4  # because VAE downsamples 2 times (stride 2 each): 128 -> 64 -> 32
    temb_ch = 512
    sig_embed = SigmaEmbedderSinCos(temb_ch)

    model = Unet(
        in_dim=H_lat,
        in_ch=64,
        out_ch=64,
        seq_len=T,
        temb_ch=temb_ch,
        sig_embed=sig_embed,
        channels=[64, 128, 256, 256],
        attn_resolutions= [16,8],#[16, 8],
        num_res_blocks=2,
        dropout=0.1,
        cond_map_channels=3,
    ).to(device)

    schedule = ScheduleLogLinear(N=1000, sigma_min=0.02, sigma_max=10.0)

    ## Preprocess: encode x0 -> mu latents (on the fly, per batch)
    def preprocess_batch(batch, device_):
        x0_flux_norm, cond = batch
        x0_flux_norm = x0_flux_norm.to(device_, non_blocking=True)

        if isinstance(cond, dict):
            cond = {k: v.to(device_, non_blocking=True) for k, v in cond.items()}  # maps stays 128x128

        with torch.no_grad():
            mu, _logvar = vae.encoder(x0_flux_norm)  # (B,64,T,32,32)
        return mu, cond

    #def preprocess_batch(batch, device_):
    #    x0_flux_norm, cond = batch
    #    x0_flux_norm = x0_flux_norm.to(device_, non_blocking=True)
#
    #    if isinstance(cond, dict):
    #        cond = {k: v.to(device_, non_blocking=True) for k, v in cond.items()}
#
    #    # Downsample cond maps to latent resolution (32x32)
    #    if cond is not None and "maps" in cond:
    #        cond["maps"] = downsample_cond_maps(cond["maps"], factor=4)
#
    #    with torch.no_grad():
    #        mu, _logvar = vae.encoder(x0_flux_norm)  # (B,64,T,32,32)
    #    return mu, cond

    # Training loop
    accelerator = Accelerator(
        mixed_precision='fp16',
        gradient_accumulation_steps=2,
    )

    epochs = 150
    #physics loss, comment/uncomment to enable/disable
    #physics_fn = None
    
    physics_fn = hc_physics_loss(
        decoder=vae.decoder,
        flux_scale=flux_scale,
        clip=CLIP,
        dx=1.0,
        w_bc=1.0,
        w_div=0.1,
        w_spec=0.1,
        w_smooth=0.0,
        band=1,
        div_mask_mode="invert_bmask",
        latent_clip=3.0,
        latent_soft_clip=True,
        decode_fp32=True,
        spec_use_log1p=True,
        spec_use_ratio=False,
    )


    loss_cfg = LossConfig(w_data=1.0, w_physics=0.0 if physics_fn is None else 0.1)

    physics_name = "hc_loss" if physics_fn is not None else "none"

    # Logging
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join("runs", "dm", run_id)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    writer.add_text(
        "hparams",
        (
            f"H={H}, W={W}, T={T}, B={B}, train_B={train_B}, "
            f"batch_size={batch_size}, num_workers={num_workers}, clip={CLIP}, "
            f"flux_scale={flux_scale:.6e}, flux_scale_mode={flux_scale_mode}, "
            f"physics_loss={physics_name if physics_fn is not None else 'none'}, "
            f"w_data={loss_cfg.w_data}, w_physics={loss_cfg.w_physics}, epochs={epochs}"
        ),
    )
    MAX_W = 0.2     # final physics weight (matches your loss_cfg w_physics target)
    WARMUP = 50     # epochs with 0 physics
    RAMP = 50       # epochs to ramp from 0 -> MAX_W

    def phys_w(epoch: int) -> float:
        if epoch < WARMUP:
            return 0.0
        if epoch < WARMUP + RAMP:
            # linear ramp
            return MAX_W * (epoch - WARMUP + 1) / RAMP
        return MAX_W

    loop = training_loop(
        loader=dl,
        model=model,
        schedule=schedule,
        epochs=epochs,
        lr=1e-4, # test 3e-5 later, first compare 1e-4 with new fixes
        preprocess_batch=preprocess_batch,
        accelerator=accelerator, 
        loss_cfg=loss_cfg,
        physics_loss_fn=physics_fn,
    )

    #try:
    #    for _step, st in enumerate(loop, start=1):
    #        writer.add_scalar("train/loss_total", float(st.loss.detach().cpu()), st.global_step)
    #        writer.add_scalar("train/loss_data", float(st.data_loss.detach().cpu()), st.global_step)
    #        writer.add_scalar("train/loss_physics", float(st.phys_loss.detach().cpu()), st.global_step)
    #finally:
    #    writer.close()
    # Start at 0, we will ramp this ourselves
    loss_cfg.w_physics = 0.0

    MAX_W = 0.1     # final physics weight multiplier (this multiplies your bc/div/spec internal weights)
    WARMUP = 50     # epochs with 0 physics
    RAMP = 40       # epochs to ramp from 0 -> MAX_W

    def phys_w(epoch: int) -> float:
        if epoch < WARMUP:
            return 0.0
        if epoch < WARMUP + RAMP:
            # linear ramp from 0 to MAX_W over RAMP epochs
            return MAX_W * (epoch - WARMUP + 1) / RAMP
        return MAX_W

    steps_per_epoch = len(dl)  # batches per epoch
    batch_seen = 0

    # epoch 0 weight (applies immediately)
    loss_cfg.w_physics = phys_w(0)
    writer.add_scalar("train/w_physics", loss_cfg.w_physics, 0)

    try:
        for st in loop:
            writer.add_scalar("train/loss_total", float(st.loss.detach().cpu()), st.global_step)
            writer.add_scalar("train/loss_data", float(st.data_loss.detach().cpu()), st.global_step)
            writer.add_scalar("train/loss_physics", float(st.phys_loss.detach().cpu()), st.global_step)

            batch_seen += 1

            # end of epoch -> set next epoch's weight now
            if (batch_seen % steps_per_epoch) == 0:
                next_epoch = batch_seen // steps_per_epoch
                loss_cfg.w_physics = phys_w(next_epoch)
                writer.add_scalar("train/w_physics", loss_cfg.w_physics, st.global_step)

    finally:
        writer.close()

    
    os.makedirs("checkpoints", exist_ok=True)
    physics_tag = "none" if physics_fn is None else physics_name
    ckpt_out = f"checkpoints/unet3d_SMALL_latent_lat64_phys={physics_tag}.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "flux_scale": float(flux_scale),
            "flux_scale_mode": flux_scale_mode,
            "vae_ckpt": vae_ckpt,
            "clip": float(CLIP),
        },
        ckpt_out,
    )
    print("Saved:", ckpt_out)

if __name__ == "__main__":
    main()
