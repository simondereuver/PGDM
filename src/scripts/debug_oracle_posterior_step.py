import os
import argparse
import numpy as np
import torch

from src.data.hc_dataloader import load_or_generate_heat_flux
from src.data.scaling import FluxScaler
from src.diffusion.VAE import VAE3D


# -----------------------------
# Sigma schedules (standalone)
# -----------------------------
def sigmas_loglinear(sigma_min: float, sigma_max: float, steps: int, device, dtype=torch.float32):
    # descending, include terminal 0
    s = torch.logspace(np.log10(sigma_max), np.log10(sigma_min), steps, device=device, dtype=dtype)
    s = torch.cat([s, torch.zeros(1, device=device, dtype=dtype)], dim=0)
    return s

def sigmas_karras(sigma_min: float, sigma_max: float, steps: int, rho: float, device, dtype=torch.float32):
    # descending, length steps+1, last = 0
    ramp = torch.linspace(0, 1, steps + 1, device=device, dtype=dtype)
    s_max_r = sigma_max ** (1.0 / rho)
    s_min_r = sigma_min ** (1.0 / rho)
    sig = (s_max_r + ramp * (s_min_r - s_max_r)) ** rho
    sig[-1] = torch.tensor(0.0, device=device, dtype=dtype)
    return sig


# -----------------------------
# Closed-form posterior for Markov additive-variance forward
# Forward is consistent with marginals: x_sigma ~ N(x0, sigma^2 I)
# q(x_prev | x_t, x0) is Gaussian:
#   mean = x0 + (sigma_prev^2/sigma_t^2) * (x_t - x0)
#   var  = sigma_prev^2 * (1 - sigma_prev^2/sigma_t^2)
# -----------------------------
def posterior_q_xtm1_given_xt_x0(x0: torch.Tensor, xt: torch.Tensor, sigma_t: float, sigma_prev: float):
    st2 = float(sigma_t) ** 2
    sp2 = float(sigma_prev) ** 2
    assert st2 > 0.0
    assert sp2 <= st2 + 1e-12, "Need sigma_prev <= sigma_t (descending schedule)"

    w = sp2 / st2
    mean = x0 + w * (xt - x0)
    var = sp2 * (1.0 - w)  # scalar per-element variance
    var = max(var, 0.0)
    return mean, var


# -----------------------------
# "Oracle eps" and an EDM-style deterministic one-step
# (This is NOT the posterior sampler; it has zero variance.)
# If eps_oracle = (xt - x0)/sigma_t, then Euler step:
#   x_prev = xt + (sigma_prev - sigma_t)*eps_oracle
# yields x_prev = x0 + sigma_prev * eps_oracle
# -----------------------------
def oracle_eps_from_xt_x0(xt: torch.Tensor, x0: torch.Tensor, sigma_t: float):
    return (xt - x0) / float(sigma_t)

def edm_euler_oracle_step(xt: torch.Tensor, eps_oracle: torch.Tensor, sigma_t: float, sigma_prev: float):
    return xt + (float(sigma_prev) - float(sigma_t)) * eps_oracle


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vae-ckpt", type=str, required=True)
    p.add_argument("--seq-index", type=int, default=0)
    p.add_argument("--dataset-b", type=int, default=4096)
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=128)

    p.add_argument("--sigma-min", type=float, default=0.02)
    p.add_argument("--sigma-max", type=float, default=1.5)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--schedule", choices=["karras", "loglinear"], default="karras")
    p.add_argument("--rho", type=float, default=7.0)
    p.add_argument("--i", type=int, default=40)  # choose a step index i, uses sigma[i] -> sigma[i+1]

    p.add_argument("--mc-samples", type=int, default=512)
    p.add_argument("--latent-norm", choices=["none", "single_std"], default="single_std")
    p.add_argument("--seed", type=int, default=1234)

    # Off-by-one test
    p.add_argument("--offbyone", action="store_true")

    args = p.parse_args()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # ---- load VAE + scaler meta ----
    assert os.path.exists(args.vae_ckpt), f"Missing VAE ckpt: {args.vae_ckpt}"
    ckpt = torch.load(args.vae_ckpt, map_location="cpu")

    flux_scale = float(ckpt.get("flux_scale", 1.0))
    flux_mode = str(ckpt.get("flux_transform_mode", ckpt.get("flux_scale_mode", "std"))).lower()
    flux_eps = float(ckpt.get("flux_scaler_eps", 1e-12))
    scaler = FluxScaler(mode=flux_mode, scale=flux_scale, eps=flux_eps)
    print(f"FluxScaler: mode={flux_mode} scale={flux_scale:.6e} eps={flux_eps:.1e}")

    vae = VAE3D(latent_dim=64, in_ch=2, out_ch=2, base_ch=32, num_downsamples=2).to(device)
    vae.load_state_dict(ckpt["state_dict"])
    vae.eval()

    # ---- load one real sequence ----
    raw_flux, _params_list = load_or_generate_heat_flux(
        H=128, W=128, T=32,
        B=int(args.dataset_b),
        include_T=False,
        save_every=int(args.save_every),
        seed=int(args.data_seed),
    )
    flux_phys = np.asarray(raw_flux[int(args.seq_index)]).astype(np.float32)     # (T,2,H,W)
    flux_trans = scaler.forward_np(flux_phys).astype(np.float32)                # (T,2,H,W)

    x0_flux = torch.from_numpy(flux_trans).permute(1, 0, 2, 3).unsqueeze(0).float().to(device)  # (1,2,T,H,W)
    mu, _ = vae.encoder(x0_flux)  # (1,64,T,32,32)
    x0 = mu.detach()              # treat mu as your latent target (like your DM)

    # ---- optional "single_std" normalization like your overfit script ----
    if args.latent_norm == "single_std":
        z_scale = float(x0[0].std().clamp_min(1e-12).item())
    else:
        z_scale = 1.0
    x0n = x0 / z_scale
    print(f"[latent] norm={args.latent_norm} z_scale={z_scale:.6f}  std(x0)={x0[0].std().item():.3f}  std(x0n)={x0n[0].std().item():.3f}")

    # ---- build sigma schedule ----
    if args.schedule == "karras":
        sigmas = sigmas_karras(args.sigma_min, args.sigma_max, args.steps, args.rho, device=device)
    else:
        sigmas = sigmas_loglinear(args.sigma_min, args.sigma_max, args.steps, device=device)

    i = int(args.i)
    assert 0 <= i < (len(sigmas) - 2), f"--i must be in [0, {len(sigmas)-3}]"
    sigma_t = float(sigmas[i].item())
    sigma_prev = float(sigmas[i + 1].item())
    assert sigma_prev <= sigma_t + 1e-12 and sigma_prev >= 0.0

    print(f"[sigmas] schedule={args.schedule} steps={args.steps} i={i} sigma_t={sigma_t:.6f} sigma_prev={sigma_prev:.6f}")

    # ---- make xt from known eps ----
    eps = torch.randn_like(x0n)
    xt = x0n + sigma_t * eps

    # ---- closed-form posterior params ----
    mean_post, var_post = posterior_q_xtm1_given_xt_x0(x0n, xt, sigma_t=sigma_t, sigma_prev=sigma_prev)

    # ---- Monte Carlo sample posterior and validate mean/var ----
    K = int(args.mc_samples)
    z = torch.randn((K,) + tuple(x0n.shape), device=device, dtype=x0n.dtype)  # (K,1,C,T,H,W)
    samples = mean_post.unsqueeze(0) + (var_post ** 0.5) * z

    mean_emp = samples.mean(dim=0)
    # scalar elementwise variance estimate around the *true mean*
    var_emp = (samples - mean_post.unsqueeze(0)).pow(2).mean().item()

    mean_mse = (mean_emp - mean_post).pow(2).mean().item()
    var_rel_err = abs(var_emp - var_post) / (abs(var_post) + 1e-12)

    print("\n=== CLOSED-FORM POSTERIOR CHECK ===")
    print(f"posterior var (theory)    = {var_post:.6e}")
    print(f"posterior var (empirical) = {var_emp:.6e}   rel_err={var_rel_err:.3e}")
    print(f"posterior mean MSE        = {mean_mse:.6e}   (should be ~0 with enough K)")

    # ---- "oracle eps" deterministic EDM-Euler reverse step ----
    eps_oracle = oracle_eps_from_xt_x0(xt, x0n, sigma_t=sigma_t)
    xprev_det = edm_euler_oracle_step(xt, eps_oracle, sigma_t=sigma_t, sigma_prev=sigma_prev)

    det_to_post_mean_mse = (xprev_det - mean_post).pow(2).mean().item()
    det_to_true_x0_mse = (xprev_det - x0n).pow(2).mean().item()
    print("\n=== ORACLE-EPS DETERMINISTIC STEP (EDM-Euler style) ===")
    print(f"MSE(det_step, posterior_mean) = {det_to_post_mean_mse:.6e}")
    print(f"MSE(det_step, x0)             = {det_to_true_x0_mse:.6e}")
    print("Note: deterministic step has ZERO variance, so it cannot match posterior variance by design.")

    # ---- off-by-one trap demonstration ----
    if args.offbyone:
        # intentionally pick a wrong sigma_prev (off-by-one)
        # e.g. use i+2 instead of i+1
        sigma_prev_wrong = float(sigmas[i + 2].item())
        mean_wrong, var_wrong = posterior_q_xtm1_given_xt_x0(x0n, xt, sigma_t=sigma_t, sigma_prev=sigma_prev_wrong)
        mse_wrong_mean = (mean_wrong - mean_post).pow(2).mean().item()
        print("\n=== OFF-BY-ONE DEMO ===")
        print(f"sigma_prev_wrong = sigmas[i+2] = {sigma_prev_wrong:.6f}")
        print(f"MSE(posterior_mean_wrong, posterior_mean_true) = {mse_wrong_mean:.6e}")
        print(f"var_true={var_post:.6e}  var_wrong={var_wrong:.6e}")

    # ---- extra: show why pure noise init can be OOD for single-example ----
    # Compare distance from 0-mean init to x0 at sigma_max
    x0_rms = float((x0n.pow(2).mean()).sqrt().item())
    print("\n=== SINGLE-EXAMPLE PURE-NOISE OOD HEURISTIC ===")
    print(f"RMS(x0n)={x0_rms:.4f}  sigma_max={args.sigma_max:.4f}  ratio RMS(x0n)/sigma_max={x0_rms/max(args.sigma_max,1e-12):.4f}")
    print("If this ratio is not << 1, then N(0, sigma_max^2) is far from N(x0, sigma_max^2) → pure-noise init is OOD.")


if __name__ == "__main__":
    main()