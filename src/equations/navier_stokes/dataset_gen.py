from __future__ import annotations

from dataclasses import asdict
import numpy as np

from .params import NSParamsMAC
from .solver import run_simulation
from .force_field import compute_momentum_terms_field, ForceFieldParams


def sample_ns_params(rng: np.random.Generator, *, nx: int, ny: int) -> NSParamsMAC:
    Re = float(rng.uniform(80.0, 250.0))
    u_in = float(rng.uniform(0.4, 1.0))

    r = float(rng.uniform(0.06, 0.12))
    lx = 4.0

    return NSParamsMAC(
        nx=nx,
        ny=ny,
        lx=lx,
        ly=1.0,
        rho=1.0,
        dt=2.5e-3,
        steps=3200,
        save_stride=100,
        inflow_type="poiseuille",
        obstacle_kind="circle",
        obstacle_radius=r,
        obstacle_cx=0.5 * lx,
        obstacle_cy=0.5,
        obstacle_aoa_deg=0.0,
        u_in_max=u_in,
        Re=Re,
        raise_on_cfl=False,
        save_div=False,
    )


def generate_ns_dataset_chunk(
    *,
    B: int,
    nx: int,
    ny: int,
    T_expected: int,
    seed: int,
    store_uvp: bool = True,
    progress: bool = False,
    max_tries_factor: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict], np.ndarray | None]:
    """
    Returns:
      X:    (B,T,6,H,W) float32
      mask: (B,1,H,W)   uint8
      sdf:  (B,1,H,W)   float32
      params_list: list[dict]
      uvp (optional): (B,T+1,3,H,W) float32
    """
    rng = np.random.default_rng(seed)
    X_list, mask_list, sdf_list, uvp_list, params_list = [], [], [], [], []

    tries = 0
    max_tries = int(max(B * max_tries_factor, B))

    pbar = None
    if progress:
        from tqdm import tqdm
        pbar = tqdm(total=B, desc="Generating NS dataset", dynamic_ncols=True, mininterval=0.5)

    while len(X_list) < B:
        tries += 1
        if tries > max_tries:
            raise RuntimeError(
                f"Too many rejected simulations: filled={len(X_list)}/{B} after tries={tries}. "
                f"Relax rejection criteria or increase max_tries_factor."
            )

        params = sample_ns_params(rng, nx=nx, ny=ny)
        T_force = int(T_expected)
        T_obs = T_force + 1

        stride = max(1, int(params.save_stride))
        params.steps = stride * (T_obs - 1)

        out = run_simulation(params)

        U = out["u"].astype(np.float32)  # (T_obs,H,W,2)
        P = out["p"].astype(np.float32)  # (T_obs,H,W)
        uvp = np.stack([U[..., 0], U[..., 1], P], axis=1).astype(np.float32)  # (T_obs,3,H,W)

        ff = ForceFieldParams(
            rho=float(out["rho"]),
            mu=float(out["mu"]),
            obstacle_dilate_iters=1,
        )

        assert out["u"].shape[0] == T_obs, f"Expected T_obs={T_obs}, got {out['u'].shape[0]}"

        if "mterms" in out and out["mterms"] is not None:
            X = out["mterms"].astype(np.float32)   # (T_force,H,W,6)
        else:
            X = compute_momentum_terms_field(out, ff).astype(np.float32)

        assert X.shape[0] == T_force, f"Expected T_force={T_force}, got {X.shape[0]}"

        # -> (T_force,6,H,W)
        X = np.transpose(X, (0, 3, 1, 2)).astype(np.float32)

        if not np.isfinite(X).all() or not np.isfinite(uvp).all():
            continue
        if float(np.max(np.abs(U))) > 1e3 or float(np.max(np.abs(P))) > 1e5:
            continue

        X_list.append(X)
        mask_list.append(out["mask"][None, ...].astype(np.uint8))
        sdf_list.append(out["sdf"][None, ...].astype(np.float32))

        meta_raw = asdict(params)
        meta_raw.pop("obstacle_mask", None)

        meta = {
            **meta_raw,
            "dx": float(out["dx"]),
            "dy": float(out["dy"]),
            "dt_frame": float(out["dt_frame"]),
            "dt_base": float(out["dt_base"]),
            "save_stride": int(out["save_stride"]),
            "flux_end": out["flux_end"].tolist(),
        }
        params_list.append(meta)

        if store_uvp:
            uvp_list.append(uvp)

        if pbar is not None:
            pbar.update(1)

    if pbar is not None:
        pbar.close()

    X_arr = np.stack(X_list, axis=0)        # (B,T,6,H,W)
    mask_arr = np.stack(mask_list, axis=0)  # (B,1,H,W)
    sdf_arr = np.stack(sdf_list, axis=0)    # (B,1,H,W)
    uvp_arr = np.stack(uvp_list, axis=0) if store_uvp else None  # (B,T+1,3,H,W)

    return X_arr, mask_arr, sdf_arr, params_list, uvp_arr