# src/data/dataset_gen.py
from __future__ import annotations

from dataclasses import asdict
import numpy as np

from .params import NSParamsMAC
from .solver import run_simulation

# --------------------------------------------------
# Main fixed-nu regime for DM+SR for MAIN EXPERIMENT
# --------------------------------------------------
FIXED_RHO = 1.0
U_IN_RANGE = (0.55, 0.90)
R_RANGE = (0.075, 0.105)
RE_RANGE = (80.0, 250.0)   # example stable band
LX = 4.0
LY = 1.0

def sample_ns_params(rng: np.random.Generator, *, nx: int, ny: int) -> NSParamsMAC:
    rho = FIXED_RHO

    u_in = float(rng.uniform(*U_IN_RANGE))
    r = float(rng.uniform(*R_RANGE))
    Re = float(rng.uniform(*RE_RANGE))   # sample Re directly

    params = NSParamsMAC(
        nx=nx,
        ny=ny,
        lx=LX,
        ly=LY,
        rho=rho,
        dt=2.0e-3,
        steps=32,
        save_stride=1,
        inflow_type="poiseuille",
        obstacle_kind="circle",
        obstacle_radius=r,
        obstacle_cx=0.5 * LX,
        obstacle_cy=0.5,
        obstacle_aoa_deg=0.0,
        u_in_max=u_in,
        Re=Re,                 # this now gives variable mu/nu
        raise_on_cfl=False,
        save_div=False,
        force_mode="none",
        warmup_steps=1,
    )
    return params

def generate_ns_dataset_chunk(
    *,
    B: int,
    nx: int,
    ny: int,
    T_expected: int,
    seed: int,
    store_uvp: bool = True,
    store_uv_faces: bool = False,
    return_payload: bool = False,
    progress: bool = False,
    max_tries_factor: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict], np.ndarray | None] | dict[str, np.ndarray | list[dict] | None]:
    """
    Returns:
        force_true: (B,T,2,H,W) float32 (legacy positional slot; force-free zeros)
        mask: (B,1,H,W)   uint8
        sdf:  (B,1,H,W)   float32
        params_list: list[dict]
        uvp_obs (optional): (B,T+1,3,H,W) float32
        u_faces_obs (optional payload-only): (B,T+1,H,W+1) float32
        v_faces_obs (optional payload-only): (B,T+1,H+1,W) float32

    If return_payload=True, returns a dict with:
        mask:    (B,1,H,W)
        sdf:     (B,1,H,W)
        params_list: list[dict]
        uvp_obs (optional): (B,T+1,3,H,W)
        p_obs (optional): (B,T+1,H,W)
        force_true: (B,T,2,H,W) legacy positional slot
        u_faces_obs (optional when store_uv_faces=True): (B,T+1,H,W+1)
        v_faces_obs (optional when store_uv_faces=True): (B,T+1,H+1,W)
    """
    rng = np.random.default_rng(seed)
    mask_list, sdf_list, uvp_list, force_list, params_list = [], [], [], [], []
    u_faces_list, v_faces_list = [], []

    tries = 0
    max_tries = int(max(B * max_tries_factor, B))

    pbar = None
    if progress:
        from tqdm import tqdm
        pbar = tqdm(total=B, desc="Generating NS dataset", dynamic_ncols=True, mininterval=0.5)

    while len(mask_list) < B:
        tries += 1
        if tries > max_tries:
            raise RuntimeError(
                f"Too many rejected simulations: filled={len(mask_list)}/{B} after tries={tries}. "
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

        if store_uv_faces:
            u_faces_obs = np.asarray(out["u_faces"], dtype=np.float32)
            v_faces_obs = np.asarray(out["v_faces"], dtype=np.float32)
            expected_u_shape = (T_obs, ny, nx + 1)
            expected_v_shape = (T_obs, ny + 1, nx)
            if u_faces_obs.shape != expected_u_shape:
                raise ValueError(f"Expected u_faces shape {expected_u_shape}, got {u_faces_obs.shape}")
            if v_faces_obs.shape != expected_v_shape:
                raise ValueError(f"Expected v_faces shape {expected_v_shape}, got {v_faces_obs.shape}")

        force_true = np.asarray(out["force_true"], dtype=np.float32)
        if force_true.ndim != 4 or force_true.shape[-1] != 2:
            raise ValueError(f"Expected force_true shape (T,H,W,2), got {force_true.shape}")
        force_true = np.transpose(force_true, (0, 3, 1, 2)).astype(np.float32)  # (T,2,H,W)

        assert out["u"].shape[0] == T_obs, f"Expected T_obs={T_obs}, got {out['u'].shape[0]}"
        if force_true.shape[0] != T_force:
            raise ValueError(f"Expected force_true T={T_force}, got {force_true.shape[0]}")

        if not np.isfinite(uvp).all():
            continue
        if not np.isfinite(force_true).all():
            continue
        if store_uv_faces and (not np.isfinite(u_faces_obs).all() or not np.isfinite(v_faces_obs).all()):
            continue
        if float(np.max(np.abs(U))) > 1e3 or float(np.max(np.abs(P))) > 1e5:
            continue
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
            "field_kind": "uvp",
            "channel_names": ["u", "v", "p"],
            "native_face_field_kind": "uv_faces",
            "u_face_shape": [int(T_obs), int(ny), int(nx + 1)],
            "v_face_shape": [int(T_obs), int(ny + 1), int(nx)],
        }
        meta["regime_name"] = "variable_nu_circle_main"
        meta["re_range"] = [float(RE_RANGE[0]), float(RE_RANGE[1])]
        meta["sampled_re"] = float(params.Re) if params.Re is not None else None
        meta["sampled_mu"] = float(params.mu)
        meta["sampled_nu"] = float(params.mu / params.rho)
        meta["u_in_range"] = [float(U_IN_RANGE[0]), float(U_IN_RANGE[1])]
        meta["radius_range"] = [float(R_RANGE[0]), float(R_RANGE[1])]
        meta["true_x3_coeff"] = float(params.mu / params.rho)  # for sanity check of true physics
        params_list.append(meta)

        if store_uvp:
            uvp_list.append(uvp)
        if store_uv_faces:
            u_faces_list.append(u_faces_obs)
            v_faces_list.append(v_faces_obs)
        force_list.append(force_true)

        if pbar is not None:
            pbar.update(1)

    if pbar is not None:
        pbar.close()

    mask_arr = np.stack(mask_list, axis=0)  # (B,1,H,W)
    sdf_arr = np.stack(sdf_list, axis=0)    # (B,1,H,W)
    uvp_arr = np.stack(uvp_list, axis=0) if store_uvp else None  # (B,T+1,3,H,W)
    force_arr = np.stack(force_list, axis=0)  # (B,T,2,H,W)
    u_faces_arr = np.stack(u_faces_list, axis=0) if store_uv_faces else None  # (B,T+1,H,W+1)
    v_faces_arr = np.stack(v_faces_list, axis=0) if store_uv_faces else None  # (B,T+1,H+1,W)

    if return_payload:
        payload = {
            "force_true": force_arr,
            "mask": mask_arr,
            "sdf": sdf_arr,
            "params_list": params_list,
            "uvp_obs": uvp_arr,
        }
        if uvp_arr is not None:
            payload["p_obs"] = uvp_arr[:, :, 2].astype(np.float32)
        if store_uv_faces:
            payload["u_faces_obs"] = u_faces_arr
            payload["v_faces_obs"] = v_faces_arr
        return payload

    return force_arr, mask_arr, sdf_arr, params_list, uvp_arr