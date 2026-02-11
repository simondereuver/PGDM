# src/equations/heat_conduction/solver_dm_v3.py
import numpy as np
from tqdm import tqdm


def _ensure_yx(arr: np.ndarray, Nx: int, Ny: int, name: str):
    """
    Ensure array is in (Ny, Nx) layout.
    Accepts either (Ny, Nx) or legacy (Nx, Ny) and transposes if needed.
    """
    if arr.shape == (Ny, Nx):
        return arr, False
    if arr.shape == (Nx, Ny):
        return arr.T, True
    raise ValueError(f"{name} shape {arr.shape} incompatible with Nx={Nx}, Ny={Ny}")


def make_time_profile(time_steps: int, mode="random_blocks", rng=None) -> np.ndarray:
    """
    Create a(t) in [0,1] with random on/off intervals. Shape (time_steps,).
    a(t) modulates the source power over time. (Not affected by save_every)
    """
    rng = np.random.default_rng() if rng is None else rng
    a = np.zeros((time_steps,), dtype=np.float32)

    if mode == "impulse":
        a[0] = 1.0
        return a

    if mode == "constant":
        a[:] = 1.0
        return a

    # random_blocks: random on segments
    n_blocks = int(rng.integers(1, 4))  # 1..3 on-blocks
    for _ in range(n_blocks):
        start = int(rng.integers(0, time_steps))
        dur = int(rng.integers(max(1, time_steps // 16), max(2, time_steps // 4)))
        end = min(time_steps, start + dur)
        amp = float(rng.uniform(0.3, 1.0))
        a[start:end] = np.maximum(a[start:end], amp)

    # sometimes make it more "always on"
    if rng.random() < 0.3:
        a = np.maximum(a, 0.2).astype(np.float32)

    return a


def make_gaussian_blob(Nx: int, Ny: int, cx: int, cy: int, sigma_pix: float, norm: str = "sum") -> np.ndarray:
    """
    Return blob in (Ny, Nx).

    norm:
      - "max": max(blob)=1
      - "sum": sum(blob)=1  (recommended: total injected power independent of sigma)
    """
    x = np.arange(Nx)[None, :]  # (1, Nx)
    y = np.arange(Ny)[:, None]  # (Ny, 1)
    blob = np.exp(-(((x - cx) ** 2) + ((y - cy) ** 2)) / (2.0 * sigma_pix ** 2)).astype(np.float32)

    eps = 1e-12
    if norm == "max":
        m = float(blob.max())
        if m > 0:
            blob /= (m + eps)
    elif norm == "sum":
        s = float(blob.sum())
        if s > 0:
            blob /= (s + eps)
    else:
        raise ValueError(f"Unknown blob norm: {norm}")
    return blob


def generate_heat_conduction_data(
    params_list,
    time_steps: int = 100,
    return_flux: bool = False,
    return_flux_faces: bool = False,
    save_every: int = 1,
    return_data: bool = True,
) -> np.ndarray:
    """
    Explicit heat conduction with Neumann BC.

    KEY SEMANTICS (physics-correct w.r.t save_every):
      - dt is the INTERNAL integration timestep (stability).
      - save_every only controls sampling frequency:
            dt_saved = dt * save_every
      - source_power is a POWER PER UNIT TIME (independent of save_every).
      - amp=a(t) modulates source_power over time.
      - increasing save_every -> more physical time between stored frames -> bigger changes per frame naturally.

    Outputs:
      final_data: (B, T, 3, Ny, Nx) channels [T, T_dot, T_ddot] if return_data
      final_flux: (B, T, 2, Ny, Nx) channels [qx, qy] if return_flux
      final_flux_faces: (B, T, 4, Ny, Nx) channels [qx_p, qx_m, qy_p, qy_m] if return_flux_faces
    """
    data_list = []
    flux_list = []
    flux_faces_list = []

    for params in tqdm(params_list, desc="Generating heat data"):
        Nx, Ny = int(params["Nx"]), int(params["Ny"])
        dx = float(params["dx"])
        dt = float(params["dt"])

        save_every_eff = int(params.get("save_every", save_every))
        if save_every_eff < 1:
            raise ValueError(f"save_every must be >=1, got {save_every_eff}")
        dt_saved = dt * save_every_eff
        params["dt_saved"] = float(dt_saved)  # convenient metadata for downstream

        warmup_saved = int(params.get("warmup_saved", 0))
        total_saved_frames = warmup_saved + int(time_steps)
        internal_steps = total_saved_frames * save_every_eff

        # Ensure fields are (Ny, Nx)
        T_yx, T_transposed = _ensure_yx(params["temp"].astype(np.float32), Nx, Ny, "temp")
        k_yx, k_transposed = _ensure_yx(params["k"].astype(np.float32), Nx, Ny, "k")
        if T_transposed != k_transposed:
            raise ValueError("Inconsistent array conventions: temp and k use different layouts.")

        # Stability check (conservative)
        k_max = float(np.max(k_yx))
        if k_max > 0.0:
            dt_max = dx * dx / (4.0 * k_max)
            if dt > dt_max:
                raise ValueError(
                    f"Unstable explicit scheme: dt={dt:.3e} exceeds dt_max={dt_max:.3e} (dx^2/(4*max(k)))"
                )

        # Source blob (Ny,Nx)
        if "_source_blob" in params and params["_source_blob"] is not None:
            blob_yx, _ = _ensure_yx(params["_source_blob"].astype(np.float32), Nx, Ny, "_source_blob")
        else:
            blob_yx = np.zeros((Ny, Nx), dtype=np.float32)

        # Allocate outputs for the RETURNED window only (time_steps)
        data = np.zeros((time_steps, 3, Ny, Nx), dtype=np.float32) if return_data else None
        flux = np.zeros((time_steps, 2, Ny, Nx), dtype=np.float32) if return_flux else None
        flux_faces = np.zeros((time_steps, 4, Ny, Nx), dtype=np.float32) if return_flux_faces else None

        # RNG + time profile at SAVED resolution
        rng = np.random.default_rng(params.get("seed", None))
        a_full = make_time_profile(
            total_saved_frames,
            mode=params.get("source_time_mode", "random_blocks"),
            rng=rng,
        ).astype(np.float32)

        # Store ONLY the used window for conditioning (length == time_steps)
        a_used = a_full[warmup_saved:warmup_saved + time_steps]
        params["_a_out"] = a_used.copy()

        # Internal steps run the full schedule (piecewise constant over each saved interval)
        a_internal = np.repeat(a_full, save_every_eff).astype(np.float32)

        # SOURCE: power per unit time (NOT divided by dt or dt_saved)
        # For backward compatibility, allow either "source_power" or legacy "init_heat"
        source_power = float(params.get("source_power", params.get("init_heat", 0.0)))

        # Mutable state
        T = T_yx.copy()

        # Track ALL saved frames for derivatives, even warmup frames (derivatives at dt_saved)
        T_saved_prev = None
        T_saved_prev2 = None

        # Preallocate flux arrays
        qx_p = np.zeros((Ny, Nx), dtype=np.float32)
        qx_m = np.zeros((Ny, Nx), dtype=np.float32)
        qy_p = np.zeros((Ny, Nx), dtype=np.float32)
        qy_m = np.zeros((Ny, Nx), dtype=np.float32)

        Iy = slice(1, -1)
        Ix = slice(1, -1)

        saved_counter = 0  # counts saved frames overall (including warmup)
        out_t = 0          # counts stored frames (0..time_steps-1)

        for m in range(internal_steps):
            amp = float(a_internal[m])  # in [0,1]

            # Source term has units "temperature per unit time"
            source = (source_power * amp) * blob_yx  # (Ny,Nx)

            # Interior stencil
            Tc = T[Iy, Ix]
            Txp = T[Iy, 2:]
            Txm = T[Iy, :-2]
            Typ = T[2:, Ix]
            Tym = T[:-2, Ix]

            kc = k_yx[Iy, Ix]
            kx_p = k_yx[Iy, 2:]
            kx_m = k_yx[Iy, :-2]
            ky_p = k_yx[2:, Ix]
            ky_m = k_yx[:-2, Ix]

            eps = 1e-12
            kxp = (2.0 * kc * kx_p) / (kc + kx_p + eps)
            kxm = (2.0 * kc * kx_m) / (kc + kx_m + eps)
            kyp = (2.0 * kc * ky_p) / (kc + ky_p + eps)
            kym = (2.0 * kc * ky_m) / (kc + ky_m + eps)

            qx_p[Iy, Ix] = -kxp * (Txp - Tc) / dx
            qx_m[Iy, Ix] = -kxm * (Tc - Txm) / dx
            qy_p[Iy, Ix] = -kyp * (Typ - Tc) / dx
            qy_m[Iy, Ix] = -kym * (Tc - Tym) / dx

            div_q = -(qx_p[Iy, Ix] - qx_m[Iy, Ix] + qy_p[Iy, Ix] - qy_m[Iy, Ix]) / dx

            # Update temperature (explicit Euler)
            T_new = T.copy()
            T_new[Iy, Ix] = Tc + dt * (div_q + source[Iy, Ix])

            # Neumann BCs
            T_new[0, :] = T_new[1, :]
            T_new[-1, :] = T_new[-2, :]
            T_new[:, 0] = T_new[:, 1]
            T_new[:, -1] = T_new[:, -2]

            # Save on last internal step of each saved frame
            if (m % save_every_eff) == (save_every_eff - 1):
                x = T_new  # (Ny,Nx) saved frame

                # derivatives at SAVED resolution dt_saved
                if T_saved_prev is None:
                    x_dot = np.zeros_like(x)
                    x_ddot = np.zeros_like(x)
                elif T_saved_prev2 is None:
                    x_dot = (x - T_saved_prev) / dt_saved
                    x_ddot = np.zeros_like(x)
                else:
                    x_dot = (x - T_saved_prev) / dt_saved
                    x_ddot = (x - 2.0 * T_saved_prev + T_saved_prev2) / (dt_saved ** 2)

                T_saved_prev2 = T_saved_prev
                T_saved_prev = x.copy()

                if saved_counter >= warmup_saved:
                    if out_t >= time_steps:
                        raise RuntimeError("Internal logic error: stored more frames than requested.")

                    if return_data:
                        data[out_t, 0] = x
                        data[out_t, 1] = x_dot
                        data[out_t, 2] = x_ddot

                    if return_flux_faces:
                        flux_faces[out_t, 0] = qx_p
                        flux_faces[out_t, 1] = qx_m
                        flux_faces[out_t, 2] = qy_p
                        flux_faces[out_t, 3] = qy_m

                    if return_flux:
                        flux[out_t, 0] = 0.5 * (qx_p + qx_m)
                        flux[out_t, 1] = 0.5 * (qy_p + qy_m)

                    out_t += 1

                saved_counter += 1

            T = T_new

        if out_t != time_steps:
            raise RuntimeError(f"Stored {out_t} frames but expected {time_steps} (warmup_saved={warmup_saved})")

        if return_data:
            data_list.append(data)
        if return_flux:
            flux_list.append(flux)
        if return_flux_faces:
            flux_faces_list.append(flux_faces)

    final_data = np.stack(data_list, axis=0) if return_data else None
    if return_flux:
        final_flux = np.stack(flux_list, axis=0)
        if return_flux_faces:
            final_flux_faces = np.stack(flux_faces_list, axis=0)
            return final_data, final_flux, final_flux_faces
        return final_data, final_flux
    return final_data
