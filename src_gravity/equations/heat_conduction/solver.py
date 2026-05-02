import numpy as np
from tqdm import tqdm


def _ensure_yx(arr: np.ndarray, Nx: int, Ny: int, name: str):
    """
    Ensure array is in (Ny, Nx) layout.
    Accepts either (Ny, Nx) or legacy (Nx, Ny) and transposes if needed.

    Returns:
      arr_yx: (Ny, Nx)
      was_transposed: bool
    """
    if arr.shape == (Ny, Nx):
        return arr, False
    if arr.shape == (Nx, Ny):
        return arr.T, True
    raise ValueError(f"{name} shape {arr.shape} incompatible with Nx={Nx}, Ny={Ny}")


def make_time_profile(time_steps: int, mode="random_blocks", rng=None) -> np.ndarray:
    """
    Create a(t) in [0,1] with random on/off intervals.
    Returns shape (time_steps,) float32.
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

    # sometimes make it continuous (more often on)
    if rng.random() < 0.3:
        a = np.maximum(a, 0.2).astype(np.float32)

    return a


def generate_heat_conduction_data(
    params_list,
    time_steps: int = 100,
    return_flux: bool = False,
    return_flux_faces: bool = False,
    save_every: int = 1,
) -> np.ndarray:
    """
    Generates heat conduction data for each params in params_list.

    Output:
      final_data: (B, T, 3, Ny, Nx) where channels are [T, T_dot, T_ddot].

    If return_flux=True:
      final_flux: (B, T, 2, Ny, Nx) where channels are [qx, qy] (cell-centered).

    If return_flux_faces=True:
      final_flux_faces: (B, T, 4, Ny, Nx) with channels [qx_p, qx_m, qy_p, qy_m]
      (face fluxes, interior filled; boundaries 0).

    IMPORTANT FIXES IN THIS VERSION:
      1) Source scaling: source is now "per unit time" (NO division by dt).
         - init_heat is interpreted as source strength (units of T / time)
         - Update uses dt * source, as in standard PDE discretization.
      2) Saved derivatives use dt_saved = dt * save_every (not dt).
    """
    data_list = []
    flux_list = []
    flux_faces_list = []

    for params in tqdm(params_list, desc="Generating heat data"):
        Nx, Ny = int(params["Nx"]), int(params["Ny"])
        dx = float(params["dx"])
        dt = float(params["dt"])
        save_every = int(save_every)
        dt_saved = dt * save_every
        internal_steps = int(time_steps) * save_every

        # --- Ensure all fields are in (Ny, Nx) ---
        T_yx, T_transposed = _ensure_yx(params["temp"].astype(np.float32), Nx, Ny, "temp")
        k_yx, k_transposed = _ensure_yx(params["k"].astype(np.float32), Nx, Ny, "k")

        # --- Explicit diffusion stability check (CFL-ish) ---
        k_max = float(np.max(k_yx))
        if k_max > 0.0:
            dt_max = dx * dx / (4.0 * k_max)
            if dt > dt_max:
                raise ValueError(
                    f"Unstable explicit scheme: dt={dt:.3e} exceeds "
                    f"dt_max={dt_max:.3e} (dx^2 / (4*max(k)))"
                )

        # source blob may be stored in params; if not, treat as zeros
        if "_source_blob" in params and params["_source_blob"] is not None:
            blob_yx, blob_transposed = _ensure_yx(
                params["_source_blob"].astype(np.float32), Nx, Ny, "_source_blob"
            )
        else:
            blob_yx = np.zeros((Ny, Nx), dtype=np.float32)
            blob_transposed = False

        if T_transposed != k_transposed:
            raise ValueError("Inconsistent array conventions: temp and k use different layouts.")

        # --- Allocate outputs in standard (Ny, Nx) ---
        data = np.zeros((time_steps, 3, Ny, Nx), dtype=np.float32)
        flux = np.zeros((time_steps, 2, Ny, Nx), dtype=np.float32) if return_flux else None
        flux_faces = np.zeros((time_steps, 4, Ny, Nx), dtype=np.float32) if return_flux_faces else None

        # --- RNG + time profile ---
        rng = np.random.default_rng(params.get("seed", None))
        a_out = make_time_profile(time_steps, mode=params.get("source_time_mode", "random_blocks"), rng=rng)
        params["_a_out"] = a_out.copy()

        # Important: a_out is at SAVED resolution. Repeat for internal steps.
        a_internal = np.repeat(a_out, save_every).astype(np.float32)

        # --- Prepare mutable state ---
        T = T_yx.copy()
        T_saved_prev = None
        T_saved_prev2 = None
        out_t = 0

        # Preallocate working arrays
        qx_p = np.zeros((Ny, Nx), dtype=np.float32)
        qx_m = np.zeros((Ny, Nx), dtype=np.float32)
        qy_p = np.zeros((Ny, Nx), dtype=np.float32)
        qy_m = np.zeros((Ny, Nx), dtype=np.float32)

        Iy = slice(1, -1)
        Ix = slice(1, -1)

        # ----- Source semantics -----
        # source_power is total power per unit time (conceptually)
        source_power = float(params["source_power"])

        for m in range(internal_steps):
            # --- source (per unit time) ---
            amp = float(a_internal[m])
            source = (source_power * amp) * blob_yx  # (Ny, Nx) == S(x,t), NOT divided by dt

            # --- Vectorized fluxes on interior ---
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

            # --- Update temperature ---
            # Standard explicit step: T_new = T + dt*(div_q + source)
            T_new = T.copy()
            T_new[Iy, Ix] = Tc + dt * (div_q + source[Iy, Ix])

            # Neumann BCs (insulated)
            T_new[0, :] = T_new[1, :]
            T_new[-1, :] = T_new[-2, :]
            T_new[:, 0] = T_new[:, 1]
            T_new[:, -1] = T_new[:, -2]

            x = T_new  # (Ny, Nx)

            # --- Save every N internal steps ---
            if (m % save_every) == (save_every - 1):
                # derivatives at SAVED resolution (dt_saved!)
                if T_saved_prev is None:
                    x_dot = np.zeros_like(x)
                    x_ddot = np.zeros_like(x)
                elif T_saved_prev2 is None:
                    x_dot = (x - T_saved_prev) / dt_saved
                    x_ddot = np.zeros_like(x)
                else:
                    x_dot = (x - T_saved_prev) / dt_saved
                    x_ddot = (x - 2.0 * T_saved_prev + T_saved_prev2) / (dt_saved ** 2)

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

                T_saved_prev2 = T_saved_prev
                T_saved_prev = x.copy()
                out_t += 1

            T = T_new

        if out_t != time_steps:
            raise RuntimeError(f"Saved {out_t} frames but expected {time_steps}")

        data_list.append(data)
        if return_flux:
            flux_list.append(flux)
        if return_flux_faces:
            flux_faces_list.append(flux_faces)

    final_data = np.stack(data_list, axis=0)  # (B,T,3,Ny,Nx)

    if return_flux:
        final_flux = np.stack(flux_list, axis=0)  # (B,T,2,Ny,Nx)
        if return_flux_faces:
            final_flux_faces = np.stack(flux_faces_list, axis=0)  # (B,T,4,Ny,Nx)
            return final_data, final_flux, final_flux_faces
        return final_data, final_flux

    return final_data


def make_gaussian_blob(Nx: int, Ny: int, cx: int, cy: int, sigma_pix: float) -> np.ndarray:
    """
    Return Gaussian blob in standard (Ny, Nx) layout.
    cx, cy are in (x,y) coordinates.
    """
    x = np.arange(Nx)[None, :]  # (1, Nx)
    y = np.arange(Ny)[:, None]  # (Ny, 1)
    blob = np.exp(-(((x - cx) ** 2) + ((y - cy) ** 2)) / (2.0 * sigma_pix ** 2)).astype(np.float32)

    m = float(blob.max())
    if m > 0:
        blob /= m
    return blob


def make_uniform_disk_blob(Nx: int, Ny: int, cx: int, cy: int, r_pix: float) -> np.ndarray:
    """
    Return a uniform (binary) disk blob in (Ny, Nx) layout.
    All pixels inside radius r_pix are 1, else 0.
    """
    x = np.arange(Nx)[None, :]
    y = np.arange(Ny)[:, None]
    blob = (((x - cx) ** 2 + (y - cy) ** 2) <= (r_pix ** 2)).astype(np.float32)
    return blob


def reconstruct_from_flux_faces(
    flux_faces: np.ndarray,
    T0: np.ndarray,
    dt: float,
    dx: float,
    source: np.ndarray | None = None,
    bc: str = "neumann",
) -> np.ndarray:
    """
    Reconstruct temperature using face fluxes.

    flux_faces:
      - (T, 4, Ny, Nx) or
      - (B, T, 4, Ny, Nx)
      channels = [qx_p, qx_m, qy_p, qy_m]

    T0:
      - (Ny, Nx) or
      - (B, Ny, Nx)

    source accepted shapes:
      - (Ny, Nx)                  constant in time, non-batch
      - (T, Ny, Nx)               time-varying, non-batch
      - (B, Ny, Nx)               constant in time, batched
      - (B, T, Ny, Nx)            time-varying, batched
      - (1, Ny, Nx)               one frame, broadcast over T
      - (B, 1, Ny, Nx)            one frame per batch, broadcast over T

    Returns:
      - (T, 3, Ny, Nx) if input was non-batch
      - (B, T, 3, Ny, Nx) if input was batched
    """
    has_batch = flux_faces.ndim == 5

    if not has_batch:
        flux_faces = flux_faces[None, ...]   # (1, T, 4, Ny, Nx)
        T0 = T0[None, ...]                   # (1, Ny, Nx)

    B, T, _, Ny, Nx = flux_faces.shape

    # Normalize source to shape (B, T, Ny, Nx)
    if source is None:
        source_bt = None
    else:
        source = np.asarray(source, dtype=np.float32)

        if source.ndim == 2:
            # (Ny, Nx) -> (1, 1, Ny, Nx) -> broadcast
            source = source[None, None, ...]
        elif source.ndim == 3:
            if source.shape == (T, Ny, Nx):
                # non-batch time-varying
                source = source[None, ...]   # (1, T, Ny, Nx)
            elif source.shape == (B, Ny, Nx):
                # batch constant in time
                source = source[:, None, ...]  # (B, 1, Ny, Nx)
            elif source.shape == (1, Ny, Nx):
                # one source frame
                source = source[:, None, ...]  # (1, 1, Ny, Nx)
            else:
                raise ValueError(f"Unsupported 3D source shape: {source.shape}")
        elif source.ndim == 4:
            pass  # assume already (B, T, Ny, Nx) or (B, 1, Ny, Nx)
        else:
            raise ValueError(f"Unsupported source ndim={source.ndim}, shape={source.shape}")

        # Broadcast batch
        if source.shape[0] == 1 and B > 1:
            source = np.broadcast_to(source, (B, *source.shape[1:]))

        # Broadcast time
        if source.shape[1] == 1 and T > 1:
            source = np.broadcast_to(source, (source.shape[0], T, Ny, Nx))

        if source.shape != (B, T, Ny, Nx):
            raise ValueError(
                f"Source shape after normalization is {source.shape}, expected {(B, T, Ny, Nx)}"
            )

        source_bt = source

    out = np.zeros((B, T, 3, Ny, Nx), dtype=np.float32)

    Iy = slice(1, -1)
    Ix = slice(1, -1)
    
    for b in range(B):
        T_prev = T0[b].astype(np.float32).copy()
        T_prev2 = T_prev.copy()
        for t in range(T):
            qx_p = flux_faces[b, t, 0]
            qx_m = flux_faces[b, t, 1]
            qy_p = flux_faces[b, t, 2]
            qy_m = flux_faces[b, t, 3]

            div_q = np.zeros_like(T_prev)
            div_q[Iy, Ix] = -(qx_p[Iy, Ix] - qx_m[Iy, Ix] + qy_p[Iy, Ix] - qy_m[Iy, Ix]) / dx

            s = 0.0 if source_bt is None else source_bt[b, t]

            T_new = T_prev + dt * (div_q + s)

            if bc == "neumann":
                T_new[0, :] = T_new[1, :]
                T_new[-1, :] = T_new[-2, :]
                T_new[:, 0] = T_new[:, 1]
                T_new[:, -1] = T_new[:, -2]

            if t == 0:
                T_dot = np.zeros_like(T_new)
                T_ddot = np.zeros_like(T_new)
            elif t == 1:
                T_dot = (T_new - T_prev) / dt
                T_ddot = np.zeros_like(T_new)
            else:
                T_dot = (T_new - T_prev) / dt
                T_ddot = (T_new - 2.0 * T_prev + T_prev2) / (dt ** 2)

            out[b, t, 0] = T_new
            out[b, t, 1] = T_dot
            out[b, t, 2] = T_ddot

            T_prev2[:] = T_prev
            T_prev[:] = T_new

    return out if has_batch else out[0]