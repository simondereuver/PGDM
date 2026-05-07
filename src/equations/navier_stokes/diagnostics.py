import numpy as np

from .force_field import compute_force_step
from .solver import faces_to_centers

def vorticity_centered(uc, vc, dx, dy):
    # uc,vc: (ny,nx)
    dudy = (uc[2:, :] - uc[:-2, :]) / (2*dy)
    dvdx = (vc[:, 2:] - vc[:, :-2]) / (2*dx)
    # align shapes to (ny-2, nx-2)
    return dvdx[1:-1, :] - dudy[:, 1:-1]

def diagnostics(sim, print_every: int = 500, check_force: bool = True):
    U = sim["u"]          # (T,ny,nx,2)
    div = sim["div"]      # (T,ny,nx)
    dx = float(sim["dx"]); dy = float(sim["dy"])
    mask = sim["mask"].astype(bool)  # (ny,nx)

    if div is None:
        print("diagnostics(sim): sim['div'] is None; set save_div=True to enable divergence diagnostics.")
        return

    T = int(U.shape[0])
    print_every = int(print_every)
    if print_every <= 0:
        print_every = T  # print only the first step

    def dilate_mask(mask: np.ndarray, iters: int = 2) -> np.ndarray:
        """4-neighborhood binary dilation."""
        m = mask.astype(bool).copy()
        for _ in range(iters):
            grown = m.copy()
            grown[1:, :] |= m[:-1, :]
            grown[:-1, :] |= m[1:, :]
            grown[:, 1:] |= m[:, :-1]
            grown[:, :-1] |= m[:, 1:]
            m = grown
        return m

    fluid = ~mask

    fluid_inner = fluid.copy()
    fluid_inner[[0,-1],:] = False
    fluid_inner[:,[0,-1]] = False

    obstacle_band = dilate_mask(mask, iters=2)
    eval_mask = fluid_inner & (~obstacle_band)
    worst = {"t": None, "j": None, "i": None, "val": -1.0}
    stats_inner = []
    stats_eval = []

    def _force_stats(vals: np.ndarray) -> tuple[float, float, float, float]:
        vv = np.asarray(vals, dtype=np.float64)
        vv = vv[np.isfinite(vv)]
        if vv.size == 0:
            return float("nan"), float("nan"), float("nan"), float("nan")
        p90, p99, p999 = np.percentile(vv, [90.0, 99.0, 99.9])
        return float(p90), float(p99), float(p999), float(np.max(vv))

    def _print_force_region(name: str, vals: np.ndarray) -> None:
        p90, p99, p999, vmax = _force_stats(vals)
        print(f"|f| {name:>14s}: p90={p90:.3e} p99={p99:.3e} p99.9={p999:.3e} max={vmax:.3e}")

    for t in range(0, T, print_every):
        d = div[t]
        mean_div_inner = float(np.mean(np.abs(d[fluid_inner])))
        max_div_inner = float(np.max(np.abs(d[fluid_inner])))

        if np.any(eval_mask):
            mean_div_eval = float(np.mean(np.abs(d[eval_mask])))
            max_div_eval = float(np.max(np.abs(d[eval_mask])))
        else:
            mean_div_eval = mean_div_inner
            max_div_eval = max_div_inner

        uc = U[t, :, :, 0]
        vc = U[t, :, :, 1]
        omega = vorticity_centered(uc, vc, dx, dy)

        m2 = fluid_inner[1:-1, 1:-1]
        omega_std = float(np.std(omega[m2]))
        omega_max = float(np.max(np.abs(omega[m2])))

        print(
            f"[step={t:5d}] mean(|div|): proj={mean_div_inner:.3e} | "
            f"max(|div|): proj={max_div_inner:.3e} | "
            f"std(omega)={omega_std:.3e}, max|omega|={omega_max:.3e}"
        )

        stats_inner.append((mean_div_inner, max_div_inner, omega_std, omega_max))
        stats_eval.append((mean_div_eval, max_div_eval, omega_std, omega_max))

        # Track global worst over eval_mask
        if np.any(eval_mask):
            absd = np.abs(d)
            idx_flat = int(np.argmax(absd[eval_mask]))
            jj, ii = np.argwhere(eval_mask)[idx_flat]
            val = float(absd[jj, ii])
            if val > worst["val"]:
                worst = {"t": int(t), "j": int(jj), "i": int(ii), "val": val}

    stats_inner = np.array(stats_inner)
    stats_eval = np.array(stats_eval)
    print("mean(|div|) fluid_inner: min/median/max", stats_inner[:,0].min(), np.median(stats_inner[:,0]), stats_inner[:,0].max())
    print("max(|div|)  fluid_inner: min/median/max", stats_inner[:,1].min(), np.median(stats_inner[:,1]), stats_inner[:,1].max())
    print("mean(|div|) eval_mask:   min/median/max", stats_eval[:,0].min(), np.median(stats_eval[:,0]), stats_eval[:,0].max())
    print("max(|div|)  eval_mask:   min/median/max", stats_eval[:,1].min(), np.median(stats_eval[:,1]), stats_eval[:,1].max())
    print("std(omega):  min/median/max", stats_inner[:,2].min(), np.median(stats_inner[:,2]), stats_inner[:,2].max())
    print("max(|omega|):min/median/max", stats_inner[:,3].min(), np.median(stats_inner[:,3]), stats_inner[:,3].max())
    print("WORST |div| over run:", worst)

    if check_force:
        F = sim.get("f", None)
        if F is None:
            print("No forces stored; enable solver force output to evaluate force scale.")
            return

        F = np.asarray(F)
        if F.ndim != 4 or F.shape[-1] != 2:
            print(f"Force tensor has unexpected shape {F.shape}; expected (T,ny,nx,2).")
            return

        Tf = int(F.shape[0])
        if F.shape[1:3] != mask.shape:
            print(f"Force tensor spatial shape {F.shape[1:3]} does not match mask shape {mask.shape}.")
            return

        if Tf != T:
            print(f"Force frame count differs from velocity frames: f={Tf}, u={T}. Using overlapping prefix.")
        Te = min(Tf, T)
        Fmag = np.sqrt(F[:Te, ..., 0] ** 2 + F[:Te, ..., 1] ** 2)

        outflow_w = min(5, mask.shape[1])
        outflow_strip = np.zeros_like(mask, dtype=bool)
        outflow_strip[:, -outflow_w:] = True
        obstacle_ring = obstacle_band & (~mask)

        global_vals = Fmag[np.isfinite(Fmag)]
        interior_vals = Fmag[:, eval_mask].ravel()
        outflow_vals = Fmag[:, (outflow_strip & fluid)].ravel()
        obstacle_band_vals = Fmag[:, obstacle_ring].ravel()

        print("Force scale diagnostics (|f|):")
        _print_force_region("global", global_vals)
        _print_force_region("interior", interior_vals)
        _print_force_region(f"outflow_last{outflow_w}", outflow_vals)
        _print_force_region("obstacle_band", obstacle_band_vals)

        if "p" in sim:
            P = np.asarray(sim["p"], dtype=np.float64)
            if P.ndim == 3 and P.shape[1:3] == mask.shape and P.shape[0] >= 2:
                dt_term = float(sim.get("dt_frame", sim.get("dt_base", 1.0)))
                u_faces_seq = np.asarray(sim["u_faces"], dtype=np.float64) if "u_faces" in sim else None
                v_faces_seq = np.asarray(sim["v_faces"], dtype=np.float64) if "v_faces" in sim else None

                n_term = min(Te, int(P.shape[0])) - 1
                if n_term > 0 and np.any(eval_mask):
                    sample_n = min(3, n_term)
                    sample_idx = np.linspace(0, n_term - 1, num=sample_n, dtype=int)
                    sample_idx = np.unique(sample_idx)

                    def _p99_abs(arr: np.ndarray, m: np.ndarray) -> float:
                        vals = np.abs(arr[m])
                        vals = vals[np.isfinite(vals)]
                        if vals.size == 0:
                            return float("nan")
                        return float(np.percentile(vals, 99.0))

                    print("Component term diagnostics (p99(|term|) on interior):")
                    for t in sample_idx:
                        if u_faces_seq is not None and v_faces_seq is not None and t + 1 < u_faces_seq.shape[0]:
                            uc, vc = faces_to_centers(u_faces_seq[t], v_faces_seq[t])
                            uc_next, vc_next = faces_to_centers(u_faces_seq[t + 1], v_faces_seq[t + 1])
                            u_faces_t = u_faces_seq[t]
                            v_faces_t = v_faces_seq[t]
                        else:
                            uc = U[t, ..., 0]
                            vc = U[t, ..., 1]
                            uc_next = U[t + 1, ..., 0]
                            vc_next = U[t + 1, ..., 1]
                            u_faces_t = None
                            v_faces_t = None

                        p_mid = 0.5 * (P[t] + P[t + 1])
                        _, _, terms = compute_force_step(
                            uc,
                            vc,
                            uc_next,
                            vc_next,
                            p_mid,
                            mask,
                            dx,
                            dy,
                            dt_term,
                            float(sim["rho"]),
                            float(sim["mu"]),
                            obstacle_dilate_iters=1,
                            return_components=True,
                            u_faces=u_faces_t,
                            v_faces=v_faces_t,
                        )
                        print(
                            f"[term t={int(t):4d}] "
                            f"dt(x/y)={_p99_abs(terms['term_dt_x'], eval_mask):.3e}/{_p99_abs(terms['term_dt_y'], eval_mask):.3e} "
                            f"adv(x/y)={_p99_abs(terms['term_adv_x'], eval_mask):.3e}/{_p99_abs(terms['term_adv_y'], eval_mask):.3e} "
                            f"p(x/y)={_p99_abs(terms['term_p_x'], eval_mask):.3e}/{_p99_abs(terms['term_p_y'], eval_mask):.3e} "
                            f"visc(x/y)={_p99_abs(terms['term_visc_x'], eval_mask):.3e}/{_p99_abs(terms['term_visc_y'], eval_mask):.3e}"
                        )