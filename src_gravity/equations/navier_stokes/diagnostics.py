import numpy as np

def vorticity_centered(uc, vc, dx, dy):
    # uc,vc: (ny,nx)
    dudy = (uc[2:, :] - uc[:-2, :]) / (2*dy)
    dvdx = (vc[:, 2:] - vc[:, :-2]) / (2*dx)
    # align shapes to (ny-2, nx-2)
    return dvdx[1:-1, :] - dudy[:, 1:-1]

def diagnostics(sim, print_every: int = 500):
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