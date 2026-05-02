import argparse
import numpy as np

from src.equations.heat_conduction.params import generate_new_heat_data
from src.equations.heat_conduction.solver import (
    generate_heat_conduction_data,
    reconstruct_from_flux_faces,
)
from src.SR.PySR.SR_functions import (
    pysr_learn_heat_flux_gp,
    compare_gt_vs_augmented_pysr,
)
from src.SR.GPLearn.gplearn_functions import (
    gp_learn_heat_flux_gp,
    compare_gt_vs_augmented,
)
from src.SR.DEAP.SR_fuctions import (
    deap_learn_heat_flux_gp,
    compare_gt_vs_augmented_deap,
)

def _canon_flux_tc(flux_data: np.ndarray) -> np.ndarray:
    """
    Canonicalize flux to (T, C, H, W).

    Accepts:
      - (T, C, H, W)
      - (C, T, H, W)
      - (B, T, C, H, W)  -> takes batch 0

    Returns:
      flux_tc: (T, C, H, W)
    """
    flux_data = np.asarray(flux_data, dtype=np.float32)

    if flux_data.ndim == 5:
        flux_data = flux_data[0]  # take batch 0 -> (T,C,H,W)

    if flux_data.ndim != 4:
        raise ValueError(f"Unexpected flux_data shape: {flux_data.shape}")

    # already (T,C,H,W)
    if flux_data.shape[1] in (2, 4):
        return flux_data

    # maybe (C,T,H,W)
    if flux_data.shape[0] in (2, 4):
        return np.transpose(flux_data, (1, 0, 2, 3))

    raise ValueError(f"Could not interpret flux_data shape: {flux_data.shape}")


def _center_flux_from_tc(flux_tc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert canonical flux (T,C,H,W) into cell-centered (qx, qy), each (T,H,W).

    If C == 4:
      qx = 0.5 * (qx_p + qx_m)
      qy = 0.5 * (qy_p + qy_m)

    If C == 2:
      qx = flux[:,0]
      qy = flux[:,1]
    """
    if flux_tc.shape[1] == 4:
        qx = 0.5 * (flux_tc[:, 0] + flux_tc[:, 1])
        qy = 0.5 * (flux_tc[:, 2] + flux_tc[:, 3])
    elif flux_tc.shape[1] == 2:
        qx = flux_tc[:, 0]
        qy = flux_tc[:, 1]
    else:
        raise ValueError(f"Expected 2 or 4 channels, got {flux_tc.shape[1]}")

    return qx, qy


def _require_face_flux_for_reconstruction(flux_tc: np.ndarray):
    """
    Reconstruction of T uses face fluxes, so require C==4.
    """
    if flux_tc.shape[1] != 4:
        raise ValueError(
            "reconstruct_from_flux_faces requires 4 face-flux channels "
            "[qx_p, qx_m, qy_p, qy_m]. "
            f"Got shape {flux_tc.shape} with C={flux_tc.shape[1]}."
        )


def _prepare_sequence(
    flux_data,
    k,
    source,
    dt,
    *,
    dx: float = 1.0,
    T0=None,
):
    """
    Prepare one independent sequence for SR:
      1) canonicalize flux
      2) reconstruct temperature
      3) compute centered qx, qy
      4) compute last-frame diagnostic stats

    Returns dict with:
      flux_tc, recon, T_seq, qx_seq, qy_seq, T_last, qx_last, qy_last, k
    """
    flux_tc = _canon_flux_tc(flux_data)  # (T,C,H,W)
    _require_face_flux_for_reconstruction(flux_tc)

    T_steps, _, H, W = flux_tc.shape

    k = np.asarray(k, dtype=np.float32)
    if k.ndim == 3 and k.shape[0] == 1:
        k = k[0]
    if k.shape != (H, W):
        raise ValueError(f"k shape {k.shape} incompatible with {(H, W)}")

    if T0 is None:
        T0 = np.zeros((H, W), dtype=np.float32)
    else:
        T0 = np.asarray(T0, dtype=np.float32)
        if T0.shape != (H, W):
            raise ValueError(f"T0 shape {T0.shape} incompatible with {(H, W)}")

    recon = reconstruct_from_flux_faces(
        flux_faces=flux_tc,
        T0=T0,
        dt=float(dt),
        dx=float(dx),
        source=source,
        bc="neumann",
    )  # (T,3,H,W)

    T_seq = recon[:, 0]   # (T,H,W)
    qx_seq, qy_seq = _center_flux_from_tc(flux_tc)

    T_last = T_seq[-1]
    qx_last = qx_seq[-1]
    qy_last = qy_seq[-1]

    dTdy, dTdx = np.gradient(T_last, dx, dx, edge_order=2)

    corr1 = np.corrcoef(qx_last.ravel(), (-dTdx).ravel())[0, 1]
    corr2 = np.corrcoef(qx_last.ravel(), (-(k * dTdx)).ravel())[0, 1]

    return {
        "flux_tc": flux_tc,
        "recon": recon,
        "T_seq": T_seq,
        "qx_seq": qx_seq,
        "qy_seq": qy_seq,
        "T_last": T_last,
        "qx_last": qx_last,
        "qy_last": qy_last,
        "k": k,
        "corr_qx_minus_dTdx": float(corr1),
        "corr_qx_minus_kdTdx": float(corr2),
    }


def _print_stats(tag: str, pack: dict):
    T = pack["T_last"]
    qx = pack["qx_last"]
    k = pack["k"]

    print(f"\n--- {tag} ---")
    print("k stats:", np.min(k), np.max(k), np.mean(k), np.std(k))
    print("T stats:", np.min(T), np.max(T), np.mean(T), np.std(T))
    print("qx stats:", np.min(qx), np.max(qx), np.mean(qx), np.std(qx))
    print("corr(qx, -dTdx):", pack["corr_qx_minus_dTdx"])
    print("corr(qx, -k*dTdx):", pack["corr_qx_minus_kdTdx"])


def run_heat(
    args: argparse.Namespace | None,
    flux_data=None,
    k=None,
    source=None,
    dt=1.0,
    *,
    dx: float = 1.0,
    T0=None,
    crop: int = 2,
    extra_flux_data=None,
    extra_T0=None,
    eval_on_gt: bool = False,
):
    """
    Modes
    -----
    1) GT-only:
         run_heat(None, flux_data=flux_gt, k=k, source=source, dt=dt)

    2) Pred-only:
         run_heat(None, flux_data=flux_pred, k=k, source=source, dt=dt)

    3) GT + predicted augmentation:
         run_heat(
             None,
             flux_data=flux_gt,
             extra_flux_data=flux_pred,
             k=k,
             source=source,
             dt=dt,
         )
    """
    if flux_data is None:
        if args is None:
            raise ValueError("Provide flux_data, or pass args to generate a sample.")

        data, flux, params = generate_new_heat_data(
            args.grid,
            args.grid,
            max_samples=args.max_samples,
            time_steps=32,
            save_every=4,
            return_params=True,
            return_flux=True,
        )

        final_data, flux_data = generate_heat_conduction_data(
            params_list=params,
            time_steps=args.timesteps,
            return_flux=True,
        )

        k = params[0]["k"]
        source = None
        dt = params[0].get("dt_saved", 1.0)
        T0 = params[0]["temp"]

    if k is None:
        raise ValueError("k must be provided when flux_data is provided.")

    pysr_niterations = int(getattr(args, "pysr_niterations", 100) if args is not None else 100)
    pysr_population_size = int(getattr(args, "pysr_population_size", 50) if args is not None else 50)
    pysr_random_state = int(getattr(args, "pysr_random_state", 0) if args is not None else 0)

    # ------------------------------------------------------------------
    # Primary sequence
    # ------------------------------------------------------------------
    primary = _prepare_sequence(
        flux_data=flux_data,
        k=k,
        source=source,
        dt=dt,
        dx=dx,
        T0=T0,
    )
    _print_stats("primary sequence", primary)

    ret = {
        "primary": primary,
    }

    # ------------------------------------------------------------------
    # GPLearn: primary only
    # ------------------------------------------------------------------
    gp_single = gp_learn_heat_flux_gp(
        T=primary["T_seq"],
        k=primary["k"],
        qx=primary["qx_seq"],
        qy=primary["qy_seq"],
        dx=dx,
        crop=crop,
    )
#
    print("\n[GPLearn: primary only]")
    print("GPLEARN Discovered qx:", gp_single["qx_expression"])
    print("GPLEARN Discovered qy:", gp_single["qy_expression"])
    print("GPLEARN Discovered q mse:", gp_single["q_mse"])
#
    ret["gp_single"] = gp_single

    # ------------------------------------------------------------------
    # DEAP: primary only
    # ------------------------------------------------------------------
    deap_single = deap_learn_heat_flux_gp(
        T=primary["T_seq"],
        k=primary["k"],
        qx=primary["qx_seq"],
        qy=primary["qy_seq"],
        dx=dx,
        crop=crop,
        population_size=1200,
        generations=30,
    )
#
    print("\n[DEAP: primary only]")
    print("DEAP Discovered qx:", deap_single["qx_expression"])
    print("DEAP Discovered qy:", deap_single["qy_expression"])
    print("DEAP Discovered q mse:", deap_single["q_mse"])
#
    ret["deap_single"] = deap_single

    # ------------------------------------------------------------------
    # PySR: primary only
    # ------------------------------------------------------------------
    try:
        pysr_single = pysr_learn_heat_flux_gp(
            T=primary["T_seq"],
            k=primary["k"],
            qx=primary["qx_seq"],
            qy=primary["qy_seq"],
            dx=dx,
            crop=crop,
            niterations=pysr_niterations,
            population_size=pysr_population_size,
            random_state=pysr_random_state,
        )

        print("\n[PySR: primary only]")
        print("PySR Discovered qx:", pysr_single["qx_expression"])
        print("PySR Discovered qy:", pysr_single["qy_expression"])
        print("PySR Discovered q mse:", pysr_single["q_mse"])

        ret["pysr_single"] = pysr_single

    except RuntimeError as e:
        print(f"\n[PySR skipped: primary only] {e}")

    # ------------------------------------------------------------------
    # Optional extra sequence
    # ------------------------------------------------------------------
    if extra_flux_data is not None:
        extra = _prepare_sequence(
            flux_data=extra_flux_data,
            k=k,
            source=source,
            dt=dt,
            dx=dx,
            T0=T0 if extra_T0 is None else extra_T0,
        )
        _print_stats("extra sequence", extra)
        ret["extra"] = extra

        # --------------------------------------------------------------
        # DEAP: GT vs GT+pred
        # --------------------------------------------------------------
        deap_augmented = compare_gt_vs_augmented_deap(
            T_gt=primary["T_seq"],
            k_gt=primary["k"],
            qx_gt=primary["qx_seq"],
            qy_gt=primary["qy_seq"],
            T_pred=extra["T_seq"],
            k_pred=extra["k"],
            qx_pred=extra["qx_seq"],
            qy_pred=extra["qy_seq"],
            dx=dx,
            crop=crop,
            eval_on_gt=eval_on_gt,
            population_size=1200,
            generations=30,
        )
#
        print("\n[DEAP: GT only]")
        print("rows x:", deap_augmented["gt_only"]["n_train_x"])
        print("rows y:", deap_augmented["gt_only"]["n_train_y"])
        print("qx:", deap_augmented["gt_only"]["qx_expression"])
        print("qy:", deap_augmented["gt_only"]["qy_expression"])
        print("q mse:", deap_augmented["gt_only"]["q_mse"])
#
        print("\n[DEAP: GT + predicted rows]")
        print("rows x:", deap_augmented["augmented"]["n_train_x"])
        print("rows y:", deap_augmented["augmented"]["n_train_y"])
        print("qx:", deap_augmented["augmented"]["qx_expression"])
        print("qy:", deap_augmented["augmented"]["qy_expression"])
        print("q mse:", deap_augmented["augmented"]["q_mse"])
#
        ret["deap_augmented"] = deap_augmented
#
        # --------------------------------------------------------------
        # GPLearn: GT vs GT+pred
        # --------------------------------------------------------------
        gp_augmented = compare_gt_vs_augmented(
            T_gt=primary["T_seq"],
            k_gt=primary["k"],
            qx_gt=primary["qx_seq"],
            qy_gt=primary["qy_seq"],
            T_pred=extra["T_seq"],
            k_pred=extra["k"],
            qx_pred=extra["qx_seq"],
            qy_pred=extra["qy_seq"],
            dx=dx,
            crop=crop,
            eval_on_gt=eval_on_gt,
        )
#
        print("\n[GPLearn: GT only]")
        print("rows x:", gp_augmented["gt_only"]["n_train_x"])
        print("rows y:", gp_augmented["gt_only"]["n_train_y"])
        print("qx:", gp_augmented["gt_only"]["qx_expression"])
        print("qy:", gp_augmented["gt_only"]["qy_expression"])
        print("q mse:", gp_augmented["gt_only"]["q_mse"])
#
        print("\n[GPLearn: GT + predicted rows]")
        print("rows x:", gp_augmented["augmented"]["n_train_x"])
        print("rows y:", gp_augmented["augmented"]["n_train_y"])
        print("qx:", gp_augmented["augmented"]["qx_expression"])
        print("qy:", gp_augmented["augmented"]["qy_expression"])
        print("q mse:", gp_augmented["augmented"]["q_mse"])
#
        ret["gp_augmented"] = gp_augmented

        # --------------------------------------------------------------
        # PySR: GT vs GT+pred
        # --------------------------------------------------------------
        try:
            pysr_augmented = compare_gt_vs_augmented_pysr(
                T_gt=primary["T_seq"],
                k_gt=primary["k"],
                qx_gt=primary["qx_seq"],
                qy_gt=primary["qy_seq"],
                T_pred=extra["T_seq"],
                k_pred=extra["k"],
                qx_pred=extra["qx_seq"],
                qy_pred=extra["qy_seq"],
                dx=dx,
                crop=crop,
                eval_on_gt=eval_on_gt,
                niterations=pysr_niterations,
                population_size=pysr_population_size,
                random_state=pysr_random_state,
            )

            print("\n[PySR: GT only]")
            print("rows x:", pysr_augmented["gt_only"]["n_train_x"])
            print("rows y:", pysr_augmented["gt_only"]["n_train_y"])
            print("qx:", pysr_augmented["gt_only"]["qx_expression"])
            print("qy:", pysr_augmented["gt_only"]["qy_expression"])
            print("q mse:", pysr_augmented["gt_only"]["q_mse"])

            print("\n[PySR: GT + predicted rows]")
            print("rows x:", pysr_augmented["augmented"]["n_train_x"])
            print("rows y:", pysr_augmented["augmented"]["n_train_y"])
            print("qx:", pysr_augmented["augmented"]["qx_expression"])
            print("qy:", pysr_augmented["augmented"]["qy_expression"])
            print("q mse:", pysr_augmented["augmented"]["q_mse"])

            ret["pysr_augmented"] = pysr_augmented

        except RuntimeError as e:
            print(f"\n[PySR skipped: GT vs GT+pred] {e}")

    return ret
