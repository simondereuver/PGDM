from __future__ import annotations

import argparse
import numpy as np

from src.equations.gravity.params import generate_new_gravity_data
from src.SR.PySR.gravity_SR_functions import (
    pysr_learn_gravity_poisson_gp,
    compare_gt_vs_augmented_gravity_pysr,
)
from src.SR.GPLearn.gplearn_gravity_functions import (
    gp_learn_gravity_poisson_gp,
    compare_gt_vs_augmented_gravity,
)
from src.SR.DEAP.gravity_SR_functions import (
    deap_learn_gravity_poisson_gp,
    compare_gt_vs_augmented_gravity_deap,
)


def periodic_laplacian_2d(u: np.ndarray, dx: float) -> np.ndarray:
    return (
        np.roll(u, shift=+1, axis=-1)
        + np.roll(u, shift=-1, axis=-1)
        + np.roll(u, shift=+1, axis=-2)
        + np.roll(u, shift=-1, axis=-2)
        - 4.0 * u
    ) / (float(dx) ** 2)


def _canon_scalar_tc(x: np.ndarray) -> np.ndarray:
    """
    Canonicalize scalar sequence to (T, H, W).

    Accepts:
      - (T, H, W)
      - (T, 1, H, W)
      - (1, T, H, W)
      - (B, T, 1, H, W) -> takes batch 0
      - (H, W)
    """
    x = np.asarray(x, dtype=np.float32)

    if x.ndim == 5:
        x = x[0]  # (T,1,H,W)

    if x.ndim == 4:
        if x.shape[1] == 1:
            return x[:, 0]
        if x.shape[0] == 1:
            return x[0]
        raise ValueError(f"Could not interpret scalar 4D shape: {x.shape}")

    if x.ndim == 3:
        return x

    if x.ndim == 2:
        return x[None, ...]

    raise ValueError(f"Unexpected scalar sequence shape: {x.shape}")


def _prepare_sequence(
    phi_data,
    rho_data,
    *,
    dx: float = 1.0,
):
    phi_seq = _canon_scalar_tc(phi_data)
    rho_seq = _canon_scalar_tc(rho_data)

    if phi_seq.shape != rho_seq.shape:
        raise ValueError(f"Shape mismatch: phi={phi_seq.shape}, rho={rho_seq.shape}")

    T, H, W = phi_seq.shape

    phi_last = phi_seq[-1]
    rho_last = rho_seq[-1]
    rho_c_last = rho_last - float(rho_last.mean())
    lap_last = periodic_laplacian_2d(phi_last, dx=dx)

    corr = np.corrcoef(lap_last.ravel(), rho_c_last.ravel())[0, 1]

    return {
        "phi_seq": phi_seq,
        "rho_seq": rho_seq,
        "phi_last": phi_last,
        "rho_last": rho_last,
        "rho_c_last": rho_c_last,
        "lap_last": lap_last,
        "corr_lap_phi_vs_rho_c": float(corr),
    }


def _print_stats(tag: str, pack: dict):
    phi = pack["phi_last"]
    rho = pack["rho_last"]
    lap = pack["lap_last"]

    print(f"\n--- {tag} ---")
    print("phi stats:", np.min(phi), np.max(phi), np.mean(phi), np.std(phi))
    print("rho stats:", np.min(rho), np.max(rho), np.mean(rho), np.std(rho))
    print("lap(phi) stats:", np.min(lap), np.max(lap), np.mean(lap), np.std(lap))
    print("corr(lap(phi), rho-rho_mean):", pack["corr_lap_phi_vs_rho_c"])


def run_gravity(
    args: argparse.Namespace | None,
    phi_data=None,
    rho_data=None,
    *,
    dx: float = 1.0,
    crop: int = 2,
    extra_phi_data=None,
    extra_rho_data=None,
    eval_on_gt: bool = False,
):
    """
    Modes
    -----
    1) GT-only:
         run_gravity(None, phi_data=phi_gt, rho_data=rho_gt)

    2) Pred-only:
         run_gravity(None, phi_data=phi_pred, rho_data=rho_gt)

    3) GT + predicted augmentation:
         run_gravity(
             None,
             phi_data=phi_gt,
             rho_data=rho_gt,
             extra_phi_data=phi_pred,
             extra_rho_data=rho_gt,
         )
    """
    if phi_data is None or rho_data is None:
        if args is None:
            raise ValueError("Provide phi_data and rho_data, or pass args to generate a sample.")

        data, rho, params_list = generate_new_gravity_data(
            Nx=args.grid,
            Ny=args.grid,
            max_samples=args.max_samples,
            time_steps=args.timesteps,
            return_params=True,
            return_rho=True,
        )
        phi_data = data[0, :, 0]      # (T,H,W)
        rho_data = rho[0, :, 0]       # (T,H,W)

    pysr_niterations = int(getattr(args, "pysr_niterations", 100) if args is not None else 100)
    pysr_population_size = int(getattr(args, "pysr_population_size", 50) if args is not None else 50)
    pysr_random_state = int(getattr(args, "pysr_random_state", 0) if args is not None else 0)

    primary = _prepare_sequence(
        phi_data=phi_data,
        rho_data=rho_data,
        dx=dx,
    )
    _print_stats("primary sequence", primary)

    ret = {
        "primary": primary,
    }

    gp_single = gp_learn_gravity_poisson_gp(
        phi=primary["phi_seq"],
        rho=primary["rho_seq"],
        dx=dx,
        crop=crop,
    )
    print("\n[GPLearn: primary only]")
    print("expression:", gp_single["expression"])
    print("mse:", gp_single["mse"])
    ret["gp_single"] = gp_single

    deap_single = deap_learn_gravity_poisson_gp(
        phi=primary["phi_seq"],
        rho=primary["rho_seq"],
        dx=dx,
        crop=crop,
        population_size=1200,
        generations=30,
    )
    print("\n[DEAP: primary only]")
    print("expression:", deap_single["expression"])
    print("mse:", deap_single["mse"])
    ret["deap_single"] = deap_single

    try:
        pysr_single = pysr_learn_gravity_poisson_gp(
            phi=primary["phi_seq"],
            rho=primary["rho_seq"],
            dx=dx,
            crop=crop,
            niterations=pysr_niterations,
            population_size=pysr_population_size,
            random_state=pysr_random_state,
        )
        print("\n[PySR: primary only]")
        print("expression:", pysr_single["expression"])
        print("mse:", pysr_single["mse"])
        ret["pysr_single"] = pysr_single
    except RuntimeError as e:
        print(f"\n[PySR skipped: primary only] {e}")

    if extra_phi_data is not None and extra_rho_data is not None:
        extra = _prepare_sequence(
            phi_data=extra_phi_data,
            rho_data=extra_rho_data,
            dx=dx,
        )
        _print_stats("extra sequence", extra)
        ret["extra"] = extra

        deap_augmented = compare_gt_vs_augmented_gravity_deap(
            phi_gt=primary["phi_seq"],
            rho_gt=primary["rho_seq"],
            phi_pred=extra["phi_seq"],
            rho_pred=extra["rho_seq"],
            dx=dx,
            crop=crop,
            eval_on_gt=eval_on_gt,
            population_size=1200,
            generations=30,
        )
        ret["deap_augmented"] = deap_augmented

        gp_augmented = compare_gt_vs_augmented_gravity(
            phi_gt=primary["phi_seq"],
            rho_gt=primary["rho_seq"],
            phi_pred=extra["phi_seq"],
            rho_pred=extra["rho_seq"],
            dx=dx,
            crop=crop,
            eval_on_gt=eval_on_gt,
        )
        ret["gp_augmented"] = gp_augmented

        try:
            pysr_augmented = compare_gt_vs_augmented_gravity_pysr(
                phi_gt=primary["phi_seq"],
                rho_gt=primary["rho_seq"],
                phi_pred=extra["phi_seq"],
                rho_pred=extra["rho_seq"],
                dx=dx,
                crop=crop,
                eval_on_gt=eval_on_gt,
                niterations=pysr_niterations,
                population_size=pysr_population_size,
                random_state=pysr_random_state,
            )
            ret["pysr_augmented"] = pysr_augmented
        except RuntimeError as e:
            print(f"\n[PySR skipped: GT vs GT+pred] {e}")

    return ret