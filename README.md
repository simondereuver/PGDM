# PGDM: Physics-Guided Diffusion Models for Symbolic Regression

This repository accompanies our NeurIPS paper (to appear) and provides a full pipeline for physics-guided data generation, diffusion modeling, corrector training, and symbolic regression on two PDE systems: incompressible Navier-Stokes and 2D heat conduction.

## Abstract

Fill in later.

## Overview

PGDM is a modular framework that combines:
- physics-aware data generation for PDE systems,
- generative modeling (VAE + diffusion model) for synthetic sequence creation,
- a physics-guided corrector that improves physical validity,
- symbolic regression backends (PySR, DEAP-GP, gplearn) for equation recovery,
- evaluation utilities for fidelity and physical consistency metrics.

## Table of contents

- Overview
- Repository layout
- Setup
- Quickstart
- Experimental design
- Reproducing paper results
- Training the generative models
- Data generation
- Dependencies
- Citation
- Contributing
- Bug reports
- Contact

## Repository layout

- `src/`: core training, data loaders, evaluation scripts, symbolic regression, and aggregation
- `jobs/`: Slurm scripts (the Python commands are shown below)
- `data/`: cached datasets and splits
- `checkpoints/`: model checkpoints
- `results/`: SR outputs, fidelity evaluations, and aggregated tables
- `runs/`, `outputs/`, `notebooks/`, `diagnostics/`: logs and analysis utilities

## Setup

- Python 3.10+ recommended
- Install dependencies (choose the PyTorch wheel that matches your CUDA/CPU)

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

For the server environment (training VAE and diffusion models):

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements_server.txt
```

## Quickstart

Run a single symbolic regression backend with synthetic-only data:

```
python -m src.SR.run_all_ns_backends \
	--backends pysr \
	--out-dir results/NS_KEEP_N_0_RESULTS/KEEP_N_0_prod_ns_pysr_v_independent_128_final_$(date +%Y%m%d_%H%M%S) \
	--dm-ckpt checkpoints/unet3d_ns_lat128_20260419-023648.pt \
	--corrector-ckpt checkpoints/ns_field_corrector/run_corr_dm_lat128_r7_long_gentle/corrector_best.pt \
	--data-root data/ns2d \
	--split test \
	--equation v \
	--num-seq 30 \
	--seeds 0,1,2,3,4 \
	--keep-n-real-list 0 \
	--budget-mode independent \
	--crop-h 64 \
	--crop-w 64 \
	--max-points 132000 \
	--dm-steps 80 \
	--dm-rho 7.0 \
	--viscous-feature-mode raw \
	--pysr-niterations 3 \
	--pysr-population-size 20 \
	--pysr-parsimony 0.0 \
	--pysr-maxsize 30 \
	--pysr-model-selection best \
	--keep-n-real-policy full_range_uniform
```

## Experimental design

The pipeline is composed of four primary components:

1) Data generation: Synthetic PDE trajectories are produced by cached data generators for Navier-Stokes and heat conduction.
2) Generative model: A VAE encodes PDE fields into latent space, and a diffusion model generates synthetic sequences.
3) Physics-guided corrector: A learned corrector improves physical consistency of generated sequences.
4) Symbolic regression: PySR, DEAP-GP, and gplearn recover governing equations from the generated sequences.

## Reproducing paper results

### Symbolic regression (KEEP_N_0)

All SR outputs are written under `results/NS_KEEP_N_0_RESULTS/`.

Navier-Stokes (DEAP):

```
python -m src.SR.run_all_ns_backends \
	--backends deap \
	--out-dir results/NS_KEEP_N_0_RESULTS/KEEP_N_0_prod_ns_deap_v_independent_128_final_$(date +%Y%m%d_%H%M%S) \
	--dm-ckpt checkpoints/unet3d_ns_lat128_20260419-023648.pt \
	--corrector-ckpt checkpoints/ns_field_corrector/run_corr_dm_lat128_r7_long_gentle/corrector_best.pt \
	--data-root data/ns2d \
	--split test \
	--equation v \
	--num-seq 30 \
	--seeds 0,1,2,3,4 \
	--keep-n-real-list 0 \
	--budget-mode independent \
	--crop-h 64 \
	--crop-w 64 \
	--max-points 132000 \
	--dm-steps 80 \
	--dm-rho 7.0 \
	--viscous-feature-mode raw \
	--deap-niterations 12 \
	--deap-population-size 300 \
	--deap-tournament-size 7 \
	--deap-init-depth-min 1 \
	--deap-init-depth-max 4 \
	--deap-max-tree-height 6 \
	--deap-const-min -0.25 \
	--deap-const-max 0.25 \
	--deap-cxpb 0.7 \
	--deap-mutpb 0.2 \
	--deap-complexity-penalty 1e-4 \
	--deap-function-set add,sub,mul,div \
	--keep-n-real-policy full_range_uniform
```

Navier-Stokes (gplearn):

```
python -m src.SR.run_all_ns_backends \
	--backends gplearn \
	--out-dir results/NS_KEEP_N_0_RESULTS/KEEP_N_0_prod_ns_gplearn_v_independent_128_final_$(date +%Y%m%d_%H%M%S) \
	--dm-ckpt checkpoints/unet3d_ns_lat128_20260419-023648.pt \
	--corrector-ckpt checkpoints/ns_field_corrector/run_corr_dm_lat128_r7_long_gentle/corrector_best.pt \
	--data-root data/ns2d \
	--split test \
	--equation v \
	--num-seq 30 \
	--seeds 0,1,2,3,4 \
	--keep-n-real-list 0 \
	--budget-mode independent \
	--crop-h 64 \
	--crop-w 64 \
	--max-points 132000 \
	--dm-steps 80 \
	--dm-rho 7.0 \
	--viscous-feature-mode raw \
	--gplearn-niterations 8 \
	--gplearn-population-size 500 \
	--gplearn-tournament-size 20 \
	--gplearn-parsimony-coefficient 0.001 \
	--gplearn-const-min -0.25 \
	--gplearn-const-max 0.25 \
	--gplearn-init-depth-min 1 \
	--gplearn-init-depth-max 4 \
	--gplearn-gp-verbose 0 \
	--keep-n-real-policy full_range_uniform
```

Navier-Stokes (PySR):

```
python -m src.SR.run_all_ns_backends \
	--backends pysr \
	--out-dir results/NS_KEEP_N_0_RESULTS/KEEP_N_0_prod_ns_pysr_v_independent_128_final_$(date +%Y%m%d_%H%M%S) \
	--dm-ckpt checkpoints/unet3d_ns_lat128_20260419-023648.pt \
	--corrector-ckpt checkpoints/ns_field_corrector/run_corr_dm_lat128_r7_long_gentle/corrector_best.pt \
	--data-root data/ns2d \
	--split test \
	--equation v \
	--num-seq 30 \
	--seeds 0,1,2,3,4 \
	--keep-n-real-list 0 \
	--budget-mode independent \
	--crop-h 64 \
	--crop-w 64 \
	--max-points 132000 \
	--dm-steps 80 \
	--dm-rho 7.0 \
	--viscous-feature-mode raw \
	--pysr-niterations 3 \
	--pysr-population-size 20 \
	--pysr-parsimony 0.0 \
	--pysr-maxsize 30 \
	--pysr-model-selection best \
	--keep-n-real-policy full_range_uniform
```

Heat conduction (DEAP):

```
python -m src.SR.run_all_heat_backends \
	--backends deap \
	--out-dir results/NS_KEEP_N_0_RESULTS/KEEP_N_0_prod_hc_deap_primary_30seq_5seed_$(date +%Y%m%d_%H%M%S) \
	--dm-ckpt checkpoints/tamas_hc_models/unet3d_latent_lat64_phys.pt \
	--corrector-ckpt checkpoints/tamas_hc_models/corrector_best.pt \
	--data-root data/heat_conduction \
	--split test \
	--num-seq 30 \
	--seeds 0,1,2,3,4 \
	--keep-n-real-list 0 \
	--budget-mode independent \
	--crop-h 64 \
	--crop-w 64 \
	--max-points 132000 \
	--dm-steps 80 \
	--dm-rho 7.0 \
	--save-every 1 \
	--deap-population-size 300 \
	--deap-generations 12 \
	--deap-tournament-size 7 \
	--deap-height-limit 6 \
	--deap-complexity-penalty 1e-4
```

Heat conduction (gplearn):

```
python -m src.SR.run_all_heat_backends \
	--backends gplearn \
	--out-dir results/NS_KEEP_N_0_RESULTS/KEEP_N_0_prod_hc_gplearn_500x8_30seq_5seed_$(date +%Y%m%d_%H%M%S) \
	--dm-ckpt checkpoints/tamas_hc_models/unet3d_latent_lat64_phys.pt \
	--corrector-ckpt checkpoints/tamas_hc_models/corrector_best.pt \
	--data-root data/heat_conduction \
	--split test \
	--num-seq 30 \
	--seeds 0,1,2,3,4 \
	--keep-n-real-list 0 \
	--budget-mode independent \
	--crop-h 64 \
	--crop-w 64 \
	--max-points 132000 \
	--dm-steps 80 \
	--dm-rho 7.0 \
	--save-every 1 \
	--gplearn-population-size 500 \
	--gplearn-generations 8
```

Heat conduction (PySR):

```
python -m src.SR.run_all_heat_backends \
	--backends pysr \
	--out-dir results/NS_KEEP_N_0_RESULTS/KEEP_N_0_prod_hc_pysr_primary_30seq_5seed_$(date +%Y%m%d_%H%M%S) \
	--dm-ckpt checkpoints/tamas_hc_models/unet3d_latent_lat64_phys.pt \
	--corrector-ckpt checkpoints/tamas_hc_models/corrector_best.pt \
	--data-root data/heat_conduction \
	--split test \
	--num-seq 30 \
	--seeds 0,1,2,3,4 \
	--keep-n-real-list 0 \
	--budget-mode independent \
	--crop-h 64 \
	--crop-w 64 \
	--max-points 132000 \
	--dm-steps 80 \
	--dm-rho 7.0 \
	--save-every 1 \
	--pysr-niterations 3 \
	--pysr-population-size 20 \
	--pysr-parsimony 0.0 \
	--pysr-maxsize 30 \
	--pysr-model-selection best
```

Sparsity experiments: set `--keep-n-real-list 2,4,8,16` (or any list you want) to mix real data with synthetic sequences.

### Aggregate SR results

```
python -m src.SR.common_utils.aggregate_main_results \
	--main-csv-glob "results/NS_KEEP_N_0_RESULTS/**/hc_*_test.csv" \
	--main-csv-glob "results/NS_KEEP_N_0_RESULTS/**/ns_*_test.csv" \
	--keep-n-real 0 \
	--out-dir "results/NS_KEEP_N_0_RESULTS/aggregate_keep_n_0_$(date +%Y%m%d_%H%M%S)"
```

### Fidelity evaluation

Heat conduction:

```
python -m src.direct_heat_fidelity_eval \
	--out-dir results/eval_hc_fidelity_64seq_1seed_$(date +%Y%m%d_%H%M%S) \
	--dm-ckpt checkpoints/tamas_hc_models/unet3d_latent_lat64_phys.pt \
	--corrector-ckpt checkpoints/tamas_hc_models/corrector_best.pt \
	--data-root data/heat_conduction \
	--split test \
	--num-seq 64 \
	--seeds 0 \
	--dm-steps 80 \
	--dm-rho 7.0 \
	--save-every 1 \
	--device cuda
```

Navier-Stokes:

```
python -m src.direct_ns_fidelity_eval \
	--out-dir results/eval_ns_fidelity_64seq_1seed_$(date +%Y%m%d_%H%M%S) \
	--dm-ckpt checkpoints/unet3d_ns_lat128_20260419-023648.pt \
	--corrector-ckpt checkpoints/ns_field_corrector/run_corr_dm_lat128_r7_long_gentle/corrector_best.pt \
	--data-root data/ns2d \
	--split test \
	--num-seq 64 \
	--seeds 0 \
	--dm-steps 80 \
	--dm-rho 7.0 \
	--device cuda
```

Paper metrics (output columns in `metrics.csv`):
- Heat: `flux_mse_to_gt`, `flux_r2_to_gt`, `q_mse_to_gt`, `q_r2_to_gt`, `temp_recon_mse_to_gt`, `temp_recon_r2_to_gt`, `divq_mse_to_gt`, `fourier_l1`, `fourier_rmse`
- Navier-Stokes: `mse_to_gt`, `loss_div`, `loss_mom`, `loss_bc`, `loss_p_gauge`, `loss_p_solid`, `solid_face_vel_abs_mean`

## Training the generative models

### Navier-Stokes VAE

```
python -m src.train_vae_ns \
	--epochs 140 \
	--batch-size 24 \
	--num-workers 4 \
	--lr 8e-05 \
	--beta 1e-4 \
	--latent-dim 128 \
	--base-ch 48 \
	--num-downsamples 2 \
	--w-deriv 0.5 \
	--w-lap 0.25 \
	--deriv-ch-w-u 1.8 \
	--deriv-ch-w-v 1.0 \
	--deriv-ch-w-p 3.0 \
	--cache-name ns_uv_faces_p_pad160_varnu_re080_250_u055_090_r075_105_ss1 \
	--face-pack-pad-to-h 160 \
	--face-pack-pad-to-w 160 \
	--generation-chunk-size 16 \
	--mp-workers 4 \
	--sample-stats-n 1200000
```

Note: `train_vae_ns` currently uses the `uv_faces_p` field representation internally (no CLI flag).

### Navier-Stokes diffusion model

```
python -m src.train_ldm_ns \
	--vae_ckpt checkpoints/vae_ns/20260327-114504/vae_ns_last.pt \
	--epochs 180 \
	--batch_size 8 \
	--num_workers 8 \
	--lr 0.00012 \
	--x0_aux_weight 0.9 \
	--cond_probe_every 300000 \
	--ch_w_u 1.0 \
	--ch_w_v 1.0 \
	--ch_w_p 1.0
```

Note: `train_ldm_ns` warns that `--ch_w_u/--ch_w_v/--ch_w_p` are ignored for latent training.

### Navier-Stokes corrector

```
python -m src.train_field_corrector_ns \
	--cache_dir data/ns_corrector_cache/run_20260326_ns \
	--out_dir checkpoints/ns_field_corrector/run_corr_dm_lat128_r7_long_gentle \
	--batch_size 16 \
	--epochs 160 \
	--lr 0.00014 \
	--weight_decay 5e-05 \
	--num_workers 8 \
	--seed 1 \
	--base_ch 32 \
	--depth 4 \
	--dropout 0.0 \
	--sr_target_eq v \
	--w_sup 1.0 \
	--w_phys 0.1 \
	--w_feat 0.05 \
	--w_spec 10.0 \
	--w_calib 0.04 \
	--w_coef 0.2 \
	--w_corr 0.2 \
	--w_calib_x0 1.0 \
	--w_calib_x1 0.0 \
	--w_calib_x2 1.0 \
	--w_calib_x3 0.0 \
	--w_coef_c 0.3 \
	--w_coef_x0 0.3 \
	--w_coef_x1 0.2 \
	--w_coef_x2 0.8 \
	--w_coef_x3 0.2 \
	--coef_ridge 0.001 \
	--w_corr_x0 0.4 \
	--w_corr_x1 0.2 \
	--w_corr_x2 1.0 \
	--w_corr_x3 0.2 \
	--w_div 1.0 \
	--w_mom 0.08 \
	--w_bc 0.25 \
	--w_p_gauge 0.02 \
	--w_p_solid 0.02 \
	--obs_margin_cells 1.5 \
	--val_batches 32 \
	--save_every_epochs 0
```

Note: the corrector trainer does not expose `w_stay` or `w_deriv` as CLI flags.

### Heat conduction training

Fill in later.

## Data generation

Data is generated on demand by the training and evaluation scripts:
- `train_vae_ns` and `train_ldm_ns` call `load_or_generate_ns_data` and will create caches in `data/ns2d` if missing.
- `direct_heat_fidelity_eval` calls `load_or_generate_heat_flux` and will create heat conduction caches in `data/heat_conduction` if missing.

## Dependencies

Core dependencies (see `requirements.txt` for the full list):
- numpy
- pandas
- torch
- matplotlib
- pysr
- deap
- gplearn

## Citation

Fill in later.

## Contributing

Pull requests are welcome. Please open an issue to discuss substantial changes.

## Bug reports

Please open a GitHub issue with steps to reproduce, logs, and environment details.

## Contact

Fill in later.