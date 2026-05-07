# PGDM: Physics-Guided Diffusion Models for Symbolic Regression

This repository accompanies our NeurIPS paper (to appear) and provides a full pipeline for physics-guided data generation, diffusion modeling, corrector training, and symbolic regression on three PDE systems: incompressible Navier-Stokes, 2D heat conduction and single-mass Newtonian potential.

Hushi
hushishow
Invisible

simon brah — 05/05/2026 14:20
nice
great, then we decide thats what we do tomorrow
Hushi — 05/05/2026 14:21
👍
Hushi — 05/05/2026 14:36
I was gonna say that if you want, I wanna go to the gym tomorrow as well considering I haven't got in a while either, if you want we can go together
simon brah — 05/05/2026 15:11
im most likely not going to the gym tomorrow
but we will see
im gonna do all upper body and run today with gf
simon brah — 05/05/2026 22:53
been working on this now
problem is we cant really do what teddy wants
because the height is larger than the width
so it doesnt really fit what thesis poster he likes
simon brah — 05/05/2026 22:54
it doesnt really fir this
Hushi — 05/05/2026 22:56
I see
we can msg him tomorrow saying that the required poster is a different dimension than what he gave us
simon brah — 05/05/2026 22:57
Image
I made this now
so we can write our own text
can fix the intro image
so it doesnt say "Intro"
I have been whipping gpt into creating these 6 separate images
header, intro, problem definition, maincontribution table etc
otherwise doing this by own design is going to take a long time for me
Hushi — 05/05/2026 22:59
yeah
if push comes to shove I can make it by hand in krita, but the overall design I think is good
just a bit messed up with the proportions
simon brah — 05/05/2026 23:00
yeah
can test to fix it tomorrow
idk
we can try to fix it on the lecture
Hushi — 05/05/2026 23:00
ye
simon brah — 05/05/2026 23:01
anyways im off to bed
Hushi — 05/05/2026 23:01
I'll be logging off as well
tired
see you tomorrow
simon brah — 05/05/2026 23:02
see ya
simon brah — Yesterday at 10:30
where ya at
Hushi — Yesterday at 10:31
I slept faster than the sleep limit so I couldn't wake up in time
I'm gonna get there by the mid lecture break
simon brah — Yesterday at 10:32
ok
simon brah — Yesterday at 11:12
Presentation structure:
Problem and RQS
Introduction (background and problem, mention company if you have one, maybe we skip mentioning nasa and just mention ACML)
Methodology
-scientific
-domain
How did you get your data and clean it?
How did you train your model?
Results
tables
diagrams
plots
Discussion
interpretation of results
connection to SOTA
limitations/method/validity
Conclusion
contribution
significance
future work
mention that we have achieved our goal, answered research questions etc


Spend roughly 30% on problem/introduction/method and 70% of the presentation on results/discussion/conclusion
simon brah — Yesterday at 11:31
What to write in the review:
Thesis as a whole
strengths & weaknesses
alternative approaches
if any claims are supported (if any conclusions are drawn, novelty (new contribution))

General comments:
Positive feedback (look for strong parts in the thesis that are done well and highlight them, if you find any parts that are weak -> provide constructive feedback (it would have been better to do it in this way etc)) The goal is not to shoot down the thesis but rather to provide feedback on how to improve the work.
If you cannot answer a question (say something like: Good question, we did not think of this or bla bla bla, we will keep it in mind for future work)
Hushi — 10:37
I crawled out of merge hell
PR is now good
with that, I'm gonna pop down to the store for some monsters
simon brah — 10:42
ok i have some stuff before we merge
Hushi — 10:54
what's up?
simon brah — 10:54
we should only keep the one that we use
Image
Hushi — 10:55
ah
forgot about that one
are there any others/
simon brah — 10:55
same here
Image
Hushi — 10:55
?
simon brah — 10:55
yeah but maybe we do it on call?
i can show and ask
Hushi
 started a call. — 10:55
simon brah — 13:56
https://github.com/bilgesi/SR-LLM-Integration
GitHub
GitHub - bilgesi/SR-LLM-Integration: Research project on LLM integr...
Research project on LLM integration with Symbolic Regression - bilgesi/SR-LLM-Integration
simon brah — 14:51
https://epubs.siam.org/doi/10.1137/20M1318043
https://www.sciencedirect.com/science/article/abs/pii/S092523122200546X?via%3Dihub
Hushi — 14:53
Attachment file type: acrobat
GradientsPathologies.pdf
4.94 MB
simon brah — 16:29
## Abstract

Symbolic regression (SR) is a family of methods that searches for an explicit mathematical expression that best explains the relationship between variables directly from data, without assuming a predefined equation form. SR has repeatedly shown its ability to recover interpretable governing equations directly from data, often being a central component in physical scientific discovery systems. However, its success is often limited by sparse sampling, noise, and incomplete coverage of the underlying dynamics. Previous studies show that data enrichment could, in principle, mitigate these limitations, although generating additional samples that are both statistically realistic and physically admissible remains a major challenge. In this study, we introduce a physics-guided latent diffusion framework for enriching datasets used in SR. Our approach combines a variational autoencoder, a latent diffusion model, and a physics-informed corrector to generate synthetic spatiotemporal observations that respect governing constraints while expanding the effective support of the training data, aiming to improve downstream SR recovery.

We test our framework on three canonical spatiotemporal physical dynamics: heat conduction, incompressible Navier–Stokes flow, and the single-mass Newtonian gravitational potential. Across these systems, we test three out-of-the-box SR backends, GPLearn, DEAP, and PySR, and compare SR trained on retained real frames only, real frames enriched with uncorrected diffusion completions, and real frames enriched with physics-corrected diffusion completions. The results show that enrichment is beneficial primarily when the generated data preserve the physical structure required by the downstream SR task. For heat conduction, Real+PhysLDM consistently outperforms both Real-only and Real+LDM across all sparsity levels and SR backends, reducing $q$-MSE to the order of $10^{-4}$ and increasing $q$-$R^2$ to $0.9667$–$0.9994$. For Navier–Stokes, Real+PhysLDM gives the strongest recovery in the most sparse regimes, $N=2$ and $N=4$, achieving the best $\partial_t v$-MSE and $\partial_t v$-$R^2$ for all three SR backends, with $R^2$ values up to $0.7413$. For the gravitational-potential task, Real+PhysLDM generally improves recovery over Real-only and Real+LDM for GPLearn and PySR, while remaining substantially better than uncorrected diffusion completions across the evaluated SR backends.

message.txt
4 KB
﻿
## Abstract

Symbolic regression (SR) is a family of methods that searches for an explicit mathematical expression that best explains the relationship between variables directly from data, without assuming a predefined equation form. SR has repeatedly shown its ability to recover interpretable governing equations directly from data, often being a central component in physical scientific discovery systems. However, its success is often limited by sparse sampling, noise, and incomplete coverage of the underlying dynamics. Previous studies show that data enrichment could, in principle, mitigate these limitations, although generating additional samples that are both statistically realistic and physically admissible remains a major challenge. In this study, we introduce a physics-guided latent diffusion framework for enriching datasets used in SR. Our approach combines a variational autoencoder, a latent diffusion model, and a physics-informed corrector to generate synthetic spatiotemporal observations that respect governing constraints while expanding the effective support of the training data, aiming to improve downstream SR recovery.

We test our framework on three canonical spatiotemporal physical dynamics: heat conduction, incompressible Navier–Stokes flow, and the single-mass Newtonian gravitational potential. Across these systems, we test three out-of-the-box SR backends, GPLearn, DEAP, and PySR, and compare SR trained on retained real frames only, real frames enriched with uncorrected diffusion completions, and real frames enriched with physics-corrected diffusion completions. The results show that enrichment is beneficial primarily when the generated data preserve the physical structure required by the downstream SR task. For heat conduction, Real+PhysLDM consistently outperforms both Real-only and Real+LDM across all sparsity levels and SR backends, reducing $q$-MSE to the order of $10^{-4}$ and increasing $q$-$R^2$ to $0.9667$–$0.9994$. For Navier–Stokes, Real+PhysLDM gives the strongest recovery in the most sparse regimes, $N=2$ and $N=4$, achieving the best $\partial_t v$-MSE and $\partial_t v$-$R^2$ for all three SR backends, with $R^2$ values up to $0.7413$. For the gravitational-potential task, Real+PhysLDM generally improves recovery over Real-only and Real+LDM for GPLearn and PySR, while remaining substantially better than uncorrected diffusion completions across the evaluated SR backends.

Additional synthetic-only and physical-validity analyses show that the physics-informed corrector improves generated samples in ways that are directly relevant to equation discovery. Compared with uncorrected LDM, PhysLDM reduces the heat-conduction Fourier residual RMSE by $96.32\%$, the Navier–Stokes momentum residual loss by $91.13\%$, and the gravitational-potential trajectory RMSE by $98.64\%$. These findings indicate that synthetic data enrichment can improve SR, but only when the added samples are not merely statistically plausible; they must also remain consistent with the governing physical relations that SR is expected to recover.

**Keywords:** scientific machine learning; physics-informed learning; equation discovery; generative modeling.
message.txt
4 KB

## Overview

PGDM is a modular framework that combines:
- physics-aware data generation for PDE systems,
- generative modeling (VAE + diffusion model) for synthetic sequence creation,
- a physics-guided corrector that improves physical validity,
- symbolic regression backends (PySR, DEAP-GP, gplearn) for equation recovery,
- evaluation utilities for fidelity and physical consistency metrics.

Certain directories are not present in this repository, as their contents are too large to be stored on github. There will automatically be generated when running the commands listed below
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
- `results/`: SR outputs, fidelity evaluations, and aggregated tables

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

Navier-Stokes All (DEAP + GPLearn + PySR):

```
python -m src.SR.run_all_ns_backends \
	--backends deap \
	--out-dir <directory> \
	--dm-ckpt <model_checkpoint> \
	--corrector-ckpt <model_checkpoint> \
	--data-root <directory> \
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
	--keep-n-real-policy full_range_uniform \
	--gplearn-niterations 8 \
	--gplearn-population-size 500 \
	--gplearn-tournament-size 20 \
	--gplearn-parsimony-coefficient 0.001 \
	--gplearn-const-min -0.25 \
	--gplearn-const-max 0.25 \
	--gplearn-init-depth-min 1 \
	--gplearn-init-depth-max 4 \
	--gplearn-gp-verbose 0 \
	--keep-n-real-policy full_range_uniform \
	--pysr-niterations 3 \
	--pysr-population-size 20 \
	--pysr-parsimony 0.0 \
	--pysr-maxsize 30 \
	--pysr-model-selection best \
	--keep-n-real-policy full_range_uniform
```

Heat conduction All (DEAP + GPLearn + PySR):

```
python -m src.SR.run_all_heat_backends \
	--backends deap, gplearn, pysr \
	--out-dir <directory> \
	--dm-ckpt <model_checkpoint> \
	--corrector-ckpt <model_checkpoint> \
	--data-root <directory> \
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
	--deap-complexity-penalty 1e-4 \
	--gplearn-population-size 500 \
	--gplearn-generations 8 \
	--pysr-niterations 3 \
	--pysr-population-size 20 \
	--pysr-parsimony 0.0 \
	--pysr-maxsize 30 \
	--pysr-model-selection best
```

Gravity All(DEAP + GPLearn + PySR):
```
python -m src_gravity.SR.run_all_gravity_backends \
  --backends gplearn, gplearn, pysr  \
  --out-dir <directory> \
  --dm-ckpt <model_checkpoint> \
  --corrector-ckpt <model_checkpoint> \
  --data-root <directory>  \
  --split test  \
  --num-seq 30  \
  --seeds 0,1,2,3,4   \
  --keep-n-real-list 0   \
  --budget-mode independent   \
  --crop-h 64   \
  --crop-w 64   \
  --max-points 50000  \
  --dm-steps 80  \
  --dm-rho 7.0  \
  --source-mask-radius-factor 0.0  \
  --deap-niterations 100  \
  --deap-population-size 300  \
  --deap-workers 8 \
  --gplearn-niterations 50 \
  --gplearn-population-size 100 \
  --gplearn-gp-n-jobs 8 \
  --pysr-niterations 8  \
  --pysr-population-size 20  \
  --pysr-maxsize 15  \
  --pysr-parallelism multiprocessing \
  --pysr-procs 8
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


### Heat conduction VAE
```
	python -m src.train_vae
```

### Heat conduction diffusion model
```
	python -m src.train_ldm_hc
```
### Heat conduction corrector cache
```
	python -m src.precompute_corrector_cache_hc \
  		--dm_ckpt <model_checkpoint> \
  		--out_dir <directory> \
  		--B 4096 \
  		--batch_size 1 \
  		--steps 80 \
  		--rho 7.0
```
### Heat conduction corrector
```
	python -m src.train_flux_corrector_hc \
  		--cache_dir <directory> \
  		--batch_size 8 \
  		--epochs 100 \
  		--base_ch 32 \
  		--depth 3 \
  		--w_sup 1.0 \
  		--w_stay 0.05 \
  		--w_phys 1.0 \
  		--w_pde 0.125 \
  		--w_fourier 2.5 \
  		--w_t_recon 0.25 \
  		--w_fourier_recon 0.5
```
### Gravity VAE
```
	python -m src.train_vae_gravity 
```
### Gravity diffusion model
	python -m src_gravity.train_ldm_gravity \
	--vae_ckpt <model_checkpoint>
### Gravity Corrector cache
```
	python -m src.cache_gravity_corrector_data \
	  --dm_ckpt <model_checkpoint> \
	  --out_dir <directory> \
	  --batch_size 1 \
	  --steps 80
```
### Gravity Corrector
```
	python -m src.train_gravity_corrector \
	  --cache_dir data/gravity_corrector_cache/new \
	  --batch_size 2 \
	  --epochs 100
```
## Data generation

Data is generated on demand by the training and evaluation scripts:
- `train_vae_ns` and `train_ldm_ns` call `load_or_generate_ns_data` and will create caches in `data/ns2d` if missing.
- `direct_heat_fidelity_eval` calls `load_or_generate_heat_flux` and will create heat conduction caches in `data/heat_conduction` if missing.
- similarly for gravity `train_vae_gravity` and all other relevant scripts will call `load_or_generate_gravity_potential` and will create caches in `data/gravity_newton`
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