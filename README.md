# Physics-Guided Symbolic Regression (Navier–Stokes & Heat)

This repo simulates PDE systems (incompressible Navier–Stokes and 2D heat conduction), builds physically meaningful feature/target pairs, and runs PySR to rediscover governing equations. The main entrypoint is `src/main.py`.

## Quickstart

1) Python 3.12+ recommended. Create and activate a venv:
	- Windows: `python -m venv venv` then `venv\Scripts\activate`
	- Linux/macOS: `python -m venv venv` then `source venv/bin/activate`

2) Install deps (use the torch wheel matching your CUDA/CPU):
```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Specifically for JTH Server (VAE and DM training):
```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements_server.txt
```

## Run examples

Navier–Stokes SR (defaults: 64 steps, 64×64 grid, Reynolds 200):
```
python -m src.main --task navier_stokes
```

Heat conduction SR (defaults: 64 steps, 64×64 grid, source enabled):
```
python -m src.main --task heat_conduction
```

## What it does

- Simulates physics fields (velocity/pressure or temperature/flux) and packages them as observation sequences.
- Builds physics-aware regression datasets: Navier–Stokes uses `[conv, pressure gradient, Laplacian] -> du/dt`, heat uses `[-div_q, (s)] -> rho_cp*dT/dt`.
- Runs PySR and shows best recovered equation plus test MSE.

## Notes

- Progress bars come from PySR, set `--sr-verbosity 0` to silence.
- Force-field metadata printing is trimmed to stay readable.