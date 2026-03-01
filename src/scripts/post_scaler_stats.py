import numpy as np
from src.data.scaling import FluxScaler

def sample_post_scaler_stats(
    raw_flux: np.ndarray,
    scaler: FluxScaler,
    *,
    name: str = "flux (post-scaler)",
    sample_n: int = 2_000_000,
    seed: int = 0,
    clip_diag: float | None = 10.0,  # purely diagnostic; DOES NOT CLIP anything
):
    """
    Compute stats in the *exact space your dataset returns* (scaler.forward_np),
    but without allocating transformed arrays. Samples random elements from raw_flux.

    raw_flux: (B,T,2,H,W) float32 memmap/ndarray
    """
    assert raw_flux.ndim == 5, f"expected (B,T,2,H,W), got {raw_flux.shape}"
    B, T, C, H, W = raw_flux.shape

    rng = np.random.default_rng(seed)
    n_total = B * T * C * H * W
    n = int(min(sample_n, n_total))

    flat = rng.integers(0, n_total, size=n, dtype=np.int64)

    w = flat % W
    tmp = flat // W
    h = tmp % H
    tmp = tmp // H
    c = tmp % C
    tmp = tmp // C
    t = tmp % T
    b = tmp // T

    x = raw_flux[b, t, c, h, w].astype(np.float64)  # physical units sample

    # apply exact transform (match FluxScaler.forward_np)
    s = float(scaler.scale)
    eps = float(getattr(scaler, "eps", 1e-12))
    denom = s + eps

    mode = str(scaler.mode).lower()
    if mode in {"linear", "std"}:
        y = x / denom
    elif mode == "asinh":
        y = np.arcsinh(x / denom)
    else:
        raise ValueError(f"Unknown scaler.mode: {scaler.mode}")

    abs_y = np.abs(y)

    def pct(p): return float(np.percentile(abs_y, p))

    print(f"\n[{name}] sample_n={n:,} raw_shape={raw_flux.shape}")
    print(f"  scaler: mode={mode} scale={s:.6g} eps={eps:.1e}")
    print(f"  mean={float(y.mean()):.6g} std={float(y.std()):.6g}")
    print(
        f"  |y| p90={pct(90):.6g} p99={pct(99):.6g} p99.9={pct(99.9):.6g} "
        f"p99.99={pct(99.99):.6g} max={float(abs_y.max()):.6g}"
    )

    if clip_diag is not None:
        frac = float(np.mean(abs_y > float(clip_diag)))
        print(f"  frac(|y| > {clip_diag}) ~ {frac:.6%}  (diagnostic only)")
