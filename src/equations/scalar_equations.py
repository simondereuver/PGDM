import numpy as np

# One scalar "physics" equation: Hooke's law
# F = -k x
def hookes_law(x: np.ndarray, k: float) -> np.ndarray:
    # x shape: (N, 1) or (N,)
    x = np.asarray(x).reshape(-1)
    return -k * x


def make_scalar_dataset(
    n: int = 500,
    k: float = 2.5,
    x_range: tuple[float, float] = (-2.0, 2.0),
    noise_std: float = 0.05,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    x = rng.uniform(x_range[0], x_range[1], size=(n, 1))
    y = hookes_law(x, k=k) + rng.normal(0.0, noise_std, size=(n,))
    return x, y, ["x"], "F"
