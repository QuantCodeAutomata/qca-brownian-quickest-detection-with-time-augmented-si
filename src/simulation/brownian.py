"""Simulation of standard Brownian motion paths for quickest-change detection.

Paths follow the model:
    X_t = r * (t - theta)^+ + sigma * B_t

where B_t is a standard Brownian motion, theta is the random change-point
drawn from an exponential prior, and (x)^+ = max(0, x).
"""

import numpy as np


def simulate_brownian_paths(
    M: int,
    K: int,
    T: float,
    sigma: float,
    r: float,
    rate: float,
    seed: int | None = None,
) -> dict:
    """Simulate M Brownian paths under the change-point model.

    For each path m the change-point theta^m ~ Exp(rate) is drawn independently.
    The observed process is:

        X_{t_k}^m = r * (t_k - theta^m)^+ + sigma * B_{t_k}^m

    where B is a standard Brownian motion discretised on the uniform grid
    t_k = k * T / K, k = 0, ..., K.

    Parameters
    ----------
    M:
        Number of paths.
    K:
        Number of time steps (grid has K+1 points).
    T:
        Time horizon.
    sigma:
        Diffusion coefficient.
    r:
        Drift rate after the change-point.
    rate:
        Rate parameter lambda of the exponential prior Exp(lambda).
    seed:
        Optional random seed for reproducibility.

    Returns
    -------
    dict with keys:
        'paths'  : np.ndarray of shape (M, K+1) — observed process values.
        'thetas' : np.ndarray of shape (M,)    — change-point times.
        'grid'   : np.ndarray of shape (K+1,)  — time grid.
        'dt'     : float                        — step size T/K.
    """
    rng = np.random.default_rng(seed)

    dt = T / K
    grid = np.linspace(0.0, T, K + 1)  # shape (K+1,)

    # Draw change-points from Exp(rate)
    thetas = rng.exponential(scale=1.0 / rate, size=M)  # shape (M,)

    # Brownian increments: dB_k ~ N(0, dt), shape (M, K)
    increments = rng.normal(loc=0.0, scale=np.sqrt(dt), size=(M, K))

    # Cumulative BM: B_{t_0}=0, then cumsum of increments — shape (M, K+1)
    bm = np.concatenate(
        [np.zeros((M, 1)), np.cumsum(increments, axis=1)], axis=1
    )

    # Drift term r*(t_k - theta)^+ for each path, shape (M, K+1)
    drift = r * np.maximum(0.0, grid[np.newaxis, :] - thetas[:, np.newaxis])

    paths = drift + sigma * bm  # shape (M, K+1)

    return {"paths": paths, "thetas": thetas, "grid": grid, "dt": dt}


def simulate_nochange_paths(
    M: int,
    K: int,
    T: float,
    sigma: float,
    seed: int | None = None,
) -> dict:
    """Simulate M Brownian paths under the null hypothesis (no change-point).

    The observed process is simply:

        X_{t_k}^m = sigma * B_{t_k}^m

    Parameters
    ----------
    M:
        Number of paths.
    K:
        Number of time steps (grid has K+1 points).
    T:
        Time horizon.
    sigma:
        Diffusion coefficient.
    seed:
        Optional random seed for reproducibility.

    Returns
    -------
    dict with keys:
        'paths' : np.ndarray of shape (M, K+1) — observed process values.
        'grid'  : np.ndarray of shape (K+1,)   — time grid.
        'dt'    : float                         — step size T/K.
    """
    rng = np.random.default_rng(seed)

    dt = T / K
    grid = np.linspace(0.0, T, K + 1)  # shape (K+1,)

    # Brownian increments: dB_k ~ N(0, dt), shape (M, K)
    increments = rng.normal(loc=0.0, scale=np.sqrt(dt), size=(M, K))

    # Cumulative BM starting at 0 — shape (M, K+1)
    bm = np.concatenate(
        [np.zeros((M, 1)), np.cumsum(increments, axis=1)], axis=1
    )

    paths = sigma * bm  # shape (M, K+1)

    return {"paths": paths, "grid": grid, "dt": dt}


# ---------------------------------------------------------------------------
# Compatibility aliases
# ---------------------------------------------------------------------------

#: Alias for :func:`simulate_nochange_paths` — alternative name used in tests.
simulate_nochange_brownian = simulate_nochange_paths
