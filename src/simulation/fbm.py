"""Simulation of fractional Brownian motion (fBm) paths for quickest-change detection.

Paths follow the model:
    X_t = r * (t - theta)^+ + sigma * B_t^H

where B^H is a fractional Brownian motion with Hurst parameter H, theta is the
random change-point drawn from the configured prior, and (x)^+ = max(0, x).

Default parameters: H = 0.35, sigma = 1, r = 3.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from fbm import FBM


# ---------------------------------------------------------------------------
# Prior sampling
# ---------------------------------------------------------------------------

def draw_theta(
    prior_config: dict,
    size: int = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw change-point times from the configured prior distribution.

    Parameters
    ----------
    prior_config:
        Dict describing the prior. Supported types:

        * ``{'type': 'exponential', 'rate': lambda}``
          → Exp(lambda), i.e. ``scipy.stats.expon(scale=1/lambda)``.
        * ``{'type': 'weibull', 'shape': k, 'scale': s}``
          → Weibull(k, s), i.e. ``scipy.stats.weibull_min(c=k, scale=s)``.
    size:
        Number of samples to draw.
    rng:
        Optional numpy Generator for reproducibility.

    Returns
    -------
    np.ndarray of shape (size,) with drawn theta values.
    """
    prior_type = prior_config["type"]

    # Use rng for reproducibility when provided
    seed_val = int(rng.integers(0, 2**31)) if rng is not None else None

    if prior_type == "exponential":
        rate = float(prior_config["rate"])
        dist = stats.expon(scale=1.0 / rate)
    elif prior_type == "weibull":
        shape = float(prior_config["shape"])
        scale = float(prior_config["scale"])
        dist = stats.weibull_min(c=shape, scale=scale)
    else:
        raise ValueError(
            f"Unknown prior type '{prior_type}'. "
            "Supported: 'exponential', 'weibull'."
        )

    return dist.rvs(size=size, random_state=seed_val)


# ---------------------------------------------------------------------------
# fBm path simulation
# ---------------------------------------------------------------------------

def simulate_fbm_paths(
    M: int,
    K: int,
    T: float,
    sigma: float,
    r: float,
    prior_config: dict,
    H: float = 0.35,
    seed: int | None = None,
) -> dict:
    """Simulate M fBm paths under the change-point model.

    For each path m the change-point theta^m is drawn from ``prior_config``.
    The observed process is:

        X_{t_k}^m = r * (t_k - theta^m)^+ + sigma * B_{t_k}^{H,m}

    where B^H is a fractional Brownian motion with Hurst parameter H
    generated via the Davies-Harte method.

    Parameters
    ----------
    M:
        Number of paths.
    K:
        Number of time steps (grid has K+1 points, t_k = k*T/K).
    T:
        Time horizon.
    sigma:
        Diffusion (volatility) coefficient.
    r:
        Drift rate after the change-point.
    prior_config:
        Dict describing the prior for theta; see :func:`draw_theta`.
    H:
        Hurst parameter of the fBm. Default 0.35.
    seed:
        Optional integer seed for reproducibility.

    Returns
    -------
    dict with keys:
        'paths'  : np.ndarray of shape (M, K+1).
        'thetas' : np.ndarray of shape (M,).
        'grid'   : np.ndarray of shape (K+1,).
    """
    rng = np.random.default_rng(seed)

    grid = np.linspace(0.0, T, K + 1)  # shape (K+1,)

    # Draw change-points
    thetas = draw_theta(prior_config, size=M, rng=rng)  # shape (M,)

    paths = np.empty((M, K + 1), dtype=float)

    for m in range(M):
        # fbm.FBM generates a fBm path with n steps → K+1 points on [0, T]
        fbm_gen = FBM(n=K, hurst=H, length=T, method="daviesharte")
        fbm_path = fbm_gen.fbm()  # shape (K+1,)

        drift = r * np.maximum(0.0, grid - thetas[m])
        paths[m] = drift + sigma * fbm_path

    return {"paths": paths, "thetas": thetas, "grid": grid}


def simulate_nochange_fbm(
    M: int,
    K: int,
    T: float,
    sigma: float,
    H: float = 0.35,
    seed: int | None = None,
) -> dict:
    """Simulate M fBm paths under the null hypothesis (no change-point).

    The observed process is:

        X_{t_k}^m = sigma * B_{t_k}^{H,m}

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
    H:
        Hurst parameter. Default 0.35.
    seed:
        Optional integer seed.

    Returns
    -------
    dict with keys:
        'paths' : np.ndarray of shape (M, K+1).
        'grid'  : np.ndarray of shape (K+1,).
    """
    grid = np.linspace(0.0, T, K + 1)

    paths = np.empty((M, K + 1), dtype=float)

    for m in range(M):
        fbm_gen = FBM(n=K, hurst=H, length=T, method="daviesharte")
        fbm_path = fbm_gen.fbm()  # shape (K+1,)
        paths[m] = sigma * fbm_path

    return {"paths": paths, "grid": grid}


# ---------------------------------------------------------------------------
# Compatibility aliases
# ---------------------------------------------------------------------------

#: Alias for :func:`draw_theta` — alternative name used in tests.
sample_theta = draw_theta
