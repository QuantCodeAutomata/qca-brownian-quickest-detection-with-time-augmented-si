"""Tests for src.simulation.brownian and src.simulation.fbm."""

import numpy as np
import pytest
from scipy import stats

from src.simulation.brownian import simulate_brownian_paths, simulate_nochange_brownian
from src.simulation.fbm import (
    simulate_fbm_paths,
    simulate_nochange_fbm,
    sample_theta,
)

# ---------------------------------------------------------------------------
# Brownian motion tests
# ---------------------------------------------------------------------------


def test_brownian_paths_shape():
    """simulate_brownian_paths returns paths of shape (M, K+1) and thetas (M,)."""
    M, K, T = 30, 40, 4.0
    result = simulate_brownian_paths(M, K, T, sigma=1.0, r=3.0, rate=0.7, seed=1)
    assert result["paths"].shape == (M, K + 1)
    assert result["thetas"].shape == (M,)


def test_brownian_increments_mean():
    """Pre-change increments have mean ~0 (pure Brownian, no drift)."""
    M, K, T = 800, 50, 5.0
    result = simulate_brownian_paths(M, K, T, sigma=1.0, r=3.0, rate=0.7, seed=2)
    paths = result["paths"]
    thetas = result["thetas"]
    grid = result["grid"]

    pre_change = []
    for m in range(M):
        k_theta = int(np.searchsorted(grid, thetas[m])) - 1
        if k_theta > 1:
            pre_change.extend(np.diff(paths[m, : k_theta + 1]).tolist())

    assert len(pre_change) > 100, "Not enough pre-change increments"
    assert abs(np.mean(pre_change)) < 0.1


def test_brownian_nochange():
    """No-change Brownian paths have mean ~0 at every time point."""
    M, K, T = 500, 50, 5.0
    result = simulate_nochange_brownian(M, K, T, sigma=1.0, seed=3)
    paths = result["paths"]
    assert paths.shape == (M, K + 1)
    # Mean of terminal value should be close to 0
    assert abs(np.mean(paths[:, -1])) < 0.15


# ---------------------------------------------------------------------------
# fBM tests
# ---------------------------------------------------------------------------


def test_fbm_paths_shape():
    """simulate_fbm_paths returns paths of shape (M, K+1)."""
    M, K, T = 20, 30, 3.0
    prior = {"type": "exponential", "rate": 0.7}
    result = simulate_fbm_paths(M, K, T, sigma=1.0, r=3.0, prior_config=prior, H=0.35, seed=0)
    assert result["paths"].shape == (M, K + 1)
    assert result["thetas"].shape == (M,)


def test_fbm_hurst_scaling():
    """Var(B^H_t) ~ t^{2H} holds empirically for H=0.35."""
    M, K, T, H = 2000, 100, 1.0, 0.35
    result = simulate_nochange_fbm(M, K, T, sigma=1.0, H=H, seed=7)
    paths = result["paths"]
    grid = result["grid"]

    t1, t2 = 0.25, 1.0
    k1 = np.searchsorted(grid, t1)
    k2 = np.searchsorted(grid, t2)

    var1 = np.var(paths[:, k1])
    var2 = np.var(paths[:, k2])
    ratio = var2 / var1
    expected = (t2 / t1) ** (2 * H)
    assert abs(ratio - expected) < 0.5, (
        f"Hurst scaling off: ratio={ratio:.3f}, expected={expected:.3f}"
    )


def test_theta_exponential():
    """Thetas drawn with exponential prior pass a KS test against Exp(rate)."""
    rate = 0.7
    prior = {"type": "exponential", "rate": rate}
    thetas = sample_theta(prior, size=1500, rng=np.random.default_rng(0))
    stat, p = stats.kstest(thetas, "expon", args=(0, 1.0 / rate))
    assert p > 0.01, f"KS test failed: p={p:.4f}"


def test_theta_weibull():
    """Thetas drawn with Weibull prior pass a KS test against the correct Weibull."""
    import scipy.special

    shape, scale = 2.0, 1.0 / (0.7 * scipy.special.gamma(1.5))
    prior = {"type": "weibull", "shape": shape, "scale": scale}
    thetas = sample_theta(prior, size=1500, rng=np.random.default_rng(1))
    stat, p = stats.kstest(thetas, "weibull_min", args=(shape, 0, scale))
    assert p > 0.01, f"KS test failed: p={p:.4f}"


def test_nochange_brownian():
    """Variance of no-change Brownian paths scales as sigma^2 * T."""
    M, K, T, sigma = 500, 100, 5.0, 1.5
    result = simulate_nochange_brownian(M, K, T, sigma=sigma, seed=3)
    paths = result["paths"]
    expected_var = sigma ** 2 * T
    actual_var = np.var(paths[:, -1])
    assert abs(actual_var - expected_var) < 2.0, (
        f"Variance {actual_var:.3f} far from expected {expected_var:.3f}"
    )
