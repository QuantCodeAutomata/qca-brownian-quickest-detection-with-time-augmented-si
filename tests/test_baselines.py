"""Tests for src.baselines — CUSUM, Shiryaev, GLR-CUSUM, Page-Hinkley."""

import numpy as np
import pytest

from src.baselines.brownian_detectors import (
    calibrate_threshold,
    cusum_stop,
    cusum_stop_batch,
    glrcusum_stop,
    shiryaev_stop,
)
from src.baselines.page_hinkley import page_hinkley_stop_single
from src.simulation.brownian import simulate_brownian_paths, simulate_nochange_brownian

# Default model parameters matching the project configuration
_SIGMA = 1.0
_R = 3.0
_T = 5.0
_K = 100
_DT = _T / _K


def _pure_bm_path(seed=0):
    """Single pure Brownian path (no drift), shape (K+1,)."""
    result = simulate_nochange_brownian(1, _K, _T, sigma=_SIGMA, seed=seed)
    return result["paths"][0]


def _drift_path(drift_start=0.1, large_r=20.0, seed=1):
    """Single BM path with a large drift starting early."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.0, _T, _K + 1)
    dt = _T / _K
    increments = rng.normal(0.0, _SIGMA * np.sqrt(dt), size=_K)
    path = np.zeros(_K + 1)
    path[1:] = np.cumsum(increments)
    path += large_r * np.maximum(grid - drift_start, 0.0)
    return path


# ---------------------------------------------------------------------------
# CUSUM tests
# ---------------------------------------------------------------------------


def test_cusum_no_change():
    """CUSUM with large threshold rarely triggers on pure Brownian paths."""
    paths = [_pure_bm_path(seed=s) for s in range(100)]
    h_large = 50.0
    triggers = sum(
        cusum_stop(p, h_large, sigma=_SIGMA, r=_R, dt=_DT) < _T for p in paths
    )
    # Expect very few false alarms
    assert triggers <= 5, f"Too many CUSUM triggers on null paths: {triggers}"


def test_cusum_strong_drift():
    """CUSUM triggers quickly on paths with a large drift shift."""
    path = _drift_path(drift_start=0.1, large_r=20.0, seed=42)
    tau = cusum_stop(path, h=1.0, sigma=_SIGMA, r=_R, dt=_DT)
    assert tau < _T * 0.5, f"CUSUM did not trigger quickly: tau={tau:.3f}"


# ---------------------------------------------------------------------------
# Shiryaev test
# ---------------------------------------------------------------------------


def test_shiryaev_returns_time():
    """shiryaev_stop returns a value in [0, T]."""
    path = _pure_bm_path(seed=10)
    tau = shiryaev_stop(path, h=10.0, sigma=_SIGMA, r=_R, dt=_DT)
    assert 0.0 <= tau <= _T + 1e-9, f"Shiryaev time out of range: {tau}"


# ---------------------------------------------------------------------------
# GLR-CUSUM test
# ---------------------------------------------------------------------------


def test_glrcusum_returns_time():
    """glrcusum_stop returns a value in [0, T]."""
    path = _pure_bm_path(seed=11)
    tau = glrcusum_stop(path, h=5.0, sigma=_SIGMA, dt=_DT)
    assert 0.0 <= tau <= _T + 1e-9, f"GLR-CUSUM time out of range: {tau}"


# ---------------------------------------------------------------------------
# Page-Hinkley test
# ---------------------------------------------------------------------------


def test_page_hinkley_returns_index():
    """page_hinkley_stop_single returns an integer index in [0, K]."""
    increments = np.random.default_rng(12).normal(0.0, _SIGMA * np.sqrt(_DT), size=_K)
    idx = page_hinkley_stop_single(increments, threshold=2.0, delta=0.005)
    assert isinstance(idx, (int, np.integer))
    assert 0 <= idx <= _K, f"Page-Hinkley index {idx} out of [0, {_K}]"


# ---------------------------------------------------------------------------
# Batch CUSUM test
# ---------------------------------------------------------------------------


def test_cusum_batch_shape():
    """cusum_stop_batch returns an array of shape (M,)."""
    M = 20
    result = simulate_nochange_brownian(M, _K, _T, sigma=_SIGMA, seed=5)
    paths = result["paths"]
    taus = cusum_stop_batch(paths, h=5.0, sigma=_SIGMA, r=_R, dt=_DT)
    assert taus.shape == (M,), f"Expected ({M},), got {taus.shape}"
    assert np.all(taus > 0.0)
    assert np.all(taus <= _T + 1e-9)


# ---------------------------------------------------------------------------
# Threshold calibration test
# ---------------------------------------------------------------------------


def test_calibrate_threshold():
    """Calibrated threshold achieves PFA close to target (within 0.15)."""
    # Generate paths with change-point model
    M = 300
    target_pfa = 0.20
    result = simulate_brownian_paths(M, _K, _T, sigma=_SIGMA, r=_R, rate=0.7, seed=99)
    paths = result["paths"]
    thetas = result["thetas"]

    h_star = calibrate_threshold(
        cusum_stop_batch,
        paths,
        thetas,
        target_pfa=target_pfa,
        h_low=0.1,
        h_high=200.0,
        n_iter=20,
        sigma=_SIGMA,
        r=_R,
        dt=_DT,
    )

    taus = cusum_stop_batch(paths, h=h_star, sigma=_SIGMA, r=_R, dt=_DT)
    achieved_pfa = float(np.mean(taus < thetas))
    assert abs(achieved_pfa - target_pfa) < 0.15, (
        f"Calibration off: target={target_pfa}, achieved={achieved_pfa:.3f}"
    )
