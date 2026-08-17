"""Shared pytest fixtures for the quickest-change detection test suite."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture
def rng():
    """Fixed-seed NumPy Generator for reproducible tests."""
    return np.random.default_rng(0)


@pytest.fixture
def small_grid():
    """Small time grid: T=2.0, K=20 steps."""
    T = 2.0
    K = 20
    return np.linspace(0, T, K + 1), T, K, T / K


@pytest.fixture
def bm_paths_small(rng, small_grid):
    """50 Brownian paths on the small grid (dict API)."""
    grid, T, K, dt = small_grid
    M = 50
    from src.simulation.brownian import simulate_brownian_paths

    return simulate_brownian_paths(M, K, T, sigma=1.0, r=3.0, rate=0.7, seed=0)
