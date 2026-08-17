"""Tests for src.features.signature — pure-NumPy signature computation."""

import numpy as np
import pytest

from src.features.signature import (
    compute_all_prefix_signatures,
    siglength,
)


def test_siglength():
    """siglength(2, 4) == 30 (without level-0 term); total feature dim = 31."""
    assert siglength(2, 4) == 30
    assert siglength(2, 4) + 1 == 31  # total dim including level-0


def test_sig_dimension():
    """compute_all_prefix_signatures for a 2D path returns shape (M, K+1, 31)."""
    M, K, d = 5, 10, 2
    paths = np.random.default_rng(0).standard_normal((M, K + 1, d))
    sigs = compute_all_prefix_signatures(paths, N=4)
    assert sigs.shape == (M, K + 1, 31)


def test_sig_level0():
    """The first element of every prefix signature is 1.0 (level-0 term)."""
    M, K, d = 3, 6, 2
    paths = np.random.default_rng(1).standard_normal((M, K + 1, d))
    sigs = compute_all_prefix_signatures(paths, N=4)
    assert np.all(sigs[:, :, 0] == 1.0)


def test_sig_empty_path():
    """Single-point path (k=0) has signature [1, 0, ..., 0]."""
    path = np.zeros((1, 1, 2))  # M=1, K+1=1, d=2
    sigs = compute_all_prefix_signatures(path, N=4)
    assert sigs.shape == (1, 1, 31)
    assert sigs[0, 0, 0] == 1.0
    assert np.all(sigs[0, 0, 1:] == 0.0)


def test_sig_straight_line():
    """Signature of a straight line from (0,0) to (1,1) has known values.

    Level 1 should be [1, 1] (the increment); level 2 should be [0.5, 0.5, 0.5, 0.5].
    """
    # path: (0,0) -> (1,1)
    path = np.array([[[0.0, 0.0], [1.0, 1.0]]])  # M=1, K+1=2, d=2
    sigs = compute_all_prefix_signatures(path, N=4)
    sig = sigs[0, 1]  # signature after the first segment

    # Level 0: index 0 = 1
    assert sig[0] == 1.0
    # Level 1: indices 1:3 = [dx1, dx2] = [1, 1]
    assert np.allclose(sig[1:3], [1.0, 1.0])
    # Level 2: indices 3:7 = outer([1,1],[1,1]).flat / 2! = [0.5, 0.5, 0.5, 0.5]
    assert np.allclose(sig[3:7], [0.5, 0.5, 0.5, 0.5])


def test_sig_causal():
    """prefix_signatures[k] depends only on path[0:k+2]; future points have no effect."""
    M, K, d = 3, 10, 2
    rng = np.random.default_rng(5)
    paths = rng.standard_normal((M, K + 1, d))

    k = 4  # check prefix up to time index k
    sigs_orig = compute_all_prefix_signatures(paths.copy(), N=4)

    # Corrupt all points strictly after index k+1
    paths_mod = paths.copy()
    paths_mod[:, k + 3 :, :] = 999.0
    sigs_mod = compute_all_prefix_signatures(paths_mod, N=4)

    # Prefix signatures up to and including k should be unchanged
    assert np.allclose(sigs_orig[:, : k + 1, :], sigs_mod[:, : k + 1, :])


def test_compute_all_prefix_sigs_batch():
    """Batch computation matches running each path individually."""
    M, K, d = 4, 8, 2
    paths = np.random.default_rng(6).standard_normal((M, K + 1, d))
    batch_sigs = compute_all_prefix_signatures(paths, N=4)

    for m in range(M):
        single_sigs = compute_all_prefix_signatures(paths[m : m + 1], N=4)
        assert np.allclose(batch_sigs[m], single_sigs[0])
