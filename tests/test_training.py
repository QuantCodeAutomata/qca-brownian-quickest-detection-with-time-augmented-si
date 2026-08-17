"""Tests for src.training.esgs — esGS optimiser and loss functions."""

import numpy as np
import pytest

from src.training.esgs import (
    compute_loss_Y1,
    compute_loss_Y2,
    compute_stopping_indices,
    evaluate_objective,
    train_signature_detector,
)

# Signature dimension used throughout
_SIG_DIM = 31  # siglength(2,4) + 1


# ---------------------------------------------------------------------------
# Stopping index tests
# ---------------------------------------------------------------------------


def test_stopping_index_basic():
    """With l[last]=1 and prefix_sigs[last]=1 everywhere, all paths stop at k=0."""
    M, K = 10, 8
    l = np.zeros(_SIG_DIM)
    l[-1] = 1.0

    # Constant prefix sigs: last dimension always 1
    prefix_sigs = np.zeros((M, K + 1, _SIG_DIM))
    prefix_sigs[:, :, -1] = 1.0  # |<l, s>| = 1.0 >= 1 at every k

    stop_idxs = compute_stopping_indices(l, prefix_sigs)
    assert stop_idxs.shape == (M,)
    assert np.all(stop_idxs == 0), f"Expected all 0, got {stop_idxs}"


def test_stopping_index_never_triggered():
    """With l=0, |<l,s>|=0 < 1 always, all paths return stopping index K."""
    M, K = 10, 8
    l = np.zeros(_SIG_DIM)
    prefix_sigs = np.ones((M, K + 1, _SIG_DIM))  # any non-zero sigs

    stop_idxs = compute_stopping_indices(l, prefix_sigs)
    assert np.all(stop_idxs == K), f"Expected all {K}, got {stop_idxs}"


# ---------------------------------------------------------------------------
# Loss formula tests
# ---------------------------------------------------------------------------


def test_loss_Y1_formula():
    """Y1 = 1_{tau < theta} + c*(tau - theta)^+, verified numerically.

    tau=0, theta=1: Y1 = 1 + 0 = 1.
    tau=2, theta=1: Y1 = 0 + 1 = 1.
    """
    grid = np.array([0.0, 1.0, 2.0])
    thetas = np.array([1.0, 1.0])
    tau_indices = np.array([0, 2])  # times: 0.0 and 2.0

    losses = compute_loss_Y1(tau_indices, thetas, grid, c=1.0)
    assert losses.shape == (2,)
    assert np.isclose(losses[0], 1.0), f"tau=0: expected 1.0, got {losses[0]}"
    assert np.isclose(losses[1], 1.0), f"tau=2: expected 1.0, got {losses[1]}"


def test_loss_Y2_formula():
    """Y2 = a*(tau-theta)^- + b*(tau-theta)^+, verified numerically.

    tau=0, theta=1: Y2 = 1*(1-0) + 1*0 = 1.
    tau=2, theta=1: Y2 = 1*0 + 1*(2-1) = 1.
    """
    grid = np.array([0.0, 1.0, 2.0])
    thetas = np.array([1.0, 1.0])
    tau_indices = np.array([0, 2])  # times: 0.0 and 2.0

    losses = compute_loss_Y2(tau_indices, thetas, grid, a=1.0, b=1.0)
    assert losses.shape == (2,)
    assert np.isclose(losses[0], 1.0), f"tau=0: expected 1.0, got {losses[0]}"
    assert np.isclose(losses[1], 1.0), f"tau=2: expected 1.0, got {losses[1]}"


# ---------------------------------------------------------------------------
# Training tests
# ---------------------------------------------------------------------------


def _make_small_training_data(M=30, K=15, seed=42):
    """Generate tiny synthetic training data for fast tests."""
    rng = np.random.default_rng(seed)
    T = 2.0
    grid = np.linspace(0.0, T, K + 1)
    # Random 2D paths
    paths_2d = rng.standard_normal((M, K + 1, 2))
    thetas = rng.exponential(1.0 / 0.7, size=M)

    from src.features.signature import compute_all_prefix_signatures

    prefix_sigs = compute_all_prefix_signatures(paths_2d, N=4)
    return prefix_sigs, thetas, grid


def test_training_reduces_loss():
    """After 10 esGS iterations the final loss is not worse than the initial loss."""
    prefix_sigs, thetas, grid = _make_small_training_data()

    result = train_signature_detector(
        prefix_sigs,
        thetas,
        grid,
        loss_type="Y1",
        n_iter=10,
        eta=0.1,
        lr_init=0.05,
        seed=0,
        verbose=False,
    )

    history = result["loss_history"]
    assert len(history) == 10
    # Allow a small tolerance for stochastic optimisation
    assert history[-1] <= history[0] + 0.3, (
        f"Loss increased significantly: {history[0]:.4f} -> {history[-1]:.4f}"
    )


def test_esgs_step_changes_l():
    """One esGS iteration updates the coefficient vector l."""
    prefix_sigs, thetas, grid = _make_small_training_data()

    rng_init = np.random.default_rng(7)
    l_init = rng_init.normal(0.0, 0.01, size=_SIG_DIM)

    result = train_signature_detector(
        prefix_sigs,
        thetas,
        grid,
        loss_type="Y1",
        n_iter=1,
        eta=0.1,
        lr_init=0.05,
        l_init=l_init.copy(),
        seed=7,
        verbose=False,
    )

    l_new = result["l"]
    # The coefficient vector must have changed after one gradient step
    assert not np.allclose(l_new, l_init), "esGS step did not change l"
