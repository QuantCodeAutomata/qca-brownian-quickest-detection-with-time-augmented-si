"""Classical quickest-change detection baselines for the Brownian model.

Under H0 the observed increments satisfy delta_X_k ~ N(0, sigma^2 * dt).
Under H1 (post-change) they satisfy delta_X_k ~ N(r * dt, sigma^2 * dt).

The one-step log-likelihood ratio is

    ell_k = (r / sigma^2) * delta_X_k - (r^2 / (2 * sigma^2)) * dt

Default parameters (matching project configuration):
    sigma = 1, r = 3, dt = 0.05 (T=5, K=100).
"""

from __future__ import annotations

from typing import Callable

import numpy as np


# ---------------------------------------------------------------------------
# CUSUM
# ---------------------------------------------------------------------------

def cusum_stop(
    path: np.ndarray,
    h: float,
    sigma: float = 1.0,
    r: float = 3.0,
    dt: float = 0.05,
) -> float:
    """CUSUM stopping time for a single Brownian path.

    Runs the CUSUM recursion:

        W_0 = 0,  W_k = max(0, W_{k-1} + ell_k)

    and stops at the first k such that W_k >= h.

    Parameters
    ----------
    path:
        1-D array of shape (K+1,) — observed path values on a uniform grid.
    h:
        Detection threshold.
    sigma:
        Diffusion coefficient.
    r:
        Known post-change drift rate.
    dt:
        Uniform time-step size.

    Returns
    -------
    float
        Stopping time t_k = k * dt, or T = K * dt if the threshold is never hit.
    """
    increments = np.diff(path)  # shape (K,)
    K = len(increments)
    T = K * dt

    ell = (r / sigma ** 2) * increments - (r ** 2 / (2.0 * sigma ** 2)) * dt

    W = 0.0
    for k, e in enumerate(ell):
        W = max(0.0, W + e)
        if W >= h:
            return (k + 1) * dt
    return T


def cusum_stop_batch(
    paths: np.ndarray,
    h: float,
    sigma: float = 1.0,
    r: float = 3.0,
    dt: float = 0.05,
) -> np.ndarray:
    """CUSUM stopping times for a batch of Brownian paths.

    Parameters
    ----------
    paths:
        Array of shape (M, K+1).
    h:
        Detection threshold.
    sigma:
        Diffusion coefficient.
    r:
        Known post-change drift rate.
    dt:
        Uniform time-step size.

    Returns
    -------
    np.ndarray
        Stopping times of shape (M,).
    """
    return np.array([cusum_stop(p, h, sigma=sigma, r=r, dt=dt) for p in paths])


# ---------------------------------------------------------------------------
# Shiryaev
# ---------------------------------------------------------------------------

def shiryaev_stop(
    path: np.ndarray,
    h: float,
    sigma: float = 1.0,
    r: float = 3.0,
    dt: float = 0.05,
    lam: float = 0.7,
) -> float:
    """Shiryaev Bayesian stopping time for a single Brownian path.

    Uses the classical Shiryaev (posterior odds) statistic for a geometric
    (exponential) prior on the change-point with rate ``lam``:

        R_0 = 0,  R_k = (1 + R_{k-1}) * exp(ell_k)

    Stops at the first k such that R_k >= h.

    Note: this is the standard discrete-time approximation of the continuous
    Shiryaev statistic.  The ``lam`` parameter is accepted for API consistency
    but the statistic itself does not require it; the threshold h absorbs the
    prior.

    Parameters
    ----------
    path:
        1-D array of shape (K+1,).
    h:
        Detection threshold.
    sigma:
        Diffusion coefficient.
    r:
        Known post-change drift rate.
    dt:
        Uniform time-step size.
    lam:
        Rate of the exponential prior (unused in recursion; kept for API parity).

    Returns
    -------
    float
        Stopping time, or T = K * dt if never triggered.
    """
    increments = np.diff(path)
    K = len(increments)
    T = K * dt

    ell = (r / sigma ** 2) * increments - (r ** 2 / (2.0 * sigma ** 2)) * dt

    R = 0.0
    for k, e in enumerate(ell):
        R = (1.0 + R) * np.exp(e)
        if R >= h:
            return (k + 1) * dt
    return T


def shiryaev_stop_batch(
    paths: np.ndarray,
    h: float,
    sigma: float = 1.0,
    r: float = 3.0,
    dt: float = 0.05,
    lam: float = 0.7,
) -> np.ndarray:
    """Shiryaev stopping times for a batch of Brownian paths.

    Parameters
    ----------
    paths:
        Array of shape (M, K+1).
    h:
        Detection threshold.
    sigma:
        Diffusion coefficient.
    r:
        Known post-change drift rate.
    dt:
        Uniform time-step size.
    lam:
        Rate of the exponential prior (passed through to single-path function).

    Returns
    -------
    np.ndarray
        Stopping times of shape (M,).
    """
    return np.array(
        [shiryaev_stop(p, h, sigma=sigma, r=r, dt=dt, lam=lam) for p in paths]
    )


# ---------------------------------------------------------------------------
# GLR-CUSUM
# ---------------------------------------------------------------------------

def glrcusum_stop(
    path: np.ndarray,
    h: float,
    sigma: float = 1.0,
    dt: float = 0.05,
) -> float:
    """GLR-CUSUM stopping time for a single Brownian path with unknown drift.

    Uses a CUSUM-like recursion designed for an unknown positive post-change
    drift mu > 0.  At each step the generalised log-LR score is:

        g_k = delta_X_k / sigma - sigma * dt / 2

    which corresponds to plugging in the one-step MLE of mu = delta_X_k / dt
    and taking the positive part via the outer max(0, ·):

        G_0 = 0,  G_k = max(0, G_{k-1} + g_k)

    Stop when G_k >= h.  This is the "best simple form for unknown positive
    drift" described in the project specification.

    Parameters
    ----------
    path:
        1-D array of shape (K+1,).
    h:
        Detection threshold.
    sigma:
        Diffusion coefficient.
    dt:
        Uniform time-step size.

    Returns
    -------
    float
        Stopping time, or T = K * dt if never triggered.
    """
    increments = np.diff(path)
    K = len(increments)
    T = K * dt

    # One-step GLR score: score from the best-fit (positive) drift estimate
    scores = increments / sigma - sigma * dt / 2.0

    G = 0.0
    for k, g in enumerate(scores):
        G = max(0.0, G + g)
        if G >= h:
            return (k + 1) * dt
    return T


def glrcusum_stop_batch(
    paths: np.ndarray,
    h: float,
    sigma: float = 1.0,
    dt: float = 0.05,
) -> np.ndarray:
    """GLR-CUSUM stopping times for a batch of Brownian paths.

    Parameters
    ----------
    paths:
        Array of shape (M, K+1).
    h:
        Detection threshold.
    sigma:
        Diffusion coefficient.
    dt:
        Uniform time-step size.

    Returns
    -------
    np.ndarray
        Stopping times of shape (M,).
    """
    return np.array([glrcusum_stop(p, h, sigma=sigma, dt=dt) for p in paths])


# ---------------------------------------------------------------------------
# Threshold calibration (shared)
# ---------------------------------------------------------------------------

def calibrate_threshold(
    detector_fn: Callable[..., np.ndarray],
    paths: np.ndarray,
    thetas: np.ndarray,
    target_pfa: float = 0.30,
    h_low: float = 0.1,
    h_high: float = 20.0,
    n_iter: int = 30,
    **kwargs,
) -> float:
    """Binary-search calibration of a detector threshold against a target P(tau < theta).

    Searches for the smallest h such that the empirical false-alarm probability

        P(tau < theta)  ~=  mean(tau_m < theta_m)

    is as close as possible to ``target_pfa``.

    A higher threshold h suppresses false alarms; the binary search therefore
    raises ``h_low`` when the current false-alarm rate is too high and lowers
    ``h_high`` when it is too low.

    Parameters
    ----------
    detector_fn:
        Batch detector callable with signature
        ``detector_fn(paths, h, **kwargs) -> np.ndarray`` of stopping times.
    paths:
        Array of shape (M, K+1) of observed paths.
    thetas:
        Array of shape (M,) of true change-point times (may exceed T).
    target_pfa:
        Target false-alarm probability P(tau < theta).
    h_low:
        Lower bound for the binary search interval.
    h_high:
        Upper bound for the binary search interval.
    n_iter:
        Number of bisection iterations.
    **kwargs:
        Extra keyword arguments forwarded to ``detector_fn``.

    Returns
    -------
    float
        Calibrated threshold h.
    """
    for _ in range(n_iter):
        h_mid = 0.5 * (h_low + h_high)
        tau_times = detector_fn(paths, h_mid, **kwargs)
        pfa = float(np.mean(tau_times < thetas))
        if pfa > target_pfa:
            # Threshold too low → increase it
            h_low = h_mid
        else:
            # Threshold too high → decrease it
            h_high = h_mid
    return 0.5 * (h_low + h_high)
