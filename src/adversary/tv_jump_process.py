"""Adversarial TV-bounded càdlàg perturbation for quickest-change detection.

Implements the adversarial perturbation process

    w_t = C_TV * sum_{j=1}^J  s_j * p_j * 1{T_j <= t}

where:
    - J = 10  (number of jumps, fixed; governs approximation resolution)
    - p = (p_1, ..., p_J) ~ Dirichlet(alpha_m)  (magnitude weights on simplex)
    - T_j = T * cumsum(q)_j,  q ~ Dirichlet(alpha_t)  (jump times in (0, T])
    - s_j ~ Rademacher ±1  (jump signs, i.i.d. uniform)

The total variation of w is exactly C_TV because the p_j live on the simplex
scaled by C_TV:

    ||w||_TV = C_TV * sum_j p_j * |s_j| = C_TV.
"""

from __future__ import annotations

import numpy as np

# Number of jumps used in the TV-bounded approximation.  J=10 provides a
# sufficiently rich family of step functions while keeping sampling cheap.
_J_DEFAULT: int = 10


def sample_perturbation(
    alpha_m: np.ndarray,
    alpha_t: np.ndarray,
    C_TV: float,
    T: float,
    K: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample one TV-bounded càdlàg perturbation path on a uniform grid.

    Parameters
    ----------
    alpha_m:
        Dirichlet concentration vector of shape (J,) for the magnitude weights.
    alpha_t:
        Dirichlet concentration vector of shape (J,) for the interval shares.
    C_TV:
        Total-variation budget.  The returned path satisfies ||w||_TV = C_TV.
    T:
        Time horizon.
    K:
        Number of time steps; the grid has K+1 points t_k = k * T / K.
    rng:
        NumPy random Generator used for all sampling.

    Returns
    -------
    np.ndarray
        Perturbation values w of shape (K+1,) evaluated on the uniform grid.
        The path is càdlàg (right-continuous with left limits) and constant
        between jumps.
    """
    J = len(alpha_m)

    p = rng.dirichlet(alpha_m)           # magnitude weights, sums to 1, shape (J,)
    q = rng.dirichlet(alpha_t)           # interval shares, sums to 1, shape (J,)
    jump_times = T * np.cumsum(q)        # T_j in (0, T], shape (J,)
    signs = rng.choice([-1.0, 1.0], size=J)  # Rademacher, shape (J,)

    grid = np.linspace(0.0, T, K + 1)   # shape (K+1,)
    w = np.zeros(K + 1)

    for j in range(J):
        w += C_TV * signs[j] * p[j] * (grid >= jump_times[j]).astype(float)

    return w


def apply_perturbation(
    paths: np.ndarray,
    alpha_m: np.ndarray,
    alpha_t: np.ndarray,
    C_TV: float,
    T: float,
    rng: np.random.Generator,
    same_perturbation: bool = False,
) -> np.ndarray:
    """Apply TV-bounded adversarial perturbations to a batch of paths.

    Parameters
    ----------
    paths:
        Observed path array of shape (M, K+1).
    alpha_m:
        Dirichlet concentration vector of shape (J,) for magnitude weights.
    alpha_t:
        Dirichlet concentration vector of shape (J,) for interval shares.
    C_TV:
        Total-variation budget.
    T:
        Time horizon.
    rng:
        NumPy random Generator.
    same_perturbation:
        If ``True``, draw one perturbation and add it to every path.
        If ``False`` (default), draw an independent perturbation per path.

    Returns
    -------
    np.ndarray
        Perturbed paths Z = X + w of shape (M, K+1).
    """
    M, Kp1 = paths.shape
    K = Kp1 - 1

    if same_perturbation:
        w = sample_perturbation(alpha_m, alpha_t, C_TV, T, K, rng)
        return paths + w[np.newaxis, :]  # broadcast over M paths

    perturbed = np.empty_like(paths)
    for m in range(M):
        w = sample_perturbation(alpha_m, alpha_t, C_TV, T, K, rng)
        perturbed[m] = paths[m] + w
    return perturbed


def softplus(x: np.ndarray) -> np.ndarray:
    """Numerically stable softplus with a small positive floor.

    Useful for mapping unconstrained parameters to valid (positive) Dirichlet
    concentration values:

        softplus(x) = log(1 + exp(x)) + 1e-6

    The input is clipped to [-50, 50] before exponentiation to avoid overflow.

    Parameters
    ----------
    x:
        Input array of any shape.

    Returns
    -------
    np.ndarray
        Element-wise softplus values, strictly positive.
    """
    return np.log1p(np.exp(np.clip(x, -50, 50))) + 1e-6


def compute_tv_norm(w: np.ndarray) -> float:
    """Compute the total variation of a càdlàg step-function path.

    For a path sampled on a discrete grid the total variation is the sum of
    absolute differences between successive values:

        TV(w) = sum_{k=1}^{K} |w_k - w_{k-1}|

    For a path produced by :func:`sample_perturbation` this equals C_TV
    (up to floating-point rounding) because the signed jump magnitudes are
    C_TV * p_j * |s_j| and sum_j p_j = 1.

    Parameters
    ----------
    w:
        1-D array of shape (K+1,) — perturbation values on the uniform grid.

    Returns
    -------
    float
        Total variation of the path.
    """
    return float(np.sum(np.abs(np.diff(w))))
