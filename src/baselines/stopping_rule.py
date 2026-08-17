"""Signature-based stopping rule for quickest-change detection.

Applies a trained linear functional l over the path signature to compute a
detection statistic and returns the first time the statistic crosses the
decision boundary |<l, S(X)_t>| >= 1.
"""

from __future__ import annotations

import numpy as np


def apply_signature_detector(
    prefix_sigs: np.ndarray,
    l: np.ndarray,
    grid: np.ndarray,
) -> np.ndarray:
    """Apply a trained signature detector to pre-computed prefix signatures.

    For each path m and time index k the detection statistic is the inner
    product of the linear functional l with the prefix signature:

        score_{m,k} = <l, S(X)_{0,t_k}>

    The stopping time is the first grid point at which |score_{m,k}| >= 1:

        tau^K_m = t_k  where k = min{k : |score_{m,k}| >= 1}

    If no crossing occurs the stopping time is set to the last grid point T.

    Parameters
    ----------
    prefix_sigs:
        Array of shape (M, K+1, d) — pre-computed prefix signatures for M
        paths at K+1 time points, where d = 31 is the signature feature
        dimension.
    l:
        Array of shape (d,) — trained linear functional (weight vector).
    grid:
        Array of shape (K+1,) — the time grid t_0, t_1, ..., t_K.

    Returns
    -------
    np.ndarray
        Stopping times of shape (M,).  Paths that never cross the boundary
        receive stopping time grid[-1] = T.
    """
    # scores[m, k] = <l, prefix_sigs[m, k]>, shape (M, K+1)
    scores = prefix_sigs @ l  # (M, K+1)

    crossed = np.abs(scores) >= 1.0  # (M, K+1), boolean

    T = grid[-1]
    stopping_times = np.full(prefix_sigs.shape[0], T, dtype=float)

    for m in range(prefix_sigs.shape[0]):
        crossing_indices = np.nonzero(crossed[m])[0]
        if crossing_indices.size > 0:
            stopping_times[m] = grid[crossing_indices[0]]

    return stopping_times
