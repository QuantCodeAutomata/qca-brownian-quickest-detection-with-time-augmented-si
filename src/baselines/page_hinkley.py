"""Page-Hinkley baseline detector for quickest-change detection.

Wraps the ``river.drift.PageHinkley`` online drift detector to operate on
increment sequences of Brownian / fBM paths.  This is particularly useful
in the non-Markovian (fBM) setting where the classical Brownian LLR-based
detectors are not directly applicable.

Custom increment-based Page-Hinkley wrapper — no equivalent library
utility was found that handles raw increment arrays directly.
"""

from __future__ import annotations

import numpy as np
from river.drift import PageHinkley


def page_hinkley_stop_single(
    increments: np.ndarray,
    threshold: float = 2.0,
    delta: float = 0.005,
    min_instances: int = 1,
) -> int:
    """Page-Hinkley stopping index for a single increment sequence.

    Feeds each increment to a fresh ``river.drift.PageHinkley`` instance one
    by one and returns the 0-based index at which drift is first detected.

    Parameters
    ----------
    increments:
        1-D array of shape (K,) — path increments delta_X_k = X_{t_k} - X_{t_{k-1}}.
    threshold:
        Page-Hinkley alarm threshold (lambda parameter).
    delta:
        Allowable change magnitude per step (delta parameter).
    min_instances:
        Minimum number of samples before an alarm can be raised.

    Returns
    -------
    int
        0-based stopping index in [0, K-1], or K if no alarm was raised.
    """
    detector = PageHinkley(
        threshold=threshold,
        delta=delta,
        min_instances=min_instances,
    )
    K = len(increments)
    for k, x in enumerate(increments):
        detector.update(float(x))
        if detector.drift_detected:
            return k
    return K


def page_hinkley_stop_batch(
    paths: np.ndarray,
    threshold: float = 2.0,
    dt: float = 0.05,
    delta: float = 0.005,
    min_instances: int = 1,
) -> np.ndarray:
    """Page-Hinkley stopping times for a batch of paths.

    Converts each path to its increment sequence, runs the single-path
    detector, and converts the returned stopping index to a stopping time.

    Parameters
    ----------
    paths:
        Array of shape (M, K+1) — observed path values.
    threshold:
        Page-Hinkley alarm threshold.
    dt:
        Uniform time-step size (T / K).
    delta:
        Allowable change magnitude per step.
    min_instances:
        Minimum number of samples before an alarm can be raised.

    Returns
    -------
    np.ndarray
        Stopping times of shape (M,) in [0, T].  An index of K maps to T.
    """
    increments = np.diff(paths, axis=1)  # shape (M, K)
    K = increments.shape[1]
    T = K * dt

    stopping_times = np.empty(paths.shape[0], dtype=float)
    for m, inc in enumerate(increments):
        idx = page_hinkley_stop_single(
            inc,
            threshold=threshold,
            delta=delta,
            min_instances=min_instances,
        )
        # Index K means "no detection"; indices 0..K-1 map to time (idx+1)*dt
        stopping_times[m] = T if idx == K else (idx + 1) * dt
    return stopping_times


def calibrate_ph_threshold(
    paths: np.ndarray,
    thetas: np.ndarray,
    dt: float,
    target_pfa: float = 0.30,
    t_low: float = 0.1,
    t_high: float = 50.0,
    n_iter: int = 20,
    **kwargs,
) -> float:
    """Binary-search calibration of the Page-Hinkley threshold.

    Finds the threshold value such that the empirical false-alarm probability

        P(tau < theta)  ~=  mean(tau_m < theta_m)

    matches ``target_pfa`` as closely as possible.

    A higher threshold suppresses alarms, so when the observed false-alarm
    rate exceeds the target the lower bound is raised, and vice-versa.

    Parameters
    ----------
    paths:
        Array of shape (M, K+1) of observed paths.
    thetas:
        Array of shape (M,) of true change-point times (may exceed T = K * dt).
    dt:
        Uniform time-step size.
    target_pfa:
        Target false-alarm probability.
    t_low:
        Lower bound for the threshold binary search.
    t_high:
        Upper bound for the threshold binary search.
    n_iter:
        Number of bisection iterations.
    **kwargs:
        Additional keyword arguments forwarded to :func:`page_hinkley_stop_batch`
        (e.g. ``delta``, ``min_instances``).

    Returns
    -------
    float
        Calibrated Page-Hinkley threshold.
    """
    for _ in range(n_iter):
        t_mid = 0.5 * (t_low + t_high)
        tau_times = page_hinkley_stop_batch(paths, threshold=t_mid, dt=dt, **kwargs)
        pfa = float(np.mean(tau_times < thetas))
        if pfa > target_pfa:
            t_low = t_mid
        else:
            t_high = t_mid
    return 0.5 * (t_low + t_high)
