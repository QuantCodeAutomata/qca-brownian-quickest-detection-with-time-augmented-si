"""Exponentially-shifted Gaussian smoothing (esGS) optimiser.

Trains the linear coefficient vector ``l ∈ R^{31}`` that drives the
signature-based stopping rule:

    tau_l(m) = inf{ k ∈ {0, …, K} : |⟨l, S_k^m⟩| ≥ 1 } ∧ K

where S_k^m is the 31-dim prefix signature of path m at time k.

The objective J(l) = E[Y(tau_l)] is minimised using a zeroth-order
gradient estimator based on exponentially-shifted Gaussian smoothing.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


# ---------------------------------------------------------------------------
# Stopping time computation
# ---------------------------------------------------------------------------

def compute_stopping_indices(
    l: np.ndarray,
    prefix_sigs: np.ndarray,
) -> np.ndarray:
    """Compute stopping indices for all paths given coefficient vector l.

    The stopping rule fires at the first time k where the absolute inner
    product of l with the prefix signature S_k exceeds 1:

        tau(m) = inf{ k : |⟨l, S_k^m⟩| ≥ 1 } ∧ K

    Parameters
    ----------
    l:
        Coefficient vector of shape ``(31,)``.
    prefix_sigs:
        Prefix signatures of shape ``(M, K+1, 31)``.

    Returns
    -------
    np.ndarray of integer dtype, shape ``(M,)``.
        Stopping index tau[m] ∈ {0, …, K} for each path.
    """
    M, Kp1, _ = prefix_sigs.shape
    K = Kp1 - 1

    inner_products = prefix_sigs @ l          # (M, K+1)
    alarm = np.abs(inner_products) >= 1.0     # (M, K+1) bool

    # argmax returns first True; if no True it returns 0, so we use has_alarm
    has_alarm = alarm.any(axis=1)             # (M,) bool
    first_alarm = np.argmax(alarm, axis=1)    # (M,) — 0 when no alarm
    tau = np.where(has_alarm, first_alarm, K)
    return tau.astype(int)


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def compute_loss_Y1(
    tau_indices: np.ndarray,
    thetas: np.ndarray,
    grid: np.ndarray,
    c: float = 1.0,
) -> np.ndarray:
    """Compute per-path Y^1 losses at the stopping time.

    Y^1(tau) = 1_{tau < theta} + c * (tau - theta)^+

    where ``tau`` is converted from a grid index to the corresponding time.

    Parameters
    ----------
    tau_indices:
        Stopping indices, shape ``(M,)``, values in ``{0, …, K}``.
    thetas:
        Change-point times, shape ``(M,)``.
    grid:
        Time grid, shape ``(K+1,)``.
    c:
        Weight on the delay term.  Default 1.0.

    Returns
    -------
    np.ndarray of shape ``(M,)`` — per-path Y^1 loss values.
    """
    tau_times = grid[tau_indices]                            # (M,)
    false_alarm = (tau_times < thetas).astype(float)        # 1_{tau < theta}
    delay = np.maximum(0.0, tau_times - thetas)             # (tau-theta)^+
    return false_alarm + c * delay


def compute_loss_Y2(
    tau_indices: np.ndarray,
    thetas: np.ndarray,
    grid: np.ndarray,
    a: float = 1.0,
    b: float = 1.0,
) -> np.ndarray:
    """Compute per-path Y^2 losses at the stopping time.

    Y^2(tau) = a * (tau - theta)^- + b * (tau - theta)^+

    where ``(x)^- = max(0, -x)`` and ``(x)^+ = max(0, x)``.

    Parameters
    ----------
    tau_indices:
        Stopping indices, shape ``(M,)``, values in ``{0, …, K}``.
    thetas:
        Change-point times, shape ``(M,)``.
    grid:
        Time grid, shape ``(K+1,)``.
    a:
        Weight on the early-stopping (false-alarm) term.  Default 1.0.
    b:
        Weight on the late-stopping (delay) term.  Default 1.0.

    Returns
    -------
    np.ndarray of shape ``(M,)`` — per-path Y^2 loss values.
    """
    tau_times = grid[tau_indices]                        # (M,)
    diff = tau_times - thetas                            # tau - theta
    early = np.maximum(0.0, -diff)                      # (tau - theta)^-
    late = np.maximum(0.0, diff)                        # (tau - theta)^+
    return a * early + b * late


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

def evaluate_objective(
    l: np.ndarray,
    prefix_sigs: np.ndarray,
    loss_fn: Callable[..., np.ndarray],
    **loss_kwargs,
) -> float:
    """Evaluate the mean loss J(l) = E[loss(tau_l)].

    Parameters
    ----------
    l:
        Coefficient vector of shape ``(31,)``.
    prefix_sigs:
        Prefix signatures of shape ``(M, K+1, 31)``.
    loss_fn:
        One of :func:`compute_loss_Y1` or :func:`compute_loss_Y2`
        (or any callable with signature ``(tau_indices, **kwargs)``).
    **loss_kwargs:
        Extra keyword arguments forwarded to ``loss_fn``
        (e.g. ``thetas``, ``grid``, ``c``, ``a``, ``b``).

    Returns
    -------
    float — mean loss over all M paths.
    """
    tau = compute_stopping_indices(l, prefix_sigs)
    losses = loss_fn(tau, **loss_kwargs)
    return float(np.mean(losses))


# ---------------------------------------------------------------------------
# esGS gradient step
# ---------------------------------------------------------------------------

def esgs_step(
    l: np.ndarray,
    prefix_sigs: np.ndarray,
    loss_fn: Callable[..., np.ndarray],
    eta: float,
    gamma: float,
    rng: np.random.Generator,
    **loss_kwargs,
) -> np.ndarray:
    """Perform one esGS zeroth-order gradient step.

    Estimates the gradient of J(l) via the exponentially-shifted Gaussian
    smoothing estimator and returns the updated iterate ``l - gamma * ghat``.

    For each coordinate i:
      1. Draw V_i ~ Exp(1).
      2. Set perturbation = eta * sqrt(2 * V_i).
      3. Build l⁺ and l⁻ by shifting all coordinates by -Z (shared Gaussian
         noise) and overriding coordinate i with +/- perturbation.
      4. ghat[i] = (J(l⁺) - J(l⁻)) / (eta * sqrt(2π)).

    Parameters
    ----------
    l:
        Current coefficient vector, shape ``(31,)``.
    prefix_sigs:
        Prefix signatures of shape ``(M, K+1, 31)``.
    loss_fn:
        Loss function; see :func:`evaluate_objective`.
    eta:
        Smoothing bandwidth.
    gamma:
        Step-size (learning rate) for this iteration.
    rng:
        NumPy random Generator.
    **loss_kwargs:
        Forwarded to ``loss_fn``.

    Returns
    -------
    np.ndarray of shape ``(31,)`` — updated coefficient vector.
    """
    n = len(l)
    Z = rng.normal(0.0, eta, size=n)     # shared Gaussian shift
    ghat = np.zeros(n)

    for i in range(n):
        V_i = rng.exponential(1.0)
        perturbation = eta * np.sqrt(2.0 * V_i)

        l_pos = l - Z
        l_pos[i] = l[i] + perturbation

        l_neg = l - Z
        l_neg[i] = l[i] - perturbation

        J_pos = evaluate_objective(l_pos, prefix_sigs, loss_fn, **loss_kwargs)
        J_neg = evaluate_objective(l_neg, prefix_sigs, loss_fn, **loss_kwargs)

        ghat[i] = (J_pos - J_neg) / (eta * np.sqrt(2.0 * np.pi))

    return l - gamma * ghat


# ---------------------------------------------------------------------------
# Full training loop
# ---------------------------------------------------------------------------

def train_signature_detector(
    prefix_sigs: np.ndarray,
    thetas: np.ndarray,
    grid: np.ndarray,
    loss_type: str = "Y1",
    loss_params: dict | None = None,
    n_iter: int = 200,
    eta: float = 0.1,
    lr_init: float = 0.05,
    l_init: np.ndarray | None = None,
    seed: int = 42,
    verbose: bool = False,
) -> dict:
    """Train the signature-based stopping rule via esGS optimisation.

    Parameters
    ----------
    prefix_sigs:
        Prefix signatures of shape ``(M, K+1, 31)``.
    thetas:
        Change-point times, shape ``(M,)``.
    grid:
        Time grid, shape ``(K+1,)``.
    loss_type:
        ``'Y1'`` (false-alarm + delay) or ``'Y2'`` (asymmetric linear).
    loss_params:
        Dict of extra keyword arguments forwarded to the loss function.
        For Y1: ``{'c': 1.0}``; for Y2: ``{'a': 1.0, 'b': 1.0}``.
        Defaults: c=1.0, a=1.0, b=1.0.
    n_iter:
        Number of gradient steps.
    eta:
        esGS smoothing bandwidth.
    lr_init:
        Initial learning rate.  Decays as ``lr_init / sqrt(k+1)``.
    l_init:
        Initial coefficient vector (shape ``(31,)``).  If None, drawn
        from N(0, 0.01²).
    seed:
        Random seed for reproducibility.
    verbose:
        If True, print the mean loss every 20 iterations.

    Returns
    -------
    dict with keys:
        ``'l'``: np.ndarray of shape ``(31,)`` — trained coefficients.
        ``'loss_history'``: list of float — mean loss at each iteration.
    """
    rng = np.random.default_rng(seed)

    if loss_params is None:
        loss_params = {}

    if loss_type == "Y1":
        loss_fn = compute_loss_Y1
        default_kwargs: dict = {"c": 1.0}
    elif loss_type == "Y2":
        loss_fn = compute_loss_Y2
        default_kwargs = {"a": 1.0, "b": 1.0}
    else:
        raise ValueError(f"Unknown loss_type '{loss_type}'. Use 'Y1' or 'Y2'.")

    # Merge defaults with user-supplied params
    kwargs = {**default_kwargs, **loss_params, "thetas": thetas, "grid": grid}

    # Initialise coefficients
    l: np.ndarray = (
        rng.normal(0.0, 0.01, size=31)
        if l_init is None
        else l_init.copy()
    )

    loss_history: list[float] = []

    for k in range(n_iter):
        gamma_k = lr_init / np.sqrt(k + 1)
        l = esgs_step(l, prefix_sigs, loss_fn, eta, gamma_k, rng, **kwargs)

        current_loss = evaluate_objective(l, prefix_sigs, loss_fn, **kwargs)
        loss_history.append(current_loss)

        if verbose and (k + 1) % 20 == 0:
            print(f"  iter {k + 1:4d}/{n_iter}  loss = {current_loss:.6f}")

    return {"l": l, "loss_history": loss_history}
