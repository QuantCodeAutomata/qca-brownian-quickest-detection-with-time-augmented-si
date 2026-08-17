"""Plotting utilities for quickest-change-detection experiments.

All functions optionally save the figure to ``save_path`` (PNG/PDF) and
always call ``plt.close()`` afterwards to avoid figure accumulation.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _maybe_save_and_close(fig: plt.Figure, save_path: str | None) -> None:
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Individual plot functions
# ---------------------------------------------------------------------------

def plot_tau_vs_theta(
    tau_times: np.ndarray,
    thetas: np.ndarray,
    method_name: str,
    save_path: str | None = None,
    ax: "plt.Axes | None" = None,
) -> None:
    """Scatter plot of stopping times tau against change-point times theta.

    The diagonal y=x is shown as a reference; points above it correspond
    to early alarms (false alarms) and points below to delayed detection.

    Parameters
    ----------
    tau_times:
        Stopping times, shape ``(M,)``.
    thetas:
        Change-point times, shape ``(M,)``.
    method_name:
        Label used in the plot title.
    save_path:
        If given, save figure to this path.
    ax:
        Optional existing Axes to draw into; if None, a new figure is created.
    """
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.get_figure()

    ax.scatter(thetas, tau_times, alpha=0.4, s=8, label="paths")

    lim = (min(thetas.min(), tau_times.min()), max(thetas.max(), tau_times.max()))
    ax.plot(lim, lim, "r--", linewidth=1.0, label="tau = theta")

    ax.set_xlabel("theta (change-point time)")
    ax.set_ylabel("tau (stopping time)")
    ax.set_title(f"tau vs theta — {method_name}")
    ax.legend(fontsize=9)

    if own_fig:
        fig.tight_layout()
        _maybe_save_and_close(fig, save_path)


def plot_tau_minus_theta_hist(
    tau_times: np.ndarray,
    thetas: np.ndarray,
    method_name: str,
    save_path: str | None = None,
    ax: "plt.Axes | None" = None,
) -> None:
    """Histogram of tau - theta (signed detection delay).

    Negative values indicate false alarms; positive values indicate delays.

    Parameters
    ----------
    tau_times:
        Stopping times, shape ``(M,)``.
    thetas:
        Change-point times, shape ``(M,)``.
    method_name:
        Label used in the plot title.
    save_path:
        If given, save figure to this path.
    ax:
        Optional existing Axes to draw into; if None, a new figure is created.
    """
    diffs = tau_times - thetas

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(6, 4))
    else:
        fig = ax.get_figure()

    ax.hist(diffs, bins=50, density=True, alpha=0.75, color="steelblue",
            edgecolor="white", linewidth=0.4)
    ax.axvline(0.0, color="red", linestyle="--", linewidth=1.2, label="tau = theta")
    ax.axvline(float(diffs.mean()), color="orange", linestyle="--",
               linewidth=1.2, label=f"mean = {diffs.mean():.3f}")

    ax.set_xlabel("tau - theta")
    ax.set_ylabel("density")
    ax.set_title(f"Signed delay distribution — {method_name}")
    ax.legend(fontsize=9)

    if own_fig:
        fig.tight_layout()
        _maybe_save_and_close(fig, save_path)


def plot_tau_density_vs_prior(
    tau_times: np.ndarray,
    prior_config: dict,
    T: float,
    method_name: str,
    save_path: str | None = None,
    ax: "plt.Axes | None" = None,
) -> None:
    """Overlay the empirical density of tau with the prior density of theta.

    Parameters
    ----------
    tau_times:
        Stopping times, shape ``(M,)``.
    prior_config:
        Dict describing the prior; see ``src/simulation/fbm.py:draw_theta``.
        Supported keys: ``type`` (``'exponential'`` or ``'weibull'``),
        ``rate`` (for exponential), ``shape`` / ``scale`` (for weibull).
    T:
        Time horizon (used for the x-axis range).
    method_name:
        Label used in the plot title.
    save_path:
        If given, save figure to this path.
    ax:
        Optional existing Axes to draw into; if None, a new figure is created.
    """
    from scipy import stats

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = ax.get_figure()

    # Empirical density of tau
    ax.hist(tau_times, bins=50, density=True, alpha=0.55, color="steelblue",
            edgecolor="white", linewidth=0.4, label="tau density")

    # Prior density of theta
    x = np.linspace(0.0, T, 500)
    prior_type = prior_config.get("type", "")
    if prior_type == "exponential":
        rate = float(prior_config["rate"])
        pdf = stats.expon(scale=1.0 / rate).pdf(x)
        prior_label = f"Exp(rate={rate})"
    elif prior_type == "weibull":
        shape = float(prior_config["shape"])
        scale = float(prior_config["scale"])
        pdf = stats.weibull_min(c=shape, scale=scale).pdf(x)
        prior_label = f"Weibull(k={shape}, s={scale})"
    else:
        pdf = np.zeros_like(x)
        prior_label = "unknown prior"

    ax.plot(x, pdf, "r-", linewidth=1.8, label=f"theta prior: {prior_label}")
    ax.set_xlim(0.0, T)
    ax.set_xlabel("time")
    ax.set_ylabel("density")
    ax.set_title(f"tau vs theta prior — {method_name}")
    ax.legend(fontsize=9)

    if own_fig:
        fig.tight_layout()
        _maybe_save_and_close(fig, save_path)


def plot_sensitivity_curves(
    param_values: np.ndarray | list,
    metrics_list: list[dict],
    param_name: str,
    metric_names: list[str],
    title: str,
    save_path: str | None = None,
) -> None:
    """Plot metric values as a function of a varying parameter.

    Parameters
    ----------
    param_values:
        Sequence of parameter values (x-axis), length P.
    metrics_list:
        List of metric dicts (length P), one per parameter value.
        Each dict must contain all keys in ``metric_names``.
    param_name:
        Name of the varied parameter (x-axis label).
    metric_names:
        Keys in each metrics dict to plot (one curve per key).
    title:
        Figure title.
    save_path:
        If given, save figure to this path.
    """
    param_values = np.asarray(param_values)

    fig, ax = plt.subplots(figsize=(7, 4))

    for name in metric_names:
        vals = np.array([m[name] for m in metrics_list])
        # Check for std-error counterpart
        se_key = f"std_{name}"
        if all(se_key in m for m in metrics_list):
            ses = np.array([m[se_key] for m in metrics_list])
            ax.errorbar(param_values, vals, yerr=ses, marker="o",
                        markersize=4, linewidth=1.4, capsize=3, label=name)
        else:
            ax.plot(param_values, vals, marker="o", markersize=4,
                    linewidth=1.4, label=name)

    ax.set_xlabel(param_name)
    ax.set_ylabel("metric value")
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.xaxis.set_minor_locator(mticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())
    fig.tight_layout()

    _maybe_save_and_close(fig, save_path)
