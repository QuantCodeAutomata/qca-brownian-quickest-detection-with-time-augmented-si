"""Evaluation metrics for quickest-change-detection stopping rules.

All metric functions operate on actual stopping *times* (not grid indices)
and return point estimates together with Monte-Carlo standard errors.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Main metric set — change-point paths
# ---------------------------------------------------------------------------

def compute_metrics(
    tau_times: np.ndarray,
    thetas: np.ndarray,
    T: float,
    prefix_sigs: np.ndarray | None = None,
    l: np.ndarray | None = None,
    c: float = 1.0,
    a: float = 1.0,
    b: float = 1.0,
) -> dict:
    """Compute key performance metrics for a stopping rule.

    Parameters
    ----------
    tau_times:
        Stopping times in [0, T], shape ``(M,)``.
    thetas:
        Change-point times, shape ``(M,)``.
    T:
        Time horizon (used only for documentation; not clipped here).
    prefix_sigs:
        Optional prefix signatures ``(M, K+1, 31)`` — reserved for
        future use (e.g. recomputing tau from l).
    l:
        Optional coefficient vector ``(31,)`` — reserved for future use.
    c:
        Delay weight in Y^1.  Default 1.0.
    a:
        Early-alarm weight in Y^2.  Default 1.0.
    b:
        Late-alarm weight in Y^2.  Default 1.0.

    Returns
    -------
    dict with keys:
        ``'E_Y1'``, ``'std_E_Y1'``        — mean / std-err of Y^1 loss.
        ``'E_Y2'``, ``'std_E_Y2'``        — mean / std-err of Y^2 loss.
        ``'E_delay'``, ``'std_E_delay'``  — mean / std-err of (tau-theta)^+.
        ``'P_fa'``, ``'std_P_fa'``        — P(tau < theta) + std-err.
        ``'E_tau'``                        — mean stopping time.
        ``'n_paths'``                      — number of paths M.
    """
    M = len(tau_times)
    n = float(M)

    diff = tau_times - thetas                          # tau - theta
    delay = np.maximum(0.0, diff)                      # (tau-theta)^+
    early = np.maximum(0.0, -diff)                     # (tau-theta)^-

    fa_indicator = (tau_times < thetas).astype(float)  # 1_{tau < theta}

    y1 = fa_indicator + c * delay
    y2 = a * early + b * delay

    def _se(arr: np.ndarray) -> float:
        return float(arr.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0

    return {
        "E_Y1": float(y1.mean()),
        "std_E_Y1": _se(y1),
        "E_Y2": float(y2.mean()),
        "std_E_Y2": _se(y2),
        "E_delay": float(delay.mean()),
        "std_E_delay": _se(delay),
        "P_fa": float(fa_indicator.mean()),
        "std_P_fa": _se(fa_indicator),
        "E_tau": float(tau_times.mean()),
        "n_paths": M,
    }


# ---------------------------------------------------------------------------
# No-change metrics (null measure P_infty)
# ---------------------------------------------------------------------------

def compute_nochange_metrics(
    tau_times: np.ndarray,
    T: float,
) -> dict:
    """Compute false-alarm metrics under the no-change measure P_infty.

    Parameters
    ----------
    tau_times:
        Stopping times on paths where no change ever occurs, shape ``(M,)``.
    T:
        Time horizon.

    Returns
    -------
    dict with keys:
        ``'P_fa_inf'``, ``'std_P_fa_inf'``       — P_∞(tau < T) + std-err.
        ``'E_tau_inf'``, ``'std_E_tau_inf'``      — E_∞[tau ∧ T] + std-err.
    """
    M = len(tau_times)
    n = float(M)

    def _se(arr: np.ndarray) -> float:
        return float(arr.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0

    fa_inf = (tau_times < T).astype(float)
    capped = np.minimum(tau_times, T)

    return {
        "P_fa_inf": float(fa_inf.mean()),
        "std_P_fa_inf": _se(fa_inf),
        "E_tau_inf": float(capped.mean()),
        "std_E_tau_inf": _se(capped),
    }


# ---------------------------------------------------------------------------
# Pretty-printing
# ---------------------------------------------------------------------------

def format_metrics_table(results: dict) -> str:
    """Format a metrics dict as a Markdown table.

    Parameters
    ----------
    results:
        Dict returned by :func:`compute_metrics` or
        :func:`compute_nochange_metrics`.

    Returns
    -------
    str — multi-line Markdown table.
    """
    rows = []
    for key, val in results.items():
        if isinstance(val, float):
            rows.append((key, f"{val:.6f}"))
        else:
            rows.append((key, str(val)))

    col_w0 = max(len(r[0]) for r in rows)
    col_w1 = max(len(r[1]) for r in rows)

    sep = f"| {'-' * col_w0} | {'-' * col_w1} |"
    header = f"| {'Metric':<{col_w0}} | {'Value':<{col_w1}} |"
    lines = [header, sep]
    for name, val in rows:
        lines.append(f"| {name:<{col_w0}} | {val:<{col_w1}} |")

    return "\n".join(lines)
