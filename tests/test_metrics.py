"""Tests for src.evaluation.metrics — compute_metrics, compute_nochange_metrics."""

import numpy as np
import pytest

from src.evaluation.metrics import (
    compute_metrics,
    compute_nochange_metrics,
    format_metrics_table,
)

_T = 5.0


# ---------------------------------------------------------------------------
# Key set test
# ---------------------------------------------------------------------------


def test_metrics_output_keys():
    """compute_metrics returns all expected keys."""
    tau_times = np.array([1.0, 2.0, 3.0])
    thetas = np.array([2.0, 2.0, 2.0])
    result = compute_metrics(tau_times, thetas, _T)

    expected_keys = {"E_Y1", "E_Y2", "E_delay", "P_fa", "E_tau", "n_paths"}
    for key in expected_keys:
        assert key in result, f"Missing key '{key}' in compute_metrics output"


# ---------------------------------------------------------------------------
# P_fa formula test
# ---------------------------------------------------------------------------


def test_pfa_formula():
    """If tau=[0.1, 0.1] and thetas=[1.0, 1.0], P_fa = 1.0 (all early)."""
    tau_times = np.array([0.1, 0.1])
    thetas = np.array([1.0, 1.0])
    result = compute_metrics(tau_times, thetas, _T)
    assert result["P_fa"] == 1.0, f"Expected P_fa=1.0, got {result['P_fa']}"


# ---------------------------------------------------------------------------
# Delay formula test
# ---------------------------------------------------------------------------


def test_delay_formula():
    """E_delay = mean((tau - theta)^+).

    tau=[2.0, 3.0], thetas=[1.0, 1.0] → delays=[1.0, 2.0] → mean=1.5.
    """
    tau_times = np.array([2.0, 3.0])
    thetas = np.array([1.0, 1.0])
    result = compute_metrics(tau_times, thetas, _T)
    assert np.isclose(result["E_delay"], 1.5), (
        f"Expected E_delay=1.5, got {result['E_delay']}"
    )


# ---------------------------------------------------------------------------
# No-change metrics test
# ---------------------------------------------------------------------------


def test_nochange_metrics():
    """If all taus equal T, P_fa_inf = 0.0 (no alarms raised before T)."""
    tau_times = np.array([_T, _T])
    result = compute_nochange_metrics(tau_times, _T)
    assert result["P_fa_inf"] == 0.0, (
        f"Expected P_fa_inf=0.0, got {result['P_fa_inf']}"
    )
    assert "E_tau_inf" in result


# ---------------------------------------------------------------------------
# theta > T handling
# ---------------------------------------------------------------------------


def test_metrics_with_theta_gt_T():
    """When tau >= theta, no false alarm; handles theta > T without error."""
    # tau > theta: late alarm, no false alarm
    tau_times = np.array([4.0, 4.5])
    thetas = np.array([3.0, 3.5])  # theta < T = 5.0
    result = compute_metrics(tau_times, thetas, _T)
    assert result["P_fa"] == 0.0, (
        f"tau >= theta should give P_fa=0, got {result['P_fa']}"
    )

    # theta > T: change point beyond observation window — no error expected
    tau_times_nc = np.array([_T, _T])
    thetas_gt_T = np.array([7.0, 8.0])  # theta > T
    result_nc = compute_metrics(tau_times_nc, thetas_gt_T, _T)
    assert isinstance(result_nc["P_fa"], float)  # just verify no crash


# ---------------------------------------------------------------------------
# format_metrics_table test
# ---------------------------------------------------------------------------


def test_format_metrics_table():
    """format_metrics_table returns a non-empty string."""
    tau_times = np.array([1.0, 2.0, 3.0])
    thetas = np.array([2.0, 2.0, 2.0])
    result = compute_metrics(tau_times, thetas, _T)
    table = format_metrics_table(result)
    assert isinstance(table, str)
    assert len(table) > 0, "format_metrics_table returned empty string"
    assert "P_fa" in table
