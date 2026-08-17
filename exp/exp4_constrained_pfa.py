"""Experiment 4: Constrained Calibration via Binary Search over Y^1 Parameter c.

Binary search over the delay-weight c in the Y^1 loss to hit target
probability-of-false-alarm (PFA) levels.  Evaluated for two priors:
  - Exponential(rate=0.7)
  - Weibull(shape=2, scale=1/(0.7·Γ(1.5)))

Target PFA levels: 0.01, 0.05, 0.10, 0.15

Hyperparameters
---------------
T = 5.0; K = 100; SIGMA = 1.0; R = 3.0; H_HURST = 0.35; N_SIG = 4
M_TRAIN = 500; M_CALIB = 500; M_EVAL = 1000; N_ITER = 200; ETA = 0.1; LR_INIT = 0.05
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.special

from src.baselines.stopping_rule import apply_signature_detector
from src.evaluation.metrics import compute_metrics, compute_nochange_metrics
from src.features.signature import compute_all_prefix_signatures
from src.simulation.fbm import simulate_fbm_paths, simulate_nochange_fbm
from src.training.esgs import train_signature_detector

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

T = 5.0
K = 100
DT = T / K
SIGMA = 1.0
R = 3.0
H_HURST = 0.35
N_SIG = 4

M_TRAIN = 500
M_CALIB = 500
M_EVAL = 1000
N_ITER = 200
ETA = 0.1
LR_INIT = 0.05

EXP_PRIOR = {"type": "exponential", "rate": 0.7}
WEIBULL_PRIOR = {
    "type": "weibull",
    "shape": 2.0,
    "scale": 1.0 / (0.7 * scipy.special.gamma(1.5)),
}

TARGET_ALPHAS = [0.01, 0.05, 0.10, 0.15]


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _build_time_augmented(x_paths: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Augment 1-D paths with time to produce shape (M, K+1, 2)."""
    M = x_paths.shape[0]
    t_tiled = np.tile(grid, (M, 1))
    return np.stack([t_tiled, x_paths], axis=-1)


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------


def train_and_eval_pfa(
    prior_config: dict,
    c_val: float,
    prefix_sigs_train: np.ndarray,
    thetas_train: np.ndarray,
    grid: np.ndarray,
    prefix_sigs_calib: np.ndarray,
    thetas_calib: np.ndarray,
) -> float:
    """Train detector with Y^1 loss at delay-weight c_val; return PFA on calib set.

    Parameters
    ----------
    prior_config:
        Prior configuration dict (unused during training itself but kept for
        signature consistency with the binary-search API).
    c_val:
        Delay-penalty weight in the Y^1 loss.
    prefix_sigs_train / thetas_train:
        Training prefix signatures and change-point times.
    grid:
        Time grid, shape (K+1,).
    prefix_sigs_calib / thetas_calib:
        Calibration prefix signatures and change-point times.

    Returns
    -------
    float — empirical PFA P̂(τ < θ) on the calibration set.
    """
    result = train_signature_detector(
        prefix_sigs_train,
        thetas_train,
        grid,
        loss_type="Y1",
        loss_params={"c": c_val},
        n_iter=N_ITER,
        eta=ETA,
        lr_init=LR_INIT,
        seed=42,
        verbose=False,
    )
    l = result["l"]
    tau_calib = apply_signature_detector(prefix_sigs_calib, l, grid)
    return float(np.mean(tau_calib < thetas_calib))


def calibrate_c_for_target_pfa(
    prior_config: dict,
    alpha_target: float,
    prefix_sigs_train: np.ndarray,
    thetas_train: np.ndarray,
    prefix_sigs_calib: np.ndarray,
    thetas_calib: np.ndarray,
    grid: np.ndarray,
    c_low: float = 0.01,
    c_high: float = 10.0,
    n_iter: int = 8,
    tol: float = 0.01,
) -> tuple[float, float]:
    """Binary search over c to achieve target PFA on the calibration set.

    Higher c → more aggressive stopping → higher PFA.  The search narrows
    [c_low, c_high] until the achieved PFA is within *tol* of alpha_target
    or n_iter bisections have been performed.

    NOTE: prefix_sigs_train is reused across all c evaluations (common
    random numbers), so results are comparable without simulation variance.

    Parameters
    ----------
    prior_config:
        Prior configuration dict.
    alpha_target:
        Target PFA level.
    prefix_sigs_train / thetas_train:
        Training data (fixed across all c candidates).
    prefix_sigs_calib / thetas_calib:
        Calibration data.
    grid:
        Time grid.
    c_low, c_high:
        Initial bracket for the binary search.
    n_iter:
        Maximum number of bisection steps.
    tol:
        Early-stopping tolerance on |achieved_pfa - alpha_target|.

    Returns
    -------
    (c_star, achieved_pfa): best c value and corresponding PFA.
    """
    achieved_pfa = None
    for _ in range(n_iter):
        c_mid = (c_low + c_high) / 2.0
        achieved_pfa = train_and_eval_pfa(
            prior_config,
            c_mid,
            prefix_sigs_train,
            thetas_train,
            grid,
            prefix_sigs_calib,
            thetas_calib,
        )
        if abs(achieved_pfa - alpha_target) < tol:
            return c_mid, achieved_pfa
        if achieved_pfa < alpha_target:
            # PFA too low → need higher c (more aggressive)
            c_low = c_mid
        else:
            # PFA too high → need lower c (less aggressive)
            c_high = c_mid

    c_star = (c_low + c_high) / 2.0
    achieved_pfa = train_and_eval_pfa(
        prior_config,
        c_star,
        prefix_sigs_train,
        thetas_train,
        grid,
        prefix_sigs_calib,
        thetas_calib,
    )
    return c_star, achieved_pfa


def run_exp4_prior(
    prior_config: dict,
    prior_name: str,
    prefix_sigs_train: np.ndarray,
    thetas_train: np.ndarray,
    grid: np.ndarray,
    prefix_sigs_calib: np.ndarray,
    thetas_calib: np.ndarray,
    prefix_sigs_eval: np.ndarray,
    thetas_eval: np.ndarray,
    prefix_sigs_nochange: np.ndarray,
) -> pd.DataFrame:
    """Run constrained-PFA calibration for one prior across all target alphas.

    For each target PFA α ∈ TARGET_ALPHAS:
      1. Binary-search for c* that achieves α on the calibration set.
      2. Retrain the detector with the found c* on training data.
      3. Evaluate on eval set (PFA, delay, E[τ]) and no-change paths (P_fa_inf, E_tau_inf).

    Parameters
    ----------
    prior_config:
        Prior configuration dict.
    prior_name:
        Human-readable label, e.g. "exponential".
    prefix_sigs_train / thetas_train:
        Training data.
    grid:
        Time grid, shape (K+1,).
    prefix_sigs_calib / thetas_calib:
        Calibration data.
    prefix_sigs_eval / thetas_eval:
        Held-out evaluation data.
    prefix_sigs_nochange:
        No-change evaluation prefix signatures.

    Returns
    -------
    pd.DataFrame with columns:
        alpha_target, c_star, achieved_pfa, delay, E_tau, P_fa_inf, E_tau_inf.
    """
    rows = []
    for alpha in TARGET_ALPHAS:
        print(f"  [{prior_name}] Calibrating c for α={alpha:.2f} …", flush=True)
        c_star, achieved_pfa = calibrate_c_for_target_pfa(
            prior_config,
            alpha,
            prefix_sigs_train,
            thetas_train,
            prefix_sigs_calib,
            thetas_calib,
            grid,
        )

        # Retrain with found c* on training data
        result = train_signature_detector(
            prefix_sigs_train,
            thetas_train,
            grid,
            loss_type="Y1",
            loss_params={"c": c_star},
            n_iter=N_ITER,
            eta=ETA,
            lr_init=LR_INIT,
            seed=42,
            verbose=False,
        )
        l_star = result["l"]

        # Evaluate on eval set
        tau_eval = apply_signature_detector(prefix_sigs_eval, l_star, grid)
        metrics_eval = compute_metrics(tau_eval, thetas_eval, T)

        # Evaluate on no-change paths
        tau_nc = apply_signature_detector(prefix_sigs_nochange, l_star, grid)
        metrics_nc = compute_nochange_metrics(tau_nc, T)

        rows.append(
            {
                "alpha_target": alpha,
                "c_star": c_star,
                "achieved_pfa": achieved_pfa,
                "delay": metrics_eval["E_delay"],
                "E_tau": metrics_eval["E_tau"],
                "P_fa_inf": metrics_nc["P_fa_inf"],
                "E_tau_inf": metrics_nc["E_tau_inf"],
            }
        )
        print(
            f"    c*={c_star:.4f}  achieved_pfa={achieved_pfa:.3f}  "
            f"delay={metrics_eval['E_delay']:.3f}  P_fa_inf={metrics_nc['P_fa_inf']:.3f}"
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------


def run_exp4() -> None:
    """Run the full constrained-PFA experiment for both priors."""
    os.makedirs("results", exist_ok=True)
    grid = np.linspace(0.0, T, K + 1)

    priors = [
        (EXP_PRIOR, "exponential"),
        (WEIBULL_PRIOR, "weibull"),
    ]

    all_results: dict[str, list] = {}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax_idx, (prior_config, prior_name) in enumerate(priors):
        print(f"\n=== Prior: {prior_name} ===")

        # --- Training data ---
        print("  Simulating training paths …")
        train_out = simulate_fbm_paths(
            M_TRAIN, K, T, sigma=SIGMA, r=R,
            prior_config=prior_config, H=H_HURST, seed=1,
        )
        train_ta = _build_time_augmented(train_out["paths"], grid)
        prefix_sigs_train = compute_all_prefix_signatures(train_ta, N=N_SIG)
        thetas_train = train_out["thetas"]

        # --- Calibration data ---
        print("  Simulating calibration paths …")
        calib_out = simulate_fbm_paths(
            M_CALIB, K, T, sigma=SIGMA, r=R,
            prior_config=prior_config, H=H_HURST, seed=2,
        )
        calib_ta = _build_time_augmented(calib_out["paths"], grid)
        prefix_sigs_calib = compute_all_prefix_signatures(calib_ta, N=N_SIG)
        thetas_calib = calib_out["thetas"]

        # --- Evaluation data ---
        print("  Simulating evaluation paths …")
        eval_out = simulate_fbm_paths(
            M_EVAL, K, T, sigma=SIGMA, r=R,
            prior_config=prior_config, H=H_HURST, seed=3,
        )
        eval_ta = _build_time_augmented(eval_out["paths"], grid)
        prefix_sigs_eval = compute_all_prefix_signatures(eval_ta, N=N_SIG)
        thetas_eval = eval_out["thetas"]

        # --- No-change evaluation data ---
        print("  Simulating no-change paths …")
        nc_out = simulate_nochange_fbm(M_EVAL, K, T, sigma=SIGMA, H=H_HURST, seed=4)
        nc_ta = _build_time_augmented(nc_out["paths"], grid)
        prefix_sigs_nochange = compute_all_prefix_signatures(nc_ta, N=N_SIG)

        # --- Run calibration per alpha ---
        df = run_exp4_prior(
            prior_config, prior_name,
            prefix_sigs_train, thetas_train, grid,
            prefix_sigs_calib, thetas_calib,
            prefix_sigs_eval, thetas_eval,
            prefix_sigs_nochange,
        )

        # --- Save JSON ---
        out_path = f"results/exp4_{prior_name}.json"
        all_results[prior_name] = df.to_dict(orient="records")
        with open(out_path, "w") as fh:
            json.dump(all_results[prior_name], fh, indent=2)
        print(f"  Saved → {out_path}")
        print(df.to_string(index=False))

        # --- Plot: target vs achieved PFA ---
        ax = axes[ax_idx]
        ax.plot(
            df["alpha_target"], df["alpha_target"],
            "k--", label="target", linewidth=1.5,
        )
        ax.plot(
            df["alpha_target"], df["achieved_pfa"],
            "o-", label="calib achieved", linewidth=2,
        )
        ax.plot(
            df["alpha_target"], df["P_fa_inf"],
            "s--", label="P_fa_inf (eval)", linewidth=1.5,
        )
        ax.set_xlabel("Target PFA α")
        ax.set_ylabel("Achieved PFA")
        ax.set_title(f"Constrained PFA — {prior_name} prior")
        ax.legend()
        ax.grid(True, alpha=0.4)

    plt.tight_layout()
    fig_path = "results/exp4_calibration.png"
    plt.savefig(fig_path, dpi=120)
    plt.close(fig)
    print(f"\nSaved plot → {fig_path}")

    # Combined JSON
    combined_path = "results/exp4_combined.json"
    with open(combined_path, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"Saved combined → {combined_path}")


if __name__ == "__main__":
    run_exp4()
