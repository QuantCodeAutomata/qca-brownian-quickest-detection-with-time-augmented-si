"""Experiment 5: Repeated-Experiment Aggregation.

R=25 independent fBM paths share the same fixed change-point θ.  A
majority-vote aggregation rule fires when the fraction of individual
paths that have triggered exceeds alpha_group = 0.50.

The experiment compares single-path and aggregated detection across
fixed θ values [0.5, 1.0, 1.5, 2.0, 3.0].

Hyperparameters
---------------
T = 5.0; K = 100; SIGMA = 1.0; R = 3.0; H_HURST = 0.35; N_SIG = 4
M_TRAIN = 500; N_ITER = 200; ETA = 0.1; LR_INIT = 0.05
R_GROUP = 25 (paths per group); ALPHA_GROUP = 0.5; N_GROUPS = 200
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.special
from fbm import FBM

from src.baselines.stopping_rule import apply_signature_detector
from src.evaluation.metrics import compute_metrics, compute_nochange_metrics
from src.features.signature import compute_all_prefix_signatures
from src.simulation.fbm import simulate_fbm_paths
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
N_ITER = 200
ETA = 0.1
LR_INIT = 0.05

R_GROUP = 25         # paths per replication group
ALPHA_GROUP = 0.5    # fraction threshold for group alarm
N_GROUPS = 200       # evaluation groups per fixed-θ value

FIXED_THETAS = [0.5, 1.0, 1.5, 2.0, 3.0]

EXP_PRIOR = {"type": "exponential", "rate": 0.7}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _build_time_augmented(x_paths: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Return time-augmented paths of shape (M, K+1, 2)."""
    M = x_paths.shape[0]
    t_tiled = np.tile(grid, (M, 1))
    return np.stack([t_tiled, x_paths], axis=-1)


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------


def train_base_detector(seed: int = 42) -> tuple[np.ndarray, np.ndarray, dict]:
    """Train the base signature detector on standard fBM paths.

    Uses Y^1 loss with c=1, exponential prior, and default hyperparameters.

    Parameters
    ----------
    seed:
        Random seed for reproducibility.

    Returns
    -------
    (l_star, grid, prior_config)
        l_star: trained coefficient vector of shape (31,).
        grid:   time grid of shape (K+1,).
        prior_config: dict describing the prior used for training.
    """
    grid = np.linspace(0.0, T, K + 1)
    prior_config = EXP_PRIOR

    train_out = simulate_fbm_paths(
        M_TRAIN, K, T, sigma=SIGMA, r=R,
        prior_config=prior_config, H=H_HURST, seed=seed,
    )
    train_ta = _build_time_augmented(train_out["paths"], grid)
    prefix_sigs_train = compute_all_prefix_signatures(train_ta, N=N_SIG)

    result = train_signature_detector(
        prefix_sigs_train,
        train_out["thetas"],
        grid,
        loss_type="Y1",
        loss_params={"c": 1.0},
        n_iter=N_ITER,
        eta=ETA,
        lr_init=LR_INIT,
        seed=seed,
        verbose=False,
    )
    return result["l"], grid, prior_config


def simulate_group(
    theta_fixed: float,
    R_paths: int,
    K: int,
    T: float,
    H: float,
    sigma: float,
    r: float,
    seed: int,
) -> np.ndarray:
    """Generate R_paths independent fBM paths all sharing the same change-point.

    Each path follows:
        X_t = r * (t − θ_fixed)^+ + σ * B_t^H

    Parameters
    ----------
    theta_fixed:
        Shared change-point time for all paths in the group.
    R_paths:
        Number of paths to generate.
    K:
        Number of time steps.
    T:
        Time horizon.
    H:
        Hurst exponent.
    sigma:
        Diffusion coefficient.
    r:
        Post-change drift rate.
    seed:
        Random seed.

    Returns
    -------
    np.ndarray of shape (R_paths, K+1).
    """
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.0, T, K + 1)
    drift = r * np.maximum(0.0, grid - theta_fixed)

    paths = np.empty((R_paths, K + 1), dtype=float)
    for i in range(R_paths):
        # FBM library uses the global numpy random state; seed each path
        path_seed = int(rng.integers(0, 2**31))
        np.random.seed(path_seed)
        fbm_gen = FBM(n=K, hurst=H, length=T, method="daviesharte")
        paths[i] = drift + sigma * fbm_gen.fbm()

    return paths


def aggregate_stop(
    individual_taus: np.ndarray,
    alpha_group: float,
    T: float,
) -> float:
    """Return the aggregated stopping time from a group of individual taus.

    The group alarm fires when more than a fraction alpha_group of paths
    have individually triggered.  The aggregated time equals the order
    statistic at position floor(alpha_group * R):

        τ_group = sorted(individual_taus)[ floor(alpha_group * R) ]

    If the index is out of range, T is returned.

    Parameters
    ----------
    individual_taus:
        Stopping times from R individual paths, shape (R,).
    alpha_group:
        Fraction threshold (e.g. 0.5 for majority vote).
    T:
        Time horizon — returned when the alarm index is beyond the array.

    Returns
    -------
    float — aggregated group stopping time.
    """
    R_val = len(individual_taus)
    k_idx = int(np.floor(alpha_group * R_val))
    if k_idx >= R_val:
        return T
    sorted_taus = np.sort(individual_taus)
    return float(sorted_taus[k_idx])


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------


def run_exp5() -> None:
    """Run the repeated-aggregation experiment and save results."""
    os.makedirs("results", exist_ok=True)

    # --- Train or load base detector ---
    cache_path = "results/exp5_l_star.npy"
    grid = np.linspace(0.0, T, K + 1)

    if os.path.exists(cache_path):
        print("Loading cached base detector …")
        l_star = np.load(cache_path)
        prior_config = EXP_PRIOR
    else:
        print("Training base detector …")
        l_star, grid, prior_config = train_base_detector(seed=42)
        np.save(cache_path, l_star)
        print(f"  Saved → {cache_path}")

    # --- Evaluation loop ---
    all_results = []

    for theta_fixed in FIXED_THETAS:
        print(f"\nθ_fixed = {theta_fixed:.1f}")
        group_taus_individual = []   # all individual stopping times (flat)
        group_taus_aggregated = []   # one aggregated time per group

        for g in range(N_GROUPS):
            seed_g = int(theta_fixed * 1000) + g
            paths = simulate_group(
                theta_fixed, R_GROUP, K, T, H_HURST, SIGMA, R, seed_g,
            )

            # Time-augmented 2D paths and prefix signatures
            paths_ta = _build_time_augmented(paths, grid)
            prefix_sigs = compute_all_prefix_signatures(paths_ta, N=N_SIG)

            # Individual stopping times
            ind_taus = apply_signature_detector(prefix_sigs, l_star, grid)
            group_taus_individual.extend(ind_taus.tolist())

            # Aggregated stopping time for this group
            tau_agg = aggregate_stop(ind_taus, ALPHA_GROUP, T)
            group_taus_aggregated.append(tau_agg)

        ind_taus_arr = np.array(group_taus_individual)
        agg_taus_arr = np.array(group_taus_aggregated)

        # Thetas arrays for metrics (same fixed value)
        thetas_ind = np.full(len(ind_taus_arr), theta_fixed)
        thetas_agg = np.full(N_GROUPS, theta_fixed)

        # Compute metrics
        m_ind = compute_metrics(ind_taus_arr, thetas_ind, T)
        m_agg = compute_metrics(agg_taus_arr, thetas_agg, T)

        row = {
            "theta_fixed": theta_fixed,
            "single_delay": m_ind["E_delay"],
            "single_pfa": m_ind["P_fa"],
            "single_E_tau": m_ind["E_tau"],
            "agg_delay": m_agg["E_delay"],
            "agg_pfa": m_agg["P_fa"],
            "agg_E_tau": m_agg["E_tau"],
        }
        all_results.append(row)

        print(
            f"  Single — delay={m_ind['E_delay']:.3f}  PFA={m_ind['P_fa']:.3f}"
        )
        print(
            f"  Aggreg — delay={m_agg['E_delay']:.3f}  PFA={m_agg['P_fa']:.3f}"
        )

    # --- Save JSON ---
    json_path = "results/exp5_aggregation.json"
    with open(json_path, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nSaved → {json_path}")

    # --- Plot ---
    thetas_plot = [row["theta_fixed"] for row in all_results]
    single_delays = [row["single_delay"] for row in all_results]
    agg_delays = [row["agg_delay"] for row in all_results]
    single_pfas = [row["single_pfa"] for row in all_results]
    agg_pfas = [row["agg_pfa"] for row in all_results]

    x = np.arange(len(thetas_plot))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.bar(x - width / 2, single_delays, width, label="Single path", alpha=0.8)
    ax1.bar(x + width / 2, agg_delays, width, label=f"Aggregated (α={ALPHA_GROUP})", alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"θ={v}" for v in thetas_plot])
    ax1.set_ylabel("E[delay]")
    ax1.set_title("Expected Delay: single vs aggregated")
    ax1.legend()
    ax1.grid(True, axis="y", alpha=0.4)

    ax2.bar(x - width / 2, single_pfas, width, label="Single path", alpha=0.8)
    ax2.bar(x + width / 2, agg_pfas, width, label=f"Aggregated (α={ALPHA_GROUP})", alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"θ={v}" for v in thetas_plot])
    ax2.set_ylabel("P(τ < θ)")
    ax2.set_title("False Alarm Rate: single vs aggregated")
    ax2.legend()
    ax2.grid(True, axis="y", alpha=0.4)

    plt.tight_layout()
    fig_path = "results/exp5_comparison.png"
    plt.savefig(fig_path, dpi=120)
    plt.close(fig)
    print(f"Saved plot → {fig_path}")


if __name__ == "__main__":
    run_exp5()
