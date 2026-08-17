"""
Experiment 2: Fractional Brownian Quickest Detection vs Page-Hinkley.

Two independent sub-runs, one for each change-time prior:
  - Exponential(rate=0.7)
  - Weibull(shape=2, scale=1/(0.7·Γ(1.5)))

For each sub-run:
  1. Train Sig-Y1 and Sig-Y2 detectors on fBM paths with the given prior.
  2. Calibrate Page-Hinkley threshold to match Sig-Y1's empirical
     P(τ < θ) measured on the calibration change-point paths.
  3. Evaluate all three detectors on held-out evaluation paths.
  4. Report change-point and no-change metrics; save JSON + plots.

Hyperparameters
---------------
T        = 5.0           horizon
K        = 100           grid steps
DT       = T/K = 0.05   step size
H_HURST  = 0.35          Hurst exponent for fBM
SIGMA    = 1.0           diffusion coefficient
R        = 3.0           post-change drift magnitude
N_SIG    = 4             signature truncation level
M_TRAIN  = 500           training paths
M_CALIB  = 500           calibration paths (change-point + no-change)
M_EVAL   = 1000          evaluation paths
N_ITER   = 200           esGS iterations
ETA      = 0.1           smoothing
LR_INIT  = 0.05          initial learning rate
EXP_PRIOR  : Exponential, rate=0.7
WEIBULL_PRIOR: Weibull, shape=2, scale=1/(0.7·Γ(1.5))
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

try:
    from src.simulation.fbm import simulate_fbm_paths, simulate_nochange_fbm
    from src.features.signature import compute_all_prefix_signatures
    from src.training.esgs import train_signature_detector, compute_stopping_indices
    from src.evaluation.metrics import compute_metrics, compute_nochange_metrics, format_metrics_table
    from src.evaluation.plots import (
        plot_tau_vs_theta,
        plot_tau_minus_theta_hist,
        plot_tau_density_vs_prior,
    )
    from src.baselines.page_hinkley import page_hinkley_stop_batch, calibrate_ph_threshold
    from src.baselines.stopping_rule import apply_signature_detector
except ImportError as exc:
    print(f"\n[exp2_fbm_compare] ImportError: {exc}")
    print(
        "Could not import one or more src modules. "
        "Ensure the project root is on PYTHONPATH and that the following "
        "modules are implemented:\n"
        "  src/simulation/fbm.py         – simulate_fbm_paths, simulate_nochange_fbm\n"
        "  src/features/signature.py     – compute_all_prefix_signatures\n"
        "  src/training/esgs.py          – train_signature_detector, compute_stopping_indices\n"
        "  src/evaluation/metrics.py     – compute_metrics, compute_nochange_metrics, format_metrics_table\n"
        "  src/evaluation/plots.py       – plot_tau_vs_theta, plot_tau_minus_theta_hist,\n"
        "                                  plot_tau_density_vs_prior\n"
        "  src/baselines/page_hinkley.py – page_hinkley_stop_batch, calibrate_ph_threshold\n"
        "  src/baselines/stopping_rule.py – apply_signature_detector\n"
    )
    sys.exit(1)

import json
import numpy as np
import scipy.special
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
T = 5.0
K = 100
DT = T / K
H_HURST = 0.35
SIGMA = 1.0
R = 3.0
N_SIG = 4
M_TRAIN = 500
M_CALIB = 500
M_EVAL = 1000
N_ITER = 200
ETA = 0.1
LR_INIT = 0.05

EXP_PRIOR = {'type': 'exponential', 'rate': 0.7}
WEIBULL_PRIOR = {
    'type': 'weibull',
    'shape': 2.0,
    'scale': 1.0 / (0.7 * scipy.special.gamma(1.5)),
}

SEED_TRAIN = 42
SEED_CALIB = 123
SEED_EVAL = 456

RESULTS_DIR = Path(__file__).parent.parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_json_serializable(obj):
    """Recursively convert numpy scalars/arrays to plain Python types."""
    if isinstance(obj, dict):
        return {k: _to_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_json_serializable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def _build_time_augmented(x_paths, T, K):
    """Return time-augmented paths of shape (M, K+1, 2).

    Column 0: uniform time grid [0, T].
    Column 1: path values x_paths (shape (M, K+1)).
    """
    M = x_paths.shape[0]
    t_grid = np.linspace(0, T, K + 1)           # (K+1,)
    t_tiled = np.tile(t_grid, (M, 1))            # (M, K+1)
    return np.stack([t_tiled, x_paths], axis=-1) # (M, K+1, 2)


# ---------------------------------------------------------------------------
# Sub-experiment
# ---------------------------------------------------------------------------

def run_exp2_prior(prior_config, prior_name, seed_offset=0):
    """Run one full sub-experiment for a given change-time prior.

    Parameters
    ----------
    prior_config : dict
        Prior configuration passed to simulate_fbm_paths, e.g.
        ``{'type': 'exponential', 'rate': 0.7}``.
    prior_name : str
        Human-readable name used in titles and file names.
    seed_offset : int
        Added to all base seeds so that the two priors use non-overlapping
        random states.
    """
    safe_name = prior_name.lower().replace(' ', '_')
    seed_train = SEED_TRAIN + seed_offset
    seed_calib = SEED_CALIB + seed_offset
    seed_eval = SEED_EVAL + seed_offset

    print(f"\n{'=' * 60}")
    print(f"Experiment 2 – Prior: {prior_name}")
    print('=' * 60)

    # ------------------------------------------------------------------
    # 1a. Training paths
    # ------------------------------------------------------------------
    print("\n[1/5] Simulating training paths ...")
    train_sim = simulate_fbm_paths(M_TRAIN, K, T, SIGMA, R, prior_config, H=H_HURST, seed=seed_train)
    train_paths = train_sim['paths']
    train_theta = train_sim['thetas']
    grid = train_sim['grid']
    train_ta = _build_time_augmented(train_paths, T, K)

    print("      Computing training prefix signatures ...")
    train_sigs = compute_all_prefix_signatures(train_ta, N=N_SIG)

    # ------------------------------------------------------------------
    # 1b. Train Sig-Y1
    # ------------------------------------------------------------------
    print("      Training Sig-Y1 (Y1 loss, c=1.0) ...")
    res_Y1 = train_signature_detector(
        train_sigs, train_theta, grid,
        loss_type='Y1', loss_params={'c': 1.0},
        n_iter=N_ITER, eta=ETA, lr_init=LR_INIT, seed=seed_train,
    )
    l_Y1 = res_Y1['l']
    loss_history_Y1 = res_Y1['loss_history']

    # ------------------------------------------------------------------
    # 1c. Train Sig-Y2
    # ------------------------------------------------------------------
    print("      Training Sig-Y2 (Y2 loss, a=1.0, b=1.0) ...")
    res_Y2 = train_signature_detector(
        train_sigs, train_theta, grid,
        loss_type='Y2', loss_params={'a': 1.0, 'b': 1.0},
        n_iter=N_ITER, eta=ETA, lr_init=LR_INIT, seed=seed_train + 1,
    )
    l_Y2 = res_Y2['l']
    loss_history_Y2 = res_Y2['loss_history']

    # ------------------------------------------------------------------
    # 2. Calibration
    #    a) Apply Sig-Y1 to change-point calib paths to get target PFA.
    #    b) Calibrate Page-Hinkley to that PFA on change-point calib paths.
    # ------------------------------------------------------------------
    print("\n[2/5] Calibrating Page-Hinkley threshold ...")

    # Change-point calibration paths (used to measure Sig-Y1's PFA)
    calib_sim = simulate_fbm_paths(M_CALIB, K, T, SIGMA, R, prior_config, H=H_HURST, seed=seed_calib)
    calib_paths = calib_sim['paths']
    calib_theta = calib_sim['thetas']
    calib_ta = _build_time_augmented(calib_paths, T, K)
    calib_sigs = compute_all_prefix_signatures(calib_ta, N=N_SIG)

    tau_y1_calib = apply_signature_detector(calib_sigs, l_Y1, grid)
    # P(τ < θ): fraction where detector fires before the change time.
    pfa_target = float(np.mean(tau_y1_calib < calib_theta))
    print(f"      Sig-Y1 empirical P(τ<θ) on calib set: {pfa_target:.4f}")

    # Calibrate Page-Hinkley to match Sig-Y1's PFA on change-point calib data
    h_ph = calibrate_ph_threshold(calib_paths, calib_theta, DT, target_pfa=pfa_target)
    print(f"      Calibrated PH threshold h = {h_ph:.4f}")

    # ------------------------------------------------------------------
    # 3. Simulate evaluation paths
    # ------------------------------------------------------------------
    print("\n[3/5] Simulating evaluation paths ...")
    eval_sim = simulate_fbm_paths(M_EVAL, K, T, SIGMA, R, prior_config, H=H_HURST, seed=seed_eval)
    eval_paths = eval_sim['paths']
    eval_theta = eval_sim['thetas']
    eval_ta = _build_time_augmented(eval_paths, T, K)
    eval_sigs = compute_all_prefix_signatures(eval_ta, N=N_SIG)

    # No-change evaluation paths
    nc_sim = simulate_nochange_fbm(M_EVAL, K, T, SIGMA, H=H_HURST, seed=seed_eval + 1000)
    nochange_eval_paths = nc_sim['paths']
    nochange_eval_ta = _build_time_augmented(nochange_eval_paths, T, K)
    nochange_eval_sigs = compute_all_prefix_signatures(nochange_eval_ta, N=N_SIG)

    # ------------------------------------------------------------------
    # 4. Evaluate all three detectors
    # ------------------------------------------------------------------
    print("[4/5] Evaluating detectors ...")
    tau_sig_y1 = apply_signature_detector(eval_sigs, l_Y1, grid)
    tau_sig_y2 = apply_signature_detector(eval_sigs, l_Y2, grid)
    tau_ph = page_hinkley_stop_batch(eval_paths, h_ph, dt=DT)

    metrics = {
        'Sig-Y1':       compute_metrics(tau_sig_y1, eval_theta, T),
        'Sig-Y2':       compute_metrics(tau_sig_y2, eval_theta, T),
        'Page-Hinkley': compute_metrics(tau_ph,     eval_theta, T),
    }

    # No-change metrics
    tau_nc_y1 = apply_signature_detector(nochange_eval_sigs, l_Y1, grid)
    tau_nc_y2 = apply_signature_detector(nochange_eval_sigs, l_Y2, grid)
    tau_nc_ph = page_hinkley_stop_batch(nochange_eval_paths, h_ph, dt=DT)

    nc_metrics = {
        'Sig-Y1':       compute_nochange_metrics(tau_nc_y1, T),
        'Sig-Y2':       compute_nochange_metrics(tau_nc_y2, T),
        'Page-Hinkley': compute_nochange_metrics(tau_nc_ph, T),
    }

    combined_metrics = {
        method: {**metrics[method], **{f'nc_{k}': v for k, v in nc_metrics[method].items()}}
        for method in metrics
    }
    table = format_metrics_table(combined_metrics)
    print(f"\nResults – {prior_name} prior:")
    print(table)

    # ------------------------------------------------------------------
    # 5a. Save JSON results
    # ------------------------------------------------------------------
    results = {
        'prior': prior_config,
        'hyperparameters': {
            'T': T, 'K': K, 'DT': DT, 'H_HURST': H_HURST,
            'SIGMA': SIGMA, 'R': R, 'N_SIG': N_SIG,
            'M_TRAIN': M_TRAIN, 'M_CALIB': M_CALIB, 'M_EVAL': M_EVAL,
            'N_ITER': N_ITER, 'ETA': ETA, 'LR_INIT': LR_INIT,
        },
        'calibration': {'pfa_target': pfa_target, 'h_ph': float(h_ph)},
        'metrics': _to_json_serializable(metrics),
        'nochange_metrics': _to_json_serializable(nc_metrics),
    }
    json_path = RESULTS_DIR / f'exp2_{safe_name}_results.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results → {json_path}")

    # Append to RESULTS.md
    md_path = RESULTS_DIR / 'RESULTS.md'
    with open(md_path, 'a') as f:
        f.write(f'\n\n## Experiment 2: fBM Quickest Detection – {prior_name} prior\n\n')
        f.write(
            f'**Hyperparameters**: T={T}, K={K}, H={H_HURST}, σ={SIGMA}, r={R}, '
            f'N_SIG={N_SIG}, M_TRAIN={M_TRAIN}, M_EVAL={M_EVAL}\n\n'
        )
        f.write(f'**Prior**: `{prior_config}`\n\n')
        f.write(f'PH calibrated to Sig-Y1 PFA = {pfa_target:.4f} (h={h_ph:.4f})\n\n')
        f.write('### Metrics\n\n')
        f.write(str(table))
        f.write('\n')
    print(f"Appended to → {md_path}")

    # ------------------------------------------------------------------
    # 5b. Training loss curves
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(f'Exp 2 ({prior_name}) – esGS Training Loss Curves', fontsize=12)

    axes[0].plot(loss_history_Y1, color='steelblue', linewidth=1.2)
    axes[0].set_title('Y1 Loss (c=1.0)')
    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Loss')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(loss_history_Y2, color='darkorange', linewidth=1.2)
    axes[1].set_title('Y2 Loss (a=1.0, b=1.0)')
    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Loss')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    loss_plot_path = RESULTS_DIR / f'exp2_{safe_name}_loss_curves.png'
    plt.savefig(loss_plot_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved loss curves → {loss_plot_path}")

    # ------------------------------------------------------------------
    # 5c. Detection performance plots (3 plot types × 3 methods)
    # ------------------------------------------------------------------
    method_results = [
        ('Sig-Y1',       tau_sig_y1),
        ('Sig-Y2',       tau_sig_y2),
        ('Page-Hinkley', tau_ph),
    ]
    plot_row_fns = [
        ('tau_vs_theta',       plot_tau_vs_theta),
        ('tau_minus_theta',    plot_tau_minus_theta_hist),
        ('tau_density_prior',  plot_tau_density_vs_prior),
    ]

    fig, axes = plt.subplots(
        len(plot_row_fns), len(method_results),
        figsize=(5 * len(method_results), 4 * len(plot_row_fns)),
    )
    fig.suptitle(f'Experiment 2 – {prior_name} prior', fontsize=13)

    for row_idx, (row_label, plot_fn) in enumerate(plot_row_fns):
        for col_idx, (label, tau) in enumerate(method_results):
            ax = axes[row_idx, col_idx]
            if row_label == 'tau_density_prior':
                plot_fn(tau, prior_config, T, label, ax=ax)
            else:
                plot_fn(tau, eval_theta, label, ax=ax)
            if row_idx == 0:
                ax.set_title(label)

    plt.tight_layout()
    perf_plot_path = RESULTS_DIR / f'exp2_{safe_name}_performance_plots.png'
    plt.savefig(perf_plot_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved performance plots → {perf_plot_path}")

    print(f"\n[Experiment 2 – {prior_name} prior complete]")
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_exp2():
    """Run Experiment 2 for both the Exponential and Weibull priors."""
    run_exp2_prior(EXP_PRIOR,     prior_name='Exponential', seed_offset=0)
    run_exp2_prior(WEIBULL_PRIOR, prior_name='Weibull',     seed_offset=1000)
    print('\n[Experiment 2 fully complete]\n')


if __name__ == '__main__':
    run_exp2()
