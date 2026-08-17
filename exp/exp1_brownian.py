"""
Experiment 1: Brownian Quickest Detection Comparison.

Trains two signature-based detectors (Y1 and Y2 losses) via esGS and
compares them against CUSUM, Shiryaev, and GLR-CUSUM baselines on a
standard Brownian change-point model.

Hyperparameters
---------------
T        = 5.0          horizon
K        = 100          grid steps
DT       = T/K = 0.05  step size
M_TRAIN  = 500          training paths
M_CALIB  = 500          calibration paths (change-point) and no-change paths
M_EVAL   = 1000         evaluation paths
N_ITER   = 200          esGS iterations
ETA      = 0.1          smoothing
LR_INIT  = 0.05         initial learning rate
SIGMA    = 1.0          Brownian diffusion coefficient
R        = 3.0          post-change drift magnitude
LAMBDA   = 0.7          Exponential change-time rate
N_SIG    = 4            signature truncation level
TARGET_PFA = 0.30       PFA target used to calibrate baseline thresholds
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

try:
    from src.simulation.brownian import simulate_brownian_paths, simulate_nochange_paths
    from src.features.signature import compute_all_prefix_signatures
    from src.training.esgs import train_signature_detector, compute_stopping_indices
    from src.evaluation.metrics import compute_metrics, compute_nochange_metrics, format_metrics_table
    from src.baselines.brownian_detectors import (
        cusum_stop_batch,
        shiryaev_stop_batch,
        glrcusum_stop_batch,
        calibrate_threshold,
    )
    from src.baselines.stopping_rule import apply_signature_detector
except ImportError as exc:
    print(f"\n[exp1_brownian] ImportError: {exc}")
    print(
        "Could not import one or more src modules. "
        "Ensure the project root is on PYTHONPATH and that the following "
        "modules are implemented:\n"
        "  src/simulation/brownian.py  – simulate_brownian_paths, simulate_nochange_paths\n"
        "  src/features/signature.py   – compute_all_prefix_signatures\n"
        "  src/training/esgs.py        – train_signature_detector, compute_stopping_indices\n"
        "  src/evaluation/metrics.py   – compute_metrics, compute_nochange_metrics, format_metrics_table\n"
        "  src/baselines/brownian_detectors.py – cusum_stop_batch, shiryaev_stop_batch,\n"
        "                                        glrcusum_stop_batch, calibrate_threshold\n"
        "  src/baselines/stopping_rule.py      – apply_signature_detector\n"
    )
    sys.exit(1)

import json
import numpy as np
import pandas as pd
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
M_TRAIN = 500
M_CALIB = 500
M_EVAL = 1000
N_ITER = 200
ETA = 0.1
LR_INIT = 0.05
SIGMA = 1.0
R = 3.0
LAMBDA = 0.7
N_SIG = 4
SEED_TRAIN = 42
SEED_CALIB = 123
SEED_EVAL = 456
TARGET_PFA = 0.30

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
    t_grid = np.linspace(0, T, K + 1)          # (K+1,)
    t_tiled = np.tile(t_grid, (M, 1))           # (M, K+1)
    return np.stack([t_tiled, x_paths], axis=-1)  # (M, K+1, 2)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp1():
    print("=" * 60)
    print("Experiment 1: Brownian Quickest Detection")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Simulate training paths
    # ------------------------------------------------------------------
    print("\n[1/6] Simulating training paths ...")
    train_sim = simulate_brownian_paths(M_TRAIN, K, T, SIGMA, R, LAMBDA, seed=SEED_TRAIN)
    train_paths = train_sim['paths']    # (M_TRAIN, K+1)
    train_theta = train_sim['thetas']   # (M_TRAIN,)
    grid = train_sim['grid']            # (K+1,)

    # ------------------------------------------------------------------
    # 2. Build time-augmented paths: (M, K+1, 2)
    # ------------------------------------------------------------------
    train_ta = _build_time_augmented(train_paths, T, K)

    # ------------------------------------------------------------------
    # 3. Compute prefix signatures: (M, K+1, 31)
    # ------------------------------------------------------------------
    print("[2/6] Computing training prefix signatures ...")
    train_sigs = compute_all_prefix_signatures(train_ta, N=N_SIG)

    # ------------------------------------------------------------------
    # 4. Train l_Y1 (Y1 loss, c=1.0)
    # ------------------------------------------------------------------
    print("[3/6] Training signature detector with Y1 loss ...")
    res_Y1 = train_signature_detector(
        train_sigs, train_theta, grid,
        loss_type='Y1', loss_params={'c': 1.0},
        n_iter=N_ITER, eta=ETA, lr_init=LR_INIT, seed=SEED_TRAIN,
    )
    l_Y1 = res_Y1['l']
    loss_history_Y1 = res_Y1['loss_history']

    # ------------------------------------------------------------------
    # 5. Train l_Y2 (Y2 loss, a=1.0, b=1.0)
    # ------------------------------------------------------------------
    print("[4/6] Training signature detector with Y2 loss ...")
    res_Y2 = train_signature_detector(
        train_sigs, train_theta, grid,
        loss_type='Y2', loss_params={'a': 1.0, 'b': 1.0},
        n_iter=N_ITER, eta=ETA, lr_init=LR_INIT, seed=SEED_TRAIN + 1,
    )
    l_Y2 = res_Y2['l']
    loss_history_Y2 = res_Y2['loss_history']

    # ------------------------------------------------------------------
    # 6. Save trained coefficients
    # ------------------------------------------------------------------
    coeff_path = RESULTS_DIR / 'exp1_trained_l.json'
    coeff_data = {
        'l_Y1': _to_json_serializable(l_Y1),
        'l_Y2': _to_json_serializable(l_Y2),
    }
    with open(coeff_path, 'w') as f:
        json.dump(coeff_data, f, indent=2)
    print(f"    Saved trained coefficients → {coeff_path}")

    # ------------------------------------------------------------------
    # 7. Simulate calibration paths (change-point, for P(tau<theta) calibration)
    # ------------------------------------------------------------------
    print("[5/6] Calibrating baseline thresholds ...")
    calib_sim = simulate_brownian_paths(M_CALIB, K, T, SIGMA, R, LAMBDA, seed=SEED_CALIB)
    calib_paths = calib_sim['paths']
    calib_theta = calib_sim['thetas']

    calib_ta = _build_time_augmented(calib_paths, T, K)
    calib_sigs = compute_all_prefix_signatures(calib_ta, N=N_SIG)  # noqa: F841

    # ------------------------------------------------------------------
    # 9. Calibrate CUSUM, Shiryaev, GLR-CUSUM thresholds to TARGET_PFA=0.30
    #    P(tau < theta) ~ 0.30 using change-point calibration paths
    # ------------------------------------------------------------------
    h_cusum = calibrate_threshold(
        lambda paths, h: cusum_stop_batch(paths, h, SIGMA, R, DT),
        calib_paths, calib_theta, target_pfa=TARGET_PFA,
    )
    h_shiryaev = calibrate_threshold(
        lambda paths, h: shiryaev_stop_batch(paths, h, SIGMA, R, DT, LAMBDA),
        calib_paths, calib_theta, target_pfa=TARGET_PFA, h_high=200.0,
    )
    h_glr = calibrate_threshold(
        lambda paths, h: glrcusum_stop_batch(paths, h, SIGMA, DT),
        calib_paths, calib_theta, target_pfa=TARGET_PFA,
    )
    print(f"    Calibrated thresholds – CUSUM: {h_cusum:.4f}, "
          f"Shiryaev: {h_shiryaev:.4f}, GLR-CUSUM: {h_glr:.4f}")

    # ------------------------------------------------------------------
    # 10. Simulate evaluation paths
    # ------------------------------------------------------------------
    print("[6/6] Evaluating all methods ...")
    eval_sim = simulate_brownian_paths(M_EVAL, K, T, SIGMA, R, LAMBDA, seed=SEED_EVAL)
    eval_paths = eval_sim['paths']
    eval_theta = eval_sim['thetas']
    eval_ta = _build_time_augmented(eval_paths, T, K)
    eval_sigs = compute_all_prefix_signatures(eval_ta, N=N_SIG)

    # No-change evaluation paths
    nc_sim = simulate_nochange_paths(M_EVAL, K, T, SIGMA, seed=SEED_EVAL + 1000)
    nochange_eval_paths = nc_sim['paths']
    nochange_eval_ta = _build_time_augmented(nochange_eval_paths, T, K)
    nochange_eval_sigs = compute_all_prefix_signatures(nochange_eval_ta, N=N_SIG)

    # ------------------------------------------------------------------
    # 11. Evaluate all 5 methods on eval paths
    # ------------------------------------------------------------------
    tau_sig_y1 = apply_signature_detector(eval_sigs, l_Y1, grid)
    tau_sig_y2 = apply_signature_detector(eval_sigs, l_Y2, grid)
    tau_cusum = cusum_stop_batch(eval_paths, h_cusum, SIGMA, R, DT)
    tau_shiryaev = shiryaev_stop_batch(eval_paths, h_shiryaev, SIGMA, R, DT, LAMBDA)
    tau_glr = glrcusum_stop_batch(eval_paths, h_glr, SIGMA, DT)

    metrics = {
        'Sig-Y1':     compute_metrics(tau_sig_y1,  eval_theta, T),
        'Sig-Y2':     compute_metrics(tau_sig_y2,  eval_theta, T),
        'CUSUM':      compute_metrics(tau_cusum,    eval_theta, T),
        'Shiryaev':   compute_metrics(tau_shiryaev, eval_theta, T),
        'GLR-CUSUM':  compute_metrics(tau_glr,      eval_theta, T),
    }

    # ------------------------------------------------------------------
    # 12. Evaluate no-change performance
    # ------------------------------------------------------------------
    tau_nc_sig_y1 = apply_signature_detector(nochange_eval_sigs, l_Y1, grid)
    tau_nc_sig_y2 = apply_signature_detector(nochange_eval_sigs, l_Y2, grid)
    tau_nc_cusum = cusum_stop_batch(nochange_eval_paths, h_cusum, SIGMA, R, DT)
    tau_nc_shiryaev = shiryaev_stop_batch(nochange_eval_paths, h_shiryaev, SIGMA, R, DT, LAMBDA)
    tau_nc_glr = glrcusum_stop_batch(nochange_eval_paths, h_glr, SIGMA, DT)

    nc_metrics = {
        'Sig-Y1':    compute_nochange_metrics(tau_nc_sig_y1,   T),
        'Sig-Y2':    compute_nochange_metrics(tau_nc_sig_y2,   T),
        'CUSUM':     compute_nochange_metrics(tau_nc_cusum,    T),
        'Shiryaev':  compute_nochange_metrics(tau_nc_shiryaev, T),
        'GLR-CUSUM': compute_nochange_metrics(tau_nc_glr,      T),
    }

    # ------------------------------------------------------------------
    # 13. Print results table and save
    # ------------------------------------------------------------------
    # Merge change-point and no-change metrics per method for the table
    combined_metrics = {
        method: {**metrics[method], **{f'nc_{k}': v for k, v in nc_metrics[method].items()}}
        for method in metrics
    }
    table = format_metrics_table(combined_metrics)
    print("\nResults (Experiment 1):")
    print(table)

    results = {
        'hyperparameters': {
            'T': T, 'K': K, 'DT': DT, 'M_TRAIN': M_TRAIN, 'M_CALIB': M_CALIB,
            'M_EVAL': M_EVAL, 'N_ITER': N_ITER, 'ETA': ETA, 'LR_INIT': LR_INIT,
            'SIGMA': SIGMA, 'R': R, 'LAMBDA': LAMBDA, 'N_SIG': N_SIG,
            'TARGET_PFA': TARGET_PFA,
        },
        'calibrated_thresholds': {
            'h_cusum': float(h_cusum),
            'h_shiryaev': float(h_shiryaev),
            'h_glr': float(h_glr),
        },
        'metrics': _to_json_serializable(metrics),
        'nochange_metrics': _to_json_serializable(nc_metrics),
    }
    results_json_path = RESULTS_DIR / 'exp1_results.json'
    with open(results_json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results → {results_json_path}")

    md_path = RESULTS_DIR / 'RESULTS.md'
    with open(md_path, 'a') as f:
        f.write('\n\n## Experiment 1: Brownian Quickest Detection\n\n')
        f.write(f'**Hyperparameters**: T={T}, K={K}, σ={SIGMA}, r={R}, λ={LAMBDA}, '
                f'N_SIG={N_SIG}, M_TRAIN={M_TRAIN}, M_EVAL={M_EVAL}, '
                f'target PFA={TARGET_PFA}\n\n')
        f.write('### Change-point metrics\n\n')
        f.write(str(table))
        f.write('\n')
    print(f"Appended to → {md_path}")

    # ------------------------------------------------------------------
    # 14. Plot training loss curves
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle('Experiment 1 – esGS Training Loss Curves', fontsize=13)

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
    plot_path = RESULTS_DIR / 'exp1_loss_training_curve.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved plot → {plot_path}")

    print("\n[Experiment 1 complete]\n")


if __name__ == '__main__':
    run_exp1()
