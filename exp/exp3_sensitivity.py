"""
Experiment 3: Parameter Sensitivity Analysis.

Four independent sweeps vary one hyperparameter at a time while holding
all others fixed at their default values (see Hyperparameters block).

Sweep A – Exponential prior, Y1 loss: vary c in C_GRID
Sweep B – Exponential prior, Y2 loss: vary b in B_GRID  (a fixed at 1.0)
Sweep C – Weibull prior,     Y1 loss: vary c in C_GRID
Sweep D – Weibull prior,     Y2 loss: vary b in B_GRID  (a fixed at 1.0)

Each sweep trains and evaluates a fresh detector for every grid point,
using distinct random seeds (seed = seed_base + i*100 for training,
seed = seed_base + i*100 + 50 for evaluation) to isolate the effect
of the parameter rather than a single lucky random draw.

Hyperparameters
---------------
T        = 5.0          horizon
K        = 100          grid steps
DT       = T/K = 0.05  step size
H_HURST  = 0.35         Hurst exponent for fBM
SIGMA    = 1.0          diffusion coefficient
R        = 3.0          post-change drift magnitude
N_SIG    = 4            signature truncation level
M_TRAIN  = 500          training paths per grid point
M_EVAL   = 1000         evaluation paths per grid point
N_ITER   = 200          esGS iterations
ETA      = 0.1          smoothing
LR_INIT  = 0.05         initial learning rate
C_GRID   = [0.25, 0.5, 1.0, 1.5, 2.0]   Y1 loss parameter c
B_GRID   = [0.25, 0.5, 1.0, 1.5, 2.0]   Y2 loss parameter b
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

try:
    from src.simulation.fbm import simulate_fbm_paths, simulate_nochange_fbm
    from src.features.signature import compute_all_prefix_signatures
    from src.training.esgs import train_signature_detector
    from src.evaluation.metrics import compute_metrics, compute_nochange_metrics
    from src.baselines.stopping_rule import apply_signature_detector
except ImportError as exc:
    print(f"\n[exp3_sensitivity] ImportError: {exc}")
    print(
        "Could not import one or more src modules. "
        "Ensure the project root is on PYTHONPATH and that the following "
        "modules are implemented:\n"
        "  src/simulation/fbm.py         – simulate_fbm_paths, simulate_nochange_fbm\n"
        "  src/features/signature.py     – compute_all_prefix_signatures\n"
        "  src/training/esgs.py          – train_signature_detector\n"
        "  src/evaluation/metrics.py     – compute_metrics, compute_nochange_metrics\n"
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

C_GRID = [0.25, 0.5, 1.0, 1.5, 2.0]   # Y1 loss parameter c
B_GRID = [0.25, 0.5, 1.0, 1.5, 2.0]   # Y2 loss parameter b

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


def _is_monotone_decreasing(values):
    """Return True if every consecutive difference is ≤ 0 (weakly decreasing)."""
    arr = np.array(values, dtype=float)
    valid = ~np.isnan(arr)
    if valid.sum() < 2:
        return None
    arr = arr[valid]
    return bool(np.all(np.diff(arr) <= 0))


def _is_monotone_increasing(values):
    """Return True if every consecutive difference is ≥ 0 (weakly increasing)."""
    arr = np.array(values, dtype=float)
    valid = ~np.isnan(arr)
    if valid.sum() < 2:
        return None
    arr = arr[valid]
    return bool(np.all(np.diff(arr) >= 0))


def _extract_scalar(record, *keys):
    """Try multiple key names; return the first match, else NaN."""
    for key in keys:
        if key in record:
            return float(record[key])
    return float('nan')


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

def run_sweep(prior_config, loss_type, param_name, param_grid, seed_base=0):
    """Train and evaluate a detector for each value in param_grid.

    Parameters
    ----------
    prior_config : dict
        Prior configuration for the change time (passed to simulate_fbm_paths).
    loss_type : str
        ``'Y1'`` or ``'Y2'``.
    param_name : str
        Name of the varied parameter (e.g. ``'c'`` or ``'b'``);
        added to each returned dict.
    param_grid : list of float
        Values to sweep over.
    seed_base : int
        Base seed; training seed = seed_base + i*100,
        evaluation seed = seed_base + i*100 + 50.

    Returns
    -------
    list of dict
        One dict per grid point: merged change-point + no-change metrics
        with `param_name` inserted.
    """
    results = []

    for i, param_val in enumerate(param_grid):
        seed_train = seed_base + i * 100
        seed_eval = seed_base + i * 100 + 50
        seed_nochange_eval = seed_eval + 1000

        print(f"    {param_name}={param_val:.3f}  "
              f"(seed_train={seed_train}, seed_eval={seed_eval})", end=' ... ')

        # ------------------------------------------------------------------
        # Training
        # ------------------------------------------------------------------
        train_sim = simulate_fbm_paths(M_TRAIN, K, T, SIGMA, R, prior_config, H=H_HURST, seed=seed_train)
        train_paths = train_sim['paths']
        train_theta = train_sim['thetas']
        grid = train_sim['grid']
        train_ta = _build_time_augmented(train_paths, T, K)
        train_sigs = compute_all_prefix_signatures(train_ta, N=N_SIG)

        if loss_type == 'Y1':
            loss_params = {'c': param_val}
        else:  # Y2
            loss_params = {'a': 1.0, 'b': param_val}

        res = train_signature_detector(
            train_sigs, train_theta, grid,
            loss_type=loss_type, loss_params=loss_params,
            n_iter=N_ITER, eta=ETA, lr_init=LR_INIT, seed=seed_train,
        )
        l_coeff = res['l']

        # ------------------------------------------------------------------
        # Evaluation – change-point paths
        # ------------------------------------------------------------------
        eval_sim = simulate_fbm_paths(M_EVAL, K, T, SIGMA, R, prior_config, H=H_HURST, seed=seed_eval)
        eval_paths = eval_sim['paths']
        eval_theta = eval_sim['thetas']
        eval_ta = _build_time_augmented(eval_paths, T, K)
        eval_sigs = compute_all_prefix_signatures(eval_ta, N=N_SIG)

        tau = apply_signature_detector(eval_sigs, l_coeff, grid)
        cp_metrics = compute_metrics(tau, eval_theta, T)

        # ------------------------------------------------------------------
        # Evaluation – no-change paths (for clean PFA estimate)
        # ------------------------------------------------------------------
        nc_sim = simulate_nochange_fbm(M_EVAL, K, T, SIGMA, H=H_HURST, seed=seed_nochange_eval)
        nochange_eval_ta = _build_time_augmented(nc_sim['paths'], T, K)
        nochange_eval_sigs = compute_all_prefix_signatures(nochange_eval_ta, N=N_SIG)

        tau_nc = apply_signature_detector(nochange_eval_sigs, l_coeff, grid)
        nc_m = compute_nochange_metrics(tau_nc, T)

        # Merge: change-point metrics, no-change metrics (prefixed with 'nc_'), param value
        record = {
            **cp_metrics,
            **{f'nc_{k}': v for k, v in nc_m.items()},
            param_name: param_val,
        }
        results.append(record)

        delay = _extract_scalar(record, 'E_delay', 'mean_delay', 'delay')
        pfa = _extract_scalar(record, 'nc_P_fa_inf', 'nc_pfa', 'pfa', 'nc_PFA')
        print(f"delay={delay:.4f}, PFA={pfa:.4f}")

    return results


# ---------------------------------------------------------------------------
# Per-sweep plotting and monotonicity check
# ---------------------------------------------------------------------------

def _plot_and_check(sweep_results, param_name, sweep_label, prior_name, loss_type):
    """Save delay-vs-param and PFA-vs-param plots; print monotonicity check."""
    param_vals = [r[param_name] for r in sweep_results]
    delays = [_extract_scalar(r, 'E_delay', 'mean_delay', 'delay') for r in sweep_results]
    pfas   = [_extract_scalar(r, 'nc_P_fa_inf', 'nc_pfa', 'pfa', 'nc_PFA') for r in sweep_results]

    # ---- plots ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(
        f'Exp 3 – Sweep {sweep_label}: {prior_name} prior, {loss_type} loss, '
        f'vary {param_name}',
        fontsize=11,
    )

    axes[0].plot(param_vals, delays, marker='o', color='steelblue', linewidth=1.5)
    axes[0].set_xlabel(param_name)
    axes[0].set_ylabel('Mean delay')
    axes[0].set_title('Detection delay vs ' + param_name)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(param_vals, pfas, marker='s', color='darkorange', linewidth=1.5)
    axes[1].set_xlabel(param_name)
    axes[1].set_ylabel('PFA (no-change)')
    axes[1].set_title('PFA vs ' + param_name)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = RESULTS_DIR / f'exp3_sweep{sweep_label}_{param_name}.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved sweep plot → {plot_path}")

    # ---- monotonicity check ----
    delay_dec = _is_monotone_decreasing(delays)
    delay_inc = _is_monotone_increasing(delays)
    pfa_dec   = _is_monotone_decreasing(pfas)
    pfa_inc   = _is_monotone_increasing(pfas)

    print(f"\n    Monotonicity check – Sweep {sweep_label} "
          f"({prior_name} prior, {loss_type} loss, {param_name}):")

    if delay_dec is None or pfa_inc is None:
        print("      Insufficient data for monotonicity check.")
        return

    # Expected pattern: higher param → stop earlier → delay ↓, PFA ↑ (if param is delay weight)
    # Alternatively: higher param → stop later → delay ↑, PFA ↓ (if param is FA weight)
    if delay_dec and pfa_inc:
        print(f"      ✓ Delay is DECREASING and PFA is INCREASING with {param_name}.")
        print(f"        Interpretation: larger {param_name} promotes more aggressive detection.")
    elif delay_inc and pfa_dec:
        print(f"      ✓ Delay is INCREASING and PFA is DECREASING with {param_name}.")
        print(f"        Interpretation: larger {param_name} promotes more conservative detection.")
    else:
        trend_d = 'decreasing' if delay_dec else ('increasing' if delay_inc else 'non-monotone')
        trend_p = 'decreasing' if pfa_dec else ('increasing' if pfa_inc else 'non-monotone')
        print(f"      ~ Delay is {trend_d}, PFA is {trend_p}. "
              f"No strict monotone trade-off observed (may reflect finite-sample noise).")

    print(f"      Raw delays: {[f'{d:.4f}' for d in delays]}")
    print(f"      Raw PFAs:   {[f'{p:.4f}' for p in pfas]}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_exp3():
    """Run all four sensitivity sweeps and save results + plots."""
    print('=' * 60)
    print('Experiment 3: Parameter Sensitivity Analysis')
    print('=' * 60)

    sweeps = [
        # (label, prior_config, prior_name, loss_type, param_name, param_grid, seed_base)
        ('A', EXP_PRIOR,     'Exponential', 'Y1', 'c', C_GRID, 0),
        ('B', EXP_PRIOR,     'Exponential', 'Y2', 'b', B_GRID, 2000),
        ('C', WEIBULL_PRIOR, 'Weibull',     'Y1', 'c', C_GRID, 4000),
        ('D', WEIBULL_PRIOR, 'Weibull',     'Y2', 'b', B_GRID, 6000),
    ]

    all_results = {}

    for label, prior_cfg, prior_name, loss_type, param_name, grid, seed_base in sweeps:
        sweep_id = f'Sweep{label}'
        print(f"\n{'-' * 50}")
        print(f"  {sweep_id}: {prior_name} prior, {loss_type} loss, varying {param_name}")
        print(f"  Grid: {grid}")
        print(f"{'-' * 50}")

        sweep_results = run_sweep(prior_cfg, loss_type, param_name, grid, seed_base=seed_base)
        all_results[sweep_id] = sweep_results

        # Save JSON for this sweep
        json_path = RESULTS_DIR / f'exp3_sweep{label}.json'
        payload = {
            'sweep': sweep_id,
            'prior': prior_cfg,
            'loss_type': loss_type,
            'param_name': param_name,
            'param_grid': grid,
            'hyperparameters': {
                'T': T, 'K': K, 'DT': DT, 'H_HURST': H_HURST,
                'SIGMA': SIGMA, 'R': R, 'N_SIG': N_SIG,
                'M_TRAIN': M_TRAIN, 'M_EVAL': M_EVAL,
                'N_ITER': N_ITER, 'ETA': ETA, 'LR_INIT': LR_INIT,
            },
            'results': _to_json_serializable(sweep_results),
        }
        with open(json_path, 'w') as f:
            json.dump(payload, f, indent=2)
        print(f"    Saved → {json_path}")

        # Plot + monotonicity check
        _plot_and_check(sweep_results, param_name, label, prior_name, loss_type)

    # ------------------------------------------------------------------
    # Append summary to RESULTS.md
    # ------------------------------------------------------------------
    md_path = RESULTS_DIR / 'RESULTS.md'
    with open(md_path, 'a') as f:
        f.write('\n\n## Experiment 3: Parameter Sensitivity Analysis\n\n')
        f.write(
            f'**Hyperparameters**: T={T}, K={K}, H={H_HURST}, σ={SIGMA}, r={R}, '
            f'N_SIG={N_SIG}, M_TRAIN={M_TRAIN}, M_EVAL={M_EVAL}\n\n'
        )
        f.write('| Sweep | Prior | Loss | Param | Grid |\n')
        f.write('|-------|-------|------|-------|------|\n')
        for label, prior_cfg, prior_name, loss_type, param_name, grid, _ in sweeps:
            f.write(f'| {label} | {prior_name} | {loss_type} | {param_name} | {grid} |\n')
        f.write('\nSee `exp3_sweep*.json` for full per-point metrics.\n')

    print(f'\nAppended summary → {md_path}')
    print('\n[Experiment 3 complete]\n')


if __name__ == '__main__':
    run_exp3()
