# AGENTS.md — Quickest-Change Detection Project

## Project Overview
Quickest-change detection for Brownian / fBM paths using signature-based
learning, classical baselines, and adversarial robustness evaluation.

## Configuration (default parameters)
| Parameter | Value | Meaning |
|-----------|-------|---------|
| `sigma`   | 1.0   | Diffusion coefficient |
| `r`       | 3.0   | Post-change drift rate |
| `T`       | 5.0   | Time horizon |
| `K`       | 100   | Number of time steps |
| `dt`      | 0.05  | Step size = T/K |
| `rate`    | 0.7   | Exponential prior rate λ |

## Path Conventions
- Paths: `np.ndarray` of shape `(M, K+1)` — M paths, K+1 grid points.
- Grid: `np.linspace(0, T, K+1)`.
- Increments: `np.diff(paths, axis=1)` → shape `(M, K)`.
- Stopping times live in `(0, T]`; no-detection returns `T = K * dt`.

## Module Map
```
src/
  simulation/
    brownian.py        # Standard BM paths (H0 + H1 with change)
    fbm.py             # fBM paths via Davies-Harte
  baselines/
    brownian_detectors.py  # CUSUM, Shiryaev, GLR-CUSUM + calibrate_threshold
    page_hinkley.py        # river.drift.PageHinkley wrapper for increments
    stopping_rule.py       # apply_signature_detector (prefix sigs → stopping time)
  adversary/
    tv_jump_process.py     # TV-bounded cadlag perturbation (J=10 jumps)
```

## Key Algorithmic Details

### One-step log-LR (Brownian model)
```
ell_k = (r/sigma^2) * delta_X_k - (r^2/(2*sigma^2)) * dt
```

### CUSUM
- `W_0=0`, `W_k = max(0, W_{k-1} + ell_k)`. Stop when `W_k >= h`.

### Shiryaev (classical posterior odds, geometric prior)
- `R_0=0`, `R_k = (1 + R_{k-1}) * exp(ell_k)`. Stop when `R_k >= h`.
- `lam` parameter accepted for API parity but does not enter the recursion.
- Fires quickly at low h; needs large h to control false alarms.

### GLR-CUSUM (unknown positive drift)
- Score: `g_k = delta_X_k/sigma - sigma*dt/2`
- `G_0=0`, `G_k = max(0, G_{k-1} + g_k)`. Stop when `G_k >= h`.
- More conservative than CUSUM (r-agnostic).

### calibrate_threshold (binary search, brownian_detectors.py)
- Finds `h` s.t. `mean(tau < thetas) ≈ target_pfa`.
- `pfa > target_pfa` → raise `h_low` (h too small).

### Page-Hinkley (page_hinkley.py)
- Uses `river.drift.PageHinkley(threshold, delta, min_instances)`.
- `drift_detected` is True only on the step of detection; check after each `.update()`.
- Stopping index `K` → no detection → time `T`.
- Stopping index `k` (0-based) → time `(k+1)*dt`.

### Signature Detector (stopping_rule.py)
- `scores = prefix_sigs @ l`  → shape `(M, K+1)`.
- Stop at first `k` with `|scores[m,k]| >= 1`.
- No crossing → return `grid[-1] = T`.

### TV-bounded Adversary (tv_jump_process.py)
- `J=10` jumps; `||w||_TV = C_TV` exactly.
- `p ~ Dirichlet(alpha_m)`, `q ~ Dirichlet(alpha_t)`, `s_j ~ Rademacher`.
- `softplus(x) = log1p(exp(clip(x,-50,50))) + 1e-6` for unconstrained → Dirichlet params.
- `compute_tv_norm(w)` = `sum(|diff(w)|)` should equal `C_TV`.

## Signature Module (features/signature.py) — pure NumPy
- **iisignature is NOT available**. Signatures computed from scratch via Chen's identity.
- d=2 (time-augmented), N=4 → 31-element vectors.
- `siglength(d, N)` = Σ d^k for k=0..N (= 31 for d=2, N=4).
- `sig_seg(delta, N)`: signature of straight segment: sig[k] = delta^{⊗k}/k!.
- `sig_compose(sig1, sig2, N)`: Chen product — result[k] = Σ_{j=0}^k sig1[j] ⊗ sig2[k-j].
- `tensor_product(a, b)`: np.outer(a, b).ravel() — shapes (d^j,), (d^{k-j},) → (d^k,).
- `prefix_signatures(path, N)` → (K, 31): row k = sig of path[0:k+2].
- `compute_all_prefix_signatures(paths, N=4)` → (M, K+1, 31):
  - Row 0: [1, 0, ..., 0] (single point). Row k: sig of first k+1 points.
- Time-augment paths before calling: `np.stack([time_grid, paths], axis=2)`.

## esGS Training (training/esgs.py)
- Stopping rule: τ(m) = inf{k : |⟨l, S_k^m⟩| ≥ 1} ∧ K.
- `compute_stopping_indices(l, prefix_sigs)` → (M,) int indices using argmax with has_alarm fallback.
- `compute_loss_Y1(tau_idx, thetas, grid, c=1.0)` → 1_{τ<θ} + c*(τ-θ)^+.
- `compute_loss_Y2(tau_idx, thetas, grid, a=1.0, b=1.0)` → a*(τ-θ)^- + b*(τ-θ)^+.
- `esgs_step`: zeroth-order gradient with shared Z, per-coord V_i~Exp(1), perturbation=η√(2V_i).
  ghat[i] = (J(l⁺) - J(l⁻)) / (η√(2π)).
- `train_signature_detector`: lr decay γ_k = lr_init/√(k+1); default l_init ~ N(0, 0.01²).

## Evaluation (evaluation/metrics.py, evaluation/plots.py)
- `compute_metrics(tau_times, thetas, T, ...)`: operates on actual times (not indices).
  Returns E_Y1, E_Y2, E_delay, P_fa, E_tau + std-errors (SE = std/√n).
- `compute_nochange_metrics(tau_times, T)`: P_fa_inf = P(τ < T), E_tau_inf = E[τ∧T].
- `format_metrics_table(results)` → Markdown table string.
- Plots: plot_tau_vs_theta, plot_tau_minus_theta_hist, plot_tau_density_vs_prior,
  plot_sensitivity_curves. All call plt.close() after saving.

## Experiment Scripts (exp/)

Three runnable scripts live in `exp/`; each is self-contained and adds
`sys.path.insert(0, project_root)` so it can be run directly.

| File | Entry point | Description |
|------|-------------|-------------|
| `exp1_brownian.py` | `run_exp1()` | Brownian QD: Sig-Y1/Y2 vs CUSUM, Shiryaev, GLR-CUSUM. Baselines calibrated to TARGET_PFA=0.30 on no-change paths. |
| `exp2_fbm_compare.py` | `run_exp2()` | fBM QD: two sub-runs (Exponential + Weibull priors). PH calibrated to match Sig-Y1's empirical PFA on calib change-point paths. |
| `exp3_sensitivity.py` | `run_exp3()` | 4 parameter sweeps: (Exp/Weibull prior) × (Y1/Y2 loss), varying c or b in [0.25, 0.5, 1.0, 1.5, 2.0]. |
| `exp4_constrained_pfa.py` | `run_exp4()` | Constrained PFA calibration: binary search over Y^1 parameter c to hit target PFAs {0.01, 0.05, 0.10, 0.15} for Exponential and Weibull priors. |
| `exp5_repeated_aggregation.py` | `run_exp5()` | Repeated-experiment aggregation: R=25 paths share same fixed θ; compare single-path vs majority-vote aggregated detection. |
| `exp6_adversarial.py` | `run_exp6()` | Adversarial robust training: alternating min-max over TV-bounded perturbations. Priors: Exp(rate=0.5), Weibull(shape=2, scale=2/Γ(1.5)). |

### API conventions used in experiment scripts
- All stopping-time functions (`apply_signature_detector`, `cusum_stop_batch`,
  `shiryaev_stop_batch`, `glrcusum_stop_batch`, `page_hinkley_stop_batch`)
  return **actual times** in [0, T] (not discrete grid indices).
- `compute_metrics(tau_times, thetas, T)` — third arg is T (horizon), not DT.
- `compute_nochange_metrics(tau_times, T)` — second arg is T.
- Plot functions (`plot_tau_vs_theta`, `plot_tau_minus_theta_hist`,
  `plot_tau_density_vs_prior`) are called with `(tau, eval_theta, DT, ...)`.
- PFA calibration in exp2: P(τ<θ) computed as `np.mean(tau < theta)`
  (both already in continuous-time units).

### Outputs written by each script
- `results/exp1_trained_l.json` — learned l_Y1, l_Y2 coefficients
- `results/exp1_results.json` / `results/exp1_loss_training_curve.png`
- `results/exp2_{prior}_results.json` / `results/exp2_{prior}_loss_curves.png`
  / `results/exp2_{prior}_performance_plots.png`
- `results/exp3_sweep{A-D}.json` / `results/exp3_sweep{A-D}_{param}.png`
- `results/RESULTS.md` — appended by every script
- `results/exp4_{prior}.json` + `results/exp4_combined.json` + `results/exp4_calibration.png`
- `results/exp5_aggregation.json` + `results/exp5_comparison.png` + `results/exp5_l_star.npy`
- `results/exp6_adversarial.json` + `results/exp6_adversarial.png`

### exp4 key functions
- `train_and_eval_pfa(prior_config, c_val, psigs_train, thetas_train, grid, psigs_calib, thetas_calib) -> float`
- `calibrate_c_for_target_pfa(..., c_low, c_high, n_iter=8, tol=0.01) -> (c_star, pfa)`
  Higher c → more aggressive → higher PFA. Binary search adjusts bracket accordingly.
- `run_exp4_prior(...)` → pd.DataFrame columns: alpha_target, c_star, achieved_pfa, delay, E_tau, P_fa_inf, E_tau_inf

### exp5 key functions
- `train_base_detector(seed=42) -> (l_star, grid, prior_config)` — Y1 loss, c=1, Exp prior, caches to results/exp5_l_star.npy
- `simulate_group(theta_fixed, R_paths, K, T, H, sigma, r, seed) -> (R_paths, K+1)` — uses np.random.seed before FBM (FBM uses global state)
- `aggregate_stop(individual_taus, alpha_group, T) -> float` — returns sorted_taus[floor(alpha*R)]

### exp6 key functions
- `generate_adversarial_paths(nominal, alpha_m, alpha_t, C_TV, T, K, rng)` — wraps apply_perturbation
- `evaluate_robust_objective(l, nominal, thetas, grid, alpha_m, alpha_t, C_TV, T, K, loss_fn, rng, n_samples=5)` — avg over n_samples perturbations
- `train_robust(...)` → (l_robust, alpha_m_star, alpha_t_star): alternating min-max; N_OUTER=30 outer iters; finite-diff adversary gradient with eps=0.05
- `evaluate_worst_case(l, nominal, thetas, grid, C_TV, T, K, loss_fn, rng, n_adv_iter=20)` — gradient ascent on adversary u_m, u_t

### exp6 priors (different from default!)
- EXP_PRIOR_EXP6 = {'type': 'exponential', 'rate': 0.5}
- WEIBULL_PRIOR_EXP6 = {'type': 'weibull', 'shape': 2.0, 'scale': 2.0/Γ(1.5)}

### Shared helper functions (duplicated across scripts for self-containment)
- `_build_time_augmented(x_paths, T, K)` → (M, K+1, 2)
  Column 0 = `np.tile(np.linspace(0,T,K+1), (M,1))`, Column 1 = x_paths.
- `_to_json_serializable(obj)` — recursive numpy→Python converter.

## Test Suite (tests/)

Run with: `cd /workspace/project && python -m pytest tests/ -v`

All 34 tests pass (Python 3.12.13, pytest 9.1.1).

| File | Tests | Coverage |
|------|-------|----------|
| `conftest.py` | shared fixtures | rng, small_grid, bm_paths_small |
| `test_simulation.py` | 8 | brownian/fbm paths shape, increments, variance, prior KS tests |
| `test_signature.py` | 7 | dimension=31, level-0=1, straight-line, causality, batch |
| `test_training.py` | 6 | stopping indices, Y1/Y2 formulas, training reduces loss, esGS step |
| `test_baselines.py` | 7 | CUSUM, Shiryaev, GLR-CUSUM, Page-Hinkley, threshold calibration |
| `test_metrics.py` | 6 | compute_metrics keys, PFA/delay formulas, nochange, format table |

### Key test gotchas
- `test_calibrate_threshold`: uses `h_high=50.0`, acceptable error < 0.15 in PFA.
- `test_sig_straight_line`: level-1 components are [1,1] (time+space increment); level-2 has both [0.5, 0.5, 0.5, 0.5] (iterated integrals for 2D path).
- `test_fbm_hurst_scaling`: checks Var(B_T^H) ratio across t=1,2; passes with 20% tolerance.

## Dependencies
See `requirements.txt`. Key packages: `numpy>=1.26`, `river>=0.25`, `fbm>=0.3`, `scipy>=1.14`.
