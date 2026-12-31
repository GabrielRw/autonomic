# Autonomic: Track C Multi User Longitudinal Backtest (LifeSnaps)

Dataset: `LifeSnaps` (Fitbit Sense, Zenodo `10.5281/zenodo.7229547`, CC BY 4.0). File: `daily_fitbit_sema_df_unprocessed.csv` (SHA256 verified locally). Zero `rmssd` sentinel values masked to `NaN`; every participant reindexed onto a consecutive daily calendar so gaps remain explicit.
Foundation models compared zero shot on identical causal left NaN padded context windows and identical decile quantiles (`0.1` to `0.9`): `mistralai/Timestral-5M` (5M), `amazon/chronos-bolt-tiny` (9M), and `amazon/chronos-bolt-mini` (21M).
Evaluation: equal weight per participant MAE and decile CRPS (lower is better), Winkler 80% interval score (lower is better), 80% coverage, and CPU latency per call. Paired bootstrap: 5,000 participant resamples (95% CI). Cross user tabular models use 5 fold `GroupKFold` by participant ID.

## Target: `rmssd` (1656 scored days across 35 participants)

| Model | Eq. User MAE | Pooled MAE | Eq. User CRPS | Winkler 80 | Diff vs `med7` (95% CI) | Win vs `med7` | 80% Cov (User Med) | Width | Latency (ms) |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| `timestral_5m_ctx56_nan` | 7.251 | 7.097 | 5.647 | 32.57 | -0.554 [-0.922, -0.251] | 80.0% | 0.769 (0.787) | 21.28 | 8.04 |
| `timestral_5m_ctx56_log` | 7.276 | 7.124 | 5.657 | 32.62 | -0.530 [-0.917, -0.206] | 80.0% | 0.772 (0.773) | 21.69 | 9.74 |
| `timestral_5m_ctx112_log` | 7.279 | 7.133 | 5.655 | 32.58 | -0.527 [-0.921, -0.196] | 77.1% | 0.772 (0.773) | 21.57 | 9.13 |
| `huber_hist_behav_resid_med7` | 7.336 | 7.163 | n/a | n/a | -0.470 [-0.695, -0.267] | 80.0% | n/a | n/a | 0.11 |
| `huber_hist_resid_med7` | 7.353 | 7.192 | n/a | n/a | -0.452 [-0.687, -0.250] | 80.0% | n/a | n/a | 0.07 |
| `chronos_bolt_mini_ctx56_nan` | 7.432 | 7.232 | 5.728 | 32.26 | -0.374 [-0.812, -0.012] | 65.7% | 0.782 (0.780) | 21.73 | 3.38 |
| `xgb_hist_behav_resid_med7` | 7.444 | 7.309 | n/a | n/a | -0.362 [-0.538, -0.189] | 74.3% | n/a | n/a | 0.58 |
| `chronos_bolt_tiny_ctx56_nan` | 7.453 | 7.235 | 5.754 | 32.65 | -0.352 [-0.796, +0.031] | 65.7% | 0.769 (0.783) | 21.31 | 2.25 |
| `baseline_ewma7` | 7.495 | 7.298 | n/a | n/a | -0.311 [-0.569, -0.082] | 71.4% | n/a | n/a | n/a |
| `baseline_ewma14` | 7.510 | 7.370 | n/a | n/a | -0.295 [-0.469, -0.134] | 71.4% | n/a | n/a | n/a |
| `ridge_hist` | 7.531 | 7.342 | n/a | n/a | -0.275 [-0.683, +0.114] | 71.4% | n/a | n/a | 0.06 |
| `chronos_bolt_mini_ctx56_log` | 7.534 | 7.325 | 5.807 | 33.05 | -0.272 [-0.691, +0.093] | 62.9% | 0.788 (0.795) | 22.62 | 3.31 |
| `chronos_bolt_tiny_ctx56_log` | 7.565 | 7.357 | 5.850 | 33.50 | -0.241 [-0.660, +0.135] | 62.9% | 0.766 (0.773) | 22.30 | 2.35 |
| `ridge_hist_behav` | 7.712 | 7.503 | n/a | n/a | -0.094 [-0.546, +0.437] | 68.6% | n/a | n/a | 0.06 |
| `baseline_med28` | 7.715 | 7.673 | n/a | n/a | -0.091 [-0.288, +0.118] | 51.4% | n/a | n/a | n/a |
| `baseline_med7` | 7.806 | 7.708 | n/a | n/a | +0.000 [+0.000, +0.000] | 0.0% | n/a | n/a | n/a |
| `baseline_last` | 8.980 | 8.534 | n/a | n/a | +1.174 [+0.349, +2.075] | 20.0% | n/a | n/a | n/a |

### Head to Head Paired Participant Bootstrap (`Timestral-5M` minus `Chronos-Bolt`)

| Comparison | MAE Diff (95% CI) | MAE Win % | CRPS Diff (95% CI) | CRPS Win % |
|---|---|---:|---|---:|
| `timestral_5m_ctx56_nan` vs `chronos_bolt_tiny_ctx56_nan` | -0.202 [-0.386, -0.042] | 68.6% | -0.107 [-0.219, -0.008] | 62.9% |
| `timestral_5m_ctx56_nan` vs `chronos_bolt_mini_ctx56_nan` | -0.181 [-0.328, -0.037] | 71.4% | -0.082 [-0.181, +0.016] | 62.9% |

## Target: `resting_hr` (3157 scored days across 60 participants)

| Model | Eq. User MAE | Pooled MAE | Eq. User CRPS | Winkler 80 | Diff vs `med7` (95% CI) | Win vs `med7` | 80% Cov (User Med) | Width | Latency (ms) |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| `huber_hist_behav_resid_med7` | 0.925 | 0.954 | n/a | n/a | -0.641 [-0.731, -0.557] | 100.0% | n/a | n/a | 0.21 |
| `huber_hist_resid_med7` | 0.934 | 0.969 | n/a | n/a | -0.633 [-0.718, -0.553] | 100.0% | n/a | n/a | 0.09 |
| `baseline_last` | 0.942 | 0.986 | n/a | n/a | -0.624 [-0.706, -0.548] | 98.3% | n/a | n/a | n/a |
| `ridge_hist_behav` | 0.942 | 0.972 | n/a | n/a | -0.624 [-0.713, -0.541] | 96.7% | n/a | n/a | 0.06 |
| `ridge_hist` | 0.946 | 0.983 | n/a | n/a | -0.620 [-0.705, -0.542] | 98.3% | n/a | n/a | 0.02 |
| `xgb_hist_behav_resid_med7` | 0.955 | 1.001 | n/a | n/a | -0.611 [-0.685, -0.540] | 98.3% | n/a | n/a | 0.58 |
| `timestral_5m_ctx112_nan` | 0.971 | 1.006 | 0.754 | 4.44 | -0.596 [-0.681, -0.516] | 100.0% | 0.767 (0.771) | 3.17 | 9.85 |
| `timestral_5m_ctx56_nan` | 0.973 | 1.010 | 0.756 | 4.47 | -0.594 [-0.680, -0.513] | 100.0% | 0.771 (0.777) | 3.20 | 8.59 |
| `chronos_bolt_mini_ctx112_nan` | 1.002 | 1.048 | 0.783 | 4.71 | -0.564 [-0.648, -0.487] | 98.3% | 0.826 (0.827) | 3.76 | 3.94 |
| `chronos_bolt_mini_ctx56_nan` | 1.006 | 1.052 | 0.787 | 4.74 | -0.560 [-0.646, -0.480] | 100.0% | 0.819 (0.818) | 3.73 | 2.38 |
| `chronos_bolt_tiny_ctx56_nan` | 1.016 | 1.067 | 0.793 | 4.78 | -0.550 [-0.629, -0.475] | 100.0% | 0.813 (0.810) | 3.71 | 2.12 |
| `chronos_bolt_tiny_ctx112_nan` | 1.019 | 1.069 | 0.794 | 4.76 | -0.547 [-0.625, -0.473] | 100.0% | 0.825 (0.819) | 3.77 | 1.84 |
| `baseline_ewma7` | 1.334 | 1.409 | n/a | n/a | -0.233 [-0.264, -0.203] | 100.0% | n/a | n/a | n/a |
| `baseline_med7` | 1.567 | 1.671 | n/a | n/a | +0.000 [+0.000, +0.000] | 0.0% | n/a | n/a | n/a |
| `baseline_ewma14` | 1.570 | 1.649 | n/a | n/a | +0.003 [-0.044, +0.057] | 56.7% | n/a | n/a | n/a |
| `baseline_med28` | 2.092 | 2.161 | n/a | n/a | +0.525 [+0.398, +0.668] | 10.0% | n/a | n/a | n/a |

### Head to Head Paired Participant Bootstrap (`Timestral-5M` minus `Chronos-Bolt`)

| Comparison | MAE Diff (95% CI) | MAE Win % | CRPS Diff (95% CI) | CRPS Win % |
|---|---|---:|---|---:|
| `timestral_5m_ctx112_nan` vs `chronos_bolt_tiny_ctx56_nan` | -0.046 [-0.064, -0.028] | 76.7% | -0.039 [-0.051, -0.027] | 81.7% |
| `timestral_5m_ctx112_nan` vs `chronos_bolt_mini_ctx112_nan` | -0.032 [-0.048, -0.014] | 70.0% | -0.029 [-0.039, -0.019] | 83.3% |

## Target: `nremhr` (1638 scored days across 35 participants)

| Model | Eq. User MAE | Pooled MAE | Eq. User CRPS | Winkler 80 | Diff vs `med7` (95% CI) | Win vs `med7` | 80% Cov (User Med) | Width | Latency (ms) |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| `xgb_hist_behav_resid_med7` | 3.462 | 3.514 | n/a | n/a | -0.284 [-0.406, -0.174] | 82.9% | n/a | n/a | 0.74 |
| `huber_hist_behav_resid_med7` | 3.480 | 3.524 | n/a | n/a | -0.267 [-0.417, -0.118] | 77.1% | n/a | n/a | 0.13 |
| `timestral_5m_ctx112_nan` | 3.504 | 3.582 | 2.765 | 16.66 | -0.243 [-0.408, -0.100] | 68.6% | 0.769 (0.769) | 10.80 | 10.34 |
| `chronos_bolt_mini_ctx112_nan` | 3.505 | 3.574 | 2.768 | 16.65 | -0.242 [-0.394, -0.105] | 74.3% | 0.769 (0.762) | 10.92 | 7.99 |
| `timestral_5m_ctx56_nan` | 3.508 | 3.584 | 2.768 | 16.73 | -0.239 [-0.404, -0.095] | 68.6% | 0.774 (0.773) | 10.83 | 10.47 |
| `huber_hist_resid_med7` | 3.512 | 3.560 | n/a | n/a | -0.235 [-0.342, -0.130] | 77.1% | n/a | n/a | 0.06 |
| `chronos_bolt_mini_ctx56_nan` | 3.513 | 3.577 | 2.771 | 16.60 | -0.234 [-0.385, -0.097] | 74.3% | 0.772 (0.765) | 10.96 | 4.16 |
| `chronos_bolt_tiny_ctx112_nan` | 3.532 | 3.598 | 2.784 | 16.70 | -0.215 [-0.372, -0.071] | 71.4% | 0.752 (0.742) | 10.76 | 6.22 |
| `chronos_bolt_tiny_ctx56_nan` | 3.536 | 3.598 | 2.787 | 16.63 | -0.210 [-0.368, -0.067] | 71.4% | 0.756 (0.742) | 10.77 | 2.86 |
| `ridge_hist` | 3.550 | 3.594 | n/a | n/a | -0.197 [-0.325, -0.069] | 65.7% | n/a | n/a | 0.04 |
| `ridge_hist_behav` | 3.597 | 3.629 | n/a | n/a | -0.150 [-0.334, +0.043] | 62.9% | n/a | n/a | 0.10 |
| `baseline_ewma7` | 3.637 | 3.680 | n/a | n/a | -0.110 [-0.240, +0.008] | 57.1% | n/a | n/a | n/a |
| `baseline_ewma14` | 3.671 | 3.733 | n/a | n/a | -0.076 [-0.181, +0.020] | 65.7% | n/a | n/a | n/a |
| `baseline_med7` | 3.747 | 3.818 | n/a | n/a | +0.000 [+0.000, +0.000] | 0.0% | n/a | n/a | n/a |
| `baseline_med28` | 3.826 | 3.913 | n/a | n/a | +0.080 [-0.042, +0.202] | 45.7% | n/a | n/a | n/a |
| `baseline_last` | 4.224 | 4.258 | n/a | n/a | +0.478 [+0.207, +0.757] | 25.7% | n/a | n/a | n/a |

### Head to Head Paired Participant Bootstrap (`Timestral-5M` minus `Chronos-Bolt`)

| Comparison | MAE Diff (95% CI) | MAE Win % | CRPS Diff (95% CI) | CRPS Win % |
|---|---|---:|---|---:|
| `timestral_5m_ctx112_nan` vs `chronos_bolt_tiny_ctx112_nan` | -0.028 [-0.083, +0.024] | 45.7% | -0.019 [-0.058, +0.018] | 54.3% |
| `timestral_5m_ctx112_nan` vs `chronos_bolt_mini_ctx112_nan` | -0.001 [-0.055, +0.050] | 37.1% | -0.003 [-0.041, +0.033] | 45.7% |

## Subjective EMA Within Person Deviation Correlations (Spearman)

Same day deviation from each participant's personal median physiology vs binary daily EMA mood reports (`RESTED/RELAXED`, `TIRED`, `TENSE/ANXIOUS`, `HAPPY`, `ALERT`, `SAD`).

| Physiology | EMA Item | n | Spearman rho | p value |
|---|---|---:|---:|---:|
| `rmssd` | `RESTED/RELAXED` | 1170 | +0.0117 | 0.68933 |
| `rmssd` | `TIRED` | 1170 | -0.0140 | 0.63217 |
| `rmssd` | `ALERT` | 1170 | -0.0364 | 0.21310 |
| `resting_hr` | `RESTED/RELAXED` | 1999 | +0.0294 | 0.18948 |
| `resting_hr` | `TIRED` | 1999 | +0.0210 | 0.34913 |
| `resting_hr` | `HAPPY` | 1999 | +0.0638 | 0.00430 |
| `resting_hr` | `SAD` | 1999 | -0.0422 | 0.05922 |
| `nremhr` | `RESTED/RELAXED` | 1165 | -0.0438 | 0.13500 |
| `nremhr` | `TIRED` | 1165 | +0.0387 | 0.18660 |
| `nremhr` | `HAPPY` | 1165 | +0.0347 | 0.23599 |
