# Autonomic: Track C Multi User Longitudinal Backtest (LifeSnaps)

Dataset: `LifeSnaps` (Fitbit Sense, Zenodo `10.5281/zenodo.7229547`, CC BY 4.0). File: `daily_fitbit_sema_df_unprocessed.csv` (SHA256 verified locally). Zero `rmssd` sentinel values masked to `NaN`; every participant reindexed onto a consecutive daily calendar so gaps remain explicit.
Evaluation: equal weight per participant MAE (primary) and pooled row MAE across identical eligible days for participants with at least 10 scored days. Paired bootstrap: 5,000 participant resamples (95% CI). Cross user tabular models use 5 fold `GroupKFold` by participant ID.

## Target: `rmssd` (1656 scored days across 35 participants)

| Model | Eq. User MAE | Pooled MAE | Bias | Diff vs `med7` (95% CI) | Win vs `med7` | Diff vs `ewma7` (95% CI) | 80% Cov (User Med) | Width | Latency (ms) |
|---|---:|---:|---:|---|---:|---|---|---:|---:|
| `timestral_5m_ctx56_nan` | 7.251 | 7.097 | -0.134 | -0.554 [-0.922, -0.251] | 80.0% | -0.243 [-0.432, -0.067] | 0.769 (0.787) | 21.28 | 0.26 |
| `timestral_5m_ctx56_log` | 7.276 | 7.124 | -0.486 | -0.530 [-0.917, -0.206] | 80.0% | -0.219 [-0.427, -0.020] | 0.772 (0.773) | 21.69 | 0.28 |
| `timestral_5m_ctx112_log` | 7.279 | 7.133 | -0.521 | -0.527 [-0.921, -0.196] | 77.1% | -0.216 [-0.434, -0.010] | 0.772 (0.773) | 21.57 | 0.57 |
| `huber_hist_behav_resid_med7` | 7.336 | 7.163 | -0.020 | -0.470 [-0.695, -0.267] | 80.0% | -0.159 [-0.290, -0.016] | n/a | n/a | 0.05 |
| `huber_hist_resid_med7` | 7.353 | 7.192 | -0.081 | -0.452 [-0.687, -0.250] | 80.0% | -0.141 [-0.237, -0.038] | n/a | n/a | 0.03 |
| `xgb_hist_behav_resid_med7` | 7.444 | 7.309 | -0.037 | -0.362 [-0.538, -0.189] | 74.3% | -0.051 [-0.235, +0.165] | n/a | n/a | 0.34 |
| `baseline_ewma7` | 7.495 | 7.298 | +0.020 | -0.311 [-0.569, -0.082] | 71.4% | +0.000 [+0.000, +0.000] | n/a | n/a | n/a |
| `baseline_ewma14` | 7.510 | 7.370 | -0.005 | -0.295 [-0.469, -0.134] | 71.4% | +0.016 [-0.118, +0.186] | n/a | n/a | n/a |
| `ridge_hist` | 7.531 | 7.342 | -1.496 | -0.275 [-0.683, +0.114] | 71.4% | +0.036 [-0.179, +0.285] | n/a | n/a | 0.02 |
| `ridge_hist_behav` | 7.712 | 7.503 | -1.489 | -0.094 [-0.546, +0.437] | 68.6% | +0.217 [-0.136, +0.679] | n/a | n/a | 0.04 |
| `baseline_med28` | 7.715 | 7.673 | -0.138 | -0.091 [-0.288, +0.118] | 51.4% | +0.220 [-0.071, +0.544] | n/a | n/a | n/a |
| `baseline_med7` | 7.806 | 7.708 | +0.257 | +0.000 [+0.000, +0.000] | 0.0% | +0.311 [+0.082, +0.569] | n/a | n/a | n/a |
| `baseline_last` | 8.980 | 8.534 | +0.008 | +1.174 [+0.349, +2.075] | 20.0% | +1.485 [+0.820, +2.248] | n/a | n/a | n/a |

## Target: `resting_hr` (3157 scored days across 60 participants)

| Model | Eq. User MAE | Pooled MAE | Bias | Diff vs `med7` (95% CI) | Win vs `med7` | Diff vs `ewma7` (95% CI) | 80% Cov (User Med) | Width | Latency (ms) |
|---|---:|---:|---:|---|---:|---|---|---:|---:|
| `huber_hist_behav_resid_med7` | 0.925 | 0.954 | -0.006 | -0.641 [-0.731, -0.557] | 100.0% | -0.408 [-0.472, -0.346] | n/a | n/a | 0.05 |
| `huber_hist_resid_med7` | 0.934 | 0.969 | -0.013 | -0.633 [-0.718, -0.553] | 100.0% | -0.400 [-0.461, -0.342] | n/a | n/a | 0.03 |
| `baseline_last` | 0.942 | 0.986 | -0.016 | -0.624 [-0.706, -0.548] | 98.3% | -0.391 [-0.451, -0.335] | n/a | n/a | n/a |
| `ridge_hist_behav` | 0.942 | 0.972 | +0.012 | -0.624 [-0.713, -0.541] | 96.7% | -0.391 [-0.455, -0.331] | n/a | n/a | 0.02 |
| `ridge_hist` | 0.946 | 0.983 | +0.004 | -0.620 [-0.705, -0.542] | 98.3% | -0.388 [-0.448, -0.330] | n/a | n/a | 0.01 |
| `xgb_hist_behav_resid_med7` | 0.955 | 1.001 | -0.007 | -0.611 [-0.685, -0.540] | 98.3% | -0.378 [-0.430, -0.328] | n/a | n/a | 0.15 |
| `timestral_5m_ctx112_nan` | 0.971 | 1.006 | -0.032 | -0.596 [-0.681, -0.516] | 100.0% | -0.363 [-0.427, -0.304] | 0.767 (0.771) | 3.17 | 0.74 |
| `timestral_5m_ctx56_nan` | 0.973 | 1.010 | -0.032 | -0.594 [-0.680, -0.513] | 100.0% | -0.361 [-0.425, -0.301] | 0.771 (0.777) | 3.20 | 0.54 |
| `baseline_ewma7` | 1.334 | 1.409 | -0.038 | -0.233 [-0.264, -0.203] | 100.0% | +0.000 [+0.000, +0.000] | n/a | n/a | n/a |
| `baseline_med7` | 1.567 | 1.671 | -0.071 | +0.000 [+0.000, +0.000] | 0.0% | +0.233 [+0.203, +0.264] | n/a | n/a | n/a |
| `baseline_ewma14` | 1.570 | 1.649 | -0.038 | +0.003 [-0.044, +0.057] | 56.7% | +0.236 [+0.199, +0.277] | n/a | n/a | n/a |
| `baseline_med28` | 2.092 | 2.161 | -0.071 | +0.525 [+0.398, +0.668] | 10.0% | +0.758 [+0.637, +0.892] | n/a | n/a | n/a |

## Target: `nremhr` (1638 scored days across 35 participants)

| Model | Eq. User MAE | Pooled MAE | Bias | Diff vs `med7` (95% CI) | Win vs `med7` | Diff vs `ewma7` (95% CI) | 80% Cov (User Med) | Width | Latency (ms) |
|---|---:|---:|---:|---|---:|---|---|---:|---:|
| `xgb_hist_behav_resid_med7` | 3.462 | 3.514 | -0.406 | -0.284 [-0.406, -0.174] | 82.9% | -0.175 [-0.307, -0.047] | n/a | n/a | 0.22 |
| `huber_hist_behav_resid_med7` | 3.480 | 3.524 | -0.410 | -0.267 [-0.417, -0.118] | 77.1% | -0.157 [-0.299, -0.006] | n/a | n/a | 0.04 |
| `timestral_5m_ctx112_nan` | 3.504 | 3.582 | -0.257 | -0.243 [-0.408, -0.100] | 68.6% | -0.133 [-0.237, -0.037] | 0.769 (0.769) | 10.80 | 0.58 |
| `timestral_5m_ctx56_nan` | 3.508 | 3.584 | -0.282 | -0.239 [-0.404, -0.095] | 68.6% | -0.129 [-0.235, -0.031] | 0.774 (0.773) | 10.83 | 0.39 |
| `huber_hist_resid_med7` | 3.512 | 3.560 | -0.435 | -0.235 [-0.342, -0.130] | 77.1% | -0.125 [-0.221, -0.037] | n/a | n/a | 0.02 |
| `ridge_hist` | 3.550 | 3.594 | +0.016 | -0.197 [-0.325, -0.069] | 65.7% | -0.087 [-0.190, +0.013] | n/a | n/a | 0.01 |
| `ridge_hist_behav` | 3.597 | 3.629 | +0.063 | -0.150 [-0.334, +0.043] | 62.9% | -0.040 [-0.216, +0.147] | n/a | n/a | 0.02 |
| `baseline_ewma7` | 3.637 | 3.680 | -0.016 | -0.110 [-0.240, +0.008] | 57.1% | +0.000 [+0.000, +0.000] | n/a | n/a | n/a |
| `baseline_ewma14` | 3.671 | 3.733 | -0.002 | -0.076 [-0.181, +0.020] | 65.7% | +0.034 [-0.024, +0.094] | n/a | n/a | n/a |
| `baseline_med7` | 3.747 | 3.818 | -0.537 | +0.000 [+0.000, +0.000] | 0.0% | +0.110 [-0.008, +0.240] | n/a | n/a | n/a |
| `baseline_med28` | 3.826 | 3.913 | -0.578 | +0.080 [-0.042, +0.202] | 45.7% | +0.190 [+0.041, +0.336] | n/a | n/a | n/a |
| `baseline_last` | 4.224 | 4.258 | -0.016 | +0.478 [+0.207, +0.757] | 25.7% | +0.588 [+0.398, +0.791] | n/a | n/a | n/a |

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
