# Vitalstral Recovery: Track A Longitudinal Forecasting Report

Dataset: `1000-days-of-hrv` (1,057 consecutive calendar dates, 2023 to 2025, single participant).
Development period: `2023-01-01` through `2024-09-25`.
Validation period: `2024-09-26` through `2025-04-24`.
Holdout period (untouched during all iterations): `2025-04-25` through `2025-11-22`.

## 1. Development Audit and Date Convention Check

* Recording sources in dev: `{'hrv4training': 425, 'hrvlogger': 186, 'MISSING': 23}`
* Recording sources in val: `{'hrvlogger': 182, 'MISSING': 24, 'camerahrv': 5}`
* Artifact column (dev): `{'nonmissing': 186, 'nonzero': 2, 'max': 1.0}`
* Workout missingness in dev: `{'duration_s_cardio': {'nonmissing': 187, 'pct_missing': 70.5}, 'duration_s_not_cardio': {'nonmissing': 149, 'pct_missing': 76.5}, 'avg_hr_cardio': {'nonmissing': 187, 'pct_missing': 70.5}, 'avg_hr_not_cardio': {'nonmissing': 149, 'pct_missing': 76.5}, 'calories_cardio': {'nonmissing': 187, 'pct_missing': 70.5}, 'calories_not_cardio': {'nonmissing': 149, 'pct_missing': 76.5}}`
* Timestral 5M load time (CPU): **0.79 s**
* Apple M4 10 call microbenchmark: `{'cpu_10calls_ms_per_call': 414.2, 'mps_10calls_ms_per_call': None}`

### Date Alignment Correlations (Development Period Only)

| Lag (days) | Night RMSSD vs cardio duration r | Night RMSSD vs cardio calories r | Morning HR vs cardio duration r | n pairs |
|---|---:|---:|---:|---:|
| lag_0 | -0.0142 | 0.0006 | -0.1188 | 147 |
| lag_1 | 0.0197 | 0.0438 | -0.0908 | 155 |
| lag_2 | 0.1047 | 0.0807 | -0.0903 | 151 |

## 2. Validation Results: `night_rmssd` (n = 200)

| Model | MAE | Bias | Diff vs med7 | 95% CI | 80% Cov | Width | Latency (ms/call) |
|---|---:|---:|---:|---|---:|---:|---:|
| `timestral_5m_ctx112_log` | 5.091 | +0.552 | -0.469 | [-0.910, -0.086] | 0.770 | 14.75 | 154.34 |
| `timestral_5m_ctx56_pastcov` | 5.091 | +0.649 | -0.469 | [-0.911, -0.083] | 0.795 | 15.80 | 232.75 |
| `baseline_ewma7` | 5.097 | +0.287 | -0.463 | [-0.842, -0.143] | n/a | n/a | n/a |
| `timestral_5m_ctx112_nan` | 5.097 | +0.625 | -0.463 | [-0.898, -0.080] | 0.775 | 14.78 | 168.63 |
| `timestral_5m_ctx56_log` | 5.120 | +0.465 | -0.440 | [-0.876, -0.063] | 0.755 | 15.39 | 222.66 |
| `timestral_5m_ctx56_nan` | 5.124 | +0.552 | -0.436 | [-0.875, -0.055] | 0.760 | 15.40 | 215.86 |
| `timestral_5m_ctx56_conformal` | 5.124 | +0.552 | -0.436 | [-0.875, -0.055] | 0.820 | 16.55 | 215.86 |
| `timestral_5m_ctx56_ffill` | 5.130 | +0.350 | -0.430 | [-0.884, -0.033] | 0.755 | 15.20 | 155.42 |
| `timestral_5m_ctx56_multivar` | 5.147 | +0.514 | -0.413 | [-0.839, -0.038] | 0.795 | 15.66 | 188.68 |
| `timestral_5m_ctx28_nan` | 5.212 | +0.342 | -0.348 | [-0.750, -0.008] | 0.765 | 16.09 | 110.55 |
| `timestral_5m_ctx56_allcov` | 5.217 | +0.591 | -0.343 | [-0.772, +0.032] | 0.750 | 15.65 | 479.77 |
| `ridge_hist_log` | 5.274 | +0.976 | -0.286 | [-0.730, +0.092] | n/a | n/a | 0.13 |
| `ridge_hist_train_log` | 5.292 | +1.044 | -0.268 | [-0.759, +0.153] | n/a | n/a | 0.14 |
| `ridge_hist_raw` | 5.329 | +1.173 | -0.231 | [-0.701, +0.171] | n/a | n/a | 0.60 |
| `hybrid_ctl_ridge_hist` | 5.329 | +1.173 | -0.231 | [-0.701, +0.171] | n/a | n/a | 1.18 |
| `ridge_hist_train_raw` | 5.362 | +1.218 | -0.198 | [-0.727, +0.252] | n/a | n/a | 0.22 |
| `hybrid_ctl_ridge_hist_train` | 5.362 | +1.218 | -0.198 | [-0.727, +0.252] | n/a | n/a | 0.53 |
| `ridge_hist_train_resid_med7` | 5.404 | +1.218 | -0.156 | [-0.569, +0.171] | n/a | n/a | 0.17 |
| `hybrid_ts_ridge_hist` | 5.420 | +1.430 | -0.140 | [-0.663, +0.291] | n/a | n/a | 0.52 |
| `ridge_hist_resid_med7` | 5.433 | +1.135 | -0.127 | [-0.483, +0.169] | n/a | n/a | 0.22 |
| `hybrid_ts_ridge_hist_train` | 5.449 | +1.441 | -0.111 | [-0.687, +0.353] | n/a | n/a | 0.40 |
| `huber_hist_train_resid_med7` | 5.485 | +1.644 | -0.075 | [-0.440, +0.188] | n/a | n/a | 0.20 |
| `huber_hist_log` | 5.486 | +1.548 | -0.074 | [-0.616, +0.371] | n/a | n/a | 0.85 |
| `huber_hist_raw` | 5.510 | +1.987 | -0.050 | [-0.540, +0.382] | n/a | n/a | 0.39 |
| `hybrid_ctl_huber_hist` | 5.510 | +1.987 | -0.050 | [-0.540, +0.382] | n/a | n/a | 1.12 |
| `huber_hist_train_raw` | 5.532 | +2.014 | -0.028 | [-0.599, +0.469] | n/a | n/a | 0.28 |
| `hybrid_ctl_huber_hist_train` | 5.532 | +2.014 | -0.028 | [-0.599, +0.469] | n/a | n/a | 2.34 |
| `huber_hist_resid_med7` | 5.549 | +1.506 | -0.011 | [-0.314, +0.215] | n/a | n/a | 0.17 |
| `huber_hist_train_log` | 5.553 | +1.396 | -0.007 | [-0.631, +0.526] | n/a | n/a | 1.17 |
| `hybrid_ts_huber_hist` | 5.555 | +2.068 | -0.005 | [-0.523, +0.439] | n/a | n/a | 1.06 |
| `hybrid_ts_huber_hist_train` | 5.557 | +2.051 | -0.003 | [-0.599, +0.491] | n/a | n/a | 2.81 |
| `baseline_med7` | 5.560 | +0.245 | +0.000 | [+0.000, +0.000] | n/a | n/a | n/a |
| `baseline_med28` | 5.638 | +0.943 | +0.077 | [-0.425, +0.522] | n/a | n/a | n/a |
| `xgb_hist_train_resid_med7` | 5.647 | +1.466 | +0.087 | [-0.289, +0.376] | n/a | n/a | 0.92 |
| `xgb_hist_resid_med7` | 5.705 | +1.458 | +0.145 | [-0.189, +0.444] | n/a | n/a | 0.67 |
| `hybrid_ts_xgb_hist` | 5.739 | +2.570 | +0.179 | [-0.499, +0.753] | n/a | n/a | 4.40 |
| `hybrid_ts_xgb_hist_train` | 5.807 | +2.761 | +0.247 | [-0.513, +0.878] | n/a | n/a | 5.01 |
| `xgb_hist_train_log` | 5.969 | +2.974 | +0.409 | [-0.351, +1.020] | n/a | n/a | 1.79 |
| `xgb_hist_train_raw` | 6.001 | +3.089 | +0.441 | [-0.332, +1.089] | n/a | n/a | 1.68 |
| `hybrid_ctl_xgb_hist_train` | 6.001 | +3.089 | +0.441 | [-0.332, +1.089] | n/a | n/a | 4.07 |
| `xgb_hist_raw` | 6.008 | +3.083 | +0.448 | [-0.245, +1.052] | n/a | n/a | 1.09 |
| `hybrid_ctl_xgb_hist` | 6.008 | +3.083 | +0.448 | [-0.245, +1.052] | n/a | n/a | 2.90 |
| `xgb_hist_log` | 6.018 | +2.975 | +0.458 | [-0.219, +1.044] | n/a | n/a | 1.10 |
| `baseline_last` | 6.440 | +0.130 | +0.880 | [+0.217, +1.413] | n/a | n/a | n/a |

## 2. Validation Results: `rmssd` (n = 183)

| Model | MAE | Bias | Diff vs med7 | 95% CI | 80% Cov | Width | Latency (ms/call) |
|---|---:|---:|---:|---|---:|---:|---:|
| `huber_hist_train_resid_med7` | 12.747 | +0.172 | -0.630 | [-1.057, -0.200] | n/a | n/a | 0.64 |
| `ridge_hist_train_resid_med7` | 12.751 | +0.069 | -0.626 | [-1.462, +0.149] | n/a | n/a | 0.47 |
| `hybrid_ts_huber_hist_train` | 12.762 | +2.151 | -0.615 | [-1.532, +0.227] | n/a | n/a | 0.04 |
| `hybrid_ts_ridge_hist_train` | 12.781 | +1.263 | -0.596 | [-1.587, +0.310] | n/a | n/a | 0.02 |
| `xgb_hist_train_resid_med7` | 12.806 | +0.196 | -0.571 | [-1.252, +0.038] | n/a | n/a | 6.92 |
| `huber_hist_train_raw` | 12.835 | +2.264 | -0.542 | [-1.513, +0.310] | n/a | n/a | 1.31 |
| `hybrid_ctl_huber_hist_train` | 12.847 | +2.846 | -0.530 | [-1.494, +0.352] | n/a | n/a | 0.03 |
| `ridge_hist_train_raw` | 12.868 | +1.150 | -0.509 | [-1.541, +0.386] | n/a | n/a | 13.27 |
| `hybrid_ctl_ridge_hist_train` | 12.871 | +1.631 | -0.506 | [-1.505, +0.421] | n/a | n/a | 0.02 |
| `xgb_hist_train_log` | 12.921 | +0.296 | -0.455 | [-1.358, +0.338] | n/a | n/a | 6.12 |
| `huber_hist_log` | 12.952 | +0.065 | -0.424 | [-1.266, +0.295] | n/a | n/a | 1.39 |
| `xgb_hist_train_raw` | 12.956 | +0.845 | -0.421 | [-1.282, +0.307] | n/a | n/a | 6.13 |
| `ridge_hist_train_log` | 12.959 | +0.044 | -0.418 | [-1.367, +0.408] | n/a | n/a | 0.88 |
| `huber_hist_resid_med7` | 12.971 | -0.356 | -0.405 | [-0.794, -0.034] | n/a | n/a | 0.34 |
| `hybrid_ts_xgb_hist_train` | 12.983 | +1.136 | -0.394 | [-1.423, +0.518] | n/a | n/a | 0.26 |
| `huber_hist_train_log` | 12.996 | +1.272 | -0.381 | [-1.397, +0.479] | n/a | n/a | 3.02 |
| `hybrid_ts_huber_hist` | 13.006 | +0.929 | -0.371 | [-1.169, +0.340] | n/a | n/a | 0.04 |
| `hybrid_ctl_xgb_hist_train` | 13.009 | +1.702 | -0.368 | [-1.342, +0.453] | n/a | n/a | 0.24 |
| `huber_hist_raw` | 13.044 | +0.742 | -0.333 | [-1.153, +0.384] | n/a | n/a | 1.34 |
| `hybrid_ctl_huber_hist` | 13.069 | +1.433 | -0.307 | [-1.149, +0.426] | n/a | n/a | 0.03 |
| `hybrid_ts_ridge_hist` | 13.095 | -0.316 | -0.282 | [-1.085, +0.431] | n/a | n/a | 0.02 |
| `xgb_hist_resid_med7` | 13.118 | +0.297 | -0.258 | [-0.947, +0.384] | n/a | n/a | 3.72 |
| `ridge_hist_resid_med7` | 13.140 | -0.999 | -0.237 | [-0.937, +0.397] | n/a | n/a | 0.46 |
| `ridge_hist_raw` | 13.142 | -0.395 | -0.235 | [-1.080, +0.496] | n/a | n/a | 1.73 |
| `hybrid_ctl_ridge_hist` | 13.189 | -0.024 | -0.188 | [-1.008, +0.546] | n/a | n/a | 0.05 |
| `timestral_5m_ctx28_nan` | 13.197 | -0.683 | -0.180 | [-1.022, +0.595] | 0.743 | 39.92 | 582.67 |
| `ridge_hist_log` | 13.215 | -1.284 | -0.162 | [-0.973, +0.535] | n/a | n/a | 0.26 |
| `timestral_5m_ctx56_pastcov` | 13.218 | -0.458 | -0.159 | [-1.029, +0.670] | 0.760 | 41.18 | 405.48 |
| `xgb_hist_log` | 13.231 | -0.835 | -0.146 | [-1.010, +0.591] | n/a | n/a | 3.39 |
| `hybrid_ctl_xgb_hist` | 13.247 | +0.137 | -0.130 | [-1.020, +0.606] | n/a | n/a | 0.15 |
| `timestral_5m_ctx56_nan` | 13.271 | -0.598 | -0.106 | [-0.922, +0.702] | 0.765 | 39.82 | 211.22 |
| `timestral_5m_ctx56_conformal` | 13.271 | -0.598 | -0.106 | [-0.922, +0.702] | 0.781 | 41.49 | 211.22 |
| `timestral_5m_ctx56_log` | 13.293 | -1.226 | -0.084 | [-0.935, +0.734] | 0.754 | 40.25 | 161.62 |
| `timestral_5m_ctx112_log` | 13.313 | -0.433 | -0.063 | [-0.927, +0.706] | 0.694 | 37.90 | 151.04 |
| `timestral_5m_ctx112_nan` | 13.315 | +0.131 | -0.062 | [-0.929, +0.725] | 0.705 | 37.80 | 163.42 |
| `baseline_ewma7` | 13.332 | -0.020 | -0.045 | [-0.848, +0.635] | n/a | n/a | n/a |
| `timestral_5m_ctx56_multivar` | 13.340 | -0.594 | -0.037 | [-0.869, +0.772] | 0.749 | 40.02 | 131.21 |
| `timestral_5m_ctx56_allcov` | 13.362 | -0.616 | -0.015 | [-0.890, +0.806] | 0.765 | 40.43 | 26.31 |
| `hybrid_ts_xgb_hist` | 13.367 | +0.601 | -0.010 | [-0.976, +0.897] | n/a | n/a | 0.17 |
| `baseline_med7` | 13.377 | -1.249 | +0.000 | [+0.000, +0.000] | n/a | n/a | n/a |
| `xgb_hist_raw` | 13.429 | -0.206 | +0.053 | [-0.779, +0.772] | n/a | n/a | 6.58 |
| `baseline_med28` | 13.626 | -1.262 | +0.249 | [-0.942, +1.539] | n/a | n/a | n/a |
| `timestral_5m_ctx56_ffill` | 13.745 | -1.210 | +0.368 | [-0.459, +1.222] | 0.732 | 39.00 | 151.57 |
| `baseline_last` | 16.480 | +0.163 | +3.104 | [+1.631, +4.714] | n/a | n/a | n/a |

## 2. Validation Results: `mean_hr` (n = 183)

| Model | MAE | Bias | Diff vs med7 | 95% CI | 80% Cov | Width | Latency (ms/call) |
|---|---:|---:|---:|---|---:|---:|---:|
| `huber_hist_raw` | 2.516 | -0.229 | -0.357 | [-0.556, -0.154] | n/a | n/a | 0.03 |
| `ridge_hist_resid_med7` | 2.520 | -0.087 | -0.353 | [-0.542, -0.167] | n/a | n/a | 0.03 |
| `huber_hist_resid_med7` | 2.528 | -0.272 | -0.345 | [-0.497, -0.184] | n/a | n/a | 0.05 |
| `huber_hist_train_raw` | 2.531 | -0.353 | -0.342 | [-0.533, -0.146] | n/a | n/a | 0.04 |
| `ridge_hist_raw` | 2.534 | -0.053 | -0.339 | [-0.538, -0.148] | n/a | n/a | 0.02 |
| `ridge_hist_train_raw` | 2.536 | -0.216 | -0.337 | [-0.527, -0.156] | n/a | n/a | 0.04 |
| `ridge_hist_log` | 2.539 | -0.102 | -0.334 | [-0.531, -0.143] | n/a | n/a | 0.04 |
| `ridge_hist_train_log` | 2.543 | -0.249 | -0.330 | [-0.518, -0.148] | n/a | n/a | 0.03 |
| `hybrid_ts_ridge_hist` | 2.558 | -0.207 | -0.315 | [-0.525, -0.114] | n/a | n/a | 0.02 |
| `ridge_hist_train_resid_med7` | 2.560 | -0.132 | -0.313 | [-0.498, -0.140] | n/a | n/a | 0.02 |
| `huber_hist_train_resid_med7` | 2.562 | -0.221 | -0.311 | [-0.466, -0.152] | n/a | n/a | 0.03 |
| `hybrid_ctl_ridge_hist` | 2.565 | -0.260 | -0.308 | [-0.514, -0.108] | n/a | n/a | 0.06 |
| `hybrid_ts_huber_hist` | 2.579 | -0.423 | -0.294 | [-0.483, -0.091] | n/a | n/a | 0.06 |
| `hybrid_ctl_huber_hist` | 2.583 | -0.462 | -0.290 | [-0.483, -0.088] | n/a | n/a | 0.08 |
| `hybrid_ts_ridge_hist_train` | 2.590 | -0.491 | -0.283 | [-0.491, -0.088] | n/a | n/a | 0.07 |
| `xgb_hist_train_raw` | 2.593 | -0.553 | -0.281 | [-0.460, -0.099] | n/a | n/a | 0.27 |
| `xgb_hist_raw` | 2.596 | -0.442 | -0.278 | [-0.454, -0.093] | n/a | n/a | 0.22 |
| `hybrid_ctl_ridge_hist_train` | 2.601 | -0.535 | -0.272 | [-0.482, -0.074] | n/a | n/a | 0.03 |
| `hybrid_ts_huber_hist_train` | 2.609 | -0.591 | -0.264 | [-0.452, -0.081] | n/a | n/a | 0.06 |
| `hybrid_ctl_huber_hist_train` | 2.616 | -0.649 | -0.257 | [-0.453, -0.067] | n/a | n/a | 0.05 |
| `xgb_hist_train_resid_med7` | 2.618 | -0.315 | -0.255 | [-0.380, -0.127] | n/a | n/a | 0.25 |
| `timestral_5m_ctx56_allcov` | 2.640 | -0.068 | -0.233 | [-0.402, -0.018] | 0.792 | 8.51 | 17.94 |
| `hybrid_ts_xgb_hist` | 2.646 | -0.566 | -0.227 | [-0.420, -0.024] | n/a | n/a | 0.29 |
| `xgb_hist_resid_med7` | 2.651 | -0.229 | -0.222 | [-0.360, -0.085] | n/a | n/a | 0.18 |
| `hybrid_ctl_xgb_hist` | 2.651 | -0.592 | -0.222 | [-0.398, -0.037] | n/a | n/a | 0.27 |
| `timestral_5m_ctx56_pastcov` | 2.656 | -0.090 | -0.217 | [-0.381, -0.015] | 0.820 | 8.84 | 9.96 |
| `timestral_5m_ctx56_nan` | 2.663 | -0.061 | -0.210 | [-0.358, -0.028] | 0.803 | 8.57 | 19.22 |
| `timestral_5m_ctx56_conformal` | 2.663 | -0.061 | -0.210 | [-0.358, -0.028] | 0.803 | 8.91 | 19.22 |
| `timestral_5m_ctx56_log` | 2.666 | -0.093 | -0.207 | [-0.354, -0.025] | 0.798 | 8.57 | 12.64 |
| `hybrid_ts_xgb_hist_train` | 2.667 | -0.621 | -0.207 | [-0.385, -0.015] | n/a | n/a | 0.48 |
| `hybrid_ctl_xgb_hist_train` | 2.669 | -0.716 | -0.205 | [-0.387, -0.026] | n/a | n/a | 0.46 |
| `timestral_5m_ctx56_multivar` | 2.674 | -0.103 | -0.199 | [-0.355, -0.002] | 0.809 | 8.69 | 11.27 |
| `timestral_5m_ctx28_nan` | 2.682 | -0.028 | -0.191 | [-0.339, -0.013] | 0.820 | 8.78 | 9.40 |
| `timestral_5m_ctx112_nan` | 2.691 | -0.196 | -0.182 | [-0.339, -0.005] | 0.798 | 8.31 | 26.50 |
| `timestral_5m_ctx112_log` | 2.695 | -0.226 | -0.178 | [-0.335, -0.001] | 0.798 | 8.31 | 12.40 |
| `timestral_5m_ctx56_ffill` | 2.696 | +0.028 | -0.177 | [-0.351, +0.021] | 0.809 | 8.27 | 21.00 |
| `baseline_ewma7` | 2.700 | +0.006 | -0.173 | [-0.302, -0.046] | n/a | n/a | n/a |
| `baseline_med7` | 2.873 | -0.102 | +0.000 | [+0.000, +0.000] | n/a | n/a | n/a |
| `baseline_med28` | 2.928 | -0.131 | +0.055 | [-0.159, +0.366] | n/a | n/a | n/a |
| `baseline_last` | 3.242 | -0.008 | +0.369 | [+0.038, +0.750] | n/a | n/a | n/a |

## 3. Notes

* Every model was evaluated on identical eligible validation dates per target.
* Paired differences use a 7 day moving block bootstrap with 5,000 resamples; negative values indicate lower MAE than the 7 day median.
* The holdout period starting 2025 to 04 to 25 remained strictly untouched during development and iteration.
