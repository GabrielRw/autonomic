# Vitalstral Recovery: Track B Food, Training, and Physiology Ablations

Dataset: `BUT CGM v1.0.0` (CC BY 4.0). All cross validation folds are grouped strictly by 3 digit participant ID so repeated recordings for participants 154 and 155 always stay in the same fold.
Metric: equal weight per participant MAE (lower is better). Uncertainty: paired participant bootstrap with 5,000 resamples (95% CI).

## Target: `target_rmssd_5m_med` (475 nights across 58 participants, log transform: True)

| Model | Feature block | Equal participant MAE | Diff vs shrunk median | 95% CI |
|---|---|---:|---:|---|
| `baseline` | `baseline_shrunk_med` | 11.207 | 0.000 | n/a |
| `ridge` | `H` | 10.232 | -0.975 | [-1.724, -0.277] |
| `ridge` | `H+T` | 10.116 | -1.092 | [-1.917, -0.295] |
| `ridge` | `H+F` | 10.060 | -1.147 | [-2.008, -0.353] |
| `ridge` | `H+T+F` | 10.087 | -1.120 | [-1.975, -0.318] |
| `ridge` | `H+T+P` | 10.156 | -1.051 | [-1.831, -0.310] |
| `ridge` | `H+T+F+P` | 10.146 | -1.061 | [-1.834, -0.320] |
| `huber` | `H` | 9.906 | -1.301 | [-2.268, -0.387] |
| `huber` | `H+T` | 9.966 | -1.241 | [-2.193, -0.337] |
| `huber` | `H+F` | 10.030 | -1.178 | [-2.160, -0.252] |
| `huber` | `H+T+F` | 10.016 | -1.191 | [-2.125, -0.299] |
| `huber` | `H+T+P` | 10.181 | -1.026 | [-1.778, -0.300] |
| `huber` | `H+T+F+P` | 10.232 | -0.975 | [-1.708, -0.239] |
| `xgb` | `H` | 9.914 | -1.293 | [-2.308, -0.360] |
| `xgb` | `H+T` | 9.890 | -1.317 | [-2.319, -0.403] |
| `xgb` | `H+F` | 9.856 | -1.351 | [-2.367, -0.419] |
| `xgb` | `H+T+F` | 9.793 | -1.414 | [-2.406, -0.501] |
| `xgb` | `H+T+P` | 9.958 | -1.249 | [-2.278, -0.346] |
| `xgb` | `H+T+F+P` | 9.898 | -1.309 | [-2.324, -0.415] |

### Key Decision Contrasts (Ridge, Huber, XGBoost)

| Model | Contrast | MAE A | MAE B | Diff (A minus B) | 95% CI |
|---|---|---:|---:|---:|---|
| `ridge` | `food_over_HT_(H+T+F_minus_H+T)` | 10.087 | 10.116 | -0.028 | [-0.155, +0.090] |
| `ridge` | `food_over_HTP_(H+T+F+P_minus_H+T+P)` | 10.146 | 10.156 | -0.010 | [-0.132, +0.109] |
| `ridge` | `training_over_H_(H+T_minus_H)` | 10.116 | 10.232 | -0.117 | [-0.394, +0.097] |
| `ridge` | `phys_over_HT_(H+T+P_minus_H+T)` | 10.156 | 10.116 | +0.041 | [-0.196, +0.288] |
| `huber` | `food_over_HT_(H+T+F_minus_H+T)` | 10.016 | 9.966 | +0.050 | [-0.118, +0.222] |
| `huber` | `food_over_HTP_(H+T+F+P_minus_H+T+P)` | 10.232 | 10.181 | +0.051 | [-0.136, +0.242] |
| `huber` | `training_over_H_(H+T_minus_H)` | 9.966 | 9.906 | +0.060 | [-0.057, +0.192] |
| `huber` | `phys_over_HT_(H+T+P_minus_H+T)` | 10.181 | 9.966 | +0.215 | [-0.140, +0.641] |
| `xgb` | `food_over_HT_(H+T+F_minus_H+T)` | 9.793 | 9.890 | -0.097 | [-0.231, +0.044] |
| `xgb` | `food_over_HTP_(H+T+F+P_minus_H+T+P)` | 9.898 | 9.958 | -0.060 | [-0.163, +0.043] |
| `xgb` | `training_over_H_(H+T_minus_H)` | 9.890 | 9.914 | -0.024 | [-0.099, +0.051] |
| `xgb` | `phys_over_HT_(H+T+P_minus_H+T)` | 9.958 | 9.890 | +0.068 | [-0.113, +0.255] |

### Sensitivity Checks (Ridge, `H+T+F` minus `H+T` and `H+T+F+P` minus `H+T+P`)

| Sensitivity | Nights | Participants | Food over H+T diff (95% CI) | Food over H+T+P diff (95% CI) |
|---|---:|---:|---|---|
| `delay30m` | 475 | 58 | -0.054 [-0.171, +0.058] | -0.039 [-0.142, +0.063] |
| `delay60m` | 475 | 58 | -0.050 [-0.186, +0.081] | -0.044 [-0.160, +0.068] |
| `cutoff22` | 439 | 58 | -0.033 [-0.177, +0.098] | -0.014 [-0.090, +0.063] |
| `strict_qc` | 453 | 57 | -0.049 [-0.172, +0.062] | -0.045 [-0.166, +0.065] |
| `loose_qc` | 482 | 58 | -0.034 [-0.256, +0.168] | +0.026 [-0.181, +0.221] |

## Target: `target_hr_med` (475 nights across 58 participants, log transform: False)

| Model | Feature block | Equal participant MAE | Diff vs shrunk median | 95% CI |
|---|---|---:|---:|---|
| `baseline` | `baseline_shrunk_med` | 3.349 | 0.000 | n/a |
| `ridge` | `H` | 2.724 | -0.625 | [-0.955, -0.327] |
| `ridge` | `H+T` | 2.784 | -0.565 | [-0.907, -0.254] |
| `ridge` | `H+F` | 2.779 | -0.570 | [-0.914, -0.260] |
| `ridge` | `H+T+F` | 2.765 | -0.584 | [-0.933, -0.276] |
| `ridge` | `H+T+P` | 2.717 | -0.632 | [-0.971, -0.330] |
| `ridge` | `H+T+F+P` | 2.671 | -0.678 | [-1.031, -0.358] |
| `huber` | `H` | 2.667 | -0.682 | [-1.015, -0.379] |
| `huber` | `H+T` | 2.718 | -0.631 | [-0.981, -0.324] |
| `huber` | `H+F` | 2.740 | -0.610 | [-0.965, -0.290] |
| `huber` | `H+T+F` | 2.771 | -0.578 | [-0.936, -0.256] |
| `huber` | `H+T+P` | 2.633 | -0.716 | [-1.054, -0.408] |
| `huber` | `H+T+F+P` | 2.698 | -0.651 | [-1.007, -0.327] |
| `xgb` | `H` | 2.765 | -0.584 | [-0.917, -0.286] |
| `xgb` | `H+T` | 2.715 | -0.634 | [-0.988, -0.322] |
| `xgb` | `H+F` | 2.772 | -0.577 | [-0.910, -0.284] |
| `xgb` | `H+T+F` | 2.707 | -0.642 | [-0.999, -0.331] |
| `xgb` | `H+T+P` | 2.690 | -0.659 | [-1.014, -0.344] |
| `xgb` | `H+T+F+P` | 2.700 | -0.649 | [-1.002, -0.339] |

### Key Decision Contrasts (Ridge, Huber, XGBoost)

| Model | Contrast | MAE A | MAE B | Diff (A minus B) | 95% CI |
|---|---|---:|---:|---:|---|
| `ridge` | `food_over_HT_(H+T+F_minus_H+T)` | 2.765 | 2.784 | -0.019 | [-0.090, +0.043] |
| `ridge` | `food_over_HTP_(H+T+F+P_minus_H+T+P)` | 2.671 | 2.717 | -0.046 | [-0.151, +0.048] |
| `ridge` | `training_over_H_(H+T_minus_H)` | 2.784 | 2.724 | +0.060 | [-0.041, +0.168] |
| `ridge` | `phys_over_HT_(H+T+P_minus_H+T)` | 2.717 | 2.784 | -0.067 | [-0.169, +0.035] |
| `huber` | `food_over_HT_(H+T+F_minus_H+T)` | 2.771 | 2.718 | +0.053 | [-0.004, +0.126] |
| `huber` | `food_over_HTP_(H+T+F+P_minus_H+T+P)` | 2.698 | 2.633 | +0.065 | [-0.017, +0.147] |
| `huber` | `training_over_H_(H+T_minus_H)` | 2.718 | 2.667 | +0.051 | [-0.052, +0.156] |
| `huber` | `phys_over_HT_(H+T+P_minus_H+T)` | 2.633 | 2.718 | -0.085 | [-0.198, +0.025] |
| `xgb` | `food_over_HT_(H+T+F_minus_H+T)` | 2.707 | 2.715 | -0.008 | [-0.040, +0.024] |
| `xgb` | `food_over_HTP_(H+T+F+P_minus_H+T+P)` | 2.700 | 2.690 | +0.011 | [-0.012, +0.033] |
| `xgb` | `training_over_H_(H+T_minus_H)` | 2.715 | 2.765 | -0.050 | [-0.096, -0.001] |
| `xgb` | `phys_over_HT_(H+T+P_minus_H+T)` | 2.690 | 2.715 | -0.026 | [-0.112, +0.069] |

### Sensitivity Checks (Ridge, `H+T+F` minus `H+T` and `H+T+F+P` minus `H+T+P`)

| Sensitivity | Nights | Participants | Food over H+T diff (95% CI) | Food over H+T+P diff (95% CI) |
|---|---:|---:|---|---|
| `delay30m` | 475 | 58 | -0.024 [-0.093, +0.035] | +0.022 [-0.014, +0.060] |
| `delay60m` | 475 | 58 | +0.005 [-0.060, +0.062] | +0.027 [-0.019, +0.078] |
| `cutoff22` | 439 | 58 | -0.022 [-0.086, +0.035] | +0.012 [-0.110, +0.128] |
| `strict_qc` | 453 | 57 | +0.023 [-0.040, +0.090] | +0.013 [-0.026, +0.055] |
| `loose_qc` | 482 | 58 | +0.022 [-0.014, +0.068] | +0.035 [-0.006, +0.079] |

## Timestral 5M Pre Cutoff 15 Minute Physiology Check

* Evaluated nights: **467** across **58** participants
* `target_rmssd_5m_med`: Timestral minus rolling = **-0.073** [-0.361, +0.180]; Combined minus rolling = **+0.032** [-0.073, +0.128]
* `target_hr_med`: Timestral minus rolling = **+0.042** [-0.032, +0.118]; Combined minus rolling = **-0.001** [-0.050, +0.050]
