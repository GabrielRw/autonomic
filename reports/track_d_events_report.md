# Autonomic: Track D Event Categorization and Gap Imputation (`timestral-ops`)

Library: `GabrielRw/timestral-ops` v0.2.1 (Apache 2.0, commit `ea3727b1d693e161ba740e7473d1f3f25bc2f7ae`) running unmodified frozen `mistralai/Timestral-5M` weights (`bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f`) locally on CPU.
Configuration: frozen dual causal dense views extracted once per dataset and reused across presets and labels while fitting quantile PPV convolutions, raw multiscale convolutions, block scalers, and LOO heads strictly inside each fold training split. `D1a` and `D2` used `shifts=(0, 16)` with `qconv_out_channels=16` for fast CPU turnaround; `D1b` used full `shifts=(0, 8, 16, 24)` with `qconv_out_channels=48`.
Note on causal separation: Track D1 and D2 use strictly causal windows or same day completed 24 hour traces with purged or grouped cross validation. Track D3 bidirectional imputation is evaluated strictly for **retrospective historical gap filling**, never live causal forecasting.

## D1a. `1000-days-of-hrv`: Binary Stressor Detection (5 Block Chronological CV, 7 Day Purge Gap)

| Model | n | Stressors | AUROC | PR AUC | Balanced Acc | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `rolling_28d_zscore_logreg` | 1030 | 91 | **0.7011** | **0.2402** | **0.6659** | 0.46 |
| `tabular_window_xgb` | 1030 | 91 | 0.6364 | 0.2128 | 0.6213 | 0.88 |
| `tabular_window_logreg` | 1030 | 91 | 0.6279 | 0.2140 | 0.6002 | 0.35 |
| `timestral_ops_hybrid` | 1030 | 91 | 0.6141 | 0.1353 | 0.5018 | 52.08 |
| `timestral_ops_pure` | 1030 | 91 | 0.6117 | 0.1506 | 0.5113 | 83.34 |

## D1b. `1000-days-of-hrv`: 4 Class Event Categorization (Episode Grouped CV, 5 Folds)

Classes and contiguous episode counts: `{'sick': 23, 'stress': 23, 'travel': 14, 'alcohol': 13}`

| Model | n | Macro F1 | Balanced Acc | Accuracy | Per Class Recall | Time (s) |
|---|---:|---:|---:|---:|---|---:|
| `timestral_ops_hybrid` | 86 | **0.4576** | **0.4589** | **0.5465** | `{'sick': 0.824, 'stress': 0.458, 'travel': 0.400, 'alcohol': 0.154}` | 11.20 |
| `rolling_28d_zscore_logreg` | 86 | 0.3959 | 0.4224 | 0.4070 | `{'sick': 0.324, 'stress': 0.458, 'travel': 0.600, 'alcohol': 0.308}` | 0.10 |
| `timestral_ops_pure` | 86 | 0.3862 | 0.3947 | 0.4884 | `{'sick': 0.735, 'stress': 0.500, 'travel': 0.267, 'alcohol': 0.077}` | 4.20 |
| `tabular_window_logreg` | 86 | 0.3608 | 0.3750 | 0.3721 | `{'sick': 0.324, 'stress': 0.458, 'travel': 0.333, 'alcohol': 0.385}` | 0.10 |

## D2. `BUT CGM`: 24 Hour 15 Minute `(HR, RMSSD)` Classification (5 Fold Participant Grouped CV)

### Target: `sport_activity_today`

| Model | n | Positive | AUROC | PR AUC | Balanced Acc | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `tabular_summary_logreg` | 483 | 273 | **0.8336** | **0.8768** | 0.7753 | 0.03 |
| `tabular_summary_xgb` | 483 | 273 | 0.8034 | 0.8479 | **0.7802** | 0.13 |
| `timestral_ops_hybrid` | 483 | 273 | 0.7824 | 0.8304 | 0.7099 | 99.96 |
| `timestral_ops_pure` | 483 | 273 | 0.6902 | 0.7400 | 0.6505 | 6.04 |

### Target: `illness_symptoms`

| Model | n | Positive | AUROC | PR AUC | Balanced Acc | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `timestral_ops_hybrid` | 484 | 30 | **0.5649** | 0.0795 | 0.5000 | 185.76 |
| `tabular_summary_xgb` | 484 | 30 | 0.5634 | 0.0773 | 0.5248 | 0.43 |
| `tabular_summary_logreg` | 484 | 30 | 0.5559 | 0.0810 | **0.5636** | 0.09 |
| `timestral_ops_pure` | 484 | 30 | 0.5278 | **0.0995** | 0.5167 | 19.57 |

## D3. Retrospective Interior Gap Imputation (3 Day and 7 Day Gaps)

| Dataset | Gap | Windows | Forward Fill MAE | Linear Interp MAE | Timestral Fwd MAE (80% Cov) | Timestral Bidir MAE (80% Cov) |
|---|---|---:|---:|---:|---|---|
| `polar_night_rmssd` | `gap_3d` | 30 | 6.178 | 5.651 | 5.869 | **5.272** (0.800) |
| `polar_night_rmssd` | `gap_7d` | 30 | 6.390 | 5.795 | **5.314** | 5.329 (0.733) |
| `lifesnaps_rmssd` | `gap_3d` | 26 | 9.349 | 7.950 | 8.559 | **7.315** (0.692) |
| `lifesnaps_rmssd` | `gap_7d` | 11 | 9.000 | 7.204 | 7.662 | **6.257** (0.831) |
| `lifesnaps_resting_hr` | `gap_3d` | 30 | 1.874 | **1.173** | 1.817 | 1.237 (0.789) |
| `lifesnaps_resting_hr` | `gap_7d` | 20 | 2.227 | **1.252** | 2.203 | 1.322 (0.871) |

## Key Engineering Note

* In `timestral_ops/encoder.py`, `QuantileConvFeatureExtractor.transform` does not currently carry `@torch.inference_mode()`. Adding that decorator avoids autograd graph overhead on large CPU runs and is a clean upstream improvement for `GabrielRw/timestral-ops`.
