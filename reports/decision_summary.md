# Autonomic: Offline Validation Decision Summary

Date: 31 December 2026
Datasets: `1000-days-of-hrv` (single participant, 1,057 consecutive calendar dates) and `BUT CGM v1.0.0` (CC BY 4.0, 60 participants across 65 recordings; 966 lightweight CSV files verified against `SHA256SUMS.txt`, raw ECG and ACC HDF5 excluded).
Timestral model: `mistralai/Timestral-5M` (snapshot `bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f`, `timestral==1.0.0` commit `a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff`).

## 1. Executive Decisions

| Decision Question | Verdict | Quantitative Evidence |
|---|---|---|
| Does `Timestral-5M` earn its place over simple baselines (`med7`, `ewma7`, `med28`) and regularized tabular models? | **Conditional yes for probabilistic intervals and regime shifts; no for point MAE alone on long stable series.** | On untouched holdout `night_rmssd` (`n = 196`), `ridge_hist_log` (5.676 ms), `timestral_5m_ctx112_log` (5.715 ms), `baseline_med28` (5.753 ms), and `baseline_ewma7` (5.813 ms) are closely clustered, all beating `baseline_med7` (6.293 ms). On holdout morning `rmssd` (`n = 202`), zero shot `timestral_5m_ctx28_nan` achieved the best MAE (11.929 ms, diff `-1.249` vs `med7`, 95% CI `[-2.370, -0.321]`) and lowest bias (+0.508 ms vs +3.125 to +4.481 ms for Huber models). Across all three holdout targets, zero shot Timestral 80% prediction intervals stayed tightly calibrated (**0.767 to 0.787** coverage) at roughly **11 to 13 ms per CPU call**. |
| Does manual meal logging (`F`) earn its place in the first release alongside exercise (`T`) and wearable physiology (`P`)? | **No for population level overnight forecasting.** | Across 475 nights and 58 participants in `BUT CGM`, adding food logs to training (`H+T+F` minus `H+T`) changed equal participant MAE by only **-0.028 ms** (95% CI `[-0.155, +0.090]`) on overnight RMSSD and **-0.019 bpm** (95% CI `[-0.090, +0.043]`) on overnight HR with Ridge. Adding food on top of wearable physiology (`H+T+F+P` minus `H+T+P`) yielded **-0.010 ms** (`[-0.132, +0.109]`) and **-0.046 bpm** (`[-0.151, +0.048]`). Every model family (Ridge, Huber, XGBoost) and sensitivity check (30 min delay, 60 min delay, 22:00 cutoff, strict and loose QC) crossed zero. |
| What about cold start users with zero prior nights? | **Pre cutoff wearable physiology (`P`) and training (`T`) help substantially; food (`F`) hurts.** | On night 0 (`n = 58` unique participants), population median MAE was **17.774 ms** (RMSSD) and **5.132 bpm** (HR). Adding `T+P` reduced error to **15.659 ms** (`-2.115 ms`) and **3.716 bpm** (`-1.416 bpm`). Adding food (`T+F+P`) degraded both to **18.438 ms** and **3.927 bpm**. |
| Should `Timestral-5M` replace simple rolling summaries on 15 minute pre cutoff physiology? | **No.** | Across 467 nights and 58 participants, Timestral 15 minute forecasts minus simple 2h and 4h rolling medians gave **-0.073 ms** (`[-0.361, +0.180]`) for RMSSD and **+0.042 bpm** (`[-0.032, +0.118]`) for HR. |

## 2. Track A Summary: Longitudinal Forecasting (`1000-days-of-hrv`)

All appendix baselines reproduced exactly on validation `iloc[634:845]` (`2024-09-26` to `2025-04-24`). Model selection was frozen in `reports/frozen_config.json` before touching holdout `iloc[845:1057]` (`2025-04-25` to `2025-11-22`). Holdout was evaluated **once**.

### Holdout Results (Untouched Until Single Shot Evaluation)

| Target (n) | Model | MAE | Bias | Diff vs `med7` | 95% CI | 80% Cov | Width | Latency (ms/call) |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `night_rmssd` (196) | `ridge_hist_log` | **5.676** | +0.840 | -0.617 | [-1.182, -0.116] | n/a | n/a | 0.04 |
| `night_rmssd` (196) | `timestral_5m_ctx112_log` | 5.715 | -0.373 | -0.578 | [-1.110, -0.075] | 0.781 | 18.75 | 12.96 |
| `night_rmssd` (196) | `baseline_med28` | 5.753 | -0.375 | -0.541 | [-0.990, -0.056] | n/a | n/a | n/a |
| `night_rmssd` (196) | `timestral_5m_ctx56_nan` | 5.772 | -0.096 | -0.521 | [-1.019, -0.044] | 0.776 | 18.78 | 10.93 |
| `night_rmssd` (196) | `baseline_ewma7` | 5.813 | -0.140 | -0.480 | [-0.974, -0.043] | n/a | n/a | n/a |
| `night_rmssd` (196) | `baseline_med7` | 6.293 | -0.176 | 0.000 | [0.000, 0.000] | n/a | n/a | n/a |
| `rmssd` (202) | `timestral_5m_ctx28_nan` | **11.929** | +0.508 | -1.249 | [-2.370, -0.321] | 0.767 | 37.94 | 12.95 |
| `rmssd` (202) | `timestral_5m_ctx56_nan` | 12.102 | +0.702 | -1.076 | [-2.255, -0.099] | 0.787 | 37.81 | 12.08 |
| `rmssd` (202) | `baseline_ewma7` | 12.302 | +0.223 | -0.876 | [-1.603, -0.277] | n/a | n/a | n/a |
| `rmssd` (202) | `huber_hist_resid_med7` | 12.569 | +3.125 | -0.609 | [-1.608, +0.173] | n/a | n/a | 0.03 |
| `rmssd` (202) | `baseline_med7` | 13.177 | -0.035 | 0.000 | [0.000, 0.000] | n/a | n/a | n/a |
| `mean_hr` (202) | `huber_hist_raw` | **3.406** | -1.034 | -0.723 | [-1.335, -0.315] | n/a | n/a | 0.08 |
| `mean_hr` (202) | `ridge_hist_resid_med7` | 3.420 | -0.679 | -0.709 | [-1.331, -0.309] | n/a | n/a | 0.04 |
| `mean_hr` (202) | `timestral_5m_ctx56_nan` | 3.452 | -0.203 | -0.677 | [-1.428, -0.147] | 0.777 | 10.37 | 11.16 |
| `mean_hr` (202) | `baseline_ewma7` | 3.766 | +0.041 | -0.363 | [-0.759, -0.077] | n/a | n/a | n/a |
| `mean_hr` (202) | `baseline_med7` | 4.129 | -0.117 | 0.000 | [0.000, 0.000] | n/a | n/a | n/a |

Key Track A lessons:
* **Regime shift resilience**: On morning `rmssd` and `mean_hr`, fitted tabular models picked up noticeable holdout bias (+3.13 to +4.48 ms on `rmssd`, -0.68 to -1.03 bpm on `mean_hr`) because the participant's baseline shifted across 2025. Zero shot `Timestral-5M` and `baseline_ewma7` tracked the shift naturally with near zero bias.
* **Calibration**: `Timestral-5M` native P10 to P90 intervals achieved 76.7% to 78.7% holdout coverage against the nominal 80% target without needing heavy tuning.
* **Hybrid stacking**: Adding Timestral quantiles into Ridge, Huber, or XGBoost did not improve over identical tabular controls without Timestral.
* **Practical latency**: On Apple M4 CPU, steady state inference averaged roughly 11 to 13 ms per forecast in the holdout loop (load time 0.79 s), well within budget for a once daily silent evening forecast.

## 3. Track B Summary: Combined Food, Exercise, and Physiology (`BUT CGM v1.0.0`)

Cohort audit verified **966/966** lightweight CSV files with 0 missing and 0 hash mismatches. At the 20:00 local cutoff with standard beat quality rules (forward QRS adjacency check rejecting gaps and trailing `RR=0` rows, physiological bounds 300 to 2,000 ms, ratio 0.80 to 1.20), the cohort yields **533 clean nights across 58 participants** (median valid 5 minute window fraction: **1.000**), of which **475 nights (58 participants)** have strictly prior night history and **471 nights (58 participants)** also have pre cutoff meals.

* **Cutoff timing reality**: **68.9%** of logged days (457/663) include a meal at or after **20:00** (median last meal hour: **20.83**, 75th percentile **21.83**). Even at **22:00**, **22.8%** of days still contain a later meal.
* **Regression to personal mean dominates**: On both targets, every regularized model (`H`, `H+T`, `H+F`, `H+T+F`, `H+T+P`, `H+T+F+P`) substantially beat the naive shrunk personal median (RMSSD: 11.207 down to ~9.8 to 10.2 ms; HR: 3.349 down to ~2.63 to 2.78 bpm). The largest standardized Ridge coefficients were prior personal baseline (`h_prior_med_*`), previous night reading (`h_prev_*`), and pre cutoff daytime wearable physiology (`p_hr_med_last4h`, `p_rmssd_med_last4h`, `p_rmssd_med_day`).
* **Meal logging adds no consistent gain**: Neither `H+T+F` vs `H+T` nor `H+T+F+P` vs `H+T+P` crossed zero in the right direction consistently across Ridge, Huber, XGBoost, 30 or 60 minute logging delays, 22:00 cutoff, or strict/loose beat quality rules.
* **Caveat for food hypothesis**: Because `BUT CGM` offers only ~8 to 10 days per person, it can only test population level meal effects, not individualized delayed reactions over months. Also, ingestion logging timestamps are absent.

## 4. Recommendations for Open Source Wearables

1. **Ship a lean watch first MVP without mandatory meal logging.** Make food logging optional (for personal pattern journals) rather than a required model input. Do not claim meal forecasting benefits until a longer personal pilot demonstrates incremental error reduction.
2. **Use a dual baseline + zero shot foundation model architecture.** Pair a lightweight `EWMA7` / log space Ridge fallback with `Timestral-5M` (native `NaN` handling, `context_len=56` for HR and `28` to `112` for HRV, log transform on RMSSD). This gives fast, resilient point estimates during regime shifts and usable 80% uncertainty bands out of the box.
3. **Exploit pre cutoff wearable physiology for cold start nights.** When a user has zero prior nights, daytime HR/RMSSD summaries plus completed exercise duration dramatically reduce initial error (`-2.1 ms` RMSSD, `-1.4 bpm` HR). As personal history accumulates, transition weight rapidly to the user's own recent baseline.
4. **Enforce strict beat adjacency before computing 5 minute RMSSD.** Always verify that `RR[i]` matches `QRS[i+1] - QRS[i]` within tolerance in forward interval datasets like `BUT CGM` so gaps and trailing zero rows never corrupt overnight HRV.
5. **Preserve strict local privacy and silent pilot discipline.** Keep raw health logs local and gitignored. Run a 90 night silent personal pilot forecasting at 20:00 (or user bedtime minus 2 hours, since 68.9% eat after 20:00), collecting a 1 to 5 morning readiness rating before revealing any forecast, and keep the product strictly within wellness tracking (no diagnosis, alerts, or medical claims).

## 5. Limitations and Open Items

* `1000-days-of-hrv` represents one individual (`N = 1`) and lacks intraday workout timestamps or meal logs; recording apps changed between development (`hrv4training`, `hrvlogger`) and validation (`hrvlogger`, `camerahrv`).
* `BUT CGM v1.0.0` provides short windows (~10 days per person) with shifted calendar dates and automated QRS detections (raw ECG waveform verification against a hand annotated sample was not run in this CSV only pass).
* Subjective recovery ratings and causal intervention effects remain unmeasured offline and require the prospective personal pilot.

## 6. Verification and Reproducibility

* Environment manifest: `reports/environment_manifest.json`
* Appendix verification: `reports/appendix_verification.json` (`103001`: 14 verified files, 10 sleep windows, 85 meals before cutoff, 10 windows with beats; `polar.csv` exact match)
* Dataset audit: `reports/dataset_audit.md` and `reports/data_manifest.json`
* Track A report and JSON: `reports/track_a_report.md` and `reports/track_a_results.json`
* Track B report and JSON: `reports/track_b_report.md` and `reports/track_b_results.json`
* Frozen config and holdout JSON: `reports/frozen_config.json` and `reports/holdout_results.json`
* Automated tests: `pytest -v` (15 passed: midnight crossings, overlap detection, repeated ID grouping, missing day age, HRV gap non bridging, Track A/B/C strict leakage invariance, pilot store gating, and LifeSnaps calendar reindexing)

## 7. Track C Update: Multi User Longitudinal Backtest (`LifeSnaps`, Fitbit Sense)

Zenodo `10.5281/zenodo.7229547` (CC BY 4.0, `daily_fitbit_sema_df_unprocessed.csv`, 71 total participants, 7,973 reindexed daily rows). Full tables are in [track_c_lifesnaps_report.md](track_c_lifesnaps_report.md).

* **Overnight `rmssd` (1,656 scored days across 35 participants)**: zero shot `timestral_5m_ctx56_nan` achieved the **lowest equal user MAE (7.251 ms)**, beating `baseline_med7` by **-0.554 ms** (95% CI `[-0.922, -0.251]`, **80.0% participant win rate**), beating `baseline_ewma7` by **-0.243 ms** (95% CI `[-0.432, -0.067]`), and beating pooled `GroupKFold` Huber, XGBoost, and Ridge models. Native 80% interval coverage was **0.769** overall (user median **0.787**) at **0.26 ms per batched CPU call**.
* **Daily `resting_hr` (3,157 scored days across 60 participants)**: Fitbit `resting_hr` is heavily smoothed internally, so `baseline_last` (0.942 bpm) crushed `med7` (1.567 bpm) and `ewma7` (1.334 bpm). `huber_hist_behav_resid_med7` led at **0.925 bpm** (100% win rate vs `med7`), while zero shot `timestral_5m_ctx112_nan` scored **0.971 bpm** (100% win rate vs `med7`, coverage **0.767**).
* **Overnight `nremhr` (1,638 scored days across 35 participants)**: pooled `xgb_hist_behav_resid_med7` led at **3.462 bpm** (`-0.284` vs `med7`, `-0.175` vs `ewma7`), closely followed by `huber_hist_behav_resid_med7` (**3.480 bpm**) and zero shot `timestral_5m_ctx112_nan` (**3.504 bpm**, coverage **0.769**).
* **Subjective EMA correlations**: same day within person deviations in Fitbit `rmssd`, `resting_hr`, and `nremhr` showed near zero Spearman correlations with binary daily mood reports (`RESTED/RELAXED` rho `+0.012` for `rmssd`, `-0.044` for `nremhr`), reinforcing the need for a dedicated 1 to 5 morning readiness rating in any personal pilot.

## 8. Track D Update: Event Categorization and Gap Imputation (`GabrielRw/timestral-ops`)

Evaluated `GabrielRw/timestral-ops` v0.2.1 (Apache 2.0) running unmodified frozen `Timestral-5M` weights locally on CPU. Full tables are in [track_d_events_report.md](track_d_events_report.md).

* **D1a (`1000-days-of-hrv` binary stressor detection, purged 5 block CV)**: simple `rolling_28d_zscore_logreg` won decisively (**AUROC 0.7011**, PR AUC **0.2402**, Balanced Acc **0.6659**) over `timestral_ops_hybrid` (**0.6141**) and `timestral_ops_pure` (**0.6117**). Low dimensional personal z scores remain strongest for imbalanced yes/no anomaly detection.
* **D1b (`1000-days-of-hrv` 4 class event categorization, episode grouped CV, 86 labeled days across `sick`, `stress`, `travel`, `alcohol`)**: `timestral_ops_hybrid` (full 4 shift, `qconv_out_channels=48`) **won overall** (**Macro F1 0.4576**, **Balanced Acc 0.4589**, **Accuracy 0.5465**), catching **82.4% of sick days** vs 32.4% for rolling z scores (0.3959 Macro F1). Alcohol remained hard to separate (15.4% recall) because single night HRV dips overlap heavily with other stressors.
* **D2 (`BUT CGM` 24h 15 min `(HR, RMSSD)` classification, 5 fold participant grouped CV)**: for `sport_activity_today` (n = 483), summary statistics (`tabular_summary_logreg` AUROC **0.8336**, `xgb` **0.8034**) beat `timestral_ops_hybrid` (**0.7824**) because peak heart rate trivially flags workouts. For `illness_symptoms` (n = 484, 30 positive), all models hovered near chance (**0.528 to 0.565 AUROC**), confirming that single day cross user HRV/HR curves alone cannot diagnose illness.
* **D3 (retrospective 3 day and 7 day interior gap imputation)**: bidirectional `TimestralImputer` beat **both** linear interpolation and forward fill on noisy HRV series (`polar_night_rmssd` 3d: **5.272** vs 5.651 linear / 6.178 ffill, exact **0.800** coverage; `lifesnaps_rmssd` 3d: **7.315** vs 7.950; `lifesnaps_rmssd` 7d: **6.257** vs 7.204, coverage **0.831**), while linear interpolation slightly beat it on Fitbit's already smoothed `resting_hr` (**1.173** vs 1.237).
* **Combined product recommendation**: use **rolling z scores / Timestral quantile surprise** for lightweight anomaly alerts, **bidirectional `TimestralImputer`** for clean retrospective wearable charts (never live causal forecasting), and **`timestral_ops_hybrid`** specifically for multi day **event shape categorization** once a user has collected tagged episodes (not cross user illness diagnosis).
