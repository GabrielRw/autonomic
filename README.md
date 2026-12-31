# Autonomic

Offline validation and forecasting benchmark for open source wearables. Evaluates whether `mistralai/Timestral-5M`, exercise logs, wearable daytime physiology, and meal logging improve next night HRV and resting heart rate forecasts over simple personal baselines.

## Quick Summary

* **Track A (`1000-days-of-hrv`, single participant, 1,057 days)**: On the single shot holdout (`2025-04-25` to `2025-11-22`), zero shot `Timestral-5M` outperformed `med7` on all three targets (`night_rmssd` 5.715 vs 6.293 ms, morning `rmssd` 11.929 vs 13.177 ms, morning `mean_hr` 3.452 vs 4.129 bpm), stayed well calibrated (76.7% to 78.7% coverage for 80% intervals), and avoided the regime shift bias seen in fitted linear models. A simple `EWMA7` baseline captured most of the point error improvement on `night_rmssd` and `rmssd`.
* **Track B (`BUT CGM v1.0.0`, 58 clean participants, 475 nights with history)**: Adding manual meal logs did **not** reliably improve population level overnight RMSSD or HR forecasting beyond training or wearable physiology across any model family or sensitivity check (30/60 minute logging delays, 22:00 cutoff, strict/loose QC). On cold start night 0 (58 participants), pre cutoff wearable physiology plus exercise improved MAE noticeably while meal logs hurt.
* **Key product timing finding**: **68.9%** of logged days in `BUT CGM` include a meal at or after 20:00 local time (median last meal hour: 20.83).

* **Track C (`LifeSnaps`, Fitbit Sense, 71 participants, 4+ months)**: Across 35 users and 1,656 scored overnight `rmssd` days, zero shot `Timestral-5M` achieved the best equal user MAE (**7.251 ms**), significantly beating `med7` (**-0.554 ms**, 80.0% win rate), `ewma7` (**-0.243 ms**), and pooled `GroupKFold` Huber/XGBoost/Ridge models, with **0.769** coverage for 80% intervals (user median **0.787**) at **0.26 ms** per batched CPU call. On heavily smoothed Fitbit `resting_hr` (60 users, 3,157 days), `huber_hist_behav_resid_med7` led (**0.925 bpm**) alongside `baseline_last` (**0.942 bpm**) and `Timestral-5M` (**0.971 bpm**). On `nremhr` (35 users, 1,638 days), `xgb_hist_behav_resid_med7` led (**3.462 bpm**) ahead of `Timestral-5M` (**3.504 bpm**) and `ewma7` (**3.637 bpm**). See [reports/track_c_lifesnaps_report.md](reports/track_c_lifesnaps_report.md).

* **Track D (`GabrielRw/timestral-ops` v0.2.1, event categorization and gap imputation)**: Evaluated frozen `Timestral-5M` representations on `1000-days-of-hrv` and `BUT CGM` plus bidirectional `TimestralImputer` on `1000-days-of-hrv` and `LifeSnaps`. Highlights: `timestral_ops_hybrid` won 4 class episode grouped event categorization (**Macro F1 0.4576**, **82.4% sick recall** vs 32.4% for rolling z scores), while simple 28 day z scores won binary stressor detection (**AUROC 0.7011** vs 0.6141), simple peak HR summaries won workout detection (**AUROC 0.8336** vs 0.7824), and bidirectional `TimestralImputer` beat linear interpolation and forward fill on noisy HRV gaps (`lifesnaps_rmssd` 7d: **6.257** vs 7.204, 83.1% coverage). See [reports/track_d_events_report.md](reports/track_d_events_report.md).

See [reports/decision_summary.md](reports/decision_summary.md) for full decisions, tables, and recommendations.

## Repository Layout

* `src/autonomic/`: data loaders (`data_polar.py`, `data_but_cgm.py`), beat quality and 5 minute RMSSD (`hrv_signals.py`), metrics and paired bootstrap (`metrics.py`), Track A models (`models_track_a.py`), and Track B features and grouped CV (`features_track_b.py`).
* `scripts/`:
  * `01_download_and_verify.py`: reproduces both handoff appendix checks.
  * `download_but_csvs.py`: downloads the 966 lightweight `BUT CGM` CSVs (strictly excludes binary ECG/ACC HDF5 files) and verifies SHA256 hashes.
  * `02_audit_but_cohort.py`: full cohort coverage funnel, dinner timing, activity coverage, and `reports/dataset_audit.md`.
  * `03_run_track_a.py`: Track A dev/val experiments (holdout untouched) and `reports/track_a_report.md`.
  * `04_run_track_b.py`: Track B grouped CV ablations (`H` through `H+T+F+P`), sensitivities, and Timestral 15 minute physiology check.
  * `05_evaluate_holdout.py`: single shot holdout evaluation using `reports/frozen_config.json`.
  * `06_audit_raw_ecg.py`: spot audit of automated QRS detections against raw 1,000 Hz ECG waveforms on 3 contrasting nights.
  * `07_pilot_demo.py`: offline dry run of the silent personal pilot workflow on synthetic data.
  * `08_run_track_c_lifesnaps.py`: Track C multi user longitudinal backtest on `LifeSnaps` (`rmssd`, `resting_hr`, `nremhr`, and EMA correlations).
  * `09_run_track_d_timestral_ops.py`: Track D event detection, 4 class categorization, and bidirectional gap imputation via `GabrielRw/timestral-ops`.
* `src/autonomic/pilot.py`: local first personal pilot engine with wearable CSV/JSON parsers, bedtime relative evening cutoffs, cold start shrinkage, `Timestral-5M` inference, immutable forecast logging, morning 1 to 5 rating gate, and full local purge.
* `tests/`: unit and invariant tests for midnight crossings, repeated participant ID grouping, missing calendar days, HRV gap non bridging, strict post cutoff leakage, and pilot store gating.
* `reports/`: generated audit, benchmark, environment, and decision reports (no raw health data).

## Privacy

Raw and processed health data (`data/`, `*.csv`, `*.parquet`) plus local caches (`.venv/`, `.cache/`) are strictly excluded via `.gitignore`. Never commit personal or study health records.

## Reproducibility Commands

```bash
.venv/bin/python scripts/01_download_and_verify.py
.venv/bin/python scripts/02_audit_but_cohort.py
.venv/bin/python scripts/03_run_track_a.py
.venv/bin/python scripts/04_run_track_b.py
.venv/bin/python scripts/05_evaluate_holdout.py
.venv/bin/pytest -v
```
