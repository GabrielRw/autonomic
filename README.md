# Autonomic

An open source, leak free offline benchmark and local first silent pilot engine for wearable recovery forecasting, event categorization, and gap imputation. Built on unmodified `mistralai/Timestral-5M` weights and `GabrielRw/timestral-ops` (Apache 2.0), tested across three public wearable datasets totaling 130+ participants and thousands of nights.

![Autonomic Forecasting Benchmark Overview](assets/benchmark_overview.svg)

## At a Glance

| Track | Dataset | Task & Primary Metric | Best Model | Honest Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **Track A** | `1000-days-of-hrv` (Polar, `N = 1`, 1,057 days) | Single shot holdout forecasting (`MAE`, 80% interval coverage) | `ridge_hist_log` (5.676 ms `night_rmssd`), `timestral_5m_ctx28_nan` (11.929 ms `rmssd`), `huber_hist_raw` (3.406 bpm `mean_hr`) | Zero shot `Timestral-5M` stayed tightly calibrated (76.7% to 78.7% coverage) and avoided regime shift bias; `EWMA7` matched most point MAE on stable series |
| **Track B** | `BUT CGM v1.0.0` (1,000 Hz ECG + meals + exercise, `N = 58`, 533 clean nights) | Meal logging incremental value (`H+T` vs `H+T+F`, equal participant `MAE`) | Ridge / Huber / XGBoost ablations | Meal logs added no reliable population level gain (`-0.028 ms`, 95% CI `[-0.155, +0.090]`); **68.9%** of days have meals at or after 20:00; cold start night 0 improved sharply from daytime physiology + workouts |
| **Track C** | `LifeSnaps` (Fitbit Sense, `N = 71`, 4+ months) | Multi user `rmssd`, `resting_hr`, `nremhr` (MAE, decile CRPS, Winkler 80, CPU latency) | **`timestral_5m_ctx56_nan`** (7.251 ms `rmssd`, **5.647 CRPS**, **80.0% win vs `med7`**) | Zero shot `Timestral-5M` (5M) beat `Chronos-Bolt-Tiny` (9M, `-0.202 ms` MAE, `-0.107` CRPS) and `Chronos-Bolt-Mini` (21M, `-0.181 ms` MAE) on `rmssd` and `resting_hr`, tied Mini on `nremhr`; `Chronos-Bolt` ran 2x to 3.5x faster on CPU (`2.25` to `3.38 ms` vs `8.04 ms`/sample) |
| **Track D** | `1000-days-of-hrv`, `BUT CGM`, `LifeSnaps` (`timestral-ops` v0.2.1) | Event detection, 4 class categorization, and retrospective gap imputation | `rolling_28d_zscore_logreg` (binary `AUROC 0.7011`), **`timestral_ops_hybrid`** (4 class `Macro F1 0.4576`, **82.4% `sick` recall**), bidirectional `TimestralImputer` (6.257 ms on 7d `LifeSnaps` HRV gaps) | Simple 28 day z scores beat embeddings for binary anomaly alerts; `timestral-ops` excels at multi day episode shape categorization and HRV gap filling (retrospective only) |

## Key Findings

![Autonomic Ablations, Event Categorization, and Gap Imputation](assets/insights_panel.svg)

* **Foundation model head to head (`Timestral-5M` vs `Chronos-Bolt`):** On `LifeSnaps`, `Timestral-5M` (5M) beat both `amazon/chronos-bolt-tiny` (9M) and `amazon/chronos-bolt-mini` (21M) on overnight `rmssd` (`-0.202 ms` vs Tiny, `-0.181 ms` vs Mini, both 95% CIs strictly below zero) and `resting_hr` (`-0.039` CRPS vs Tiny, `-0.029` CRPS vs Mini, >81% user win rates), tied Mini on `nremhr` (`-0.001 ms`), while `Chronos-Bolt` ran 2x to 3.5x faster per sample on CPU in identical `batch_size = 64` runs (`2.25` to `3.38 ms` vs `8.04 ms`).
* **Multi user generalization works zero shot:** On `LifeSnaps` overnight `rmssd`, unmodified `Timestral-5M` beat every baseline (`last`, `med7`, `med28`, `ewma7`, `ewma14`), both `Chronos-Bolt` models, and every pooled cross user model (`Huber`, `XGBoost`, `Ridge`), winning for 80% of participants vs `med7` with calibrated 80% intervals (0.769 overall, 0.787 user median).
* **Single person stability favors simplicity alongside intervals:** On `1000-days-of-hrv`, `EWMA7` and log space Ridge closely tracked `Timestral-5M` on `night_rmssd` holdout MAE (5.676 to 5.813 ms vs 6.293 ms `med7`). Where `Timestral-5M` pulled ahead was regime shift resilience on morning `rmssd` (+0.508 ms bias vs +3.125 to +4.481 ms for Huber) and calibrated uncertainty bands.
* **Manual meal logging did not earn mandatory placement:** Across 475 nights and 58 participants in `BUT CGM`, food features failed to improve overnight RMSSD or HR beyond training and wearable physiology across Ridge, Huber, XGBoost, 30 or 60 minute logging delays, 22:00 cutoff, and strict or loose beat quality rules. Moreover, 68.9% of logged days include food at or after 20:00 (22.8% at or after 22:00), favoring bedtime relative cutoffs.
* **Cold start night 0 benefits from daytime wearables:** With zero prior nights (`n = 58` unique participants), combining daytime HR/RMSSD summaries with completed exercise lowered error from 17.774 to **15.659 ms** (RMSSD) and from 5.132 to **3.716 bpm** (HR); adding meal logs degraded both.
* **Raw waveform integrity confirmed:** Spot auditing 36 five minute sleep windows across 3 contrasting `BUT CGM` nights (`148001` low outlier, `103001` typical, `114001` high outlier) against raw 1,000 Hz ECG HDF5 waveforms showed **99.93% to 100.0%** QRS peak alignment, **0.9991 to 1.0000** F1 agreement with an independent envelope peak detector, and **0.061 to 0.070 ms** median RMSSD difference.
* **Upstream signal bug caught before modeling:** In `BUT CGM`, `RR[i]` is the forward interval `QRS[i+1] - QRS[i]` (with a trailing `HR=0.00, RR=0` row per daily file). Enforcing forward QRS sample adjacency prevents false beat rejections and guarantees gaps are never bridged.
* **Subjective feelings need dedicated ratings:** Same day within person deviations in `LifeSnaps` Fitbit `rmssd`, `resting_hr`, and `nremhr` showed near zero Spearman correlation with binary EMA mood reports (`RESTED/RELAXED` rho `+0.012` for `rmssd`). The local pilot engine enforces a 1 to 5 morning rating gate before revealing any prior evening forecast.

## Web App (Autonomic Studio)

Install the package locally and launch the offline web app (automatically detects `Timestral-5M` weights in either `.cache/hf` or your standard Hugging Face cache; pass `--download` to fetch weights on first run, or `--no-models` for statistical fallbacks):

```bash
pip install -e .
autonomic-app
```

![Autonomic Studio Local Web App](assets/autonomic_studio.png)

Open `http://127.0.0.1:8765` for a calm two view interface backed by a single **Connect Data** drawer:

* **Today:** blind morning check in (causal bedtime cutoff forecast in raw space with adaptive shrinkage toward `med7`, device source switch warnings, and a 1 to 5 subjective rating gate before revealing the 80% interval), a quick 1 tap daily tag bar, and a 30 day recovery trajectory chart.
* **Insights:** Personal Impact Board (dual channel HRV and RHR surprise estimates with 95% bootstrap CIs, Frozen episode baselines, joint OLS co occurrence adjustment, and automatic prior day Effort tiers `prior_rest_day`, `prior_moderate_effort`, `prior_high_effort` requiring zero manual tagging) with four collapsible secondary panels for **Similar Past Episodes** (exploratory historical context only via `win28` `timestral-ops` 4 stat embeddings or 6D z score cosine fallback), **History Gap Repair** (bidirectional uncertainty bands with CSV export), **Contiguous Episode Scan** (causal 28 day median z score dips), and **Overnight Sleep Curve Lab** (5 minute NOOP `hrSample` and `rrInterval` binning, dropout repair, whole night shape matching, and gated few shot personal prompts).
* **Connect Data drawer:** auto detects macOS NOOP (`ryanbr/noop`) local SQLite storage (`whoop.sqlite`, read only `?mode=ro`), exposes a built in **NOOP Push Protocol v1.0 receiver** (`/api/noop/push`, supporting Android and iOS `replace_window` NDJSON batches with bearer auth, bounded gzip decoding, idempotency, and atomic window replacement), and accepts unified `.csv`, `.json`, `.sqlite`, and `.db` uploads for Garmin, Whoop, and NOOP backups.

![Autonomic Studio Honest Journal](assets/honest_journal.png)

For a minimalist 5 second morning terminal workflow:

```bash
autonomic-checkin --demo
```

For technical integration patterns and compliance guardrails, see [docs/integrations.md](docs/integrations.md). For our companion and upstream analytics proposal for `ryanbr/noop`, see [docs/noop_proposal.md](docs/noop_proposal.md).

## Reports & Artifacts

* [docs/noop_proposal.md](docs/noop_proposal.md): ready to share proposal for `ryanbr/noop` covering external Push Protocol v1.0 integration and four deterministic `StrandAnalytics` upgrades.
* [docs/noop_community_launch.md](docs/noop_community_launch.md): ready to publish `ryanbr/noop` PR body, `r/NoopBand` post, and NOOP Discord draft linked to our verified Swift and Kotlin fork branch.
* [docs/research_findings.md](docs/research_findings.md): verified Tier 1 forecasting, Honest Journal, device provenance, and episode retrieval upgrades alongside Tier 2 directional findings and honest nulls.
* [reports/decision_summary.md](reports/decision_summary.md): executive verdicts, recommendations, and limitations across all 4 tracks.
* [reports/dataset_audit.md](reports/dataset_audit.md): SHA256 verification of all 966 lightweight `BUT CGM` CSVs, joint coverage funnel, dinner timing, and dataset comparison.
* [reports/ecg_audit_report.md](reports/ecg_audit_report.md): raw 1,000 Hz ECG spot audit across 3 contrasting nights.
* [reports/track_a_report.md](reports/track_a_report.md): Track A longitudinal validation results (holdout JSON in [reports/holdout_results.json](reports/holdout_results.json)).
* [reports/track_b_report.md](reports/track_b_report.md): Track B `H`, `T`, `F`, `P` ablations, cutoff and delay sensitivities, and Timestral 15 minute physiology check.
* [reports/track_c_lifesnaps_report.md](reports/track_c_lifesnaps_report.md): Track C multi user `LifeSnaps` benchmark and EMA correlations.
* [reports/track_d_events_report.md](reports/track_d_events_report.md): Track D `timestral-ops` stressor detection, 4 class categorization, 24h `BUT CGM` classification, and retrospective gap imputation.
* [reports/environment_manifest.json](reports/environment_manifest.json): pinned package versions, git commits, and Hugging Face model snapshot revision.

## Repository Layout

* `src/autonomic/`: data loaders (`data_polar.py`, `data_but_cgm.py`, `data_lifesnaps.py`), canonical Garmin and Whoop adapters (`adapters.py`), SQLite Honest Journal and episode similarity engine (`journal.py`), beat quality and 5 minute RMSSD (`hrv_signals.py`), metrics and paired bootstraps (`metrics.py`), Track A models (`models_track_a.py`), Track B grouped CV (`features_track_b.py`), Track D windows and purged splits (`track_d_events.py`), the local first silent pilot engine (`pilot.py`), terminal check in CLI (`cli_checkin.py`), and the local web app (`web.py` + `static/index.html`).
* `scripts/`:
  * `01_download_and_verify.py`: reproduces initial verification baselines and `103001` sample check.
  * `download_but_csvs.py`: downloads the 966 lightweight `BUT CGM` CSVs (excludes multi GB binary ECG/ACC HDF5 files) and verifies SHA256 hashes.
  * `02_audit_but_cohort.py`: full cohort coverage funnel, dinner timing, and activity coverage audit.
  * `03_run_track_a.py`: Track A development and validation suite (holdout untouched).
  * `04_run_track_b.py`: Track B grouped CV ablations and sensitivity checks.
  * `05_evaluate_holdout.py`: single shot holdout evaluation using [reports/frozen_config.json](reports/frozen_config.json).
  * `06_audit_raw_ecg.py`: raw 1,000 Hz ECG waveform spot audit on 3 nights.
  * `07_pilot_demo.py`: offline dry run of the silent personal pilot workflow on synthetic data.
  * `08_run_track_c_lifesnaps.py`: Track C multi user longitudinal backtest on `LifeSnaps`.
  * `09_run_track_d_timestral_ops.py`: Track D event categorization and bidirectional gap imputation via `GabrielRw/timestral-ops`.
  * `10_generate_charts.py`: generates reproducible SVG benchmark visuals in `assets/` directly from `reports/*.json`.
* `tests/`: 19 automated tests covering midnight crossings, duplicate sleep detection, repeated participant ID grouping, missing calendar day age, HRV gap non bridging, strict post cutoff leakage invariance, contiguous episode grouping, chronological purge gaps, and pilot rating gate enforcement.

## Reproducibility & Verification

```bash
.venv/bin/python scripts/01_download_and_verify.py
.venv/bin/python scripts/02_audit_but_cohort.py
.venv/bin/python scripts/03_run_track_a.py
.venv/bin/python scripts/04_run_track_b.py
.venv/bin/python scripts/05_evaluate_holdout.py
.venv/bin/python scripts/06_audit_raw_ecg.py
.venv/bin/python scripts/07_pilot_demo.py
.venv/bin/python scripts/08_run_track_c_lifesnaps.py
.venv/bin/python scripts/09_run_track_d_timestral_ops.py
.venv/bin/python scripts/10_generate_charts.py
.venv/bin/pytest -v
```

## Privacy & Scope

* **Wellness research only:** excludes medical diagnosis, arrhythmia alerts, disease forecasts, medical advice, and automated training clearance.
* **Local first data hygiene:** raw and processed health records (`data/`, `*.csv`, `*.parquet`, `*.h5`, `*.jsonl`) plus virtual environments and model caches (`.venv/`, `.cache/`) are strictly excluded via `.gitignore`.

## Licenses & Dataset Citations

* Code in this repository is licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)).
* Model weights: `mistralai/Timestral-5M` (Modified MIT) via `mistralai/timestral` (Apache 2.0) and `GabrielRw/timestral-ops` (Apache 2.0).
* **BUT CGM v1.0.0** (CC BY 4.0): Saclova, L., Nemcova, A., Goldschmidt, T., Kralik, M., Chlibkova, D., Smital, L., Smisek, R., & Hubalek, J. Brno University of Technology Continuous Glycaemia, ECG, Activity and Food Intake Database. PhysioNet (`https://physionet.org/content/but-cgm/1.0.0/`).
* **LifeSnaps** (CC BY 4.0): Yfantidou, S., Karagianni, C., Efstathiou, S., Vakali, A., Palotti, J., Giakatos, D. P., Marchioro, T., Kazlouski, A., Ferrari, E., & Girdzijauskas, S. (2022). *LifeSnaps: a 4 month multi modal dataset capturing unobtrusive snapshots of our lives in the wild.* Zenodo (`10.5281/zenodo.7229547`).
* **1000 Days of HRV**: Sinichi, A., Krabbendam, L., & Gevonden, M. (2026). *1000 Days of HRV: A Case Study of Daily Post Wake Up Heart Rate Variability for Tracking Stressful Life Events.* PsyArXiv (`https://osf.io/preprints/psyarxiv/xh3ju_v1`).
