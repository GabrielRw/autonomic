# Changelog

All notable changes to Autonomic are documented in this file following Keep a Changelog conventions and Semantic Versioning.

## [0.1.0] 2026-12-31

### Added

* **Track A (`1000-days-of-hrv`)**: reproducible longitudinal benchmark comparing persistence, 7 day median, 28 day median, `EWMA7`, regularized `Ridge`/`Huber`, `XGBoost`, and zero shot `mistralai/Timestral-5M` (native `NaN`, log space, covariates, conformal intervals, and hybrid stacking) with a single shot untouched holdout (`2025-04-25` to `2025-11-22`).
* **Track B (`BUT CGM v1.0.0`)**: SHA256 verification of all 966 lightweight CSVs, forward QRS adjacency validation, 5 minute RMSSD computation with strict gap non bridging, grouped participant CV ablations (`H`, `H+T`, `H+F`, `H+T+F`, `H+T+P`, `H+T+F+P`), dinner timing audit, logging delay sensitivities, cold start night 0 diagnostic, and Timestral 15 minute pre cutoff physiology check.
* **Raw ECG Spot Audit**: validated automated QRS detections against raw 1,000 Hz ECG HDF5 traces across 3 contrasting nights (`148001`, `103001`, `114001`; 99.93% to 100.0% peak alignment, 0.9991 to 1.0000 F1).
* **Track C (`LifeSnaps`, Fitbit Sense)**: multi user, multi month longitudinal benchmark across 71 participants (7,973 reindexed daily rows) on `rmssd`, `resting_hr`, and `nremhr`, plus within person EMA correlations.
* **Track D (`GabrielRw/timestral-ops` v0.2.1)**: purged 5 block binary stressor detection, episode grouped 4 class event categorization, 5 fold participant grouped 24 hour `BUT CGM` classification, and retrospective 3 day and 7 day interior gap imputation.
* **Personal Pilot Engine (`src/autonomic/pilot.py`)**: local first wearable CSV/JSON parsers, bedtime relative evening cutoffs, cold start shrinkage, immutable append only JSONL logging, 1 to 5 morning rating gate, and full local deletion (`purge_all()`).
* **Repository Engineering Standards**: Apache 2.0 license, `ruff` and `mypy` checks, GitHub Actions CI, PR and Issue templates, `CONTRIBUTING.md`, `CHANGELOG.md`, and structured experiment registry (`reports/experiments.json` and `reports/EXPERIMENTS.md`).

### Fixed

* Corrected forward RR interval adjacency check (`RR[i]` vs `QRS[i+1] - QRS[i]`) in `src/autonomic/hrv_signals.py` to avoid rejecting valid sinus beats and cleanly discard trailing `RR=0` rows.
* Fixed duplicate column alignment edge case in `participant_bootstrap_diff` (`src/autonomic/metrics.py`).
* Resolved `ruff` formatting/lint issues and updated `pyproject.toml` to SPDX license expression.
