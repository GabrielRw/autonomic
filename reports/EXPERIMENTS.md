# Experiment Registry

Machine readable record: [experiments.json](experiments.json). Every experiment logs its model version, verified dataset hash, split protocol, random seed, headline metrics, and exact reproduction command.

| Experiment ID | Model Version | Dataset | Split | Seed | Headline Metric | Reproduction Command | Report |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| `track-a-val` | `Timestral-5M@bdd20cfc` + Ridge/Huber/XGB | `1000-days-of-hrv` (`N = 1`, 1,057d) | Dev `0:634`, Val `634:845`, Holdout untouched | 42 | `night_rmssd` MAE **5.091** (`cov80` 0.770) | `.venv/bin/python scripts/03_run_track_a.py` | [track_a_report.md](track_a_report.md) |
| `track-a-holdout` | `frozen_config.json` (`Timestral-5M` + Ridge/Huber) | `1000-days-of-hrv` (`N = 1`, 1,057d) | Single shot holdout `845:1057` | 42 | `rmssd` MAE **11.929** (`cov80` 0.767 vs `med7` 13.177) | `.venv/bin/python scripts/05_evaluate_holdout.py` | [holdout_results.json](holdout_results.json) |
| `track-b-but-cgm` | Ridge/Huber/XGB + `Timestral-5M` | `BUT CGM v1.0.0` (`N = 58`, 533 clean nights) | 5 fold `GroupKFold` by participant ID | 42 | Food over `H+T`: `-0.028 ms` `[-0.155, +0.090]`; cold start `T+P`: `-2.1 ms` | `.venv/bin/python scripts/04_run_track_b.py` | [track_b_report.md](track_b_report.md) |
| `but-cgm-raw-ecg-audit` | 5 to 25 Hz Butterworth + envelope R peak detector | `BUT CGM` raw 1,000 Hz ECG (3 nights) | 12 windows per night (36 total) | 0 | QRS alignment 99.93% to 100.0%, F1 0.9991 to 1.0000 | `.venv/bin/python scripts/06_audit_raw_ecg.py` | [ecg_audit_report.md](ecg_audit_report.md) |
| `track-c-lifesnaps` | `Timestral-5M@bdd20cfc` + Ridge/Huber/XGB | `LifeSnaps` (`N = 71`, 7,973 daily rows) | Causal zero shot + 5 fold `GroupKFold` | 42 | `rmssd` MAE **7.251** (80% win vs `med7`, 0.26 ms/call) | `.venv/bin/python scripts/08_run_track_c_lifesnaps.py` | [track_c_lifesnaps_report.md](track_c_lifesnaps_report.md) |
| `track-d-timestral-ops` | `timestral-ops@ea3727b1` + `Timestral-5M` | `1000-days-of-hrv`, `BUT CGM`, `LifeSnaps` | Purged 5 block, episode grouped, participant grouped | 42 | 4 class **Macro F1 0.4576** (82.4% `sick` recall); 7d HRV imp **6.257 ms** | `.venv/bin/python scripts/09_run_track_d_timestral_ops.py` | [track_d_events_report.md](track_d_events_report.md) |
