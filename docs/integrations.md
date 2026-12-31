# Integration Architecture and Engineering Guide

This guide outlines technical integration patterns for deploying `Autonomic` components inside endurance coaching apps, wearable companion software, data aggregator APIs, and sports science research pipelines. All workflows are scoped strictly to non medical wellness tracking, coaching analytics, and longitudinal research.

## Verified Evidence Summary

* **Zero shot multi user forecasting (Track C, `LifeSnaps`, 35 users, 1,656 days):** unmodified `mistralai/Timestral-5M` (5M) achieved `7.251 ms` equal user MAE (`5.647` decile CRPS) on overnight `rmssd`, beating `med7` (`-0.554 ms`, 80.0% user win rate), `ewma7` (`-0.243 ms`), `Chronos-Bolt-Tiny` (9M: `7.453 ms`, `5.754` CRPS), `Chronos-Bolt-Mini` (21M: `7.432 ms`, `5.728` CRPS), and all pooled `GroupKFold` tabular models (`Huber`, `XGBoost`, `Ridge`) with calibrated 80% prediction intervals (`0.769` overall, `0.787` user median). In the same `batch_size = 64` CPU benchmark, `Chronos-Bolt` was 2x to 3.5x faster per sample (`2.25` to `3.38 ms` vs `8.04 ms` for `Timestral-5M`).
* **Single user stability and regime shift resilience (Track A, `1000-days-of-hrv`, single shot holdout):** zero shot `Timestral-5M` maintained tight interval coverage (`76.7%` to `78.7%`) and avoided the morning `rmssd` regime shift bias seen in fitted `Huber` (`+0.508 ms` vs `+3.125` to `+4.481 ms`).
* **Manual meal logging null result (Track B, `BUT CGM`, 58 users, 475 nights):** adding food features failed to beat training plus wearable physiology baselines across Ridge (`-0.028 ms`, 95% CI `[-0.155, +0.090]`), Huber, XGBoost, 30 and 60 minute logging delays, 22:00 cutoff, and strict or loose beat quality rules.
* **Cold start Night 0 and late eating (Track B, `BUT CGM`):** `68.9%` of logged days include food at or after 20:00 (`22.8%` at or after 22:00), favoring bedtime relative cutoffs over fixed evening clocks. On Night 0 (`n = 58`), daytime physiology plus workouts lowered RMSSD MAE from `17.774` to `15.659 ms` and HR MAE from `5.132` to `3.716 bpm`; adding meal logs degraded both.
* **Event categorization and retrospective gap filling (Track D, `timestral-ops` v0.2.1):** simple 28 day median z scores outperformed embeddings on binary anomaly alerts (`AUROC 0.7011` vs `0.6141`), while `timestral-ops` hybrid led 4 class episode shape categorization (`Macro F1 0.4576`, `82.4%` recall on `sick` episodes). Bidirectional `TimestralImputer` reduced 7 day `LifeSnaps` HRV gap MAE from `7.204 ms` (linear) to `6.257 ms` with `83.1%` interval coverage (retrospective only).
* **Subjective feelings decoupling (Track C, `LifeSnaps`):** same day within person deviations in Fitbit `rmssd` showed near zero correlation with `RESTED/RELAXED` EMA responses (`rho = +0.012`), motivating blind morning check ins before displaying wearable forecasts.

## Recommended Integration Patterns

### 1. CPU Forecasting Sidecar

Batch active user histories once per evening through unmodified `Timestral-5M` weights on CPU (`batch_size = 64`). Store `p10`, `p50`, and `p90` quantiles alongside a simple `EWMA7` reference. Zero GPU infrastructure and zero per user fine tuning are required.

### 2. Retrospective History Repair Job

Run bidirectional `TimestralImputer` strictly on closed historical intervals (3 to 7 day interior gaps caused by travel, dead batteries, or non wear). Always persist imputed rows with explicit metadata columns (`is_imputed`, `imputed_p10`, `imputed_p50`, `imputed_p90`) separate from measured sensor observations. Never train downstream causal predictors on imputed targets without masking.

### 3. Blind Morning Check In Gate

Enforce the `PilotStore` rating gate pattern (`src/autonomic/pilot.py`) so users record a 1 to 5 subjective energy score before revealing the prior evening forecast. This prevents confirmation bias and provides clean labels for evaluating whether physiological ranges track felt recovery for a given user.

### 4. Low Cost Anomaly Detection Plus Episode Tagging

Use causal 28 day rolling median z scores for real time daily anomaly screening (fastest, cheapest, highest binary AUROC on `1000-days-of-hrv`). Reserve `timestral-ops` multi shift embeddings strictly for retrospective categorization of already flagged multi day episodes (`sick`, `stress`, `travel`, `alcohol`).

## Domain Fit

* **Endurance coaching platforms:** calibrated prediction intervals and missing day repair without GPU cost.
* **Wearable companion apps:** lower onboarding friction by skipping mandatory food diaries and anchoring Night 0 cold starts on daytime physiology plus workouts.
* **Wearable data aggregator APIs:** optional derived gap repair layer returning uncertainty bounds and explicit imputation flags alongside raw normalized streams.
* **Sports science and longitudinal studies:** reproducible beat quality auditing, forward RR adjacency enforcement, and audited 1,000 Hz ECG spot check methodology (`99.93%` to `100.0%` QRS alignment, `0.061` to `0.070 ms` median RMSSD difference).

## Scope and Compliance Guardrails

* **Wellness research and coaching only:** excludes medical diagnosis, arrhythmia alerts, clinical triage, disease forecasting, and automated training clearance.
* **Privacy first:** raw health streams remain local or inside the customer environment; zero personal or study health data is required to run unmodified `Timestral-5M` weights.
* **Transparent uncertainty:** publish prediction intervals and imputation flags rather than opaque single number readiness scores.
