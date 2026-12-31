# B2B Use Cases and Outreach Guide

This document collects realistic commercial applications of the `Autonomic` benchmark and `Autonomic Studio` local web application, backed strictly by verified results from Tracks A through D. All recommendations apply to non medical wellness tracking, sports coaching, and research analytics only.

## Verified Evidence Base

* **Zero shot multi user generalization (Track C, `LifeSnaps`, 35 users, 1,656 days):** unmodified `mistralai/Timestral-5M` achieved `7.251 ms` equal user MAE on overnight `rmssd`, beating `med7` (`-0.554 ms`, 80.0% user win rate), `ewma7` (`-0.243 ms`), and all pooled `GroupKFold` tabular models (`Huber`, `XGBoost`, `Ridge`) at `0.26 ms` per batched CPU call with calibrated 80% intervals (0.769 overall, 0.787 user median).
* **Single user stability and regime shift resilience (Track A, `1000-days-of-hrv`, single shot holdout):** zero shot `Timestral-5M` stayed tightly calibrated (76.7% to 78.7% coverage) and avoided the large morning `rmssd` regime shift bias seen in fitted `Huber` (`+0.508 ms` vs `+3.125` to `+4.481 ms`).
* **Meal logging adds no reliable overnight HRV gain (Track B, `BUT CGM`, 58 users, 475 nights):** adding food features failed to beat training plus wearable baselines across Ridge (`-0.028 ms`, 95% CI `[-0.155, +0.090]`), Huber, XGBoost, 30 and 60 minute delays, 22:00 cutoff, and strict or loose beat quality rules.
* **Cold start Night 0 and late eating (Track B, `BUT CGM`):** 68.9% of logged days include a meal at or after 20:00 (22.8% at or after 22:00), favoring bedtime relative cutoffs. On Night 0 (`n = 58`), daytime physiology plus workouts reduced RMSSD MAE from `17.774` to `15.659 ms` and HR MAE from `5.132` to `3.716 bpm`; adding food logs degraded both.
* **Event categorization and retrospective gap filling (Track D, `timestral-ops` v0.2.1):** simple 28 day z scores won binary anomaly alerts (`AUROC 0.7011` vs `0.6141`), while `timestral-ops` hybrid excelled at 4 class multi day episode shapes (`Macro F1 0.4576`, `82.4%` recall on `sick` episodes). Bidirectional `TimestralImputer` reduced 7 day `LifeSnaps` HRV gap MAE from `7.204 ms` (linear) to `6.257 ms` with `83.1%` interval coverage (retrospective only).
* **Passive HRV does not equal mood (Track C, `LifeSnaps`):** same day within person deviations in Fitbit `rmssd` had near zero correlation with `RESTED/RELAXED` EMA responses (`rho = +0.012`), justifying blind morning subjective check ins before displaying wearable scores.

## Target Business Segments

### 1. Independent Endurance Coaching Platforms and Training Apps

* **Example companies:** Intervals.icu, Runalyze, Final Surge, Humango, Athletica, Kubios, HRV4Training, Elite HRV.
* **Pain point:** most platforms show raw rolling 7 day averages or static green, yellow, and red readiness bands without calibrated prediction intervals or principled missing day handling.
* **Value of Autonomic:** drop in Apache 2.0 forecasting and gap repair powered by unmodified `Timestral-5M` weights running on cheap CPU servers (`0.26 ms` per batched call, zero GPU bill, zero per athlete model training). Simple 28 day z scores handle low cost daily anomaly flags while `timestral-ops` tags multi day dip shapes for coach review.

### 2. Open and Mid Tier Wearable Hardware Makers

* **Example companies:** Circular, Ultrahuman, RingConn, Coros, Suunto, Polar, Amazfit (Zepp), and independent Garmin Connect IQ developers.
* **Pain point:** high onboarding friction from manual food diaries and mood tags, plus noisy Night 0 cold start readiness estimates for new buyers.
* **Value of Autonomic:** evidence across 58 ECG monitored participants showing that skipping mandatory food logging loses no measurable overnight HRV accuracy, while daytime physiology and workout summaries fix Night 0 cold starts. Zero shot `Timestral-5M` also improves overnight HRV forecasts for 80% of users out of the box before collecting proprietary training data.

### 3. Wearable Data Aggregator APIs

* **Example companies:** Terra API, Vital (Junction), Rook, Sahha, Thryve.
* **Pain point:** downstream apps receive fragmented multi vendor time series full of travel gaps, dead battery dropouts, and sensor swaps.
* **Value of Autonomic:** optional retrospective repair layer that fills 3 to 7 day interior HRV gaps using bidirectional `TimestralImputer` with explicit `is_imputed` flags and calibrated 80% uncertainty bands (`p10` to `p90`), never silently mixing imputed rows with measured values.

### 4. Sports Science Labs, Pro or Collegiate Teams, and Wellness Research Groups

* **Pain point:** longitudinal studies using Fitbit, Polar, or ECG patches routinely lose 15% to 35% of participant nights to non wear or motion artifacts, and subtle vendor conventions (like forward RR indexing) can silently corrupt HRV calculations.
* **Value of Autonomic:** reproducible beat quality pipeline, verified 1,000 Hz ECG spot audit methodology (`99.93%` to `100.0%` peak alignment, `0.061` to `0.070 ms` median RMSSD difference), and audited retrospective gap imputation with uncertainty bounds.

## Integration Patterns

1. **CPU Forecasting Sidecar:** batch overnight athlete histories once per evening through `Timestral-5M` on CPU to publish calibrated `p10`, `p50`, and `p90` recovery bands without maintaining per user models.
2. **Retrospective History Repair Job:** run bidirectional `TimestralImputer` strictly on closed historical series to fill missing days for longitudinal dashboards, storing `is_imputed`, `imputed_p10`, `imputed_p50`, and `imputed_p90` separately from raw sensor observations.
3. **Blind Morning Check In Flow:** adopt the `PilotStore` rating gate pattern (`src/autonomic/pilot.py`) so users record a 1 to 5 subjective energy score before seeing wearable forecasts, preventing confirmation bias in coaching feedback loops.

## Scope and Compliance Guardrails

* **Wellness research and coaching only:** excludes medical diagnosis, arrhythmia alerts, clinical triage, disease forecasting, and automated training clearance.
* **Transparent imputation:** always mark imputed values explicitly and never train downstream models on imputed targets without masking or flags.
* **Privacy first:** raw health streams remain local or inside the customer environment; zero personal or study health data is required to run unmodified `Timestral-5M` weights.

## Outreach Templates

### Template A: Endurance Coaching Platform

Subject: Calibrated HRV forecasts and gap filling on CPU (Apache 2.0 benchmark)

Hi `[Name]`,

I built `Autonomic` (https://github.com/GabrielRw/autonomic), an open source wearable forecasting benchmark built on `Timestral-5M` (Apache 2.0 code, CPU only). On the public `LifeSnaps` Fitbit cohort (35 users, 1,656 days), zero shot `Timestral-5M` beat 7 day medians for 80% of users (`7.251 ms` vs `7.806 ms` MAE) at `0.26 ms` per batched CPU call, with calibrated 80% prediction intervals (`76.9%` overall coverage).

I also added a local web tool (`Autonomic Studio`) for blind morning check ins and 3 to 7 day HRV gap repair (`6.257 ms` vs `7.204 ms` linear MAE on `LifeSnaps`). If `[Company]` is exploring lightweight interval forecasting or missing day repair without GPU cost, happy to share the benchmark notebooks or walk through how it integrates.

Best,
`[Your Name]`

### Template B: Wearable Hardware Startup

Subject: Why skipping mandatory food logging did not hurt overnight HRV forecasts

Hi `[Name]`,

While benchmarking recovery models across 130+ participants from `LifeSnaps`, `BUT CGM` (1,000 Hz ECG with food and exercise logs), and `1000-days-of-hrv`, we tested whether manual meal logs actually improve overnight HRV predictions. Across 58 participants and 475 nights, adding meal features produced no consistent gain (`-0.028 ms`, 95% CI `[-0.155, +0.090]`), while daytime physiology plus completed workouts sharply improved Night 0 cold start accuracy (`17.774` to `15.659 ms`).

Also, 68.9% of logged days had meals at or after 20:00, which makes bedtime relative cutoffs much cleaner than fixed clock cutoffs. All reproducible code and reports are open at https://github.com/GabrielRw/autonomic. Happy to send a brief 3 bullet summary tailored to `[Company]` if useful.

Best,
`[Your Name]`

### Template C: Wearable Data Aggregator API

Subject: Open source retrospective HRV gap imputation with uncertainty bands

Hi `[Name]`,

Missing nights from dead batteries, travel, and non wear are a constant headache for apps consuming normalized wearable APIs. I published `Autonomic` (https://github.com/GabrielRw/autonomic), which benchmarks bidirectional `TimestralImputer` on real interior HRV gaps in `LifeSnaps` and `1000-days-of-hrv`.

On 7 day `LifeSnaps` RMSSD gaps, bidirectional imputation lowered MAE from `7.204 ms` (linear) to `6.257 ms` while reporting calibrated 80% uncertainty bands (`83.1%` coverage) and keeping `is_imputed` strictly separated from raw sensor rows. Everything runs locally on CPU under Apache 2.0. Would love to share a quick demo if `[Company]` is considering derived recovery or gap repair endpoints.

Best,
`[Your Name]`
