# NOOP iOS Native On Device UI, UX, and Long Term Adaptation Research

This document records our end to end product, UX, and empirical backtest decisions for integrating deterministic causal analytics and on device `Timestral-5M` directly inside **NOOP iOS** (`NOOPiOS` / `StrandDesign` / `StrandAnalytics`).

## 1. Core Architectural & Scientific Commitments

* **100% Native On Device Inside NOOP:** Every statistical test and `Timestral-5M` inference runs offline inside the phone app itself (`9.94 MB` IEEE 754 float16 binary exported via `scripts/15_export_timestral_mobile_fp16.py`, `0.079 ms` maximum quantile difference vs PyTorch fp32 across all 21 quantiles and 5 horizons). No separate desktop companion or cloud server is required.
* **100% Real Human Physiological Data Only:** Every screenshot, UI mockup, and benchmark uses real public wearable datasets (`1000-days-of-hrv` Polar H10 chest strap `iloc[:845]` Dev+Val with `iloc[845:1057]` frozen untouched, real 278 night `WHOOP 4.0 user-69-7e79` with 264 workouts, real `WHOOP 5.0 user-0002-1aad`, `LifeSnaps` 71 Fitbit users, and `BUT CGM v1.0.0`). Synthetic demo data is never cited for performance claims.
* **Editable Figma Starter Kit:** https://www.figma.com/design/w5HYAXqom0guPH7zeXQDcR (`01 · Foundations`, `02 · StrandDesign Components`, `03 · iOS Starter Screens`, including editable `Old vs New` pairs).

## 2. Honest Attribution: Pure Causal Statistics vs `Timestral-5M`

We use fast deterministic math everywhere simple math wins, and invoke `Timestral-5M` only where a probabilistic time series foundation model empirically beats moving averages:

| NOOP iOS Screen | Driven by `Timestral-5M`? | What Powers It & Empirical Justification |
| :--- | :--- | :--- |
| **`Today` · Next 5 Mornings Trajectory** | **Yes (100%)** | Multi day post dip rebound curve (`h = 1..5`) + calibrated 80% uncertainty band on histories `>= 90` nights (`scripts/13_benchmark_multiday_trajectory.py`). Below 90 nights, falls back to 7 day baseline (`WHOOP 5.0` 62 night negative result respected). |
| **`Sleep` · Optical Dropout Band & Sleep Twins** | **Yes (100%)** | Bidirectional probabilistic repair across 15 to 60 minute mid sleep wrist contact loss + historical overnight curve similarity (`scripts/11_benchmark_overnight_curves.py`). |
| **`Trends` · Honest Unworn Gaps** | **Half & Half** | Breaking false continuous splines across `> 7` unworn nights (like the real 31 day Feb 22 to Mar 28 gap in `user-69-7e79`) is pure chart logic; optional `1 to 5` missed night 80% uncertainty bridges use bidirectional `Timestral-5M`. |
| **`Insights` · Next Morning (`What Moves You`)** | **Mostly Statistics** | Automatic strap effort tiers (`High effort day`, `Rest day`), 7 day causal baseline subtraction, Student t Welch p values, co occurrence notes, and 5% Benjamini Hochberg FDR (`scripts/12_benchmark_noop_vs_autonomic.py`). |
| **`Insights` · Long Term Base (Multi Month)** | **90% Statistics / 10% Gap Repair** | Rested morning filtering, continuous aerobic modality filtering, detrended 28 day non overlapping blocks, and a 12 week minimum history gate are pure statistics (`scripts/14_benchmark_long_term_adaptation.py`). Bidirectional `Timestral-5M` serves only to repair 4 day unworn rest weekend breaks (`0.647 ms` Sleep HRV MAE vs `1.051 ms` linear interpolation). |

## 3. Long Term Adaptation Backtest & Exercise Physiology Rules

Full numbers and reproduction command live in [long_term_adaptation_report.md](../reports/long_term_adaptation_report.md) (`.venv/bin/python scripts/14_benchmark_long_term_adaptation.py`):

1. **False Positive Calibration (`1,000` Drifting Null Trials):** Naive sliding daily 28 day correlations hallucinate `p < 0.05` cards **`76.2%`** of the time under slow physiological drift, and raw undetrended 28 day blocks still false trigger **`43.3%`** of the time. First differenced non overlapping 28 day blocks cut false positives to **`6.9%`**.
2. **Rested Mornings Only (Fitness vs Fatigue Separation):** Evaluating Resting HR and Sleep HRV only on rested mornings (`prior day training < 15 min`) prevents yesterday's acute workout fatigue from masking multi month aerobic remodeling. On `Polar H10` (`30` blocks), months with `~90 min/wk` of steady Zone 2 showed **`2.28 bpm` lower rested Resting HR** (`63.83` vs `66.11 bpm`, linear detrended `r = -0.415`, `p = 0.0228`) and **`+4.35 ms` higher Sleep HRV** (`101.73` vs `97.38 ms`, block `r = +0.544`, `p = 0.0041`).
3. **Zone 2 Is Not Exclusive (Rank All Multi Month Drivers):** Peer reviewed sports physiology (Reimers et al. across 191 trials; Helgerud et al. `4x4` stroke volume trials; Storoschuk et al. 2025) shows moderate continuous cardio, tempo, and HIIT all lower Resting HR, alongside sleep duration, alcohol reduction, weight loss, and deloading chronic lifting fatigue. Even in our `Polar H10` backtest, **Total Cardio Volume across all zones** correlated more strongly with Sleep HRV (`r = +0.662`, `p = 0.0002`) than Zone 2 alone (`r = +0.544`). `Long Term Base` should therefore rank all multi month candidates (`Total Cardio`, `Easy Zone 2`, `Hard Interval Cardio`, `Strength Load`, `Sleep Duration`, `Logged Habits`) rather than hardcoding Zone 2.
4. **Sport Modality Guard:** On `WHOOP 4.0 user-69-7e79` (`264` workouts, `158` lifting sessions), summing raw `HR Zone 2 %` across weightlifting sets falsely credits `42.5 min/wk` of Zone 2 and yields wrong sign `r = +0.219` on RHR. Filtering for continuous aerobic modalities reveals `12.2 min/wk` and suppresses false Zone 2 claims. On `LifeSnaps` (`23` Fitbit users, `92` blocks), filtering for sustained `>= 30 min` aerobic sessions and rested mornings eliminates a wrong sign raw Zone 1 RHR artifact (`r = +0.331` down to `-0.034`) and recovers a positive HRV trend (`r = +0.226`, `p = 0.0619`).
5. **12 Week Minimum History Gate:** Directional sign agreement against 845 day ground truth is only `58.6%` on RHR at `8` weeks (`2` blocks), rises to `78.6%` RHR / `78.3%` Sleep HRV at **`12` weeks (`84` nights -> unlock `Building`)**, and hits `92.0%` RHR / `90.0%` Sleep HRV at **`24` weeks (`168` nights -> unlock `Solid`)**.
6. **Honest Negative Result on 3 Month and 6 Month Forecasts:** Walk forward tests at `+3` and `+6` months show linear slope extrapolation explodes to `7.04 bpm` and `13.33 ms` MAE, while unconditional `Timestral-5M` loses to a flat current baseline on Sleep HRV (`5.09` vs `4.58 ms` at 3 months, `53.3%` coverage on an 80% interval) and requires `8.0+ bpm` wide bands on Resting HR. NOOP should forecast **only `Next 5 Mornings`** and keep `Long Term Base` strictly retrospective.

## 4. UX Simplification Principles (3 Second Athlete Read)

![Long Term Base UX Simplification](../assets/noop_ios_long_term_base_ux.png)

* **Zero statistics jargon on consumer cards:** Never expose `30 blocks`, `6.9% FPR`, `>= 12w gate`, `>=` operators, or `r` and `p` values on main cards; place plain methodology notes behind an optional `(i)` info sheet.
* **Honest association phrasing:** Match NOOP's *"association, not cause"* voice. Write *"Rested HR was 2.3 bpm lower in months with 1h+ of easy cardio"* rather than *"Easy cardio lowered your rested HR by 2.3 bpm."*
* **One unit per chart with real dates:** Never cross `bpm` and `ms` lines on an unlabeled axis. Switch between `Resting HR` and `Sleep HRV` via `SegmentedPillControl`, placing direct endpoint pills (`66.1 bpm` to `63.8 bpm`) above aligned monthly training bars (`Oct` through `Mar`).
* **Consistent two box grammar:** Keep NOOP's `WITH` (left) vs `WITHOUT` (right) two column comparison for the active metric, and move the `12 week` rule exclusively into the onboarding progress state (`Week 9 of 12`) for users who actually have fewer than `84` nights.

## 5. Biological Age & NOOP `FitnessAgeEngine` Evaluation (`Timestral-5M` Negative Result)

NOOP already ships an offline **Age & Longevity** view (`More` > `Body` > `Vitality`, powered by `FitnessAgeEngine` using the Norwegian HUNT non exercise `VO2max` equation, plus a `Lab Book` blood biomarker table). Full benchmark details live in [fitness_age_report.md](../reports/fitness_age_report.md) (`.venv/bin/python scripts/16_benchmark_fitness_age_negative_result.py`):

* **Why `Timestral-5M` Fails on Cross Sectional Fitness Age:** Instance normalization (`z` score scaling inside the time series encoder) erases absolute Resting HR and HRV levels (`45 bpm` vs `82 bpm`). On `LifeSnaps` (`n = 65`, 5 fold CV), simple HUNT inputs (`Resting HR + BMI + Activity + Sex`) predicted `VO2max` with **`1.992 mL/kg/min` MAE (`R2 = +0.813`)**, whereas `Timestral-5M` embeddings alone yielded **`5.709 mL/kg/min` MAE (`R2 = -0.024`, zero signal)** and adding embeddings degraded hybrid accuracy (`4.102` MAE, `R2 = +0.514`). Chronological age prediction from overnight ECG on `BUT CGM` (`n = 58`) was likewise negative (`R2 = -0.109` to `-0.298`).
* **Deterministic Upgrade That Actually Improves `FitnessAgeEngine`:** Feeding our 28 day **rested morning Resting HR** (instead of raw fatigued 7 day RHR) and **continuous aerobic hours** (excluding weightlifting spikes) into NOOP's existing HUNT formula cuts week to week apparent Fitness Age jitter by **`2.35x`** (`1.53` years down to `0.65` years on `Polar H10` Dev+Val) and removes up to **`+1.69 years`** of artificial fatigue aging during peak training weeks, while `Lab Book` can optionally compute deterministic 9 marker blood `Levine PhenoAge`.
