# Autonomic Research Findings: Verified Upgrades and Honest Nulls

This document summarizes the verified research iteration conducted across `LifeSnaps`, `BUT CGM v1.0.0`, and `1000-days-of-hrv` development and validation splits (`iloc[0:845]`, through `2025-04-24`). The locked Track A holdout (`iloc[845:1057]`, `2025-04-25` to `2025-11-22`) remained strictly untouched throughout all experiments.

Every headline claim passed independent verification for strict temporal causality, exact sample sizes, paired bootstrap confidence intervals, and holdout firewall compliance.

## Tier 1: Verified Wins Shipped in Autonomic

### 1. Causal past covariates for noisy overnight HRV and sleep HR

Passing strictly prior daily context (`[t - 56 : t]`, dates `< t`) via `past_covariates` into unmodified `mistralai/Timestral-5M` in raw space improved both noisy `LifeSnaps` overnight channels:

| Target | Sample | Covariate Bundle | Equal User MAE | CRPS | Equal User Winkler 80 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `rmssd` | `n = 1,656`, 35 users | `ts_past_full6` (`resting_hr`, `nremhr`, `steps`, `sleep_duration`, `very_active_minutes`, `sleep_efficiency`) | `7.251` to `7.187` (`-0.065 [-0.122, -0.013]`, 71.4% win) | `5.647` to `5.592` (`-0.055 [-0.090, -0.023]`) | `33.02` to `32.57` (`-0.45 [-0.72, -0.21]`) |
| `nremhr` | `n = 1,638`, 35 users | `ts_past_phys_behav` | `3.508` to `3.471` (`-0.036 [-0.056, -0.017]`, 77.1% win) | `2.768` to `2.746` (`-0.022 [-0.036, -0.008]`) | improved |
| Polar Val `night_rmssd` | `n = 200` (`iloc[634:845]`) | `ts_past_workout_ctx56` | comparable | comparable | `24.00` to `23.70` (`-0.30 [-0.65, -0.03]`, coverage `0.760` to `0.795`) |

Scope rule: enable causal past covariates only on noisy HRV targets (`rmssd`, `night_rmssd`). Smooth Fitbit `resting_hr` remains strictly univariate because covariates degraded its MAE (`+0.011` to `+0.021` bpm).

### 2. Cross family quantile ensemble (`0.70 Timestral-5M + 0.30 Chronos-Bolt-Mini`)

Blending raw quantile predictions from `Timestral-5M` and `amazon/chronos-bolt-mini` (`0.70 / 0.30`, approximately 20 ms single call CPU) was the only tested approach that improved or matched all three `LifeSnaps` targets simultaneously without tuning:

* Univariate `rmssd`: Equal User Winkler 80 changed by `-0.25 [-0.47, -0.04]` (coverage `0.782`).
* Univariate `resting_hr` (`n = 3,157`, 60 users): CRPS changed by `-0.004 [-0.007, -0.001]` (coverage `0.771` to `0.798`).
* Univariate `nremhr`: MAE `-0.022 [-0.039, -0.007]`, CRPS `-0.022 [-0.032, -0.012]`, Winkler 80 `-0.19 [-0.26, -0.11]`.
* Stacked with covariates: `rmssd` reached CRPS `5.590` (`-0.057 [-0.099, -0.019]`) and Winkler 80 `32.44` (`-0.58 [-0.94, -0.26]`, 80.0% win rate); `nremhr` reached MAE `3.458`, edging out supervised XGBoost (`3.462`) zero shot.

`src/autonomic/pilot.py` exposes `blend_quantile_forecasts` and optional `chronos_pipeline` support directly inside `forecast_recovery_evening`.

### 3. Honest Journal dual channel surprise, frozen baseline, and joint OLS

Upgrades in `src/autonomic/journal.py` eliminate four failure modes identified on real wearable journals:

* **Dual channel `mean_hr` / RHR surprise with 95% bootstrap CIs:** catches `sick` (`+3.24 [+1.62, +5.23] bpm`, `n = 30`) and `stress` (`+1.86 [+0.13, +3.64] bpm`, `n = 20`) missed by `night_rmssd` alone, and reverses cross user fitness confounding on `LifeSnaps` steps (`resting_hr` raw `-3.14` vs causal surprise `+0.26 [+0.10, +0.42] bpm`, `U = 66`).
* **Day 1 onset and pre episode frozen causal baseline (`actual[t] - p50(t_onset)`):** fixes multi day illness washout (`sick` morning `rmssd` all days `-5.47` ms vs `-8.09 [-14.02, -2.11]` ms on Day 1 and `-7.00 [-11.83, -2.17]` ms frozen across all 30 days; `mean_hr` `+3.81 [+2.22, +5.79]` bpm frozen).
* **Joint OLS co occurrence adjustment:** exposes confounded tags cleanly (`social` drops from `-6.38 [-11.01, -1.87]` ms univariate to `-2.09 [-6.70, +1.97]` ms null after adjusting for `alcohol` and `poor_sleep`).
* **Interval normalized composite strain:** `0.5 * (z_rhr - z_rmssd)` flags `sick` cleanly on `night_rmssd + mean_hr` (`+0.253 [+0.106, +0.410]`).

### 4. Raw space bidirectional `TimestralImputer`

Raw space bidirectional imputation outperformed linear interpolation across `1000-days-of-hrv` Dev+Val `night_rmssd`:

* 3 day gaps (`n = 79` windows): MAE `4.773` vs `5.159` ms (`-0.3865 [-0.7463, -0.0397]`).
* 7 day gaps (`n = 32` windows): MAE `5.073` vs `6.002` ms (`-0.9292 [-1.6728, -0.2758]`).
* Directionally improved `LifeSnaps` `rmssd` (`3d`: `7.315` vs `7.950`; `7d`: `6.257` vs `7.204`) with zero negative `q10` bounds across 616 imputed gap points.

### 5. Device provenance guard and episode retrieval fix

* **Sensor or source switch guard:** all 3 `rec_source` transitions in `1000-days-of-hrv` Dev+Val landed inside the Top 8 morning `rmssd` forecast errors (`42.29` ms MAE vs `10.21` ms non transition, a 4.1x spike). `pilot.py` now sets `source_switch_detected = True` and appends `"source_switch"` to `missing_fields` whenever `rec_source` or `source` changes across the last two non null entries, and Autonomic Studio surfaces an amber banner.
* **Episode retrieval defaults:** the prior `journal.py` default (`win14`, `shifts=(0,)`, mean pooling) scored below exact chance on real episodes (`Top 1 = 0.1333 [0.0500, 0.2167]` vs exact chance `0.2580`, `n = 60`). Defaults are now upgraded to `window_len = 28`, `shifts = (0, 8, 16)`, and 4 statistic pooling (`Top 1 = 0.3333 [0.2167, 0.4500]`) when `TimestralEncoder` is available, with a zero weight `z_score_vector_cosine_6d` fallback (`Top 3 = 0.6167` on Polar Dev+Val). Retrieval is explicitly labeled as exploratory historical context only.

## Tier 2: Tail Protection and Directional Findings

* **Causal adaptive shrinkage toward `med7` (now enabled by default in `pilot.py`):** weighting `w = (n_valid_ctx / (n_valid_ctx + 10.0)) * (0.7 if age_last >= 2 else 1.0)` while shifting `p10` and `p90` by `p50_shrunk - p50` cut `LifeSnaps` `rmssd` worst user regret vs `med7` by 55.6% (`+0.861` to `+0.382` ms), lifted user win rate from `80.0%` to `91.4%` (`32/35`), and improved Polar post gap MAE (`night_rmssd` `5.46` to `5.24` ms; morning `rmssd` `13.46` to `12.74` ms) with neutral mean MAE (`7.251` to `7.232` ms, `-0.019 [-0.088, +0.044]`).
* **Multi channel HR and HRV deltas for binary stressor detection (D1a):** `zscore_plus_deltas_full_logreg` (21 features) lifted AUROC from `0.7102` to `0.7463` (`+0.0361 [-0.0140, +0.0870]`, PR AUC `0.2122` to `0.2765`).
* **50/50 out of fold late probability fusion for 4 class categorization (D1b):** combining `timestral_ops_hybrid` (strong on multi day `sick`, `0.828` recall) with `rolling_28d_zscore_logreg` (strong on acute `alcohol`, `0.667` recall) reached Macro F1 `0.4446 [0.3089, 0.5559]` on `n = 60` episodes.
* **Shrunk online conformal (`m / (m + 20)`):** calibrates coverage to `0.795` to `0.808` and cuts per user coverage error by 30% to 65% with minimal Winkler cost (`+0.01` to `+0.18`), useful strictly when hard 80% coverage targets are required.

## Verified Dead Ends and Honest Nulls (Not Shipped)

1. **Log transform for `Timestral-5M` forecasting and imputation:** hurt `LifeSnaps` worst user regret (`+0.861` to `+1.218` ms) and degraded `LifeSnaps` imputation (`3d` `+0.270` ms, `7d` `+0.128` ms, losing `5/5` users). Raw space is now the default.
2. **Causal input Winsorization and MAD clipping:** degraded CRPS (`+0.016` to `+0.025`) and Winkler 80 (`32.57` to `33.21` / `33.55`) by trimming genuine dispersion.
3. **Day of week `known_covariates`:** degraded Polar Val MAE (`+0.192 [+0.082, +0.330]`) and `LifeSnaps` CRPS (`+0.122 [+0.021, +0.225]`).
4. **Past covariates on smooth Fitbit `resting_hr`:** hurt MAE (`+0.011` to `+0.021` bpm) and CRPS across all bundles.
5. **Unregularized per user online conformal for Winkler 80:** finite sample quantile variance worsened Winkler 80 across every `LifeSnaps` target (`+0.07` to `+2.30`).
6. **Three model median ensemble and universal `EWMA7` anchoring:** let correlated Chronos models outvote Timestral (`+0.133` ms on `rmssd`) and degraded `resting_hr` (`+0.015 bpm`).
7. **`BUT CGM` subgroup discovery for food and training:** null after multiple testing (`9/144` nominal hits, global BH minimum `q = 0.288`).
8. **`LifeSnaps` daily EMA mood tags:** `TIRED` and `TENSE/ANXIOUS` were null across all targets; nominal `RESTED/RELAXED` dip on `nremhr` failed multiple testing across 18 tests.
9. **Heavy Ridge (`alpha = 5` to `20`) for displayed Honest Journal effects:** shrank rare tag magnitudes by 30% to 45%; joint OLS is used instead.
10. **Feature concatenation into `timestral_ops_hybrid`:** internal column re standardization inside `LOORidgeClassifier` and `LOOKernelRidgeClassifier` erases block weights prior to concatenation.
11. **Episode similarity as an automated classifier:** null overall relative to exact chance (`Top 1 = 0.2580`, `Top 3 = 0.5867`); shipped strictly as exploratory historical context.
12. **Dev trained Huber gap meta corrector on Polar:** non significant on validation (`+0.021 [-0.035, +0.081]` `night_rmssd`).

## Overnight 5 Minute Curve Benchmark (`BUT CGM v1.0.0`)

Across `100` clean 7 hour overnight curves (`40` participants, strict 5 fold `StratifiedGroupKFold`, saved in `reports/overnight_curves_benchmark.json`), we evaluated all three high frequency `timestral-ops` capabilities:

* **Bidirectional 5 minute dropout imputation (~10 to 12 ms per night CPU):**
  * 60 minute gaps (`12` bins, `n = 1,200` points): beat linear interpolation and forward fill on both channels (HR `1.853` vs `1.907` bpm linear, `cov80 = 0.848`; RMSSD `7.832` vs `8.143` ms linear, `cov80 = 0.806`).
  * 30 minute gaps (`6` bins, `n = 600` points): tied linear on HR (`1.501` vs `1.509` bpm, `cov80 = 0.855`) and trailed slightly on short RMSSD (`6.638` vs `6.467` ms, `cov80 = 0.805`). Zero shot `TimestralImputer` earns its value on longer gaps and calibrated 80% uncertainty bands.
* **Cross participant whole night shape classification (`had_post_cutoff_meal`, `had_activity`):**
  * `had_post_cutoff_meal` (ate at or after 20:00): daily summary `0.633` AUROC, 50/50 fusion `0.631`, `TimestralEncoder` 4 stat `0.617` (`199 ms` total encode), morphology 6D `0.546`. Honest tie with simple daily summaries.
  * `had_activity`: all models scored below chance (`0.425` to `0.459` AUROC) across participants, confirming inter user baseline variance dominates cross person classification and motivating strictly within person prompts.
* **Personal `BidirectionalTimestralLoRA` check (`participant 155`, `15` train / `7` held out nights):** ran in `1.06 s` on CPU (`rank=4`, `2` epochs), but overfit on 15 nights (`3.920` vs `2.369` bpm zero shot, `+1.551` bpm worse). Keep zero shot `TimestralImputer` as the default.

## Wellness Scope Note

All features in Autonomic remain strictly for wellness tracking, personal experimentation, and time series research. They exclude medical diagnosis, arrhythmia alerts, disease forecasts, clinical advice, and automated training clearance.
