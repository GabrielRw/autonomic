# Scientific Backtest: Long Term Aerobic Adaptation & Zone 2 Cardio

Reproducible command: `.venv/bin/python scripts/14_benchmark_long_term_adaptation.py`

Strict data hygiene: `data/raw/polar.csv` is restricted exclusively to `iloc[:845]` (`798` measured days from 2023 to 2025); the frozen holdout `iloc[845:1057]` is completely untouched.

## 1. False Positive Calibration (1,000 Drifting Autocorrelated Null Trials)

| Method | Null False Positive Rate (Nominal 5.0%) | Verdict |
| :--- | :--- | :--- |
| Naive sliding daily 28d correlation | **76.2%** | Severe hallucination under slow physiological drift |
| Raw 28d non overlapping blocks (undetrended) | **43.3%** | Still inflated by multi month seasonal baseline drift |
| First differenced 28d non overlapping blocks | **6.9%** | Properly calibrated (`11x` to `12x` lower false positives) |

## 2. Multi Year Chest Strap Polar H10 Adaptation (`30` Non Overlapping 28d Blocks)

Personal Zone 2 is defined strictly causally (`cardio >= 15 min` with session `avg_hr` at or below the expanding prior 75th percentile cardio HR) and evaluated only on **unfatigued mornings** (`prior day training < 15 min`).

| Metric | High Zone 2 Blocks (`90 to 91 min/wk`) | Low Zone 2 Blocks (`39 to 41 min/wk`) | Shift | Linear Detrended `r` (`p`) | First Differenced `r` (`p`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Unfatigued Resting HR | `63.83 bpm` | `66.11 bpm` | **`-2.28 bpm`** | `-0.415` (`p=0.0228`) | `-0.357` (`p=0.0571`) |
| Unfatigued Overnight Sleep HRV | `101.73 ms` | `97.38 ms` | **`+4.35 ms`** | `+0.317` (`p=0.1222`) | `+0.389` (`p=0.0604`) |
| Unfatigued Morning HRV | `112.12 ms` | `103.63 ms` | **`+8.48 ms`** | Steady Zone 2 only | High HR cardio `r=-0.11` (`p=0.5635`) |

## 3. Real World Guardrail Verification (WHOOP 4.0, WHOOP 5.0, LifeSnaps)

* **Heavy Lifter Modality Trap (`WHOOP 4.0 user-69-7e79`, `264` workouts):** `158` sessions (`9784.0` min) are Weightlifting or Strength Trainer. Summing raw `HR Zone 2 %` across all sports falsely credits `42.5 min/wk` of Zone 2 and yields wrong sign `r = +0.219` on RHR (`p = 0.3393`). Filtering for continuous aerobic sports reveals only `12.2 min/wk` of true Zone 2 and suppresses a misleading card.
* **Short History Gate (`WHOOP 5.0 user-0002-1aad`):** `80` measured nights is properly held in `Calibrating` until `84` nights (`12` weeks).
* **LifeSnaps Multi User Cohort (`23` Fitbit users, `92` four week blocks):** Naive raw Fitbit Zone 1 minutes produce a wrong sign RHR artifact (`r = +0.331`, `p = 0.0013`) and zero HRV signal (`r = -0.002`). Filtering for sustained `>= 30 min` aerobic sessions and unfatigued mornings eliminates the wrong sign RHR artifact (`r = -0.034`) and recovers a positive within user HRV trend (`r = +0.226`, `p = 0.0619`).

## 4. Minimum History Gate Calibration

| History Window | Independent 28d Blocks | RHR Sign Accuracy | Night HRV Sign Accuracy | UI Confidence Gate |
| :--- | :--- | :--- | :--- | :--- |
| `8 weeks` | `2` | `58.6%` | `75.0%` | **Locked (Calibrating)** |
| `12 weeks` | `3` | `78.6%` | `78.3%` | **Unlock Building** |
| `16 weeks` | `4` | `77.8%` | `86.4%` | **Building** |
| `24 weeks` | `6` | `92.0%` | `90.0%` | **Unlock Solid (if p < 0.05)** |
| `36 weeks` | `9` | `95.5%` | `94.1%` | **Solid** |

## 5. Bidirectional `Timestral-5M` Repair Across 4 Day Unworn Rest Breaks

| 28d Unfatigued Baseline Target | Blocks Tested | Observed Only MAE | Linear Interpolation MAE | Bidirectional `Timestral-5M` MAE |
| :--- | :--- | :--- | :--- | :--- |
| Unfatigued Resting HR (`bpm`) | `28` | `0.668` | `0.625` | **`0.61`** |
| Unfatigued Overnight HRV (`ms`) | `23` | `0.768` | `1.051` (bridges fatigued workout nights) | **`0.647`** (`38.4%` lower error vs linear) |

### Heavy Training Weeks (`5 to 6` Workout Days/Week) Rested Baseline Recovery

When athletes train 6 days per week and barely observe 1 true rest morning per block, projecting `Timestral-5M`'s Day +5 recovery endpoint estimates their true rested baseline more accurately than either a lone rest morning (`0.962` vs `2.608 bpm` RHR across `52` blocks; `1.847` vs `4.572 ms` Sleep HRV across `50` blocks) or averaging fatigued mornings (`1.143 bpm` and `2.025 ms`).

## 6. Exercise Science & Multi Month Forecast Negative Result

* **Total Cardio vs Zone 2 Alone:** Combining all continuous aerobic intensities correlates even more strongly with rested Overnight Sleep HRV (`r = +0.633`, `p = 0.0007`) than Zone 2 in isolation (`r = +0.546`). NOOP should rank all multi month candidates (Total Cardio, Easy Zone 2, Hard Cardio, Strength Load, Sleep Duration, Logged Habits) and use honest association wording.
* **Why 3 Month and 6 Month Forecasts Are Excluded:** Walk forward tests show linear slope extrapolation blows up to `4.03 bpm` / `7.76 ms` MAE at 3 months and `7.04 bpm` / `12.52 ms` at 6 months. Even `Timestral-5M` loses to a flat current baseline on Sleep HRV at 3 months (`5.11 ms` vs `4.82 ms`, with 80% interval coverage dropping to `50.0%`) and requires `12.85 bpm` wide bands on Resting HR at 6 months. Keep predictions strictly to `Next 5 Mornings`.
