# Scientific Backtest: Fitness Age & Biological Age (`Timestral-5M` Negative Result)

Reproducible command: `.venv/bin/python scripts/16_benchmark_fitness_age_negative_result.py`

## 1. Why `Timestral-5M` Does Not Improve Fitness Age or VO2max

Time series foundation models normalize every input window by its own mean and standard deviation (`z` score instance normalization) before encoding. That step erases absolute physiological level (for example `45 bpm` marathoner vs `82 bpm` sedentary resting HR), whereas cross sectional cardiorespiratory fitness (`VO2max`) and HUNT `Fitness Age` depend primarily on absolute Resting HR, body composition, sex, and sustained activity volume.

### A. `LifeSnaps` 5 Fold Cross Validation (`n = 65` Users for VO2max, `n = 62` for Age)

| Model | VO2max MAE (`mL/kg/min`) | VO2max `R2` | Age `>= 30` AUROC | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **HUNT style inputs (`RHR + BMI + Activity + Sex`)** | **`1.992`** | **`+0.813`** | `0.48` | Best and simplest |
| Extended tabular (`+ log RMSSD + RHR std`) | `2.084` | `+0.812` | `0.505` | Ties HUNT inputs |
| `Timestral-5M` trajectory embeddings alone (`384d`) | `5.709` | `-0.024` | `0.56` | Zero signal (level erased by normalization) |
| Hybrid (`Tabular + Timestral-5M`) | `4.102` | `+0.514` | `0.562` | Overfits high dimensional embeddings |

### B. `BUT CGM` Overnight ECG Chronological Age 5 Fold CV (`n = 58` Participants)

* HUNT inputs (`Overnight HR + BMI + Sex + Weekly Training Hours`): MAE `4.64 years` (`R2 = -0.109`).
* HUNT + Overnight ECG `log RMSSD`: MAE `5.12 years` (`R2 = -0.298`).

## 2. What Actually Improves NOOP's Existing `FitnessAgeEngine` (Deterministic Input Cleanup)

In the published Nes et al. HUNT equation (`0.167 mL/kg/min` per bpm vs `0.327 mL/kg/min` per year of age), every `+1.0 bpm` of acute workout fatigue inflates apparent Fitness Age by `+0.511 years`:
* **`2.35x` Less Week to Week Fitness Age Jitter (`Polar H10` Dev+Val `iloc[:845]`):** Replacing raw 7 day mean RHR with our 28 day **rested morning RHR** cuts week to week apparent Fitness Age volatility from `1.53 years` down to **`0.65 years`** (`2.35x` stabler).
* **Eliminates Heavy Training Week Artificial Aging:** During peak training weeks (top 15% load), raw fatigued RHR makes the athlete look artificially older by up to **`+1.69 years`** compared to their true rested baseline.
* **Complementary Blood Biomarker Option (`Lab Book`):** Because NOOP already includes a `labMarker` SQLite table, clinical blood biological age (`Levine PhenoAge` 9 biomarker open equation) can run deterministically when blood labs are logged, keeping `Timestral-5M` focused strictly on dynamic recovery trajectories and gap repair where it wins.
