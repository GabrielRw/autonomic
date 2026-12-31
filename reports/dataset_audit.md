# Vitalstral Recovery: Dataset Audit Report

Generated from verified local CSV downloads of `1000-days-of-hrv` and `BUT CGM v1.0.0` (CC BY 4.0). Raw binary ECG and accelerometer HDF5 files were intentionally excluded.

## 1. BUT CGM Download Verification

* Verified lightweight CSV files matching `SHA256SUMS.txt`: **966**
* Missing target CSV files: **0**
* Hash mismatches: **0**
* Recordings in completeness table: **65** across **60** unique participants
* Repeated participants (grouped together in all cross validation folds): `{'154': 4, '155': 3}`

## 2. Joint Coverage Funnel (Clean Beats + Sleep + History + Meals)

| Cutoff and quality rule | Eligible nights (clean beats) | Participants | Nights with prior night | Participants (prior) | Nights with prior + meal before cutoff | Participants (prior + meal) | Median valid 5 min window fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20:00 standard | 533 | 58 | 475 | 58 | 471 | 58 | 1.0 |
| 20:00 strict | 511 | 58 | 453 | 57 | 449 | 57 | 1.0 |
| 20:00 loose | 540 | 58 | 482 | 58 | 478 | 58 | 1.0 |
| 22:00 standard | 497 | 58 | 439 | 58 | 437 | 58 | 1.0 |

### Exclusion Breakdown (20:00 Standard Rule)

| Exclusion reason | Count |
|---|---:|
| `excluded_no_beats_in_sleep` | 54 |
| `excluded_insufficient_clean_windows` | 11 |
| `excluded_sleep_started_at_or_after_06` | 6 |
| `excluded_sleep_started_before_cutoff` | 4 |
| `missing_sleep_records` | 2 |
| `excluded_implausible_sleep_duration` | 2 |

## 3. Target Distributions (20:00 Standard Rule)

* Overnight median 5 minute RMSSD across eligible nights: **54.14 ms**
* Overnight median HR across eligible nights: **55.1 bpm**
* Sleep handling counts on eligible nights (`0`=automatic, `1`=manual): `{'0.0': 318, '1.0': 215}`
* Eligible nights where reconstructed span differs from reported duration by over 1 minute: **7**

## 4. Dinner Timing Relative to Evening Cutoffs

* Total timestamped meal events (rows sharing a timestamp aggregated): **4286** across **663** logged days
* Days with a meal at or after 20:00: **457** (68.9%)
* Days with a meal at or after 22:00: **151** (22.8%)
* Last meal hour quantiles: median **20.83**, 75th percentile **21.83**, 90th percentile **22.67**

## 5. Activity Log Coverage

* Total parsed activity records: **754**
* Activities with at least one CPET intensity zone recorded: **558** (74.0%)
* Activity class breakdown: `{'other': 79, 'endurance': 568, 'strength': 107}`
* Top 10 activity types: `{'Walking': 234, 'Running': 175, 'Strength Training': 84, 'Cycling': 70, 'Indoor Cycling': 63, 'Orienteering': 18, 'Mountain Biking': 17, 'Hunting': 16, 'Swimming': 12, 'Climbing': 10}`

## 6. Comparison of Open Source Wearable Dataset Candidates

| Dataset | Participants | Duration | Overnight HRV target | Meal logs | Exercise logs | Role in Vitalstral |
|---|---:|---|---|---|---|---|
| `1000-days-of-hrv` | 1 | 1,057 consecutive days | Polar nightly RMSSD + morning RMSSD and HR | None | Daily cardio and noncardio summaries (no intraday timestamps) | Primary Track A longitudinal benchmark |
| `BUT CGM v1.0.0` | 60 (65 recordings) | ~10 days each | ECG derived beat to beat RR at 1,000 Hz | Timestamped foods and macros | Timestamped sports watch activities with CPET zones | Primary Track B combined food, training, and physiology benchmark |
| `CGMacros` | ~45 | ~10 days each | None verified (Fitbit activity + CGM) | Photos and nutrient logs | Fitbit steps and activity | Optional nutrition feature extraction check only |
| Zenodo Garmin Vivosmart 5 | Small cohort / single | Multi month | Wearable daily HRV and sleep summaries | None | Wearable activity logs | Optional secondary check for Garmin schema alignment |
| PhysioNet BIG IDEAs Lab | ~16 | ~10 days each | Empatica E4 wearable signals + CGM | Logged meals (diet focus) | Accelerometry | Secondary backup only if BUT CGM overlap is insufficient |

## 7. Notes on Date Conventions and Limitations

* All BUT CGM calendar dates are shifted per participant by random whole weeks into years 2100 to 2199. Local clock times and within participant order are preserved. Never pool records by shifted year.
* Because food ingestion timestamps (when a user actually opened the app to log a meal) are absent, Track B treats meal records as retrospective and repeats evaluation with 30 minute and 60 minute logging delays.
* Beat to beat RR intervals come from an automated three detector QRS algorithm on single lead ECG. Quality checks enforce physiological bounds, QRS sample adjacency so gaps are never bridged, and an ectopic ratio rule.
