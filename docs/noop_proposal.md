# Proposal for `ryanbr/noop`: External Push Protocol v1.0 Companion and Deterministic Analytics Upgrades

This document contains a ready to share GitHub Discussion or Issue draft for `ryanbr/noop` (`https://github.com/ryanbr/noop`). It proposes two complementary, scope respectful additions that fit NOOP's offline first, non diagnostic design and keep maintenance pressure off the core repository.

## Copy Ready Discussion Draft

**Title:** Companion Push Protocol v1.0 receiver (`Autonomic`) and optional `StrandAnalytics` deconfounding math

Hi everyone,

First, thank you for building NOOP and documenting both the local `whoop.sqlite` schema and the Push Protocol v1.0 contract so clearly. In `docs/SCOPE.md`, NOOP notes that it ships the push client and format rather than a receiver, leaving dashboards and analytics companions outside the core repo.

I have been running an open source (Apache 2.0), local only wearable research project called **Autonomic** (`https://github.com/GabrielRw/autonomic`), evaluated on three public datasets (`LifeSnaps`, `BUT CGM v1.0.0`, and `1000-days-of-hrv` dev and validation splits; wellness tracking only, no clinical claims). I would like to propose two things:

### Part A: Zero core burden external companion (`Autonomic Studio`)

Autonomic now speaks both NOOP local data paths with zero cloud upload and zero changes required inside `ryanbr/noop`:

1. **macOS read only SQLite connector:** opens `~/Library/Application Support/OpenWhoop/whoop.sqlite` strictly with `?mode=ro` (WAL mode safe), preferring imported rows over derived `noop` rows when both cover a day and preserving `deviceId` provenance.
2. **NOOP Push Protocol v1.0 receiver:** implements `GET` capability negotiation (`NOOP-Push-Accept-Version: 1.0`, bearer auth, persistent `receiverStateId`) and `POST` NDJSON `replace_window` ingestion (`dailyMetric`, `sleepSession`, `workout`, `journal`) with bounded gzip decoding, batch idempotency under `(sourceId, deviceId, batchId)`, single active generation superseding, and atomic window replacement including empty window deletion.

Once connected, NOOP users get optional local extras outside the core app:

* Blind morning check in (1 to 5 subjective readiness gate before revealing tonight's 80% prediction interval from unmodified `Timestral-5M` weights, running offline on CPU).
* Dual channel honest journal impact estimates with 95% bootstrap confidence intervals, pre episode frozen baselines, joint OLS co occurrence adjustment, and automatic prior day Effort tiers (`prior_rest_day`, `prior_moderate_effort`, `prior_high_effort`) requiring zero manual journal logging.
* Retrospective bidirectional gap filling (`TimestralImputer`) for missing nights with explicit `is_imputed` flags and uncertainty bands.
* Exploratory similar past episode matching labeled strictly as historical context (never automated classification).

### Part B: Four pure math upgrades for `StrandAnalytics` (zero ML weights)

In `docs/ANALYTICS.md`, `BehaviorInsights.swift` currently compares naive raw group means (`daysWith` vs `daysWithout`) with a normal approximation Welch t test, and `evaluateIllness` compares trailing 2 days against a 28 day baseline without checking source changes.

Our longitudinal tests surfaced four deterministic, lightweight improvements that fit NOOP's existing Swift and Kotlin parity philosophy:

1. **Causal baseline surprise residuals in `BehaviorInsights`:** compare `actual[t] - baseline[t-1]` (reusing NOOP's existing `Baselines` EWMA) instead of raw values. On `LifeSnaps`, scoring prior day steps against raw `resting_hr` gave `-3.14` bpm due to cross user fitness confounding, while causal surprise recovered the true acute direction (`+0.26 [+0.10, +0.42]` bpm).
2. **Day 1 onset and pre episode frozen causal baseline:** on multi day illness tags, rolling 1 step baselines adapt downward during the episode and dilute the apparent drop. Measuring `actual[t] - baseline(t_onset)` preserved the full signal on `1000-days-of-hrv` Dev+Val (`sick` morning RMSSD: `-5.47` ms adapted vs `-8.09 [-14.02, -2.11]` ms on Day 1 and `-7.00 [-11.83, -2.17]` ms frozen; `mean_hr` `+3.81 [+2.22, +5.79]` bpm frozen).
3. **Co occurrence warnings and optional joint OLS adjustment:** flagging behaviors logged on `>= 60%` of the same nights (and optionally fitting a small OLS over eligible tags) stops confounded labels from taking credit or blame. On `1000-days-of-hrv` Dev+Val, `social` dropped from `-6.38 [-11.01, -1.87]` ms univariate to `-2.09 [-6.70, +1.97]` ms null once adjusted for `alcohol` and `poor_sleep`.
4. **Provenance switch guard in `evaluateIllness`:** suppressing Day 0 strain notices when `scoreInputProvenance` switches source (for example imported CSV to `noop` computed or another strap) avoids artificial step jumps. All 3 `rec_source` switches in `1000-days-of-hrv` Dev+Val landed in the Top 8 morning RMSSD forecast errors (`42.29` ms MAE vs `10.21` ms non transition, a 4.1x spike).

### Questions for maintainers

1. Would you welcome a small link in community integrations or the Push Protocol docs pointing users to Autonomic as an external v1.0 receiver example?
2. If there is interest in Part B, I can open a narrowly scoped PR (or spec first issue with fixed test vectors for Swift and Kotlin parity) starting with the provenance switch guard and causal surprise option in `BehaviorInsights`.

Happy to keep everything aligned with `docs/SCOPE.md`, `CONTRIBUTING.md`, and NOOP's non diagnostic wording rules.

## Alignment Checklist

* **Scope fit:** external receiver lives outside `ryanbr/noop`, keeping core dependencies and PR queue light.
* **Privacy fit:** strictly offline, loopback or LAN HTTP(S) only with user supplied bearer token, zero telemetry, zero cloud accounts.
* **Medical disclaimer fit:** wellness tracking and research only; excludes medical diagnosis, arrhythmia alerts, and clinical claims.
* **Parity fit:** Part B proposals are deterministic math with no randomness or ML runtime, ready for Swift and Kotlin parity vectors.
