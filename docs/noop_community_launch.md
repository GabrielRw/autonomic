# NOOP Community Launch Drafts

This document holds ready to share drafts for our upstream analytics contribution to `ryanbr/noop` and the companion offline tool `GabrielRw/autonomic`.

No pull request has been opened on `ryanbr/noop` and no public post has been published automatically. All drafts preserve full credit for the `3,282` upstream commits, `60+` contributors, and `PolyForm Noncommercial 1.0.0` license.

Live fork links:

* Fork branch: https://github.com/GabrielRw/noop/tree/feat/causal-surprise-and-source-switch-guard
* Compare and PR URL: https://github.com/ryanbr/noop/compare/main...GabrielRw:noop:feat/causal-surprise-and-source-switch-guard
* Fork commit: `147f4249` (`22 files changed, 698 insertions(+), 34 deletions(-)` vs `origin/main`)
* License separation: NOOP changes live strictly in `GabrielRw/noop` (`PolyForm Noncommercial 1.0.0`). Autonomic lives strictly in `GabrielRw/autonomic` (`Apache 2.0`) and never copies NOOP source code.

---

## 1. Ready to Paste `ryanbr/noop` Pull Request Body

Title: `feat: add source switch guard and causal surprise helpers to StrandAnalytics`

```markdown
## What this PR does

Adds three small, deterministic, zero dependency analytics improvements to `StrandAnalytics` with Swift and Kotlin parity, motivated by longitudinal backtests across public wearable datasets:

1. **Device or source switch suppression in `IllnessSignalEngine`** (`IllnessSignalEngine.swift` and `IllnessSignalEngine.kt`):
   * Adds `sourceSwitch: Bool = false` (`val sourceSwitch: Boolean = false`) to `Context`.
   * Adds `case sourceSwitch` (`SOURCE_SWITCH`) to `SuppressionReason` (and introduces the `SuppressionReason` enum plus backward compatible `suppressionReasons: List<SuppressionReason> = emptyList()` on `Result` in Kotlin to match Swift).
   * Routes `sourceSwitch` through the existing `confounderDampen` (`0.45`) pipeline with label `"device or source change"`.
   * Updates `Strand/Screens/SkinTempCardsView.swift` (`localizedConfounder`) and adds `"Device or source change"` translations across all 10 locales in `Strand/Resources/Localizable.xcstrings`.
   * Defaults keep existing callers 100% backward compatible.

2. **Causal surprise residual helper in `EffectRanker`** (`EffectRanker.swift` and `EffectRanker.kt`):
   * Pure, DB free static helper `causalSurpriseResiduals(outcomeByDay:, ewmaSpan: 7, minPrior: 3)`.
   * Uses `alpha = 2 / (ewmaSpan + 1)` across sorted `"yyyy-MM-dd"` calendar days, emitting `actual - priorEwma` strictly after `minPrior` prior finite days have been folded in so future days never leak backward.

3. **Co occurring behavior overlap helper and causal ranking in `EffectRanker`** (`EffectRanker.swift` and `EffectRanker.kt`):
   * Pure, DB free static helper `coOccurringBehaviors(behaviors:, minDays: 3, minOverlapFraction: 0.60)` returning deterministically sorted partner tags logged on at least `minOverlapFraction` of a tag's logged days.
   * Pure helper `rankCausalSurprise(behaviors:, controls:, outcomeByDay:, outcome:, minLag: 1, ewmaSpan: 7, minPrior: 3)` scoring strictly on causal EWMA residuals, restricting candidate lags to `>= minLag` (default `1`, eliminating `same day` reverse timing), and keeping readable raw `meanWith` / `meanWithout` on matched residual days.

4. **Production UI wiring in Swift and Kotlin** (`InsightsHubView.swift`, `InsightsHubScreen.kt`, and `AppViewModel.kt`):
   * `IllnessSignalEngine.detectSourceSwitch(recentSources:, baselineSources:)` wired into `AppViewModel.illnessJournalContext`.
   * `InsightsHubViewModel` switched from raw `EffectRanker.rank` to `EffectRanker.rankCausalSurprise` and now computes `coOccurring`.
   * `MoverCard` renders a muted neutral `"No clear pattern"` state with no directional `%` delta badge when `!effect.significant`, and displays a localized `"Often logged with: ..."` footnote when co occurring tags exist (all 9 Android `strings.xml` locales and all 10 Apple `Localizable.xcstrings` locales added).

Why these changes? Measured across public datasets (wellness research only, no diagnosis claims):

* `1000-days-of-hrv` Dev+Val (`iloc[:845]`): all 3 `rec_source` device switches landed in the Top 8 morning RMSSD errors (`42.29 ms` vs `10.21 ms` MAE, `4.1x` error spike).
* `1000-days-of-hrv` Dev+Val: `social` appeared to drop HRV (`-6.38 [-11.01, -1.87]` ms) univariately, then collapsed to null (`-2.09 [-6.70, +1.97]` ms) once adjusted jointly for `alcohol` and `poor_sleep`.
* `LifeSnaps` (`N = 71`): prior day steps vs raw `resting_hr` read `-3.14` bpm (driven by baseline drift) and reversed to `+0.26 [+0.10, +0.42]` bpm under causal surprise residuals.

Fork branch preserves all `3,282` upstream commits, `LICENSE` (`PolyForm Noncommercial 1.0.0`), and `ATTRIBUTION.md`. Everything stays 100% offline on device.

## Type of change

- [ ] Bug fix
- [x] New feature
- [ ] Refactor / cleanup
- [ ] Documentation
- [ ] CI / tooling

## How it was tested

* Swift package tests (`swift test --package-path Packages/StrandAnalytics`): **2,157 tests passed, 0 failures** (`83.292s`). Covers `IllnessSignalEngineTests` (`detectSourceSwitch`, `sourceSwitch` dampening) and `EffectRankerTests` (`causalSurpriseResiduals`, `coOccurringBehaviors`, `rankCausalSurprise`) using shared numeric vectors.
* Android unit tests (`./gradlew testFullDebugUnitTest --tests "com.noop.analytics.IllnessSignalEngineTest" --tests "com.noop.analytics.EffectRankerTest"`): **BUILD SUCCESSFUL**, `IllnessSignalEngineTest` **13/13 passed** (`0.006s`), `EffectRankerTest` **15/15 passed** (`0.051s`), zero warnings in touched files.
* Android Emulator live verification (`Pixel_7_Pro`, `./gradlew assembleDemoDebug`, untouched 120 day synthetic `DemoSeeder`, `0` crashes in `AndroidRuntime:E`):
  * **Before:** `What Moves You` highlighted `Any alcohol?` at #1 claiming `Charge was 15% higher (avg 50 vs 43, n=6 vs 34) (same day)` (`d = 0.78 moderate`) and `Caffeine after 4pm?` as `9% higher` (`2 mornings later`).
  * **After:** all 3 random demo cards calmly render neutral `No clear pattern` with no loud `%` delta badges, `Any alcohol?` drops to the bottom at `next morning` (`lag = 1`) instead of impossible `same day` (`lag = 0`), and `Felt stressed?` surfaces `Often logged with: Caffeine after 4pm?`.
* Doc comment lint (`python3 Tools/doc_comment_lint.py`): **OK**, `0` new detached doc comments (`2354` files, `23` baselined sites remaining).
* i18n coverage (`python3.12 Tools/i18n_audit.py --ci HEAD`): **exit 0** across Android, Apple, focus locales, and non focus locales.
* Parity ratchet: intentionally left `Tools/parity_twin_map.json`, `Tools/parity_ledger_baseline.json`, and `Tools/parity_dispositions.json` untouched rather than inventing upstream issue numbers.
* Not tested on physical BLE strap hardware because no BLE, decoder, or database schema code was modified.

## Checklist

- [x] Swift package tests pass for any package I touched (`swift test` in `Packages/<name>`)
- [x] Android unit tests pass if I touched `android/` (`./gradlew testFullDebugUnitTest` scoped to the two modified analytics test classes)
- [x] No new build warnings introduced
- [ ] UI changes use only `StrandDesign` tokens (no layout or visual UI changes made; only one localized confounder label case added in `SkinTempCardsView.swift`)
- [x] No hardcoded hex frame bytes; protocol facts live in the schema / decoders
- [x] Follows the conventions in [`docs/CONTRIBUTING.md`](../docs/CONTRIBUTING.md)
- [x] I did not commit generated output (`Strand.xcodeproj/`) or any secrets/keystores

## Related issues

None yet (ready to bind an issue number if maintainers want a parity disposition for the two new pure helpers before wiring UI callers).
```

---

## 2. Ready to Post `r/NoopBand` Reddit Post

Title: `Sharing an offline Swift + Kotlin analytics PR for NOOP (device switch guard + causal surprise helpers) and a Push Protocol v1.0 companion`

Body:

> First, huge respect to ryanbr and all 60+ contributors behind NOOP. Preserving the full 3,282 commit history, the PolyForm Noncommercial 1.0.0 license, and the 100% offline ethos matters a lot to this community, so anything I forked keeps every commit, license file, and attribution line intact and never adds a cloud backend or account.
>
> I have been running leak free longitudinal benchmarks on public wearable datasets (`1000-days-of-hrv`, `LifeSnaps`, `BUT CGM`, and anonymized CC BY 4.0 WHOOP 4.0 and 5.0 exports) and wanted to contribute back two small, practical upgrades in plain Swift and Kotlin:
>
> 1. **Device or source switch guard in `IllnessSignalEngine`**: On `1000-days-of-hrv`, all 3 data source switches landed in the Top 8 morning RMSSD errors (`42.29 ms` vs `10.21 ms` MAE, a `4.1x` jump). Adding an optional `sourceSwitch` context flag routes device changes through the existing `0.45` confounder dampening path so a strap swap is less likely to look like sudden strain.
> 2. **Two pure helper functions in `EffectRanker`**: `causalSurpriseResiduals` computes strictly causal one step EWMA residuals (`actual - priorEwma` with zero future leakage), which flipped a misleading `LifeSnaps` steps correlation from `-3.14` bpm raw to `+0.26 [+0.10, +0.42]` bpm. `coOccurringBehaviors` surfaces tags that mostly appear together, after `social` dropped from `-6.38 ms` univariate to null (`-2.09 [-6.70, +1.97]` ms) once adjusted for `alcohol` and `poor_sleep`.
>
> Both Swift and Kotlin tests pass locally (`2,157/2,157` Swift tests in `StrandAnalytics`, `13/13` `IllnessSignalEngineTest`, `15/15` `EffectRankerTest`), along with `doc_comment_lint.py` and `i18n_audit.py --ci HEAD` across all locales. On the `Pixel_7_Pro` Android Emulator with NOOP's untouched 120 day demo dataset, `Any alcohol?` went from a misleading #1 `15% higher (same day)` card down to a calm neutral `No clear pattern` at `next morning`, and `Felt stressed?` surfaced `Often logged with: Caffeine after 4pm?`. The branch is sitting cleanly on my fork here (no uninvited PR spammed onto upstream yet, happy to open it if maintainers want it):
> https://github.com/GabrielRw/noop/tree/feat/causal-surprise-and-source-switch-guard
>
> Compare view:
> https://github.com/ryanbr/noop/compare/main...GabrielRw:noop:feat/causal-surprise-and-source-switch-guard
>
> Separately, if anyone wants optional local forecasting intervals (`Timestral-5M`), automatic prior day Effort tiers without filling a journal, or 5 day gap repair on their own machine, I built a completely separate Apache 2.0 companion web app (`Autonomic Studio`) that talks to NOOP read only via local `whoop.sqlite` or the existing **Push Protocol v1.0** (`replace_window` NDJSON, tested live with `296` gzipped rows returning HTTP `200`). On real WHOOP 4.0 data (`user-69-7e79`, `n = 277` nights), it scored `21.090 ms` MAE with `78.7%` coverage on an 80% interval (vs `22.522 ms` `med7`), auto detected `prior_high_effort` at `-8.83 [-15.63, -2.34]` ms HRV without manual tags, and cut 5 day HRV gap error by `21.7%` vs linear interpolation (`21.934` vs `28.029 ms`). On smaller WHOOP 5.0 data (`user-0002-1aad`, `n = 64`), simple `med7` still won (`7.727` vs `8.296 ms`), and I report the nulls openly.
>
> Repo (strictly separate Apache 2.0 repo, no NOOP source copied):
> https://github.com/GabrielRw/autonomic
>
> Wellness tracking and research only, not medical advice. Would love feedback on whether the Swift + Kotlin `StrandAnalytics` helpers would be useful to wire into the UI, and what edge cases you hit most often when switching bands or reading journal insights.

---

## 3. Ready to Post NOOP Discord Message

> Hey folks, quick heads up on two offline analytics helpers I built for `StrandAnalytics` (Swift + Kotlin parity, zero deps, full `3,282` commit history and PolyForm license preserved on my fork, no cloud):
>
> * `IllnessSignalEngine`: optional `sourceSwitch` context flag + `SuppressionReason.sourceSwitch` (`"device or source change"`), wired into the existing `0.45` confounder dampening pipeline plus all 10 `Localizable.xcstrings` entries. Motivated by `1000-days-of-hrv`, where all 3 source switches hit the Top 8 HRV errors (`42.29` vs `10.21 ms` MAE, `4.1x`).
> * `EffectRanker`: two pure static helpers, `causalSurpriseResiduals` (strictly causal EWMA residuals, no future leakage) and `coOccurringBehaviors` (flags overlapping journal tags before reading a univariate effect as isolated).
>
> Verified locally: `swift test` (`2,157/2,157`), Gradle `IllnessSignalEngineTest` (`13/13`) and `EffectRankerTest` (`15/15`), `doc_comment_lint.py`, and `i18n_audit.py --ci HEAD` all green. Wired into `InsightsHubView.swift`, `InsightsHubScreen.kt`, and `AppViewModel.kt`, and verified live on `Pixel_7_Pro` (Before showed `Any alcohol?` at #1 `+15% same day`; After shows neutral `No clear pattern` at `next morning` and `Often logged with: Caffeine after 4pm?`). Left `parity_twin_map.json` untouched rather than inventing issue numbers.
>
> Branch: https://github.com/GabrielRw/noop/tree/feat/causal-surprise-and-source-switch-guard
> Compare: https://github.com/ryanbr/noop/compare/main...GabrielRw:noop:feat/causal-surprise-and-source-switch-guard
>
> Also built a separate Apache 2.0 local companion (`https://github.com/GabrielRw/autonomic`) that connects read only via `whoop.sqlite` or Push Protocol v1.0 (`replace_window` NDJSON) if anyone wants optional `Timestral-5M` intervals, automatic Effort tiers, or gap repair. Let me know if it makes sense to open the PR upstream or wire UI callers first.
