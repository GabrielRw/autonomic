"""Honest Journal engine: SQLite store, trend adjusted surprise associations, and episode similarity.

Core design principles derived from Autonomic Tracks A through D:
  * Single user journal storage uses stdlib SQLite (< 1 ms queries, clean edits and GDPR deletes).
  * Habit associations use causal forecast surprise residuals (actual minus expected),
    with 95% bootstrap confidence intervals, minimum sample guardrails, and co occurrence flags.
  * Episode similarity uses frozen timestral-ops embeddings (cosine distance against past tagged
    episodes) so users get helpful tag suggestions starting from just a few labeled events.
"""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from autonomic.track_d_events import assign_contiguous_episodes

EPISODE_TAGS = ("sick", "travel", "stress", "alcohol", "hard_training", "illness", "fatigue")
AUTO_EFFORT_TAGS = ("prior_rest_day", "prior_moderate_effort", "prior_high_effort")


def derive_effort_tier_entries(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Derive automatic prior day Effort tier tags aligned to the following morning wake date.

    Uses NOOP 0 to 100 Effort (`daily_strain`) when available (<48 rest, 48 to 67 moderate,
    >=67 high), otherwise falls back to `workout_dur_min` (<15 rest, 15 to 60 moderate, >=60 high).
    """
    if df.empty or "date" not in df.columns:
        return []
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()
    work = work.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    max_d = work["date"].max()

    use_strain = False
    if "daily_strain" in work.columns:
        strain_s = pd.to_numeric(work["daily_strain"], errors="coerce")
        if int(strain_s.notna().sum()) >= 1:
            use_strain = True

    use_workout = False
    if not use_strain and "workout_dur_min" in work.columns:
        dur_s = pd.to_numeric(work["workout_dur_min"], errors="coerce")
        if int(dur_s.notna().sum()) >= 1:
            use_workout = True

    if not use_strain and not use_workout:
        return []

    derived: list[dict[str, Any]] = []
    for _, row in work.iterrows():
        d_val = pd.Timestamp(row["date"]).normalize()
        next_d = d_val + timedelta(days=1)
        if next_d > max_d:
            continue
        if use_strain:
            raw_v = pd.to_numeric(row.get("daily_strain"), errors="coerce")
            if not np.isfinite(raw_v):
                continue
            eff = float(raw_v)
            if eff < 48.0:
                tag = "prior_rest_day"
            elif eff < 67.0:
                tag = "prior_moderate_effort"
            else:
                tag = "prior_high_effort"
            note = f"Prior day Effort {eff:.0f}/100"
        else:
            raw_v = pd.to_numeric(row.get("workout_dur_min"), errors="coerce")
            if not np.isfinite(raw_v):
                continue
            dur = float(raw_v)
            if dur < 15.0:
                tag = "prior_rest_day"
            elif dur < 60.0:
                tag = "prior_moderate_effort"
            else:
                tag = "prior_high_effort"
            note = f"Prior day workout {dur:.0f} min"
        derived.append(
            {
                "date": str(next_d.date()),
                "tag": tag,
                "value": 1,
                "notes": note,
                "source": "auto_effort",
            }
        )
    return derived


class JournalStore:
    """Lightweight local SQLite store for daily journal tags and notes."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS journal_entries (
                date TEXT NOT NULL,
                tag TEXT NOT NULL,
                value INTEGER NOT NULL DEFAULT 1,
                notes TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT 'manual',
                updated_at_utc TEXT NOT NULL,
                PRIMARY KEY (date, tag)
            )
            """
        )
        return conn

    def upsert_entry(
        self,
        date: str,
        tag: str,
        value: int = 1,
        notes: str = "",
        source: str = "manual",
    ) -> dict[str, Any]:
        d_str = str(pd.Timestamp(date).date())
        clean_tag = str(tag).strip().lower().replace(" ", "_")
        if not clean_tag:
            raise ValueError("Tag must be non empty.")
        val_int = 1 if int(value) != 0 else 0
        now_utc = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO journal_entries(date, tag, value, notes, source, updated_at_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(date, tag) DO UPDATE SET
                    value = excluded.value,
                    notes = excluded.notes,
                    source = excluded.source,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (d_str, clean_tag, val_int, str(notes), str(source), now_utc),
            )
        return {
            "date": d_str,
            "tag": clean_tag,
            "value": val_int,
            "notes": str(notes),
            "source": str(source),
            "updated_at_utc": now_utc,
        }

    def upsert_many(self, entries: list[dict[str, Any]]) -> int:
        if not entries:
            return 0
        now_utc = datetime.now(timezone.utc).isoformat()
        rows = []
        for e in entries:
            d_str = str(pd.Timestamp(e["date"]).date())
            clean_tag = str(e["tag"]).strip().lower().replace(" ", "_")
            if not clean_tag:
                continue
            val_int = 1 if int(e.get("value", 1)) != 0 else 0
            rows.append((d_str, clean_tag, val_int, str(e.get("notes", "")), str(e.get("source", "import")), now_utc))
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO journal_entries(date, tag, value, notes, source, updated_at_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(date, tag) DO UPDATE SET
                    value = excluded.value,
                    notes = excluded.notes,
                    source = excluded.source,
                    updated_at_utc = excluded.updated_at_utc
                """,
                rows,
            )
        return len(rows)

    def list_entries(self) -> list[dict[str, Any]]:
        if not self.db_path.exists():
            return []
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT date, tag, value, notes, source, updated_at_utc FROM journal_entries ORDER BY date ASC, tag ASC"
            )
            return [dict(r) for r in cur.fetchall()]

    def delete_entry(self, date: str, tag: str) -> None:
        if not self.db_path.exists():
            return
        d_str = str(pd.Timestamp(date).date())
        clean_tag = str(tag).strip().lower().replace(" ", "_")
        with self._connect() as conn:
            conn.execute("DELETE FROM journal_entries WHERE date = ? AND tag = ?", (d_str, clean_tag))

    def purge_all(self) -> None:
        if self.db_path.exists():
            self.db_path.unlink()


def generate_demo_journal_bundle(n_days: int = 90, seed: int = 42) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Generate a deterministic 90 day synthetic Garmin/Whoop athlete series plus journal tags.

    Includes:
      * Two multi day sick episodes (days 28 to 31 and days 72 to 75)
      * Two travel dips (days 45 to 47 and days 81 to 82)
      * Genuine alcohol surprise hit (~ -7.5 ms HRV, +2.8 bpm RHR)
      * Null late_meal nights (zero true effect, echoing Track B)
      * Confounded magnesium nights logged primarily during already declining HRV stretches
      * One 4 day missing gap (days 21 to 24)
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-09-15", periods=n_days, freq="D")
    t = np.arange(n_days, dtype=float)

    seasonal_hrv = 3.2 * np.sin(2.0 * np.pi * t / 14.0)
    seasonal_hr = -1.0 * np.sin(2.0 * np.pi * t / 14.0)
    rmssd = 56.0 + seasonal_hrv + rng.normal(0.0, 2.8, size=n_days)
    rhr = 52.0 + seasonal_hr + rng.normal(0.0, 1.0, size=n_days)
    workout = np.where(t % 7 == 6, 0.0, np.clip(rng.normal(48.0, 18.0, size=n_days), 0.0, 110.0))

    entries: list[dict[str, Any]] = []

    def add_tag(idx: int, tag: str, notes: str = "") -> None:
        if 0 <= idx < n_days:
            entries.append(
                {
                    "date": str(dates[idx].date()),
                    "tag": tag,
                    "value": 1,
                    "notes": notes,
                    "source": "demo",
                }
            )

    # Sick episodes (similar multi day shapes so nearest neighbor retrieval shines).
    sick_ep1 = [28, 29, 30, 31]
    sick_ep2 = [72, 73, 74, 75]
    if n_days >= 78:
        rmssd[28:32] -= np.array([10.5, 16.0, 13.8, 8.2])
        rhr[28:32] += np.array([4.0, 6.6, 5.4, 2.8])
        workout[28:32] = 0.0
        for i in sick_ep1:
            add_tag(i, "sick", "fever and sore throat")

        rmssd[72:76] -= np.array([9.8, 15.2, 13.1, 7.6])
        rhr[72:76] += np.array([3.8, 6.1, 5.0, 2.6])
        workout[72:76] = 0.0
        # Leave the second sick episode untagged on day 74? Actually tag day 72 only so
        # similarity highlights the past labeled sick episode!
        add_tag(72, "sick", "early cold symptoms")

    # Travel dips.
    if n_days >= 84:
        rmssd[45:48] -= np.array([7.5, 6.8, 5.2])
        rhr[45:48] += np.array([2.8, 2.5, 1.9])
        for i in (45, 46):
            add_tag(i, "travel", "overnight flight")
        rmssd[81:83] -= np.array([7.2, 6.5])
        rhr[81:83] += np.array([2.6, 2.3])
        add_tag(81, "travel", "work trip")

    # Alcohol nights with genuine negative surprise (~ -7.5 ms HRV, +2.8 bpm RHR).
    alcohol_days = [6, 12, 18, 36, 42, 51, 57, 63, 68, 78, 85]
    for i in alcohol_days:
        if i < n_days:
            rmssd[i] -= 7.5 + float(rng.normal(0.0, 1.2))
            rhr[i] += 2.8 + float(rng.normal(0.0, 0.5))
            add_tag(i, "alcohol", "evening drinks")

    # Late meal nights spread evenly across cycle phases (zero true effect, Track B null result).
    late_meal_days = [5, 11, 16, 26, 35, 40, 46, 52, 56, 61, 65, 70, 79, 83, 88]
    for i in late_meal_days:
        if i < n_days:
            add_tag(i, "late_meal", "dinner after 21:00")

    # Magnesium deliberately confounded with already low baseline days (reverse causality demo).
    low_idx = [i for i in range(5, n_days) if seasonal_hrv[i] < -1.5 and i not in sick_ep1 and i not in sick_ep2]
    for i in low_idx[:12]:
        add_tag(i, "magnesium", "logged while feeling tired")

    # Rare new tag (should show "Needs more data").
    for i in (10, 55, 86):
        add_tag(i, "sauna", "20 min evening session")

    # Realistic 4 day missing gap.
    if n_days >= 26:
        rmssd[21:25] = np.nan
        rhr[21:25] = np.nan

    bedtimes = ["22:50" if int(i) % 3 == 0 else ("23:25" if int(i) % 3 == 1 else "23:10") for i in range(n_days)]
    waketimes = ["06:45" if int(i) % 2 == 0 else "07:10" for i in range(n_days)]

    df = pd.DataFrame(
        {
            "date": dates,
            "source": "demo",
            "night_rmssd": np.round(rmssd, 2),
            "resting_hr": np.round(rhr, 2),
            "sleep_start": bedtimes,
            "sleep_end": waketimes,
            "workout_dur_min": np.round(workout, 1),
        }
    )
    return df, entries


def _causal_expected_series(
    values: np.ndarray,
    forecaster: Any | None,
    use_log: bool = False,
    context_len: int = 56,
    batch_size: int = 64,
    min_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Return strictly causal (p10, p50, p90, engine) arrays ending before each target day."""
    n = len(values)
    s = pd.Series(values, dtype=float)
    ewma_exp = s.shift(1).ewm(span=7, min_periods=3, adjust=True).mean().to_numpy(dtype=float)
    roll_std = s.shift(1).rolling(28, min_periods=5).std(ddof=1).to_numpy(dtype=float)
    spread = np.where(np.isfinite(roll_std), np.maximum(roll_std, min_scale), min_scale)
    p10_fb = ewma_exp - 1.28155 * spread
    p90_fb = ewma_exp + 1.28155 * spread
    if forecaster is None:
        return p10_fb, ewma_exp, p90_fb, "ewma7_surprise_fallback"

    work = np.log(np.where(values > 0, values, np.nan)) if use_log else values.copy()
    valid_targets = [i for i in range(7, n) if np.sum(np.isfinite(work[max(0, i - context_len) : i])) >= 7]
    if not valid_targets:
        return p10_fb, ewma_exp, p90_fb, "ewma7_surprise_fallback"

    ctx_mat = np.full((len(valid_targets), context_len), np.nan, dtype=float)
    for row_i, t_i in enumerate(valid_targets):
        lo = max(0, t_i - context_len)
        sl = work[lo:t_i]
        ctx_mat[row_i, context_len - len(sl) :] = sl

    p10_out = p10_fb.copy()
    p50_out = ewma_exp.copy()
    p90_out = p90_fb.copy()
    probe = forecaster.forecast(np.linspace(1.0, 2.0, 28), prediction_length=1)
    q_levels = [float(q) for q in probe.quantile_levels]
    i10 = int(np.argmin([abs(lv - 0.1) for lv in q_levels]))
    i50 = int(np.argmin([abs(lv - 0.5) for lv in q_levels]))
    i90 = int(np.argmin([abs(lv - 0.9) for lv in q_levels]))
    for start in range(0, len(valid_targets), batch_size):
        end = min(len(valid_targets), start + batch_size)
        try:
            fc = forecaster.forecast(ctx_mat[start:end], prediction_length=1, clip_nonnegative=False)
        except TypeError:
            fc = forecaster.forecast(ctx_mat[start:end], prediction_length=1)
        q_arr = np.asarray(fc.quantiles, dtype=float)[:, 0, 0, :]
        q10 = q_arr[:, i10]
        q50 = q_arr[:, i50]
        q90 = q_arr[:, i90]
        if use_log:
            q10, q50, q90 = np.exp(q10), np.exp(q50), np.exp(q90)
        for k, t_i in enumerate(valid_targets[start:end]):
            if np.isfinite(q50[k]):
                p50_out[t_i] = float(q50[k])
            if np.isfinite(q10[k]):
                p10_out[t_i] = float(q10[k])
            if np.isfinite(q90[k]):
                p90_out[t_i] = float(q90[k])
    return p10_out, p50_out, p90_out, "timestral_5m_surprise"


def _group_contiguous_positions(pos: np.ndarray) -> list[list[int]]:
    """Group sorted integer day indices into contiguous runs (gap > 1 day splits episodes)."""
    if len(pos) == 0:
        return []
    episodes: list[list[int]] = [[int(pos[0])]]
    for idx_val in pos[1:]:
        i = int(idx_val)
        if i == episodes[-1][-1] + 1:
            episodes[-1].append(i)
        else:
            episodes.append([i])
    return episodes


def _bootstrap_joint_ols(
    design_mat: np.ndarray,
    y: np.ndarray,
    n_resamples: int = 500,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit joint OLS via lstsq and return (coef, ci_lo, ci_hi) excluding intercept."""
    beta = np.linalg.lstsq(design_mat, y, rcond=None)[0][1:]
    n_obs = len(y)
    n_boot = max(100, min(int(n_resamples), 500))
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, len(beta)), dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_obs, size=n_obs)
        boots[b] = np.linalg.lstsq(design_mat[idx], y[idx], rcond=None)[0][1:]
    ci_lo = np.percentile(boots, 2.5, axis=0)
    ci_hi = np.percentile(boots, 97.5, axis=0)
    return beta, ci_lo, ci_hi


def _bootstrap_mean_ci(
    vals: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    if len(vals) == 0:
        return float("nan"), float("nan")
    if len(vals) == 1:
        v = float(vals[0])
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_resamples, len(vals)))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compute_journal_associations(
    df: pd.DataFrame,
    entries: list[dict[str, Any]],
    forecaster: Any | None = None,
    min_samples: int = 5,
    n_resamples: int = 2000,
    seed: int = 42,
    include_auto_effort: bool = True,
) -> dict[str, Any]:
    """Compute dual channel raw space surprise, frozen episode, composite, and OLS associations."""
    t0 = time.perf_counter()
    if df.empty:
        return {"engine": "none", "latency_ms": 0.0, "n_days": 0, "associations": []}

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()
    work = work.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    idx = pd.date_range(work["date"].min(), work["date"].max(), freq="D")
    reidx = work.set_index("date").reindex(idx)

    rmssd = pd.to_numeric(reidx["night_rmssd"], errors="coerce").to_numpy(dtype=float)
    rhr = pd.to_numeric(reidx["resting_hr"], errors="coerce").to_numpy(dtype=float)

    # Verified Tier 1 rule: raw space forecasts for both channels.
    p10_rmssd, exp_rmssd, p90_rmssd, engine = _causal_expected_series(
        rmssd, forecaster=forecaster, use_log=False, min_scale=1.5
    )
    p10_rhr, exp_rhr, p90_rhr, _ = _causal_expected_series(
        rhr, forecaster=forecaster, use_log=False, min_scale=0.6
    )

    surp_rmssd = rmssd - exp_rmssd
    surp_rhr = rhr - exp_rhr
    sd_rmssd = np.maximum((p90_rmssd - p10_rmssd) / 2.563103, 1.5)
    sd_rhr = np.maximum((p90_rhr - p10_rhr) / 2.563103, 0.6)
    z_rmssd = surp_rmssd / sd_rmssd
    z_rhr = surp_rhr / sd_rhr
    composite_arr = np.where(
        np.isfinite(z_rmssd) & np.isfinite(z_rhr),
        0.5 * (z_rhr - z_rmssd),
        np.nan,
    )

    date_to_i = {str(d.date()): i for i, d in enumerate(idx)}
    merged_entries: list[dict[str, Any]] = []
    if include_auto_effort:
        auto_entries = derive_effort_tier_entries(work)
        explicit_keys = {
            (str(pd.Timestamp(e["date"]).date()), str(e.get("tag", "")).strip().lower().replace(" ", "_"))
            for e in entries
        }
        for ae in auto_entries:
            key = (str(ae["date"]), str(ae["tag"]))
            if key not in explicit_keys:
                merged_entries.append(ae)
    merged_entries.extend(entries)

    tag_dates: dict[str, set[str]] = {}
    for e in merged_entries:
        if int(e.get("value", 1)) != 1:
            continue
        t_name = str(e.get("tag", "")).strip().lower().replace(" ", "_")
        d_str = str(pd.Timestamp(e["date"]).date())
        if t_name and d_str in date_to_i:
            tag_dates.setdefault(t_name, set()).add(d_str)

    # Joint OLS adjustment across tags with >= min_samples scored HRV days.
    ols_map: dict[str, tuple[float, float, float]] = {}
    eligible_tags: list[str] = []
    valid_y_mask = np.isfinite(surp_rmssd)
    for t_name in sorted(tag_dates.keys()):
        pos_t = np.array([date_to_i[d] for d in sorted(tag_dates[t_name])], dtype=int)
        if int(np.sum(np.isfinite(surp_rmssd[pos_t]))) >= min_samples:
            eligible_tags.append(t_name)

    # Drop the reference middle tier if all three exhaustive Effort tiers are present.
    if all(t in eligible_tags for t in AUTO_EFFORT_TAGS):
        eligible_tags = [t for t in eligible_tags if t != "prior_moderate_effort"]

    if len(eligible_tags) >= 2 and int(np.sum(valid_y_mask)) > len(eligible_tags) + 1:
        y_indices = np.where(valid_y_mask)[0]
        y_vec = surp_rmssd[y_indices]
        design = np.ones((len(y_indices), 1 + len(eligible_tags)), dtype=float)
        for col_j, t_name in enumerate(eligible_tags):
            pos_set = {date_to_i[d] for d in tag_dates[t_name]}
            design[:, col_j + 1] = [1.0 if int(day_i) in pos_set else 0.0 for day_i in y_indices]
        ols_beta, ols_lo, ols_hi = _bootstrap_joint_ols(
            design, y_vec, n_resamples=n_resamples, seed=seed
        )
        for col_j, t_name in enumerate(eligible_tags):
            ols_map[t_name] = (float(ols_beta[col_j]), float(ols_lo[col_j]), float(ols_hi[col_j]))

    associations: list[dict[str, Any]] = []
    for tag, dset in sorted(tag_dates.items()):
        pos = np.array([date_to_i[d] for d in sorted(dset)], dtype=int)
        mask_yes = np.zeros(len(idx), dtype=bool)
        mask_yes[pos] = True

        sr_yes = surp_rmssd[mask_yes]
        sr_yes = sr_yes[np.isfinite(sr_yes)]
        shr_yes = surp_rhr[mask_yes]
        shr_yes = shr_yes[np.isfinite(shr_yes)]
        comp_yes = composite_arr[mask_yes]
        comp_yes = comp_yes[np.isfinite(comp_yes)]

        raw_yes = rmssd[mask_yes]
        raw_yes = raw_yes[np.isfinite(raw_yes)]
        raw_no = rmssd[~mask_yes]
        raw_no = raw_no[np.isfinite(raw_no)]
        naive_diff = float(np.mean(raw_yes) - np.mean(raw_no)) if (len(raw_yes) and len(raw_no)) else None

        n_scored = int(len(sr_yes))
        if n_scored > 0:
            mean_sr = float(np.mean(sr_yes))
            ci_lo, ci_hi = _bootstrap_mean_ci(sr_yes, n_resamples=n_resamples, seed=seed)
        else:
            mean_sr, ci_lo, ci_hi = 0.0, 0.0, 0.0

        n_rhr = int(len(shr_yes))
        if n_rhr > 0:
            mean_shr: float | None = float(np.mean(shr_yes))
            rhr_ci_lo: float | None
            rhr_ci_hi: float | None
            rhr_ci_lo, rhr_ci_hi = _bootstrap_mean_ci(shr_yes, n_resamples=n_resamples, seed=seed)
        else:
            mean_shr, rhr_ci_lo, rhr_ci_hi = None, None, None

        n_comp = int(len(comp_yes))
        if n_comp > 0:
            comp_mean: float | None = float(np.mean(comp_yes))
            comp_ci_lo: float | None
            comp_ci_hi: float | None
            comp_ci_lo, comp_ci_hi = _bootstrap_mean_ci(comp_yes, n_resamples=n_resamples, seed=seed)
        else:
            comp_mean, comp_ci_lo, comp_ci_hi = None, None, None

        # Contiguous episode grouping for Day 1 onset and pre episode frozen causal baseline.
        ep_groups = _group_contiguous_positions(pos)
        day1_vals = [float(surp_rmssd[g[0]]) for g in ep_groups if np.isfinite(surp_rmssd[g[0]])]
        day1_rmssd = float(np.mean(day1_vals)) if day1_vals else None

        frozen_rmssd_vals: list[float] = []
        frozen_rhr_vals: list[float] = []
        for g in ep_groups:
            onset = g[0]
            if np.isfinite(exp_rmssd[onset]):
                for day_i in g:
                    if np.isfinite(rmssd[day_i]):
                        frozen_rmssd_vals.append(float(rmssd[day_i] - exp_rmssd[onset]))
            if np.isfinite(exp_rhr[onset]):
                for day_i in g:
                    if np.isfinite(rhr[day_i]):
                        frozen_rhr_vals.append(float(rhr[day_i] - exp_rhr[onset]))

        if frozen_rmssd_vals:
            fr_arr = np.asarray(frozen_rmssd_vals, dtype=float)
            fr_rmssd_mean: float | None = float(np.mean(fr_arr))
            fr_rmssd_lo: float | None
            fr_rmssd_hi: float | None
            fr_rmssd_lo, fr_rmssd_hi = _bootstrap_mean_ci(fr_arr, n_resamples=n_resamples, seed=seed)
        else:
            fr_rmssd_mean, fr_rmssd_lo, fr_rmssd_hi = None, None, None

        if frozen_rhr_vals:
            frh_arr = np.asarray(frozen_rhr_vals, dtype=float)
            fr_rhr_mean: float | None = float(np.mean(frh_arr))
            fr_rhr_lo: float | None
            fr_rhr_hi: float | None
            fr_rhr_lo, fr_rhr_hi = _bootstrap_mean_ci(frh_arr, n_resamples=n_resamples, seed=seed)
        else:
            fr_rhr_mean, fr_rhr_lo, fr_rhr_hi = None, None, None

        # Detect co occurring tags logged on >= 60% of the same nights.
        co_tags: list[str] = []
        for other, oset in tag_dates.items():
            if other == tag:
                continue
            overlap = len(dset & oset)
            if len(dset) >= 3 and overlap / len(dset) >= 0.6:
                co_tags.append(other)

        ols_entry = ols_map.get(tag)
        ols_eff = round(ols_entry[0], 2) if ols_entry is not None else None
        ols_ci_lo_val = round(ols_entry[1], 2) if ols_entry is not None else None
        ols_ci_hi_val = round(ols_entry[2], 2) if ols_entry is not None else None

        # Dual channel honest verdicts.
        hrv_low = ci_hi < 0.0
        hrv_high = ci_lo > 0.0
        rhr_high = n_rhr >= min_samples and rhr_ci_lo is not None and rhr_ci_lo > 0.0
        rhr_low = n_rhr >= min_samples and rhr_ci_hi is not None and rhr_ci_hi < 0.0
        comp_high = n_comp >= min_samples and comp_ci_lo is not None and comp_ci_lo > 0.0
        comp_low = n_comp >= min_samples and comp_ci_hi is not None and comp_ci_hi < 0.0

        if n_scored < min_samples:
            verdict = "Needs more data"
        elif hrv_low and rhr_high:
            verdict = "Likely strain (lower HRV and higher HR)"
        elif hrv_high and rhr_low:
            verdict = "Likely recovery boost (higher HRV and lower HR)"
        elif hrv_low:
            verdict = "Likely lower HRV vs expected"
        elif hrv_high:
            verdict = "Likely higher HRV vs expected"
        elif rhr_high:
            verdict = "Likely elevated HR vs expected"
        elif rhr_low:
            verdict = "Likely lower HR vs expected"
        elif comp_high:
            verdict = "Likely composite strain vs expected"
        elif comp_low:
            verdict = "Likely lower composite strain vs expected"
        else:
            verdict = "No clear personal effect"

        associations.append(
            {
                "tag": tag,
                "is_auto": tag in AUTO_EFFORT_TAGS,
                "n_logged": int(len(dset)),
                "n_scored": n_scored,
                "n_episodes": len(ep_groups),
                "rmssd_surprise_mean": round(mean_sr, 2) if n_scored > 0 else None,
                "ci_lo": round(ci_lo, 2) if n_scored > 0 else None,
                "ci_hi": round(ci_hi, 2) if n_scored > 0 else None,
                "rhr_surprise_mean": round(mean_shr, 2) if mean_shr is not None else None,
                "rhr_ci_lo": round(rhr_ci_lo, 2) if rhr_ci_lo is not None else None,
                "rhr_ci_hi": round(rhr_ci_hi, 2) if rhr_ci_hi is not None else None,
                "day1_rmssd_surprise": round(day1_rmssd, 2) if day1_rmssd is not None else None,
                "frozen_rmssd_surprise": round(fr_rmssd_mean, 2) if fr_rmssd_mean is not None else None,
                "frozen_rmssd_ci_lo": round(fr_rmssd_lo, 2) if fr_rmssd_lo is not None else None,
                "frozen_rmssd_ci_hi": round(fr_rmssd_hi, 2) if fr_rmssd_hi is not None else None,
                "frozen_rhr_surprise": round(fr_rhr_mean, 2) if fr_rhr_mean is not None else None,
                "frozen_rhr_ci_lo": round(fr_rhr_lo, 2) if fr_rhr_lo is not None else None,
                "frozen_rhr_ci_hi": round(fr_rhr_hi, 2) if fr_rhr_hi is not None else None,
                "composite_strain": round(comp_mean, 3) if comp_mean is not None else None,
                "composite_ci_lo": round(comp_ci_lo, 3) if comp_ci_lo is not None else None,
                "composite_ci_hi": round(comp_ci_hi, 3) if comp_ci_hi is not None else None,
                "ols_rmssd_effect": ols_eff,
                "ols_ci_lo": ols_ci_lo_val,
                "ols_ci_hi": ols_ci_hi_val,
                "naive_rmssd_diff": round(naive_diff, 2) if naive_diff is not None else None,
                "co_occurring_tags": sorted(co_tags),
                "verdict": verdict,
            }
        )

    associations.sort(
        key=lambda r: (
            0 if r["n_scored"] >= min_samples else 1,
            -abs(float(r["rmssd_surprise_mean"] or 0.0)),
        )
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "engine": engine,
        "latency_ms": latency_ms,
        "n_days": len(idx),
        "min_samples": min_samples,
        "note": "Observed associations relative to expected trend baseline; not medical causation.",
        "associations": associations,
    }


def _four_stat_pool_3d(seq: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Pool (N, T, D) sequence representations with (mean, max, std, last) over valid positions."""
    n, _, d = seq.shape
    out = np.zeros((n, 4 * d), dtype=np.float64)
    for i in range(n):
        m = valid[i].astype(bool)
        if not np.any(m):
            continue
        x = seq[i, m].astype(np.float64)
        out[i, 0:d] = x.mean(axis=0)
        out[i, d : 2 * d] = x.max(axis=0)
        out[i, 2 * d : 3 * d] = x.std(axis=0)
        out[i, 3 * d : 4 * d] = x[-1]
    return out


def _to_numpy_float32(obj: Any) -> np.ndarray:
    """Convert a torch Tensor or array like object to a float32 NumPy array."""
    if hasattr(obj, "detach"):
        return np.asarray(obj.detach().float().cpu().numpy(), dtype=np.float32)
    return np.asarray(obj, dtype=np.float32)


def _extract_curve_embeddings(
    X_win: np.ndarray,
    encoder: Any | None = None,
    z_vectors: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Extract L2 normalized embeddings via win28 TimestralEncoder 4 stat pool or 6D z score cosine."""
    if encoder is not None:
        from contextlib import nullcontext

        try:
            import torch

            ctx_mgr: Any = torch.inference_mode()
        except ImportError:
            ctx_mgr = nullcontext()

        with ctx_mgr:
            dense_views, valid = encoder.extract_dense_views(
                context=X_win.astype(np.float32),
                observation_mask=None,
                encoding_mode="dual_causal",
                shifts=(0, 8, 16),
                min_series_len=128,
                batch_size=32,
                global_norm=None,
            )
            seq_np = _to_numpy_float32(dense_views["combined"])
            val_np = (
                valid.detach().cpu().numpy()
                if hasattr(valid, "detach")
                else np.asarray(valid)
            )
            if seq_np.ndim == 4:
                from timestral_ops.encoder import _pool_patch_embeddings

                arr = _pool_patch_embeddings(seq_np, val_np).reshape(len(X_win), -1).astype(np.float64)
            elif seq_np.ndim == 3:
                if val_np.ndim == 2 and seq_np.shape[2] == val_np.shape[1] and seq_np.shape[1] != val_np.shape[1]:
                    seq_np = np.transpose(seq_np, (0, 2, 1))
                arr = _four_stat_pool_3d(seq_np, val_np)
            else:
                arr = seq_np.reshape(len(X_win), -1).astype(np.float64)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms > 1e-8, norms, 1.0)
            return arr / norms, "timestral_ops_win28_4stat"

    # Fast zero weight 6D causal z score cosine vector fallback.
    if z_vectors is not None:
        arr = np.nan_to_num(np.asarray(z_vectors, dtype=np.float64), nan=0.0)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        return arr / norms, "z_score_vector_cosine_6d"

    feats = []
    for win in X_win:
        row_parts = []
        for ch in win:
            fin = ch[np.isfinite(ch)]
            if len(fin) >= 2:
                base = float(np.median(fin))
                sd = max(float(np.std(fin, ddof=1)), 1e-3)
                z_end = (float(fin[-1]) - base) / sd
                z_last = float(np.min((fin - base) / sd)) if ch is win[0] else float(np.max((fin - base) / sd))
                z_mean3 = float(np.mean((fin[-3:] - base) / sd))
            else:
                z_end, z_last, z_mean3 = 0.0, 0.0, 0.0
            row_parts.extend([z_end, z_last, z_mean3])
        feats.append(row_parts)
    arr = np.asarray(feats, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    return arr / norms, "z_score_vector_cosine_6d"


def find_similar_episodes(
    df: pd.DataFrame,
    entries: list[dict[str, Any]],
    target_date: str | None = None,
    encoder: Any | None = None,
    window_len: int = 28,
    top_k: int = 3,
) -> dict[str, Any]:
    """Match a recovery episode against past non overlapping episodes for exploratory context."""
    disclaimer = "Exploratory historical context only; not automated classification."
    t0 = time.perf_counter()
    if df.empty or len(df) < 10:
        return {
            "engine": "none",
            "latency_ms": 0.0,
            "disclaimer": disclaimer,
            "episodes": [],
            "target": None,
            "matches": [],
            "suggested_tag": None,
        }

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()
    work = work.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    idx = pd.date_range(work["date"].min(), work["date"].max(), freq="D")
    reidx = work.set_index("date").reindex(idx)

    rmssd = pd.to_numeric(reidx["night_rmssd"], errors="coerce").to_numpy(dtype=float)
    rhr = pd.to_numeric(reidx["resting_hr"], errors="coerce").to_numpy(dtype=float)

    rmssd_z = np.full(len(idx), np.nan, dtype=float)
    rhr_z = np.full(len(idx), np.nan, dtype=float)
    flags = np.zeros(len(idx), dtype=bool)
    for i in range(len(idx)):
        lo = max(0, i - 28)
        fh = rmssd[lo:i]
        fh = fh[np.isfinite(fh)]
        if len(fh) >= 7 and np.isfinite(rmssd[i]):
            rmssd_z[i] = (rmssd[i] - float(np.median(fh))) / max(float(np.std(fh, ddof=1)), 1.0)
        fr = rhr[lo:i]
        fr = fr[np.isfinite(fr)]
        if len(fr) >= 7 and np.isfinite(rhr[i]):
            rhr_z[i] = (rhr[i] - float(np.median(fr))) / max(float(np.std(fr, ddof=1)), 0.5)
        if (np.isfinite(rmssd_z[i]) and rmssd_z[i] <= -1.5) or (np.isfinite(rhr_z[i]) and rhr_z[i] >= 1.5):
            flags[i] = True

    # Build map of logged tags per date.
    tags_by_date: dict[str, list[str]] = {}
    notes_by_date: dict[str, list[str]] = {}
    for e in entries:
        if int(e.get("value", 1)) != 1:
            continue
        d_str = str(pd.Timestamp(e["date"]).date())
        tags_by_date.setdefault(d_str, []).append(str(e["tag"]))
        if e.get("notes"):
            notes_by_date.setdefault(d_str, []).append(str(e["notes"]))

    label_s = pd.Series(["flagged" if f else "normal" for f in flags])
    ep_ids = assign_contiguous_episodes(pd.Series(idx), label_s)

    episodes: list[dict[str, Any]] = []
    for eid in sorted(set(int(x) for x in ep_ids)):
        mask = (ep_ids == eid) & flags
        if not np.any(mask):
            continue
        pos = np.where(mask)[0]
        end_i = int(pos[-1])
        ep_dates = [str(idx[k].date()) for k in pos]
        ep_tags = sorted({t for d in ep_dates for t in tags_by_date.get(d, [])})
        ep_notes = list(dict.fromkeys(n for d in ep_dates for n in notes_by_date.get(d, [])))
        nadir_h = float(np.nanmin(rmssd_z[pos])) if np.any(np.isfinite(rmssd_z[pos])) else None
        peak_r = float(np.nanmax(rhr_z[pos])) if np.any(np.isfinite(rhr_z[pos])) else None
        episodes.append(
            {
                "episode_id": int(eid),
                "start_date": ep_dates[0],
                "end_date": ep_dates[-1],
                "end_idx": end_i,
                "duration_days": int(len(pos)),
                "nadir_rmssd_z": round(nadir_h, 2) if nadir_h is not None else None,
                "peak_rhr_z": round(peak_r, 2) if peak_r is not None else None,
                "tags": ep_tags,
                "notes": ep_notes[:2],
            }
        )

    if not episodes:
        return {
            "engine": "none",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "disclaimer": disclaimer,
            "episodes": [],
            "target": None,
            "matches": [],
            "suggested_tag": None,
        }

    # Build (N, 2, window_len) causal curves and 6D z score summary vectors ending on end_idx.
    mat = np.stack([rmssd, rhr], axis=0)
    win_list = []
    z_vec_list = []
    for ep in episodes:
        ei = ep["end_idx"]
        lo = max(0, ei - window_len + 1)
        sl = mat[:, lo : ei + 1]
        buf = np.full((2, window_len), np.nan, dtype=float)
        buf[:, window_len - sl.shape[1] :] = sl
        win_list.append(buf)

        def _z_stats(z_arr: np.ndarray) -> tuple[float, float, float]:
            w3 = z_arr[max(0, ei - 2) : ei + 1]
            fin3 = w3[np.isfinite(w3)]
            z_end = float(z_arr[ei]) if np.isfinite(z_arr[ei]) else 0.0
            z_last = float(fin3[-1]) if len(fin3) else 0.0
            z_m3 = float(np.mean(fin3)) if len(fin3) else 0.0
            return z_end, z_last, z_m3

        z_vec_list.append([*_z_stats(rmssd_z), *_z_stats(rhr_z)])

    X_win = np.stack(win_list, axis=0)
    z_vectors = np.asarray(z_vec_list, dtype=np.float64)

    embs, engine = _extract_curve_embeddings(X_win, encoder=encoder, z_vectors=z_vectors)

    # Pick requested target episode (default: most recent).
    if target_date is not None:
        td = pd.Timestamp(target_date).normalize()
        target_i = min(
            range(len(episodes)),
            key=lambda i: abs((pd.Timestamp(episodes[i]["end_date"]) - td).days),
        )
    else:
        target_i = len(episodes) - 1

    target_ep = episodes[target_i]
    target_end = pd.Timestamp(target_ep["end_date"])

    matches: list[dict[str, Any]] = []
    for j, cand in enumerate(episodes):
        if j == target_i:
            continue
        gap_days = abs((pd.Timestamp(cand["end_date"]) - target_end).days)
        if gap_days < 7:
            continue
        sim = float(np.dot(embs[target_i], embs[j]))
        matches.append(
            {
                "episode_id": cand["episode_id"],
                "start_date": cand["start_date"],
                "end_date": cand["end_date"],
                "duration_days": cand["duration_days"],
                "nadir_rmssd_z": cand["nadir_rmssd_z"],
                "peak_rhr_z": cand["peak_rhr_z"],
                "tags": cand["tags"],
                "notes": cand["notes"],
                "cosine_similarity": round(sim, 3),
                "days_apart": int(gap_days),
            }
        )
    matches.sort(key=lambda m: -m["cosine_similarity"])
    top_matches = matches[:top_k]

    suggested_tag: str | None = None
    for m in top_matches:
        priority = [t for t in m["tags"] if t in EPISODE_TAGS]
        if priority:
            suggested_tag = priority[0]
            break
        if m["tags"]:
            suggested_tag = m["tags"][0]
            break

    clean_eps = [{k: v for k, v in ep.items() if k != "end_idx"} for ep in episodes]
    clean_target = {k: v for k, v in target_ep.items() if k != "end_idx"}

    return {
        "engine": engine,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "disclaimer": disclaimer,
        "episodes": clean_eps,
        "target": clean_target,
        "matches": top_matches,
        "suggested_tag": suggested_tag,
    }
