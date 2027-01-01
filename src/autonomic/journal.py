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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from autonomic.track_d_events import assign_contiguous_episodes

EPISODE_TAGS = ("sick", "travel", "stress", "alcohol", "hard_training", "illness", "fatigue")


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
    use_log: bool,
    context_len: int = 56,
    batch_size: int = 64,
) -> tuple[np.ndarray, str]:
    n = len(values)
    s = pd.Series(values, dtype=float)
    ewma_exp = s.shift(1).ewm(span=7, min_periods=3, adjust=True).mean().to_numpy(dtype=float)
    if forecaster is None:
        return ewma_exp, "ewma7_surprise_fallback"

    work = np.log(np.where(values > 0, values, np.nan)) if use_log else values.copy()
    valid_targets = [i for i in range(7, n) if np.sum(np.isfinite(work[max(0, i - context_len) : i])) >= 7]
    if not valid_targets:
        return ewma_exp, "ewma7_surprise_fallback"

    ctx_mat = np.full((len(valid_targets), context_len), np.nan, dtype=float)
    for row_i, t_i in enumerate(valid_targets):
        lo = max(0, t_i - context_len)
        sl = work[lo:t_i]
        ctx_mat[row_i, context_len - len(sl) :] = sl

    preds = ewma_exp.copy()
    probe = forecaster.forecast(np.linspace(1.0, 2.0, 28), prediction_length=1)
    mid_idx = int(np.argmin([abs(float(q) - 0.5) for q in probe.quantile_levels]))
    for start in range(0, len(valid_targets), batch_size):
        end = min(len(valid_targets), start + batch_size)
        fc = forecaster.forecast(ctx_mat[start:end], prediction_length=1)
        q50 = np.asarray(fc.quantiles)[:, 0, 0, mid_idx]
        if use_log:
            q50 = np.exp(q50)
        for k, t_i in enumerate(valid_targets[start:end]):
            if np.isfinite(q50[k]):
                preds[t_i] = float(q50[k])
    return preds, "timestral_5m_surprise"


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
) -> dict[str, Any]:
    """Compute trend adjusted forecast surprise associations per journal tag."""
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

    exp_rmssd, engine = _causal_expected_series(rmssd, forecaster=forecaster, use_log=True)
    exp_rhr, _ = _causal_expected_series(rhr, forecaster=forecaster, use_log=False)

    surp_rmssd = rmssd - exp_rmssd
    surp_rhr = rhr - exp_rhr

    date_to_i = {str(d.date()): i for i, d in enumerate(idx)}
    tag_dates: dict[str, set[str]] = {}
    for e in entries:
        if int(e.get("value", 1)) != 1:
            continue
        t_name = str(e.get("tag", "")).strip().lower().replace(" ", "_")
        d_str = str(pd.Timestamp(e["date"]).date())
        if t_name and d_str in date_to_i:
            tag_dates.setdefault(t_name, set()).add(d_str)

    associations: list[dict[str, Any]] = []
    for tag, dset in sorted(tag_dates.items()):
        pos = np.array([date_to_i[d] for d in sorted(dset)], dtype=int)
        mask_yes = np.zeros(len(idx), dtype=bool)
        mask_yes[pos] = True

        sr_yes = surp_rmssd[mask_yes]
        sr_yes = sr_yes[np.isfinite(sr_yes)]
        shr_yes = surp_rhr[mask_yes]
        shr_yes = shr_yes[np.isfinite(shr_yes)]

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

        mean_shr = float(np.mean(shr_yes)) if len(shr_yes) > 0 else None

        # Detect co occurring tags logged on >= 60% of the same nights.
        co_tags: list[str] = []
        for other, oset in tag_dates.items():
            if other == tag:
                continue
            overlap = len(dset & oset)
            if len(dset) >= 3 and overlap / len(dset) >= 0.6:
                co_tags.append(other)

        if n_scored < min_samples:
            verdict = "Needs more data"
        elif ci_hi < 0.0:
            verdict = "Likely lower HRV vs expected"
        elif ci_lo > 0.0:
            verdict = "Likely higher HRV vs expected"
        else:
            verdict = "No clear personal effect"

        associations.append(
            {
                "tag": tag,
                "n_logged": int(len(dset)),
                "n_scored": n_scored,
                "rmssd_surprise_mean": round(mean_sr, 2) if n_scored > 0 else None,
                "ci_lo": round(ci_lo, 2) if n_scored > 0 else None,
                "ci_hi": round(ci_hi, 2) if n_scored > 0 else None,
                "rhr_surprise_mean": round(mean_shr, 2) if mean_shr is not None else None,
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


def _extract_curve_embeddings(
    X_win: np.ndarray,
    encoder: Any | None = None,
) -> tuple[np.ndarray, str]:
    """Extract L2 normalized embeddings via TimestralEncoder or standardized curve fallback."""
    if encoder is not None:
        import torch

        with torch.inference_mode():
            dense_views, valid = encoder.extract_dense_views(
                context=X_win.astype(np.float32),
                observation_mask=None,
                encoding_mode="dual_causal",
                shifts=(0,),
                min_series_len=64,
                batch_size=32,
                global_norm=None,
            )
            seq = dense_views["combined"].detach().float()  # (N, T, D) or (N, D, T)
            if seq.ndim == 3:
                v_mask = valid.detach().float()
                if v_mask.ndim == 2 and seq.shape[1] == v_mask.shape[1]:
                    w = v_mask.unsqueeze(-1)
                    pooled = (seq * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
                elif v_mask.ndim == 2 and seq.shape[2] == v_mask.shape[1]:
                    w = v_mask.unsqueeze(1)
                    pooled = (seq * w).sum(dim=2) / w.sum(dim=2).clamp_min(1.0)
                else:
                    pooled = seq.mean(dim=1)
            else:
                pooled = seq.reshape(len(X_win), -1)
            arr = pooled.cpu().numpy().astype(float)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms > 1e-8, norms, 1.0)
            return arr / norms, "timestral_ops_embeddings"

    # Normalized trajectory fallback (zero weights needed).
    feats = []
    for win in X_win:
        row_parts = []
        for ch in win:
            fin = ch[np.isfinite(ch)]
            if len(fin) >= 2:
                base = float(np.median(fin[: max(1, len(fin) // 2)]))
                sd = max(float(np.std(fin)), 1e-3)
                z = (np.where(np.isfinite(ch), ch, base) - base) / sd
            else:
                z = np.zeros_like(ch)
            row_parts.append(z)
        feats.append(np.concatenate(row_parts))
    arr = np.asarray(feats, dtype=float)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    return arr / norms, "normalized_curve_cosine"


def find_similar_episodes(
    df: pd.DataFrame,
    entries: list[dict[str, Any]],
    target_date: str | None = None,
    encoder: Any | None = None,
    window_len: int = 14,
    top_k: int = 3,
) -> dict[str, Any]:
    """Match a recovery episode against past non overlapping episodes by cosine similarity."""
    t0 = time.perf_counter()
    if df.empty or len(df) < 10:
        return {
            "engine": "none",
            "latency_ms": 0.0,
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
            "episodes": [],
            "target": None,
            "matches": [],
            "suggested_tag": None,
        }

    # Build (N, 2, window_len) causal curves ending on each episode's end_idx.
    mat = np.stack([rmssd, rhr], axis=0)
    win_list = []
    for ep in episodes:
        ei = ep["end_idx"]
        lo = max(0, ei - window_len + 1)
        sl = mat[:, lo : ei + 1]
        buf = np.full((2, window_len), np.nan, dtype=float)
        buf[:, window_len - sl.shape[1] :] = sl
        win_list.append(buf)
    X_win = np.stack(win_list, axis=0)

    embs, engine = _extract_curve_embeddings(X_win, encoder=encoder)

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
        "episodes": clean_eps,
        "target": clean_target,
        "matches": top_matches,
        "suggested_tag": suggested_tag,
    }
