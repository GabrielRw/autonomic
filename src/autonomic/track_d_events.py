"""Track D dataset builders: event categorization windows, purged splits, and gap imputation.

Builds three leak-free benchmarks using GabrielRw/timestral-ops:
  - D1a/D1b: 1000-days-of-hrv multivariate windows (night_rmssd, rmssd, mean_hr)
    with contiguous episode IDs and chronological purged block CV.
  - D2a/D2b: BUT CGM 24h dense 15-minute (HR, RMSSD) curves aligned to
    daily_questionnaire.csv with strict participant-grouped CV.
  - D3: Clean interior 3-day and 7-day gap imputation benchmark on 1000-days-of-hrv
    and LifeSnaps (retrospective historical gap filling only).
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from autonomic.data_but_cgm import load_recording_beats, read_but_csv
from autonomic.hrv_signals import QUALITY_RULES, compute_windowed_hrv

STRESSOR_CATEGORIES = ("sick", "alcohol", "travel", "stress", "jetlag", "fatigue")
MULTICLASS_CATEGORIES = ("sick", "stress", "travel", "alcohol")


def assign_contiguous_episodes(dates: pd.Series, labels: pd.Series) -> np.ndarray:
    """Assign integer episode IDs so consecutive days with the same label share an ID."""
    d_arr = pd.to_datetime(dates).to_numpy()
    l_arr = labels.astype(str).to_numpy()
    ep_ids = np.zeros(len(l_arr), dtype=int)
    cur_ep = 0
    for i in range(1, len(l_arr)):
        same_label = l_arr[i] == l_arr[i - 1]
        gap_days = (d_arr[i] - d_arr[i - 1]) / np.timedelta64(1, "D")
        if not (same_label and gap_days <= 2.0):
            cur_ep += 1
        ep_ids[i] = cur_ep
    return ep_ids


def purged_chronological_splits(
    dates: pd.Series,
    n_blocks: int = 5,
    purge_days: int = 7,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield n_blocks chronological splits with a strict >= purge_days gap on both sides."""
    d_ts = pd.to_datetime(dates).reset_index(drop=True)
    n = len(d_ts)
    edges = np.linspace(0, n, n_blocks + 1, dtype=int)
    for b in range(n_blocks):
        te_idx = np.arange(edges[b], edges[b + 1])
        if len(te_idx) == 0:
            continue
        te_start = d_ts.iloc[te_idx[0]]
        te_end = d_ts.iloc[te_idx[-1]]
        purge = timedelta(days=purge_days)
        tr_mask = (d_ts <= te_start - purge) | (d_ts >= te_end + purge)
        tr_idx = np.where(tr_mask.to_numpy())[0]
        yield tr_idx, te_idx


def build_polar_event_windows(
    polar_df: pd.DataFrame,
    window_len: int = 28,
) -> dict:
    """Construct strictly causal (N, 3, window_len) windows ending on day t.

    Never reads any date > t for window t.
    """
    df = polar_df.sort_index().copy()
    channels = ("night_rmssd", "rmssd", "mean_hr")
    mat = np.stack([pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float) for c in channels], axis=0)

    n_total = len(df)
    valid_starts = window_len - 1
    dates = []
    cats = []
    X_win = []
    X_tab = []
    X_z = []

    for t in range(valid_starts, n_total):
        lo = t - window_len + 1
        win = mat[:, lo : t + 1]  # strictly <= t
        # Require at least 1 observed value across all channels on window ending t
        if np.sum(np.isfinite(win)) < 15:
            continue
        dates.append(df.index[t])
        raw_cat = df["log_category"].iloc[t] if "log_category" in df.columns else np.nan
        cats.append(str(raw_cat).strip().lower() if pd.notna(raw_cat) else "unlabeled")
        X_win.append(win.astype(np.float32))

        z_row = []
        tab_row = []
        for ch_i in range(3):
            s = win[ch_i]
            cur = s[-1]
            hist_28 = s[:-1]
            hist_7 = s[-8:-1]
            fin_28 = hist_28[np.isfinite(hist_28)]
            fin_7 = hist_7[np.isfinite(hist_7)]
            med28 = float(np.median(fin_28)) if len(fin_28) >= 3 else np.nan
            std28 = float(np.std(fin_28)) if len(fin_28) >= 3 else np.nan
            med7 = float(np.median(fin_7)) if len(fin_7) >= 2 else np.nan
            z = (
                (cur - med28) / max(std28, 1e-3)
                if (np.isfinite(cur) and np.isfinite(med28) and np.isfinite(std28))
                else np.nan
            )
            last_fin = s[np.isfinite(s)]
            last_v = float(last_fin[-1]) if len(last_fin) else np.nan
            z_last = (
                (last_v - med28) / max(std28, 1e-3)
                if (np.isfinite(last_v) and np.isfinite(med28) and np.isfinite(std28))
                else np.nan
            )
            prev3 = s[-4:-1]
            fin3 = prev3[np.isfinite(prev3)]
            slope3 = (last_v - float(np.mean(fin3))) if (np.isfinite(last_v) and len(fin3)) else np.nan
            miss_rate = float(np.mean(~np.isfinite(s)))
            z_row.extend([z, z_last])
            tab_row.extend(
                [
                    cur - med28 if (np.isfinite(cur) and np.isfinite(med28)) else np.nan,
                    cur - med7 if (np.isfinite(cur) and np.isfinite(med7)) else np.nan,
                    med7 - med28 if (np.isfinite(med7) and np.isfinite(med28)) else np.nan,
                    z,
                    z_last,
                    slope3,
                    std28,
                    miss_rate,
                ]
            )
        X_z.append(z_row)
        X_tab.append(tab_row)

    meta = pd.DataFrame({"date": pd.DatetimeIndex(dates), "category": cats})
    meta["is_stressor"] = meta["category"].isin(STRESSOR_CATEGORIES).astype(int)
    meta["episode_id"] = assign_contiguous_episodes(meta["date"], meta["category"])

    return {
        "meta": meta,
        "X_win": np.stack(X_win, axis=0),  # (N, 3, window_len)
        "X_z": np.asarray(X_z, dtype=np.float32),
        "X_tab": np.asarray(X_tab, dtype=np.float32),
        "channels": channels,
    }


def build_but_daily_24h_windows(
    but_root: Path,
    rule_name: str = "standard",
    min_valid_bins: int = 48,
) -> dict:
    """Build 24h 15-minute (HR, RMSSD) curves (N, 2, 96) aligned to BUT daily_questionnaire.csv."""
    dq_path = but_root / "daily_questionnaire.csv"
    dq = read_but_csv(dq_path)
    dq["ID"] = dq["ID"].astype(str)
    dq["date"] = pd.to_datetime(dq["date_of_measurement"]).dt.normalize()
    rule = QUALITY_RULES[rule_name]

    rec_cache: dict[str, pd.DataFrame] = {}
    X_win = []
    X_tab = []
    meta_rows = []

    for r in dq.itertuples(index=False):
        rid = str(r.ID)
        d0 = pd.Timestamp(r.date).normalize()
        rec_dir = but_root / rid
        if not rec_dir.exists():
            continue
        if rid not in rec_cache:
            beats, _ = load_recording_beats(rec_dir, rid)
            rec_cache[rid] = beats
        beats = rec_cache[rid]
        if beats.empty:
            continue

        d1 = d0 + timedelta(days=1)
        res = compute_windowed_hrv(beats, d0, d1, rule=rule, window_minutes=15, mode="pre_cutoff")
        wdf = res["window_table"]
        if wdf.empty:
            continue
        hr_arr = np.full(96, np.nan, dtype=np.float32)
        rm_arr = np.full(96, np.nan, dtype=np.float32)
        for wr in wdf.itertuples(index=False):
            wi = int(wr.win_idx)
            if 0 <= wi < 96:
                hr_arr[wi] = float(wr.hr_median) if np.isfinite(wr.hr_median) else np.nan
                rm_arr[wi] = float(wr.rmssd) if np.isfinite(wr.rmssd) else np.nan

        n_valid_hr = int(np.sum(np.isfinite(hr_arr)))
        n_valid_rm = int(np.sum(np.isfinite(rm_arr)))
        if n_valid_hr < min_valid_bins or n_valid_rm < min_valid_bins:
            continue

        tab = []
        for arr in (hr_arr, rm_arr):
            v = arr[np.isfinite(arr)]
            tab.extend(
                [
                    float(np.mean(v)),
                    float(np.median(v)),
                    float(np.std(v)),
                    float(np.min(v)),
                    float(np.max(v)),
                    float(np.percentile(v, 10)),
                    float(np.percentile(v, 90)),
                    float(np.mean(np.isfinite(arr))),
                ]
            )
        X_win.append(np.stack([hr_arr, rm_arr], axis=0))
        X_tab.append(tab)
        meta_rows.append(
            {
                "rec_id": rid,
                "participant_id": rid[:3],
                "date": d0,
                "sport_activity_today": int(r.sport_activity_today) if pd.notna(r.sport_activity_today) else -1,
                "illness_symptoms": int(r.illness_symptoms) if pd.notna(r.illness_symptoms) else -1,
                "physical_pain": int(r.physical_pain) if pd.notna(r.physical_pain) else -1,
                "sleep_quality": float(r.sleep_quality) if pd.notna(r.sleep_quality) else np.nan,
                "valid_frac_hr": round(n_valid_hr / 96.0, 3),
                "valid_frac_rmssd": round(n_valid_rm / 96.0, 3),
            }
        )

    return {
        "meta": pd.DataFrame(meta_rows),
        "X_win": np.stack(X_win, axis=0) if X_win else np.empty((0, 2, 96), dtype=np.float32),
        "X_tab": np.asarray(X_tab, dtype=np.float32) if X_tab else np.empty((0, 16), dtype=np.float32),
    }


def sample_interior_gap_windows(
    series_list: list[np.ndarray],
    window_len: int = 96,
    gap_len: int = 7,
    max_windows: int = 40,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray, int, int]]:
    """Sample interior segments with observed target gap [g0, g1) strictly inside [0, window_len)."""
    candidates: list[tuple[np.ndarray, np.ndarray, int, int]] = []
    # Keep gap safely away from edges so bidirectional context exists on both sides
    g0 = window_len // 2 - gap_len // 2
    g1 = g0 + gap_len
    for arr in series_list:
        if len(arr) < window_len:
            continue
        for start in range(0, len(arr) - window_len + 1, max(7, gap_len * 2)):
            seg = arr[start : start + window_len].astype(np.float32).copy()
            truth = seg[g0:g1].copy()
            # Require all gap points observed and >= 60% context observed on both sides
            if not np.all(np.isfinite(truth)):
                continue
            if np.mean(np.isfinite(seg[:g0])) < 0.6 or np.mean(np.isfinite(seg[g1:])) < 0.6:
                continue
            masked = seg.copy()
            masked[g0:g1] = np.nan
            candidates.append((masked, truth, g0, g1))
    if len(candidates) <= max_windows:
        return candidates
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(candidates), size=max_windows, replace=False)
    return [candidates[int(i)] for i in sorted(chosen)]
