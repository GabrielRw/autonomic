"""Track B signal processing: beat quality auditing and 5-minute overnight RMSSD.

Follows the HRV measurement checklist (PMC7082649):
- Convert QRS sample indices to local timestamps at 1,000 Hz.
- Verify RR interval units (ms) and physiological bounds.
- Verify sample-index adjacency so gaps are never bridged.
- Filter ectopic/artifact beat pairs with relative ratio rule.
- Compute RMSSD strictly within non-overlapping 5-minute windows using
  adjacent valid normal intervals only. Never bridge across windows or gaps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class QualityRule:
    """Fixed beat-to-beat quality filter configuration."""

    name: str
    rr_min_ms: float = 300.0
    rr_max_ms: float = 2000.0
    qrs_rr_tol_ms: float = 5.0
    ratio_min: float = 0.80
    ratio_max: float = 1.20
    min_valid_pairs_per_5min: int = 30
    min_valid_pair_frac_per_5min: float = 0.50
    min_valid_5min_windows_night: int = 24  # >= 2 hours of valid 5-min windows
    min_sleep_duration_min: float = 180.0
    max_sleep_duration_min: float = 840.0


QUALITY_RULES: dict[str, QualityRule] = {
    "strict": QualityRule(
        name="strict",
        rr_min_ms=333.0,
        rr_max_ms=1800.0,
        qrs_rr_tol_ms=2.0,
        ratio_min=0.85,
        ratio_max=1.15,
        min_valid_pairs_per_5min=60,
        min_valid_pair_frac_per_5min=0.70,
        min_valid_5min_windows_night=36,
    ),
    "standard": QualityRule(
        name="standard",
        rr_min_ms=300.0,
        rr_max_ms=2000.0,
        qrs_rr_tol_ms=5.0,
        ratio_min=0.80,
        ratio_max=1.20,
        min_valid_pairs_per_5min=30,
        min_valid_pair_frac_per_5min=0.50,
        min_valid_5min_windows_night=24,
    ),
    "loose": QualityRule(
        name="loose",
        rr_min_ms=250.0,
        rr_max_ms=2200.0,
        qrs_rr_tol_ms=15.0,
        ratio_min=0.70,
        ratio_max=1.30,
        min_valid_pairs_per_5min=15,
        min_valid_pair_frac_per_5min=0.30,
        min_valid_5min_windows_night=12,
    ),
}


def compute_beat_validity(
    beats: pd.DataFrame,
    rule: QualityRule,
) -> pd.DataFrame:
    """Annotate each beat row with validity flags without dropping rows.

    Expects columns: ['ts', 'QRS', 'HR', 'RR'] sorted by 'ts'.
    """
    if beats.empty:
        out = beats.copy()
        out["rr_calc_ms"] = np.nan
        out["rr_phys_ok"] = False
        out["qrs_adj_ok"] = False
        out["ratio_ok"] = False
        out["pair_valid"] = False
        out["beat_valid"] = False
        return out

    df = beats.sort_values("ts").reset_index(drop=True).copy()
    ts_ns = df["ts"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    # In BUT CGM, RR[i] is the forward interval QRS[i+1] - QRS[i] in ms
    # (the final row of each daily file carries HR=0.00, RR=0).
    dt_fwd_ms = np.empty(len(df), dtype=float)
    dt_fwd_ms[:-1] = (ts_ns[1:] - ts_ns[:-1]) / 1e6
    dt_fwd_ms[-1] = np.nan

    rr = pd.to_numeric(df["RR"], errors="coerce").to_numpy(dtype=float)
    hr = pd.to_numeric(df["HR"], errors="coerce").to_numpy(dtype=float)

    # Check if current beat's RR is physiologically valid and matches forward QRS gap
    rr_phys_ok = np.isfinite(rr) & (rr >= rule.rr_min_ms) & (rr <= rule.rr_max_ms)
    hr_phys_ok = np.isfinite(hr) & (hr >= 25.0) & (hr <= 240.0)
    # Forward adjacency: dt_fwd_ms[i] = ts[i+1] - ts[i] must match RR[i] within tolerance
    qrs_adj_ok = np.isfinite(dt_fwd_ms) & np.isfinite(rr) & (np.abs(dt_fwd_ms - rr) <= rule.qrs_rr_tol_ms)

    prev_rr = np.roll(rr, 1)
    prev_rr[0] = np.nan
    prev_rr_phys_ok = np.roll(rr_phys_ok, 1)
    prev_rr_phys_ok[0] = False
    prev_qrs_adj_ok = np.roll(qrs_adj_ok, 1)
    prev_qrs_adj_ok[0] = False

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = rr / prev_rr
    ratio_ok = np.isfinite(ratio) & (ratio >= rule.ratio_min) & (ratio <= rule.ratio_max)

    # A successive-difference pair (RR[i] - RR[i-1]) is valid ONLY when:
    # 1. Both RR[i-1] and RR[i] are physiologically valid
    # 2. Both RR[i-1] (spans ts[i-1]..ts[i]) and RR[i] (spans ts[i]..ts[i+1])
    #    match their forward QRS timestamp intervals (zero gap bridging)
    # 3. Ratio RR[i]/RR[i-1] passes ectopic/artifact threshold
    pair_valid = (
        rr_phys_ok
        & prev_rr_phys_ok
        & qrs_adj_ok
        & prev_qrs_adj_ok
        & ratio_ok
    )

    df["dt_ms"] = dt_fwd_ms
    df["rr_diff_ms"] = rr - prev_rr
    df["rr_phys_ok"] = rr_phys_ok
    df["qrs_adj_ok"] = qrs_adj_ok
    df["ratio_ok"] = ratio_ok
    df["beat_valid"] = rr_phys_ok & hr_phys_ok & qrs_adj_ok
    df["pair_valid"] = pair_valid
    return df


def compute_windowed_hrv(
    beats: pd.DataFrame,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    rule: QualityRule,
    window_minutes: int = 5,
    mode: Literal["sleep", "pre_cutoff"] = "sleep",
) -> dict:
    """Compute non-overlapping window HRV summaries inside [window_start, window_end).

    RMSSD for each window uses ONLY adjacent valid normal pairs strictly inside
    that same window. Never bridges gaps or crosses window boundaries.
    """
    total_min = (window_end - window_start).total_seconds() / 60.0
    n_expected_windows = int(np.floor(total_min / window_minutes))
    if beats.empty or n_expected_windows <= 0:
        return {
            "n_raw_beats": int(len(beats)),
            "n_valid_beats": 0,
            "n_valid_pairs": 0,
            "n_expected_windows": max(0, n_expected_windows),
            "n_valid_windows": 0,
            "valid_window_frac": 0.0,
            "beat_valid_frac": 0.0,
            "pair_valid_frac": 0.0,
            "rmssd_median": np.nan,
            "rmssd_iqr": np.nan,
            "hr_median": np.nan,
            "hr_mean": np.nan,
            "window_table": pd.DataFrame(),
        }

    sub = beats[(beats["ts"] >= window_start) & (beats["ts"] < window_end)].copy()
    if sub.empty:
        return {
            "n_raw_beats": 0,
            "n_valid_beats": 0,
            "n_valid_pairs": 0,
            "n_expected_windows": n_expected_windows,
            "n_valid_windows": 0,
            "valid_window_frac": 0.0,
            "beat_valid_frac": 0.0,
            "pair_valid_frac": 0.0,
            "rmssd_median": np.nan,
            "rmssd_iqr": np.nan,
            "hr_median": np.nan,
            "hr_mean": np.nan,
            "window_table": pd.DataFrame(),
        }

    ann = compute_beat_validity(sub, rule)
    offset_min = (ann["ts"] - window_start).dt.total_seconds() / 60.0
    ann["win_idx"] = np.floor(offset_min / window_minutes).astype(int)
    ann = ann[(ann["win_idx"] >= 0) & (ann["win_idx"] < n_expected_windows)].copy()

    # Prevent cross-window pair bridging: first beat of every window cannot form a pair
    is_first_in_win = ann["win_idx"].ne(ann["win_idx"].shift(1)).to_numpy()
    ann.loc[is_first_in_win, "pair_valid"] = False

    win_rows = []
    for win_idx, grp in ann.groupby("win_idx", sort=True):
        n_total = len(grp)
        n_valid_beats = int(grp["beat_valid"].sum())
        valid_pairs = grp.loc[grp["pair_valid"], "rr_diff_ms"].to_numpy(dtype=float)
        n_valid_pairs = len(valid_pairs)
        pair_frac = n_valid_pairs / max(1, n_total - 1) if n_total > 1 else 0.0
        beat_frac = n_valid_beats / max(1, n_total)
        # Expected minimum beats in window for reasonable HR coverage (~30 bpm * window_min * 0.5)
        min_pairs = max(10, int(round(rule.min_valid_pairs_per_5min * (window_minutes / 5.0))))
        if n_valid_pairs >= min_pairs and pair_frac >= rule.min_valid_pair_frac_per_5min:
            rmssd_val = float(np.sqrt(np.mean(valid_pairs ** 2)))
            valid_hrs = grp.loc[grp["beat_valid"], "HR"].to_numpy(dtype=float)
            hr_med = float(np.median(valid_hrs)) if len(valid_hrs) else np.nan
        else:
            rmssd_val = np.nan
            hr_med = np.nan
        win_start_ts = window_start + pd.Timedelta(minutes=int(win_idx) * window_minutes)
        win_rows.append(
            {
                "win_idx": int(win_idx),
                "win_start": win_start_ts,
                "n_beats": int(n_total),
                "n_valid_beats": n_valid_beats,
                "n_valid_pairs": n_valid_pairs,
                "beat_frac": float(beat_frac),
                "pair_frac": float(pair_frac),
                "rmssd": rmssd_val,
                "hr_median": hr_med,
            }
        )

    wdf = pd.DataFrame(win_rows)
    valid_w = wdf.dropna(subset=["rmssd", "hr_median"]) if not wdf.empty else wdf
    n_valid_w = int(len(valid_w))
    rmssd_med = float(valid_w["rmssd"].median()) if n_valid_w > 0 else np.nan
    rmssd_iqr = (
        float(valid_w["rmssd"].quantile(0.75) - valid_w["rmssd"].quantile(0.25))
        if n_valid_w > 0
        else np.nan
    )
    hr_med = float(valid_w["hr_median"].median()) if n_valid_w > 0 else np.nan
    hr_mean = float(valid_w["hr_median"].mean()) if n_valid_w > 0 else np.nan

    return {
        "n_raw_beats": int(len(ann)),
        "n_valid_beats": int(ann["beat_valid"].sum()),
        "n_valid_pairs": int(ann["pair_valid"].sum()),
        "n_expected_windows": int(n_expected_windows),
        "n_valid_windows": n_valid_w,
        "valid_window_frac": float(n_valid_w / max(1, n_expected_windows)),
        "beat_valid_frac": float(ann["beat_valid"].mean()) if len(ann) else 0.0,
        "pair_valid_frac": float(ann["pair_valid"].mean()) if len(ann) else 0.0,
        "rmssd_median": rmssd_med,
        "rmssd_iqr": rmssd_iqr,
        "hr_median": hr_med,
        "hr_mean": hr_mean,
        "window_table": wdf,
    }
