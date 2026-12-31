"""LifeSnaps (Fitbit Sense, Zenodo 7229547) loading and strictly causal feature engineering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from autonomic.data_polar import compute_age_of_last_reading

PRIMARY_TARGETS = ("rmssd", "resting_hr", "nremhr")

BEHAVIOR_COLS = (
    "steps",
    "calories",
    "lightly_active_minutes",
    "moderately_active_minutes",
    "very_active_minutes",
    "sedentary_minutes",
    "sleep_duration",
    "sleep_efficiency",
    "sleep_deep_ratio",
    "sleep_rem_ratio",
    "full_sleep_breathing_rate",
    "minutes_in_default_zone_1",
    "minutes_in_default_zone_2",
    "minutes_in_default_zone_3",
    "rmssd",
    "resting_hr",
    "nremhr",
)

EMA_COLS = (
    "RESTED/RELAXED",
    "TIRED",
    "TENSE/ANXIOUS",
    "HAPPY",
    "ALERT",
    "SAD",
)

PHYS_BOUNDS: dict[str, tuple[float, float]] = {
    "rmssd": (1e-6, 300.0),  # excludes zeros (missing-sentinel in Fitbit exports)
    "resting_hr": (30.0, 140.0),
    "nremhr": (30.0, 140.0),
    "full_sleep_breathing_rate": (5.0, 40.0),
}


def load_lifesnaps_daily(path: Path) -> tuple[pd.DataFrame, dict]:
    """Load LifeSnaps daily CSV, apply physiological bounds, and reindex per user to daily grid.

    Returns (reindexed_df, load_audit_dict).
    """
    raw = pd.read_csv(path)
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    raw["id"] = raw["id"].astype(str)

    n_raw_rows = int(len(raw))
    n_dups = int(raw.duplicated(subset=["id", "date"]).sum())
    if n_dups > 0:
        raw = raw.sort_values(["id", "date"]).drop_duplicates(subset=["id", "date"], keep="last")

    # Apply physiological bounds (crucially converting 0.0 Fitbit sentinels to NaN)
    bounds_masked: dict[str, int] = {}
    for col, (lo, hi) in PHYS_BOUNDS.items():
        if col not in raw.columns:
            continue
        s = pd.to_numeric(raw[col], errors="coerce")
        bad = s.notna() & ((s <= lo) if col == "rmssd" else (s < lo)) | (s.notna() & (s > hi))
        bounds_masked[col] = int(bad.sum())
        s = s.mask(bad, np.nan)
        raw[col] = s

    # Convert sleep_duration from milliseconds to minutes if present
    if "sleep_duration" in raw.columns:
        sd = pd.to_numeric(raw["sleep_duration"], errors="coerce")
        if sd.dropna().median() > 1e5:
            raw["sleep_duration"] = sd / 60000.0

    # Reindex each participant onto a consecutive daily calendar so missing days stay NaN
    frames: list[pd.DataFrame] = []
    for uid, grp in raw.groupby("id", sort=True):
        grp = grp.set_index("date").sort_index()
        full_idx = pd.date_range(grp.index.min(), grp.index.max(), freq="D")
        g_re = grp.reindex(full_idx)
        g_re["id"] = uid
        g_re["date"] = full_idx
        frames.append(g_re.reset_index(drop=True))

    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["id", "date"]).reset_index(drop=True)

    audit = {
        "n_raw_rows": n_raw_rows,
        "n_duplicates_dropped": n_dups,
        "n_reindexed_rows": int(len(out)),
        "n_unique_participants": int(out["id"].nunique()),
        "date_min": str(out["date"].min().date()),
        "date_max": str(out["date"].max().date()),
        "bounds_masked_to_nan": bounds_masked,
    }
    return out, audit


def compute_user_baselines(user_series: pd.Series) -> pd.DataFrame:
    """Strictly causal baselines for a single participant on a consecutive daily index."""
    h = user_series.astype(float).shift(1)
    return pd.DataFrame(
        {
            "last": h.ffill(),
            "med7": h.rolling(7, min_periods=4).median(),
            "med28": h.rolling(28, min_periods=14).median(),
            "ewma7": h.ewm(span=7, min_periods=2, adjust=True).mean(),
            "ewma14": h.ewm(span=14, min_periods=4, adjust=True).mean(),
        },
        index=user_series.index,
    )


def build_lifesnaps_features(
    df: pd.DataFrame,
    target: str,
    include_behavior: bool = False,
    log_transform: bool = False,
) -> pd.DataFrame:
    """Build strictly causal per-participant features for date t using dates <= t - 1 only.

    Input `df` MUST already be reindexed onto a consecutive daily calendar per `id`.
    """
    blocks: list[pd.DataFrame] = []
    for uid, grp in df.groupby("id", sort=True):
        grp = grp.sort_values("date").reset_index(drop=True)
        raw_y = pd.to_numeric(grp[target], errors="coerce").astype(float)
        y_work = np.log(np.where(raw_y > 0, raw_y, np.nan)) if log_transform else raw_y.to_numpy(dtype=float)
        y_s = pd.Series(y_work, index=grp.index)
        h = y_s.shift(1)

        b_raw = compute_user_baselines(raw_y)
        f = pd.DataFrame(index=grp.index)
        f["id"] = uid
        f["date"] = grp["date"]
        f["y_raw"] = raw_y
        f["base_last"] = b_raw["last"]
        f["base_med7"] = b_raw["med7"]
        f["base_med28"] = b_raw["med28"]
        f["base_ewma7"] = b_raw["ewma7"]
        f["base_ewma14"] = b_raw["ewma14"]

        # History features strictly from <= t - 1 (in working space)
        f["lag1"] = h
        f["lag2"] = y_s.shift(2)
        f["lag7"] = y_s.shift(7)
        f["lag1_missing"] = h.isna().astype(float)
        f["lag2_missing"] = y_s.shift(2).isna().astype(float)
        f["lag7_missing"] = y_s.shift(7).isna().astype(float)
        f["last_obs"] = h.ffill()
        f["age_last_reading"] = compute_age_of_last_reading(h)
        f["prior_obs_count"] = h.notna().astype(float).cumsum()

        f["med7"] = h.rolling(7, min_periods=4).median()
        f["med14"] = h.rolling(14, min_periods=7).median()
        f["med28"] = h.rolling(28, min_periods=14).median()
        f["ewma7"] = h.ewm(span=7, min_periods=2, adjust=True).mean()
        f["ewma14"] = h.ewm(span=14, min_periods=4, adjust=True).mean()
        f["std7"] = h.rolling(7, min_periods=4).std()
        f["iqr28"] = h.rolling(28, min_periods=14).quantile(0.75) - h.rolling(28, min_periods=14).quantile(0.25)
        f["trend_7_28"] = f["med7"] - f["med28"]
        f["trend_last_7"] = f["last_obs"] - f["med7"]
        f["miss_rate_7"] = h.isna().astype(float).rolling(7, min_periods=1).mean()
        f["miss_rate_28"] = h.isna().astype(float).rolling(28, min_periods=1).mean()

        dow = grp["date"].dt.dayofweek.astype(float)
        f["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        f["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

        if include_behavior:
            for col in BEHAVIOR_COLS:
                if col == target or col not in grp.columns:
                    continue
                s_col = pd.to_numeric(grp[col], errors="coerce").shift(1)
                f[f"beh_{col}_lag1"] = s_col
                f[f"beh_{col}_lag1_missing"] = s_col.isna().astype(float)
                if col in ("steps", "very_active_minutes", "calories", "sleep_duration"):
                    f[f"beh_{col}_mean7"] = s_col.rolling(7, min_periods=2).mean()

        blocks.append(f)

    return pd.concat(blocks, ignore_index=True)


def get_model_feature_cols(df_feat: pd.DataFrame, include_behavior: bool = False) -> list[str]:
    meta = {
        "id",
        "date",
        "y_raw",
        "base_last",
        "base_med7",
        "base_med28",
        "base_ewma7",
        "base_ewma14",
    }
    cols = []
    for c in df_feat.columns:
        if c in meta:
            continue
        if not include_behavior and c.startswith("beh_"):
            continue
        cols.append(c)
    return cols


def audit_lifesnaps(df: pd.DataFrame) -> dict:
    summary = {}
    for target in PRIMARY_TARGETS:
        if target not in df.columns:
            continue
        eligible_rows = 0
        user_counts = {}
        for uid, grp in df.groupby("id"):
            grp = grp.sort_values("date")
            b = compute_user_baselines(grp[target])
            ok = grp[target].notna() & b["last"].notna() & b["med7"].notna() & b["med28"].notna()
            c = int(ok.sum())
            if c > 0:
                user_counts[uid] = c
                eligible_rows += c
        u10 = {k: v for k, v in user_counts.items() if v >= 10}
        summary[target] = {
            "total_nonmissing": int(df[target].notna().sum()),
            "users_with_any_eligible": len(user_counts),
            "users_with_ge10_eligible": len(u10),
            "eligible_rows_ge10_users": int(sum(u10.values())),
            "median_eligible_per_ge10_user": float(np.median(list(u10.values()))) if u10 else 0.0,
        }
    return summary
