"""Polar 1000-days-of-hrv loading and strictly causal feature engineering."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

EXPECTED_POLAR_SHA256 = "733d964c649f97b493aad43f40c4b8363052e366f929d99a4c926d1afdf300e9"

DEV_END_IDX = 634  # Exclusive: dev is iloc[0:634] (through 2024-09-25)
VAL_START_IDX = 634
VAL_END_IDX = 845  # Exclusive: val is iloc[634:845] (2024-09-26..2025-04-24)
HOLDOUT_START_IDX = 845  # iloc[845:1057] (2025-04-25..2025-11-22)

TARGETS = ("night_rmssd", "rmssd", "mean_hr")
WORKOUT_COLS = (
    "duration_s_cardio",
    "duration_s_not_cardio",
    "avg_hr_cardio",
    "avg_hr_not_cardio",
    "calories_cardio",
    "calories_not_cardio",
)


def load_polar_dataframe(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    if not df.index.is_unique:
        raise ValueError("Duplicate dates found in polar.csv")
    expected_len = len(df.asfreq("D"))
    if expected_len != len(df):
        raise ValueError(f"polar.csv calendar has missing dates: {len(df)} rows vs {expected_len} daily dates")
    return df


def compute_baselines(series: pd.Series, ewma_span: int = 7) -> pd.DataFrame:
    """Strictly causal baseline forecasts for each date using values strictly prior."""
    h = series.shift(1)
    ewma_min = max(2, min(4, ewma_span))
    return pd.DataFrame(
        {
            "last": h.ffill(),
            "med7": h.rolling(7, min_periods=4).median(),
            "med28": h.rolling(28, min_periods=14).median(),
            "ewma7": h.ewm(span=ewma_span, min_periods=ewma_min, adjust=True).mean(),
        },
        index=series.index,
    )


def compute_age_of_last_reading(shifted_series: pd.Series) -> pd.Series:
    """Days elapsed since the most recent non-missing observation in shifted_series.

    For target date t, shifted_series[t] = y[t-1]. If y[t-1] is observed, age is 1.
    If only y[t-3] is observed, age is 3. NaN if no prior observation exists.
    """
    vals = shifted_series.to_numpy(dtype=float)
    ages = np.full(len(vals), np.nan, dtype=float)
    last_obs_idx = -1
    for i, v in enumerate(vals):
        if np.isfinite(v):
            last_obs_idx = i
        if last_obs_idx >= 0:
            ages[i] = float(i - last_obs_idx + 1)
    return pd.Series(ages, index=shifted_series.index, name="age_last_reading")


def build_track_a_features(
    df: pd.DataFrame,
    target: str,
    include_training: bool = False,
    training_lag: int = 1,
    log_transform: bool = False,
) -> pd.DataFrame:
    """Construct strictly causal tabular features for date t using data strictly < t.

    All workout columns are shifted by `training_lag` (default 1 full calendar day)
    so no same-day post-wake or evening information can leak into the forecast.
    Never equates missing training with confirmed rest: preserves explicit missing flags.
    """
    raw_y = df[target].astype(float)
    y_work = np.log(raw_y) if log_transform else raw_y
    h = y_work.shift(1)

    feats = pd.DataFrame(index=df.index)
    # Direct lags (missingness preserved for XGBoost or imputed strictly from dev for Ridge)
    feats["lag1"] = h
    feats["lag2"] = y_work.shift(2)
    feats["lag7"] = y_work.shift(7)
    feats["lag1_missing"] = h.isna().astype(float)
    feats["lag2_missing"] = y_work.shift(2).isna().astype(float)
    feats["lag7_missing"] = y_work.shift(7).isna().astype(float)

    # Causal forward fill solely for lag summary features accompanied by age/missingness
    feats["last_obs"] = h.ffill()
    feats["age_last_reading"] = compute_age_of_last_reading(h)

    # Rolling medians and dispersion
    feats["med7"] = h.rolling(7, min_periods=4).median()
    feats["med14"] = h.rolling(14, min_periods=7).median()
    feats["med28"] = h.rolling(28, min_periods=14).median()
    feats["ewma7"] = h.ewm(span=7, min_periods=4, adjust=True).mean()
    feats["std7"] = h.rolling(7, min_periods=4).std()
    feats["iqr28"] = h.rolling(28, min_periods=14).quantile(0.75) - h.rolling(28, min_periods=14).quantile(0.25)
    feats["std28"] = h.rolling(28, min_periods=14).std()
    feats["trend_7_28"] = feats["med7"] - feats["med28"]
    feats["trend_last_7"] = feats["last_obs"] - feats["med7"]
    feats["miss_rate_7"] = h.isna().astype(float).rolling(7, min_periods=1).mean()
    feats["miss_rate_28"] = h.isna().astype(float).rolling(28, min_periods=1).mean()

    # Day of week (known calendar feature)
    dow = df.index.dayofweek.astype(float)
    feats["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    feats["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    # Strictly lagged recording quality flag if present
    if "artifact" in df.columns:
        art_lag = df["artifact"].astype(float).shift(1)
        feats["artifact_lag1_present"] = art_lag.notna().astype(float)
        feats["artifact_lag1_val"] = art_lag.fillna(0.0)

    if include_training:
        if training_lag < 1:
            raise ValueError("training_lag must be >= 1 to guarantee causality")
        for col in WORKOUT_COLS:
            if col not in df.columns:
                continue
            shifted = df[col].astype(float).shift(training_lag)
            feats[f"{col}_lag{training_lag}"] = shifted
            feats[f"{col}_lag{training_lag}_missing"] = shifted.isna().astype(float)
            # Rolling 7-day sums only for duration/calories, preserving all-missing as NaN
            if col.startswith(("duration_s_", "calories_")):
                roll_sum = shifted.rolling(7, min_periods=1).sum()
                roll_cnt = shifted.notna().astype(float).rolling(7, min_periods=1).sum()
                feats[f"{col}_sum7"] = roll_sum
                feats[f"{col}_cnt7"] = roll_cnt
        # Lagged combined training indicator (at least one workout field observed and > 0)
        cardio = (
            df["duration_s_cardio"].astype(float).shift(training_lag)
            if "duration_s_cardio" in df.columns
            else pd.Series(np.nan, index=df.index)
        )
        non_cardio = (
            df["duration_s_not_cardio"].astype(float).shift(training_lag)
            if "duration_s_not_cardio" in df.columns
            else pd.Series(np.nan, index=df.index)
        )
        any_obs = cardio.notna() | non_cardio.notna()
        total_dur = cardio.fillna(0.0) + non_cardio.fillna(0.0)
        feats["total_workout_dur_lag"] = np.where(any_obs, total_dur, np.nan)
        feats["any_workout_lag_missing"] = (~any_obs).astype(float)
        feats["total_workout_dur_7d_sum"] = (
            pd.Series(feats["total_workout_dur_lag"], index=df.index).rolling(7, min_periods=1).sum()
        )
        feats["total_workout_dur_7d_cnt"] = (
            pd.Series(any_obs.astype(float), index=df.index).rolling(7, min_periods=1).sum()
        )

    return feats


def audit_polar_dev(df: pd.DataFrame) -> dict:
    """Audit polar.csv strictly on dev period (plus structural checks on val metadata)."""
    dev = df.iloc[:DEV_END_IDX]
    val = df.iloc[VAL_START_IDX:VAL_END_IDX]

    target_stats = {}
    for t in TARGETS:
        s_dev = dev[t]
        s_val = val[t]
        target_stats[t] = {
            "dev_nonmissing": int(s_dev.notna().sum()),
            "dev_total": int(len(s_dev)),
            "dev_missing_rate": round(float(s_dev.isna().mean()), 4),
            "dev_mean": round(float(s_dev.mean()), 3),
            "dev_std": round(float(s_dev.std()), 3),
            "dev_median": round(float(s_dev.median()), 3),
            "dev_iqr": round(float(s_dev.quantile(0.75) - s_dev.quantile(0.25)), 3),
            "val_nonmissing": int(s_val.notna().sum()),
            "val_total": int(len(s_val)),
        }

    # Check workout correlation with night_rmssd at lag 0 vs lag 1 on dev ONLY
    # Helps infer whether Polar night_rmssd on date t reflects the night ending morning t
    corr_check = {}
    for lag in (0, 1, 2):
        cardio_lag = dev["duration_s_cardio"].shift(lag)
        cals_lag = dev["calories_cardio"].shift(lag)
        pair_dur = pd.concat([dev["night_rmssd"], cardio_lag], axis=1).dropna()
        pair_cal = pd.concat([dev["night_rmssd"], cals_lag], axis=1).dropna()
        pair_hr = pd.concat([dev["mean_hr"], cardio_lag], axis=1).dropna()
        corr_check[f"lag_{lag}"] = {
            "night_rmssd_vs_cardio_dur_n": int(len(pair_dur)),
            "night_rmssd_vs_cardio_dur_r": round(float(pair_dur.corr().iloc[0, 1]), 4) if len(pair_dur) > 5 else None,
            "night_rmssd_vs_cardio_cal_r": round(float(pair_cal.corr().iloc[0, 1]), 4) if len(pair_cal) > 5 else None,
            "mean_hr_vs_cardio_dur_r": round(float(pair_hr.corr().iloc[0, 1]), 4) if len(pair_hr) > 5 else None,
        }

    rec_source_dev = dev["rec_source"].fillna("MISSING").value_counts().to_dict() if "rec_source" in dev.columns else {}
    rec_source_val = val["rec_source"].fillna("MISSING").value_counts().to_dict() if "rec_source" in val.columns else {}

    artifact_dev = (
        {
            "nonmissing": int(dev["artifact"].notna().sum()),
            "nonzero": int((dev["artifact"].fillna(0) > 0).sum()),
            "max": float(dev["artifact"].max()) if dev["artifact"].notna().any() else None,
        }
        if "artifact" in dev.columns
        else {}
    )
    artifact_val = (
        {
            "nonmissing": int(val["artifact"].notna().sum()),
            "nonzero": int((val["artifact"].fillna(0) > 0).sum()),
            "max": float(val["artifact"].max()) if val["artifact"].notna().any() else None,
        }
        if "artifact" in val.columns
        else {}
    )

    workout_missing_dev = {
        col: {
            "nonmissing": int(dev[col].notna().sum()),
            "pct_missing": round(float(dev[col].isna().mean()) * 100.0, 1),
        }
        for col in WORKOUT_COLS
        if col in dev.columns
    }

    return {
        "target_stats": target_stats,
        "dev_date_alignment_correlations": corr_check,
        "rec_source_dev": rec_source_dev,
        "rec_source_val": rec_source_val,
        "artifact_dev": artifact_dev,
        "artifact_val": artifact_val,
        "workout_missing_dev": workout_missing_dev,
    }


def eligible_val_mask(series: pd.Series, start: int = VAL_START_IDX, end: int = VAL_END_IDX) -> pd.Series:
    """Matches the appendix validation eligibility mask identically."""
    baselines = compute_baselines(series)
    combo = baselines[["last", "med7", "med28"]].assign(y=series)
    mask = pd.Series(False, index=series.index)
    valid_idx = combo.iloc[start:end].dropna().index
    mask.loc[valid_idx] = True
    return mask


def get_allowed_columns(df: pd.DataFrame) -> Iterable[str]:
    forbidden = {"log_category", "log_specific"}
    return [c for c in df.columns if c not in forbidden]
