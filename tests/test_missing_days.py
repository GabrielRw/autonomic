"""Tests for causal missing-day handling and age of last reading."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vitalstral.data_polar import (
    build_track_a_features,
    compute_age_of_last_reading,
    compute_baselines,
)


def test_age_of_last_reading_handles_gaps():
    idx = pd.date_range("2024-01-01", periods=7, freq="D")
    y = pd.Series([50.0, np.nan, np.nan, 55.0, np.nan, 60.0, np.nan], index=idx)
    age = compute_age_of_last_reading(y.shift(1))
    # Date 0: no prior
    assert np.isnan(age.iloc[0])
    # Date 1: y[0] observed -> age 1
    assert age.iloc[1] == 1.0
    # Date 2: y[1] missing, y[0] observed -> age 2
    assert age.iloc[2] == 2.0
    # Date 3: y[2], y[1] missing, y[0] observed -> age 3
    assert age.iloc[3] == 3.0
    # Date 4: y[3] observed -> age 1
    assert age.iloc[4] == 1.0
    # Date 5: y[4] missing -> age 2
    assert age.iloc[5] == 2.0
    # Date 6: y[5] observed -> age 1
    assert age.iloc[6] == 1.0


def test_baselines_respect_min_periods_and_no_backfill():
    idx = pd.date_range("2024-01-01", periods=10, freq="D")
    y = pd.Series([np.nan, np.nan, 40.0, 42.0, 44.0, np.nan, 46.0, 48.0, 50.0, 52.0], index=idx)
    b = compute_baselines(y)
    # First 3 days have no prior valid observations -> no backfill allowed
    assert b["last"].iloc[:3].isna().all()
    # med7 needs min_periods=4
    assert b["med7"].iloc[:6].isna().all()
    # At idx 6, shifted history window is [nan, nan, 40, 42, 44, nan] -> 3 valid < 4 -> NaN
    assert np.isnan(b["med7"].iloc[6])
    # At idx 7, shifted history window includes y[6]=46 -> [40, 42, 44, 46] -> median 43.0
    assert np.isclose(b["med7"].iloc[7], 43.0)
