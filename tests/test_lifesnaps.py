"""Unit tests for LifeSnaps loader, calendar reindexing, causality, and grouped CV."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from autonomic.data_lifesnaps import (
    build_lifesnaps_features,
    get_model_feature_cols,
    load_lifesnaps_daily,
)


def test_lifesnaps_reindexes_missing_days_and_masks_zero_rmssd(tmp_path):
    csv_p = tmp_path / "ls.csv"
    csv_p.write_text(
        "id,date,rmssd,resting_hr,steps\n"
        "u1,2021-05-01,45.0,58.0,8000\n"
        "u1,2021-05-04,0.0,59.0,7000\n"  # gap of 2 days + 0.0 sentinel rmssd
        "u1,2021-05-05,48.0,57.5,9000\n"
        "u2,2021-05-01,60.0,52.0,10000\n"
    )
    df, audit = load_lifesnaps_daily(csv_p)
    u1 = df[df["id"] == "u1"].reset_index(drop=True)
    # Must contain 5 consecutive calendar dates (May 1..May 5)
    assert len(u1) == 5
    assert list(u1["date"].dt.strftime("%Y-%m-%d")) == [
        "2021-05-01",
        "2021-05-02",
        "2021-05-03",
        "2021-05-04",
        "2021-05-05",
    ]
    # Zero rmssd sentinel must be masked to NaN
    assert np.isnan(u1.loc[3, "rmssd"])
    assert audit["bounds_masked_to_nan"]["rmssd"] == 1


def test_lifesnaps_strict_no_same_day_leakage(tmp_path):
    csv_p = tmp_path / "ls.csv"
    dates = pd.date_range("2021-05-01", periods=20, freq="D")
    rng = np.random.default_rng(1)
    df_orig = pd.DataFrame(
        {
            "id": ["u1"] * 20,
            "date": dates,
            "rmssd": 40.0 + rng.normal(0, 4, size=20),
            "resting_hr": 60.0 + rng.normal(0, 2, size=20),
            "nremhr": 58.0 + rng.normal(0, 2, size=20),
            "steps": rng.uniform(3000, 12000, size=20),
            "calories": rng.uniform(1800, 2800, size=20),
            "sleep_duration": rng.uniform(360, 500, size=20),
        }
    )
    df_orig.to_csv(csv_p, index=False)
    loaded_a, _ = load_lifesnaps_daily(csv_p)

    # Perturb every numeric column on target day idx >= 12
    df_pert = df_orig.copy()
    for col in ("rmssd", "resting_hr", "nremhr", "steps", "calories", "sleep_duration"):
        df_pert.loc[12:, col] = 9999.0
    csv_p2 = tmp_path / "ls_pert.csv"
    df_pert.to_csv(csv_p2, index=False)
    loaded_b, _ = load_lifesnaps_daily(csv_p2)

    fa = build_lifesnaps_features(loaded_a, "rmssd", include_behavior=True, log_transform=True)
    fb = build_lifesnaps_features(loaded_b, "rmssd", include_behavior=True, log_transform=True)
    cols = get_model_feature_cols(fa, include_behavior=True)
    pd.testing.assert_series_equal(fa.loc[12, cols], fb.loc[12, cols])


def test_lifesnaps_group_kfold_isolation():
    ids = np.array([f"u{i}" for i in range(10) for _ in range(5)])
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(np.zeros(len(ids)), groups=ids):
        assert set(ids[tr]).isdisjoint(set(ids[te]))
