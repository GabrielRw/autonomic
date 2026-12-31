"""Unit tests for Track D event categorization windows, purged splits, and episode grouping."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from autonomic.track_d_events import (
    assign_contiguous_episodes,
    build_polar_event_windows,
    purged_chronological_splits,
)


def test_polar_event_window_strict_causality():
    idx = pd.date_range("2024-01-01", periods=50, freq="D")
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {
            "night_rmssd": 50.0 + rng.normal(0, 5, size=50),
            "rmssd": 55.0 + rng.normal(0, 8, size=50),
            "mean_hr": 52.0 + rng.normal(0, 3, size=50),
            "log_category": [np.nan] * 50,
        },
        index=idx,
    )
    df_pert = df.copy()
    # Perturb everything strictly after index 35 (target day idx=35 -> window row 35 - 27 = 8)
    for c in ("night_rmssd", "rmssd", "mean_hr"):
        df_pert.iloc[36:, df_pert.columns.get_loc(c)] = 9999.0

    a = build_polar_event_windows(df, window_len=28)
    b = build_polar_event_windows(df_pert, window_len=28)
    target_date = idx[35]
    row_a = int(np.where(a["meta"]["date"] == target_date)[0][0])
    row_b = int(np.where(b["meta"]["date"] == target_date)[0][0])
    np.testing.assert_array_equal(a["X_win"][row_a], b["X_win"][row_b])
    np.testing.assert_array_equal(a["X_tab"][row_a], b["X_tab"][row_b])


def test_contiguous_episode_grouping():
    dates = pd.Series(pd.date_range("2024-01-01", periods=8, freq="D"))
    labels = pd.Series(["sick", "sick", "sick", "stress", "stress", "sick", "sick", "travel"])
    eps = assign_contiguous_episodes(dates, labels)
    # Days 0,1,2 same sick episode; 3,4 same stress episode; 5,6 new sick episode; 7 travel
    assert eps[0] == eps[1] == eps[2]
    assert eps[3] == eps[4] and eps[3] != eps[0]
    assert eps[5] == eps[6] and eps[5] != eps[0]
    assert eps[7] != eps[5]


def test_purged_chronological_splits_respect_gap():
    dates = pd.Series(pd.date_range("2024-01-01", periods=200, freq="D"))
    splits = list(purged_chronological_splits(dates, n_blocks=5, purge_days=7))
    assert len(splits) == 5
    for tr, te in splits:
        tr_dates = dates.iloc[tr].to_numpy()
        te_dates = dates.iloc[te].to_numpy()
        min_gap = min(
            abs((d_tr - d_te) / np.timedelta64(1, "D"))
            for d_tr in tr_dates
            for d_te in te_dates
        )
        assert min_gap >= 7.0


def test_repeated_participants_isolated_in_stratified_group_kfold():
    # Mirror BUT CGM repeated IDs (154, 155)
    p_ids = np.array(["154"] * 6 + ["155"] * 6 + [f"{100 + i}" for i in range(10) for _ in range(3)])
    y = np.array([1 if i % 3 == 0 else 0 for i in range(len(p_ids))])
    sgkf = StratifiedGroupKFold(n_splits=5)
    for tr, te in sgkf.split(np.zeros(len(p_ids)), y, p_ids):
        assert set(p_ids[tr]).isdisjoint(set(p_ids[te]))
