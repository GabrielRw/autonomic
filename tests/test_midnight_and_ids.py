"""Tests for midnight-crossing sleep reconstruction and repeated participant ID grouping."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from autonomic.data_but_cgm import (
    detect_overlapping_sleep,
    load_recording_sleep,
)


def test_sleep_midnight_crossing(tmp_path):
    rec_dir = tmp_path / "999001"
    rec_dir.mkdir()
    sleep_csv = rec_dir / "999001_sleep.csv"
    sleep_csv.write_text(
        "Date;Sleep_Start;Sleep_End;Duration_Minutes\n2105-06-10;23:30;07:15;465\n2105-06-11;00:45;08:00;435\n",
        encoding="utf-8-sig",
    )
    df, issues = load_recording_sleep(rec_dir, "999001")
    assert issues == []
    assert len(df) == 2

    # First night started on previous calendar day (20:00 cutoff is on 2105-06-09)
    r0 = df.iloc[0]
    assert r0["sleep_start"] == pd.Timestamp("2105-06-09 23:30:00")
    assert r0["sleep_end"] == pd.Timestamp("2105-06-10 07:15:00")
    assert r0["duration_span_min"] == 465.0
    assert r0["duration_diff_min"] == 0.0

    # Second night started after midnight on wake date (same calendar day)
    r1 = df.iloc[1]
    assert r1["sleep_start"] == pd.Timestamp("2105-06-11 00:45:00")
    assert r1["sleep_end"] == pd.Timestamp("2105-06-11 08:00:00")
    assert r1["duration_span_min"] == 435.0
    assert r1["duration_diff_min"] == 0.0


def test_detect_overlapping_and_duplicate_sleep():
    df = pd.DataFrame(
        {
            "wake_date": [
                pd.Timestamp("2105-06-10"),
                pd.Timestamp("2105-06-10"),
                pd.Timestamp("2105-06-11"),
                pd.Timestamp("2105-06-12"),
            ],
            "sleep_start": [
                pd.Timestamp("2105-06-09 23:00"),
                pd.Timestamp("2105-06-10 01:00"),
                pd.Timestamp("2105-06-10 23:30"),
                pd.Timestamp("2105-06-11 23:00"),
            ],
            "sleep_end": [
                pd.Timestamp("2105-06-10 06:00"),
                pd.Timestamp("2105-06-10 07:00"),
                pd.Timestamp("2105-06-11 07:00"),
                pd.Timestamp("2105-06-12 07:00"),
            ],
        }
    )
    bad = detect_overlapping_sleep(df)
    assert bad.tolist() == [True, True, False, False]


def test_repeated_participant_ids_grouped_together():
    rec_ids = [
        "154001",
        "154002",
        "154003",
        "154004",
        "155001",
        "155002",
        "155003",
        "101001",
        "102001",
        "103001",
        "104001",
        "105001",
    ]
    participant_ids = np.array([r[:3] for r in rec_ids])
    gkf = GroupKFold(n_splits=5)
    for tr_idx, te_idx in gkf.split(np.zeros(len(rec_ids)), groups=participant_ids):
        tr_p = set(participant_ids[tr_idx])
        te_p = set(participant_ids[te_idx])
        assert tr_p.isdisjoint(te_p), "Repeated participant leaked across CV folds!"
