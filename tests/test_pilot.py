"""Unit tests for the local-first personal pilot engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vitalstral.pilot import (
    PilotStore,
    compute_bedtime_cutoff,
    forecast_recovery_evening,
    parse_gadgetbridge_or_garmin_json,
    parse_generic_wearable_csv,
)


def test_bedtime_cutoff_handles_past_midnight_and_is_causal():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=6, freq="D"),
            "sleep_start": ["23:30", "00:15", "00:30", "00:00", "23:45", "18:00"],
        }
    )
    # As of 2026-01-06, past 5 onsets are [23:30, 00:15, 00:30, 00:00, 23:45] -> median 00:00
    # Subtract 2.0h lead -> 22:00 on evening 2026-01-05 (row 5's 18:00 MUST NOT affect cutoff)
    cutoff = compute_bedtime_cutoff(df, as_of_date=pd.Timestamp("2026-01-06"), lead_hours=2.0)
    assert cutoff == pd.Timestamp("2026-01-05 22:00:00")


def test_cold_start_and_immutable_rating_gate(tmp_path):
    store = PilotStore(tmp_path / "pilot_logs")
    empty_hist = pd.DataFrame(columns=["date", "night_rmssd", "resting_hr", "sleep_start"])
    rec = forecast_recovery_evening(
        empty_hist,
        target_date=pd.Timestamp("2026-05-01"),
        target_metric="night_rmssd",
        forecaster=None,
        daytime_phys_estimate=48.5,
    )
    assert rec.mode == "cold_start"
    assert rec.p50 == 48.5
    assert rec.prior_nights_count == 0
    assert rec.revealed is False

    store.record_forecast(rec)
    # Duplicate date+metric must fail (immutable record)
    with pytest.raises(ValueError):
        store.record_forecast(rec)

    # Reveal before morning rating must be blocked
    with pytest.raises(PermissionError):
        store.get_revealable_forecast("2026-05-01", "night_rmssd")

    # Invalid rating must be rejected
    with pytest.raises(ValueError):
        store.record_morning_rating("2026-05-01", 6)

    # Valid morning rating unlocks reveal
    store.record_morning_rating("2026-05-01", 4, notes="rested")
    revealed = store.get_revealable_forecast("2026-05-01", "night_rmssd")
    assert revealed["revealed"] is True
    assert revealed["p50"] == 48.5

    # Full local purge removes all files
    store.purge_all()
    assert not store.forecasts_path.exists()
    assert not store.ratings_path.exists()


def test_wearable_parsers_normalize_aliases(tmp_path):
    csv_p = tmp_path / "export.csv"
    csv_p.write_text(
        "calendar_date,hrv_rmssd,rhr,bedtime\n"
        "2026-04-01,55.2,51.0,23:10\n"
        "2026-04-02,58.1,49.5,23:25\n"
    )
    d1 = parse_generic_wearable_csv(csv_p)
    assert list(d1.columns) == ["date", "night_rmssd", "resting_hr", "sleep_start", "sleep_end", "workout_dur_min"]
    assert np.isclose(d1["night_rmssd"].iloc[1], 58.1)

    json_p = tmp_path / "garmin.json"
    json_p.write_text(
        '{"daily": [{"calendarDate": "2026-04-01", "lastNightAvg": 61.0, "restingHeartRate": 48, "sleepStartTimestampLocal": "2026-03-31 23:05:00"}]}'
    )
    d2 = parse_gadgetbridge_or_garmin_json(json_p)
    assert len(d2) == 1
    assert np.isclose(d2["night_rmssd"].iloc[0], 61.0)
    assert np.isclose(d2["resting_hr"].iloc[0], 48.0)
