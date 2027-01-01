"""Tests for canonical Garmin/Whoop adapters, SQLite JournalStore, surprise associations, and episode similarity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autonomic.adapters import (
    WhoopOAuthConfig,
    build_whoop_auth_url,
    detect_and_parse_upload,
    parse_garmin_export_content,
    parse_whoop_api_records,
    parse_whoop_cycles_csv,
    parse_whoop_journal_csv,
)
from autonomic.journal import (
    JournalStore,
    compute_journal_associations,
    find_similar_episodes,
    generate_demo_journal_bundle,
)


def test_garmin_hrv_sleep_json_and_csv_adapters() -> None:
    hrv_json = json.dumps(
        {
            "hrvSummaries": [
                {"calendarDate": "2026-12-01", "lastNightAvg": 61.5, "status": "BALANCED"},
                {"calendarDate": "2026-12-02", "lastNightAvg": 54.0, "status": "UNBALANCED"},
            ]
        }
    )
    df = parse_garmin_export_content("UDSFile_hrv.json", hrv_json)
    assert len(df) == 2
    assert set(df["source"]) == {"garmin"}
    assert df["night_rmssd"].iloc[0] == pytest.approx(61.5)

    sleep_json = json.dumps(
        [
            {
                "calendarDate": "2026-12-03",
                "avgOvernightHrv": 58.2,
                "restingHeartRate": 49,
                "sleepStartTimestampLocal": "2026-12-02T23:10:00",
                "sleepEndTimestampLocal": "2026-12-03T07:05:00",
            }
        ]
    )
    sdf = parse_garmin_export_content("sleepData.json", sleep_json)
    assert len(sdf) == 1
    assert sdf["night_rmssd"].iloc[0] == pytest.approx(58.2)
    assert sdf["resting_hr"].iloc[0] == pytest.approx(49.0)

    csv_text = "Calendar Date,Last Night Avg,Resting Heart Rate\n2026-12-04,55.5,51\n"
    cdf = parse_garmin_export_content("garmin_export.csv", csv_text)
    assert len(cdf) == 1
    assert set(cdf["source"]) == {"garmin"}
    assert cdf["night_rmssd"].iloc[0] == pytest.approx(55.5)


def test_whoop_csv_journal_api_and_oauth_helpers() -> None:
    cycles_csv = (
        "Cycle start time,Wake onset,Heart rate variability (ms),Resting heart rate (bpm),Sleep onset,Day Strain\n"
        "2026-12-01 23:00:00,2026-12-02 07:00:00,64.2,48,2026-12-01 23:15:00,14.5\n"
        "2026-12-02 23:30:00,2026-12-03 07:15:00,52.8,52,2026-12-02 23:45:00,10.2\n"
    )
    detected_c = detect_and_parse_upload("physiological_cycles.csv", cycles_csv)
    assert detected_c["kind"] == "physiology"
    assert detected_c["source"] == "whoop_csv"
    df_c = parse_whoop_cycles_csv(cycles_csv)
    assert len(df_c) == 2
    assert df_c["night_rmssd"].iloc[0] == pytest.approx(64.2)

    journal_csv = (
        "Cycle start time,Question text,Answered yes,Notes\n"
        "2026-12-01 23:00:00,Had alcohol?,true,2 glasses wine\n"
        "2026-12-02 23:30:00,Ate late?,false,\n"
        "2026-12-02 23:30:00,Took magnesium?,yes,400mg\n"
    )
    detected_j = detect_and_parse_upload("journal_entries.csv", journal_csv)
    assert detected_j["kind"] == "journal"
    entries = parse_whoop_journal_csv(journal_csv)
    assert len(entries) == 3
    assert entries[0]["tag"] == "alcohol" and entries[0]["value"] == 1
    assert entries[1]["tag"] == "late_meal" and entries[1]["value"] == 0
    assert entries[2]["tag"] == "magnesium" and entries[2]["value"] == 1

    api_df = parse_whoop_api_records(
        recovery_records=[
            {"sleep_id": "s1", "score": {"hrv_rmssd_milli": 59.4, "resting_heart_rate": 50}},
        ],
        sleep_records=[
            {"id": "s1", "start": "2026-12-05T23:00:00Z", "end": "2026-12-06T07:00:00Z"},
        ],
    )
    assert len(api_df) == 1
    assert api_df["source"].iloc[0] == "whoop_api"
    assert api_df["night_rmssd"].iloc[0] == pytest.approx(59.4)

    url = build_whoop_auth_url(WhoopOAuthConfig("cid", "sec"), "tok123")
    assert "api.prod.whoop.com/oauth/oauth2/auth" in url
    assert "client_id=cid" in url
    assert "state=tok123" in url


def test_whoop_cycles_real_world_edge_cases() -> None:
    cycles_csv = (
        "Cycle start time,Cycle end time,Heart rate variability (ms),Resting heart rate (bpm),"
        "Sleep onset,Wake onset,Day Strain,Asleep duration (min),Sleep efficiency %\n"
        # Open empty cycle (must be skipped)
        "2026-12-04 23:41:00,,,,,,,\n"
        # Strain only day with missing Wake onset (must be kept via Cycle end time)
        "2026-12-03 00:00:00,2026-12-03 23:30:00,,,,,14.2,,\n"
        # Collision on 2026-12-02: sparse row with 0.0 strain vs full scored row with 10.6 strain
        "2026-12-02 23:50:00,2026-12-03 00:00:00,,,2026-12-02 00:10:00,2026-12-02 08:00:00,0.0,,\n"
        "2026-12-02 00:10:00,2026-12-02 23:50:00,62.4,49,2026-12-02 00:10:00,2026-12-02 08:00:00,10.6,432,93\n"
        # Normal earlier day
        "2026-12-01 00:30:00,2026-12-01 23:55:00,55.0,52,2026-12-01 00:30:00,2026-12-01 07:30:00,7.8,390,88\n"
    )
    df = parse_whoop_cycles_csv(cycles_csv)
    assert len(df) == 3
    assert [str(d.date()) for d in df["date"]] == ["2026-12-01", "2026-12-02", "2026-12-03"]
    # Scored row won collision on 2026-12-02 and covariates preserved.
    r2 = df.iloc[1]
    assert r2["night_rmssd"] == pytest.approx(62.4)
    assert r2["resting_hr"] == pytest.approx(49.0)
    assert r2["workout_dur_min"] == pytest.approx(10.6)
    assert r2["sleep_duration"] == pytest.approx(432.0)
    assert r2["sleep_efficiency"] == pytest.approx(93.0)
    # Strain only row kept on 2026-12-03.
    r3 = df.iloc[2]
    assert r3["workout_dur_min"] == pytest.approx(14.2)


def test_journal_store_crud_and_gdpr_purge(tmp_path: Path) -> None:
    store = JournalStore(tmp_path / "journal.db")
    store.upsert_entry("2026-12-01", "alcohol", 1, "dinner wine")
    store.upsert_entry("2026-12-01", "alcohol", 1, "updated note")
    store.upsert_many([{"date": "2026-12-02", "tag": "late meal", "value": 1, "notes": ""}])
    items = store.list_entries()
    assert len(items) == 2
    assert items[0]["notes"] == "updated note"
    assert items[1]["tag"] == "late_meal"

    store.delete_entry("2026-12-02", "late_meal")
    assert len(store.list_entries()) == 1

    store.purge_all()
    assert not store.db_path.exists()
    assert store.list_entries() == []


def test_associations_detect_signal_null_rare_and_cooccurrence() -> None:
    df, entries = generate_demo_journal_bundle(n_days=90, seed=42)
    # Add a co occurring tag on the exact same nights as alcohol.
    for e in list(entries):
        if e["tag"] == "alcohol":
            entries.append({"date": e["date"], "tag": "late_social", "value": 1, "notes": ""})

    res = compute_journal_associations(df, entries, forecaster=None, min_samples=5, n_resamples=1000, seed=42)
    by_tag = {r["tag"]: r for r in res["associations"]}

    assert by_tag["alcohol"]["verdict"] == "Likely strain (lower HRV and higher HR)"
    assert by_tag["alcohol"]["ci_hi"] < 0.0
    assert by_tag["alcohol"]["rhr_ci_lo"] > 0.0
    assert "late_social" in by_tag["alcohol"]["co_occurring_tags"]

    # Magnesium is deliberately confounded with low cycle days, yet surprise stays null under EWMA7.
    assert by_tag["magnesium"]["verdict"] == "No clear personal effect"
    assert by_tag["sauna"]["verdict"] == "Needs more data"


def test_find_similar_episodes_non_overlapping_match() -> None:
    df, entries = generate_demo_journal_bundle(n_days=90, seed=42)
    # Query the second simulated sick episode (around 2026-11-29).
    target_date = str(df["date"].iloc[74].date())
    res = find_similar_episodes(df, entries, target_date=target_date, encoder=None, window_len=14, top_k=3)
    assert res["target"] is not None
    assert len(res["matches"]) >= 1
    # All matches must be at least 7 days away from the target episode.
    for m in res["matches"]:
        assert m["days_apart"] >= 7
    assert res["suggested_tag"] in ("sick", "travel")
