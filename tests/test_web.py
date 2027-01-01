"""Tests for the Autonomic Studio local web server and API workflows."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from autonomic.web import AutonomicAppState, _resolve_model_source, build_server


def _http_json(url: str, payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return int(err.code), json.loads(err.read().decode("utf-8"))


def _with_server(tmp_path: Path):
    state = AutonomicAppState(pilot_dir=tmp_path / "pilot", enable_models=False)
    server = build_server("127.0.0.1", 0, state)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    return server, thread, base, state


def test_index_status_and_demo_endpoints(tmp_path: Path) -> None:
    server, thread, base, _ = _with_server(tmp_path)
    try:
        with urllib.request.urlopen(f"{base}/", timeout=10) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "Autonomic Studio" in html

        code, status = _http_json(f"{base}/api/status")
        assert code == 200
        assert status["mode"] == "statistical_fallback"
        assert status["pilot_forecasts_count"] == 0

        code, demo = _http_json(f"{base}/api/demo")
        assert code == 200
        assert len(demo["rows"]) == 90
        assert len(demo["journal_entries"]) >= 20
        assert any(r["night_rmssd"] is None for r in demo["rows"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_blind_forecast_gate_and_purge(tmp_path: Path) -> None:
    server, thread, base, state = _with_server(tmp_path)
    try:
        _, demo = _http_json(f"{base}/api/demo")
        rows = demo["rows"]

        code, fc = _http_json(f"{base}/api/forecast", {"rows": rows, "target_metric": "night_rmssd"})
        assert code == 200
        assert fc["locked"] is True
        # Strictly verify forecast numbers are never leaked before morning rating.
        for hidden_key in ("p10", "p50", "p90", "ewma7"):
            assert hidden_key not in fc

        # Repeating forecast request stays locked and immutable.
        code, fc2 = _http_json(f"{base}/api/forecast", {"rows": rows, "target_metric": "night_rmssd"})
        assert code == 200
        assert fc2["locked"] is True
        assert fc2["already_existed"] is True
        assert fc2["forecast_id"] == fc["forecast_id"]

        # Submit rating 4 and verify reveal succeeds.
        code, rev = _http_json(
            f"{base}/api/rate",
            {
                "target_date": fc["target_date"],
                "target_metric": "night_rmssd",
                "rating": 4,
                "notes": "solid sleep",
            },
        )
        assert code == 200
        assert rev["locked"] is False
        assert rev["forecast"]["revealed"] is True
        assert rev["forecast"]["p50"] > 0
        assert rev["forecast"]["p10"] is not None
        assert rev["forecast"]["p90"] is not None

        # Purge deletes local JSONL store cleanly.
        code, purged = _http_json(f"{base}/api/purge", {})
        assert code == 200
        assert purged["purged"] is True
        assert purged["pilot_forecasts_count"] == 0
        assert not (state.pilot_dir / "forecasts.jsonl").exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_parse_csv_and_garmin_json(tmp_path: Path) -> None:
    server, thread, base, _ = _with_server(tmp_path)
    try:
        csv_text = "date,hrv,rhr\n2026-11-01,55.2,52\n2026-11-02,57.8,51\n"
        code, parsed_csv = _http_json(f"{base}/api/parse", {"filename": "sample.csv", "content": csv_text})
        assert code == 200
        assert len(parsed_csv["rows"]) == 2
        assert parsed_csv["rows"][0]["night_rmssd"] == 55.2

        json_text = json.dumps(
            [
                {"calendarDate": "2026-11-03", "lastNightAvg": 60.1, "restingHeartRate": 50},
                {"calendarDate": "2026-11-04", "lastNightAvg": 58.4, "restingHeartRate": 51},
            ]
        )
        code, parsed_json = _http_json(f"{base}/api/parse", {"filename": "garmin.json", "content": json_text})
        assert code == 200
        assert len(parsed_json["rows"]) == 2
        assert parsed_json["rows"][1]["night_rmssd"] == 58.4

        code, bad = _http_json(f"{base}/api/parse", {"filename": "notes.txt", "content": "hello"})
        assert code == 400
        assert "Unsupported" in bad["error"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_gap_repair_and_episode_review(tmp_path: Path) -> None:
    server, thread, base, _ = _with_server(tmp_path)
    try:
        _, demo = _http_json(f"{base}/api/demo")
        rows = demo["rows"]

        code, rep = _http_json(f"{base}/api/repair", {"rows": rows, "metric": "night_rmssd"})
        assert code == 200
        assert rep["imputed_days_count"] == 4
        assert "is_imputed" in rep["csv"]
        assert ",1," in rep["csv"]

        code, sim = _http_json(
            f"{base}/api/repair",
            {"rows": rows, "metric": "night_rmssd", "simulate_gap_len": 5},
        )
        assert code == 200
        assert sim["simulated"] is True
        assert sim["metrics"]["gap_len_days"] == 5
        assert sim["metrics"]["imputer_mae"] >= 0.0
        assert sim["metrics"]["linear_mae"] >= 0.0
        assert 0.0 <= sim["metrics"]["coverage_80"] <= 1.0

        code, eps = _http_json(f"{base}/api/episodes", {"rows": rows})
        assert code == 200
        assert eps["n_days"] == 90
        assert eps["flagged_days"] >= 4
        assert len(eps["episodes"]) >= 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_journal_and_whoop_endpoints(tmp_path: Path) -> None:
    server, thread, base, state = _with_server(tmp_path)
    try:
        code, w = _http_json(f"{base}/api/whoop/status")
        assert code == 200
        assert w["configured"] is False

        _, demo = _http_json(f"{base}/api/demo")
        jcsv = "Cycle start time,Question text,Answered yes,Notes\n2026-11-10 23:00:00,Had alcohol?,true,test\n"
        code, jp = _http_json(f"{base}/api/parse", {"filename": "journal_entries.csv", "content": jcsv})
        assert code == 200
        assert jp["kind"] == "journal"
        assert jp["imported_count"] == 1

        code, tg = _http_json(
            f"{base}/api/journal/tag",
            {"date": "2026-11-11", "tag": "sauna", "value": 1, "notes": "evening"},
        )
        assert code == 200
        assert tg["entry"]["tag"] == "sauna"

        code, assoc = _http_json(
            f"{base}/api/journal/associations",
            {"rows": demo["rows"], "journal_entries": demo["journal_entries"], "min_samples": 5},
        )
        assert code == 200
        assert assoc["engine"] == "ewma7_surprise_fallback"
        assert any(r["tag"] == "alcohol" for r in assoc["associations"])

        code, sim = _http_json(
            f"{base}/api/journal/similar",
            {"rows": demo["rows"], "journal_entries": demo["journal_entries"]},
        )
        assert code == 200
        assert sim["engine"] == "z_score_vector_cosine_6d"
        assert "Exploratory historical context" in sim["disclaimer"]
        assert len(sim["matches"]) >= 1

        code, purged = _http_json(f"{base}/api/purge", {})
        assert code == 200
        assert purged["journal_entries_count"] == 0
        assert not (state.pilot_dir / "journal.db").exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_dynamic_snapshot_resolution(tmp_path: Path) -> None:
    snap = tmp_path / "models--mistralai--Timestral-5M" / "snapshots" / "arbitrary_hash_123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")

    source, local_only = _resolve_model_source(tmp_path, allow_download=False)
    assert source == str(snap)
    assert local_only is True

    empty_cache = tmp_path / "empty_hf"
    empty_cache.mkdir()
    src_dl, local_dl = _resolve_model_source(empty_cache, allow_download=True)
    assert src_dl in ("mistralai/Timestral-5M",) or (src_dl is not None and local_dl is True)
    if src_dl == "mistralai/Timestral-5M":
        assert local_dl is False
