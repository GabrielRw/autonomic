"""Tests for the NOOP read only SQLite connector, Push Protocol v1.0 receiver, and web endpoints."""

from __future__ import annotations

import base64
import gzip
import json
import sqlite3
import threading
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

from autonomic.adapters import parse_whoop_cycles_csv
from autonomic.journal import compute_journal_associations, derive_effort_tier_entries
from autonomic.noop_connector import (
    MAX_DECODED_BYTES,
    PROTOCOL_VERSION,
    NoopPushReceiver,
    detect_noop_sqlite,
    read_noop_sqlite,
)
from autonomic.web import AutonomicAppState, build_server


def _create_sample_noop_db(db_path: Path, minimal_v4: bool = False) -> Path:
    with sqlite3.connect(db_path) as conn:
        if minimal_v4:
            conn.execute(
                """
                CREATE TABLE dailyMetric (
                    deviceId TEXT NOT NULL,
                    day TEXT NOT NULL,
                    avgHrv REAL,
                    restingHr INTEGER,
                    PRIMARY KEY (deviceId, day)
                )
                """
            )
            conn.execute(
                "INSERT INTO dailyMetric(deviceId, day, avgHrv, restingHr) "
                "VALUES ('strap-noop', '2026-12-01', 58.2, 50)"
            )
            return db_path

        conn.executescript(
            """
            CREATE TABLE dailyMetric (
                deviceId TEXT NOT NULL,
                day TEXT NOT NULL,
                totalSleepMin REAL,
                efficiency REAL,
                restingHr INTEGER,
                avgHrv REAL,
                strain REAL,
                steps INTEGER,
                PRIMARY KEY (deviceId, day)
            );
            CREATE TABLE sleepSession (
                deviceId TEXT NOT NULL,
                startTs INTEGER NOT NULL,
                endTs INTEGER NOT NULL,
                PRIMARY KEY (deviceId, startTs)
            );
            CREATE TABLE workout (
                deviceId TEXT NOT NULL,
                startTs INTEGER NOT NULL,
                endTs INTEGER NOT NULL,
                sport TEXT NOT NULL,
                durationS REAL,
                PRIMARY KEY (deviceId, startTs, sport)
            );
            CREATE TABLE journal (
                deviceId TEXT NOT NULL,
                day TEXT NOT NULL,
                question TEXT NOT NULL,
                answeredYes INTEGER NOT NULL,
                notes TEXT,
                PRIMARY KEY (deviceId, day, question)
            );
            """
        )
        # Overlap on 2026-12-01: imported 'my-whoop' MUST beat derived 'strap1-noop'.
        conn.execute(
            "INSERT INTO dailyMetric VALUES ('strap1-noop', '2026-12-01', 420, 0.85, 53, 52.0, 50.0, 7000)"
        )
        conn.execute(
            "INSERT INTO dailyMetric VALUES ('my-whoop', '2026-12-01', 450, 0.91, 49, 64.5, 72.5, 9200)"
        )
        conn.execute(
            "INSERT INTO dailyMetric VALUES ('strap1-noop', '2026-12-02', 410, 0.88, 51, 59.0, 41.0, 8100)"
        )
        s_start = int(datetime(2026, 11, 30, 23, 15, tzinfo=timezone.utc).timestamp())
        s_end = int(datetime(2026, 12, 1, 6, 45, tzinfo=timezone.utc).timestamp())
        conn.execute("INSERT INTO sleepSession VALUES ('my-whoop', ?, ?)", (s_start, s_end))
        w_start = int(datetime(2026, 12, 1, 17, 0, tzinfo=timezone.utc).timestamp())
        conn.execute("INSERT INTO workout VALUES ('my-whoop', ?, ?, 'Running', 2700.0)", (w_start, w_start + 2700))
        conn.execute(
            "INSERT INTO workout VALUES ('my-whoop', ?, ?, 'Mobility', 900.0)",
            (w_start + 3000, w_start + 3900),
        )
        conn.execute("INSERT INTO journal VALUES ('my-whoop', '2026-12-01', 'Had alcohol?', 1, 'two glasses')")
        conn.execute("INSERT INTO journal VALUES ('my-whoop', '2026-12-02', 'Took magnesium?', 0, NULL)")
    return db_path


def _ndjson_batch(
    *,
    source_id: str,
    device_id: str,
    stream: str,
    replacement_id: str,
    selector: str,
    start_inc: str | int,
    end_exc: str | int,
    part: int,
    parts: int,
    records: list[dict],
    batch_id: str | None = None,
) -> tuple[str, bytes]:
    bid = batch_id or str(uuid.uuid4())
    header = {
        "type": "batch",
        "protocolVersion": PROTOCOL_VERSION,
        "batchId": bid,
        "sourceId": source_id,
        "deviceId": device_id,
        "stream": stream,
        "delivery": "replace_window",
        "recordCount": len(records),
        "startCursor": None,
        "endCursor": None,
        "window": {
            "replacementId": replacement_id,
            "selector": selector,
            "startInclusive": start_inc,
            "endExclusive": end_exc,
            "part": part,
            "parts": parts,
        },
    }
    lines = [json.dumps(header)] + [json.dumps({"type": "record", **r}) for r in records]
    return bid, ("\n".join(lines) + "\n").encode("utf-8")


def test_detect_and_read_noop_sqlite(tmp_path: Path) -> None:
    db_p = _create_sample_noop_db(tmp_path / "whoop.sqlite")
    info = detect_noop_sqlite(db_p)
    assert info["found"] is True
    assert info["day_count"] == 2
    assert info["journal_count"] == 2
    assert "my-whoop" in info["devices"]

    bundle = read_noop_sqlite(db_p)
    df = bundle["df"]
    assert len(df) == 2
    # Imported 'my-whoop' wins over 'strap1-noop' on 2026-12-01.
    row1 = df.iloc[0]
    assert row1["rec_source"] == "my-whoop"
    assert row1["night_rmssd"] == pytest.approx(64.5)
    assert row1["resting_hr"] == pytest.approx(49.0)
    assert row1["sleep_start"] == "23:15"
    assert row1["sleep_end"] == "06:45"
    assert row1["workout_dur_min"] == pytest.approx(60.0)
    assert row1["steps"] == pytest.approx(9200.0)
    assert row1["daily_strain"] == pytest.approx(72.5)
    # Day 2 keeps derived 'strap1-noop' row.
    assert df.iloc[1]["rec_source"] == "strap1-noop"
    assert df.iloc[1]["daily_strain"] == pytest.approx(41.0)
    # Journal tags normalized.
    assert bundle["journal_entries"][0]["tag"] == "alcohol"
    assert bundle["journal_entries"][0]["value"] == 1
    assert bundle["journal_entries"][1]["tag"] == "magnesium"
    assert bundle["journal_entries"][1]["value"] == 0

    # Minimal v4 schema without steps/efficiency still works cleanly.
    v4_p = _create_sample_noop_db(tmp_path / "v4.sqlite", minimal_v4=True)
    v4_bundle = read_noop_sqlite(v4_p)
    assert len(v4_bundle["df"]) == 1
    assert v4_bundle["df"].iloc[0]["night_rmssd"] == pytest.approx(58.2)


def test_noop_push_receiver_protocol_compliance(tmp_path: Path) -> None:
    recv = NoopPushReceiver(tmp_path / "push.db", bearer_token="secret-tok")
    auth = "Bearer secret-tok"
    source_id = str(uuid.uuid4())
    device_id = "strap-1"

    # Capabilities auth & version checks.
    assert recv.handle_capabilities(None, "1.0")[0] == 401
    assert recv.handle_capabilities("Bearer wrong", "1.0")[0] == 401
    assert recv.handle_capabilities(auth, "2.0")[0] == 406
    st, caps = recv.handle_capabilities(auth, "2.0, 1.0")
    assert st == 200
    assert caps["type"] == "capabilities"
    assert caps["protocolVersion"] == "1.0"
    assert uuid.UUID(caps["receiverStateId"]).version == 4
    assert "dailyMetric" in caps["streams"]

    # Two part replace_window delivered out of order (part 2 first, gzip).
    rid1 = str(uuid.uuid4())
    bid_p2, body_p2 = _ndjson_batch(
        source_id=source_id,
        device_id=device_id,
        stream="dailyMetric",
        replacement_id=rid1,
        selector="day",
        start_inc="2026-12-01",
        end_exc="2026-12-05",
        part=2,
        parts=2,
        records=[{"key": {"day": "2026-12-02"}, "data": {"avgHrv": 60.0, "restingHr": 50}}],
    )
    bid_p1, body_p1 = _ndjson_batch(
        source_id=source_id,
        device_id=device_id,
        stream="dailyMetric",
        replacement_id=rid1,
        selector="day",
        start_inc="2026-12-01",
        end_exc="2026-12-05",
        part=1,
        parts=2,
        records=[{"key": {"day": "2026-12-01"}, "data": {"avgHrv": 55.0, "restingHr": 52}}],
    )
    st2, ack2 = recv.handle_push_batch(auth, gzip.compress(body_p2), content_encoding="gzip")
    assert st2 == 200 and ack2["batchId"] == bid_p2 and ack2["status"] == "accepted" and ack2["endCursor"] is None
    # Not yet visible until part 1 arrives.
    assert recv.status()["received_days"] == 0

    st1, ack1 = recv.handle_push_batch(auth, body_p1, content_encoding="identity")
    assert st1 == 200 and ack1["batchId"] == bid_p1
    assert recv.status()["received_days"] == 2

    # Byte identical retry (even switching gzip -> identity) returns stored 200 ack idempotently.
    st_retry, ack_retry = recv.handle_push_batch(auth, body_p2, content_encoding="identity")
    assert st_retry == 200 and ack_retry == ack2

    # Reusing batchId with different bytes returns 409 conflict.
    _, bad_body = _ndjson_batch(
        source_id=source_id,
        device_id=device_id,
        stream="dailyMetric",
        replacement_id=rid1,
        selector="day",
        start_inc="2026-12-01",
        end_exc="2026-12-05",
        part=1,
        parts=2,
        batch_id=bid_p1,
        records=[{"key": {"day": "2026-12-01"}, "data": {"avgHrv": 99.0, "restingHr": 40}}],
    )
    st_conf, err_conf = recv.handle_push_batch(auth, bad_body)
    assert st_conf == 409 and err_conf["code"] == "batch_id_conflict"

    # Superseding incomplete generation rejects late part of old generation with 409.
    rid_old = str(uuid.uuid4())
    rid_new = str(uuid.uuid4())
    _, old_p1 = _ndjson_batch(
        source_id=source_id,
        device_id=device_id,
        stream="journal",
        replacement_id=rid_old,
        selector="day",
        start_inc="2026-12-01",
        end_exc="2026-12-05",
        part=1,
        parts=2,
        records=[{"key": {"day": "2026-12-01", "question": "Alcohol"}, "data": {"answeredYes": 1}}],
    )
    assert recv.handle_push_batch(auth, old_p1)[0] == 200
    # Start and complete new generation replacing window with single different row.
    _, new_p1 = _ndjson_batch(
        source_id=source_id,
        device_id=device_id,
        stream="journal",
        replacement_id=rid_new,
        selector="day",
        start_inc="2026-12-01",
        end_exc="2026-12-05",
        part=1,
        parts=1,
        records=[{"key": {"day": "2026-12-02", "question": "Sauna"}, "data": {"answeredYes": 1}}],
    )
    assert recv.handle_push_batch(auth, new_p1)[0] == 200
    _, old_p2 = _ndjson_batch(
        source_id=source_id,
        device_id=device_id,
        stream="journal",
        replacement_id=rid_old,
        selector="day",
        start_inc="2026-12-01",
        end_exc="2026-12-05",
        part=2,
        parts=2,
        records=[],
    )
    st_sup, err_sup = recv.handle_push_batch(auth, old_p2)
    assert st_sup == 409 and err_sup["code"] == "superseded_generation"

    # Empty authoritative window deletes days inside [2026-12-02, 2026-12-05) while preserving 2026-12-01.
    _, empty_win = _ndjson_batch(
        source_id=source_id,
        device_id=device_id,
        stream="dailyMetric",
        replacement_id=str(uuid.uuid4()),
        selector="day",
        start_inc="2026-12-02",
        end_exc="2026-12-05",
        part=1,
        parts=1,
        records=[],
    )
    assert recv.handle_push_batch(auth, empty_win)[0] == 200
    ds = recv.load_canonical_dataset()
    assert len(ds["df"]) == 1
    assert str(ds["df"].iloc[0]["date"].date()) == "2026-12-01"
    assert ds["journal_entries"][0]["tag"] == "sauna"

    # Bounded gzip decode rejects zip bombs > 4 MiB decoded with 413.
    huge_gz = gzip.compress(b"a" * (MAX_DECODED_BYTES + 1024))
    st_big, err_big = recv.handle_push_batch(auth, huge_gz, content_encoding="gzip")
    assert st_big == 413 and err_big["code"] == "payload_too_large"


def _http_req(
    url: str,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return int(err.code), json.loads(err.read().decode("utf-8"))


def test_web_noop_endpoints_and_purge(tmp_path: Path) -> None:
    state = AutonomicAppState(pilot_dir=tmp_path / "pilot", enable_models=False)
    server = build_server("127.0.0.1", 0, state)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        code, st = _http_req(f"{base}/api/noop/status")
        assert code == 200
        assert st["push_path"] == "/api/noop/push"
        tok = st["bearer_token"]

        # Wire GET /api/noop/push
        c401, _ = _http_req(f"{base}/api/noop/push", headers={"NOOP-Push-Accept-Version": "1.0"})
        assert c401 == 401
        c200, caps = _http_req(
            f"{base}/api/noop/push",
            headers={"Authorization": f"Bearer {tok}", "NOOP-Push-Accept-Version": "1.0"},
        )
        assert c200 == 200 and caps["protocolVersion"] == "1.0"

        # Wire POST /api/noop/push with gzip NDJSON
        _, payload = _ndjson_batch(
            source_id=str(uuid.uuid4()),
            device_id="android-noop",
            stream="dailyMetric",
            replacement_id=str(uuid.uuid4()),
            selector="day",
            start_inc="2026-12-10",
            end_exc="2026-12-12",
            part=1,
            parts=1,
            records=[{"key": {"day": "2026-12-10"}, "data": {"avgHrv": 61.5, "restingHr": 48}}],
        )
        gz = gzip.compress(payload)
        cp, ack = _http_req(
            f"{base}/api/noop/push",
            method="POST",
            body=gz,
            headers={
                "Authorization": f"Bearer {tok}",
                "Content-Type": "application/x-ndjson; charset=utf-8",
                "Content-Encoding": "gzip",
            },
        )
        assert cp == 200 and ack["status"] == "accepted"

        # Load pushed data
        cl, loaded = _http_req(
            f"{base}/api/noop/load-pushed",
            method="POST",
            body=b"{}",
            headers={"Content-Type": "application/json"},
        )
        assert cl == 200 and len(loaded["rows"]) == 1 and loaded["rows"][0]["night_rmssd"] == 61.5

        # Connect local SQLite by explicit path
        db_p = _create_sample_noop_db(tmp_path / "whoop.sqlite")
        cc, conn_res = _http_req(
            f"{base}/api/noop/connect-sqlite",
            method="POST",
            body=json.dumps({"path": str(db_p)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert cc == 200 and len(conn_res["rows"]) == 2 and conn_res["source"] == "noop_sqlite"

        # Upload SQLite via base64
        b64 = base64.b64encode(db_p.read_bytes()).decode("ascii")
        cu, up_res = _http_req(
            f"{base}/api/noop/upload-sqlite",
            method="POST",
            body=json.dumps({"filename": "backup.sqlite", "content_base64": b64}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert cu == 200 and len(up_res["rows"]) == 2

        # Purge removes pushed DB too
        cpurge, purged = _http_req(
            f"{base}/api/purge",
            method="POST",
            body=b"{}",
            headers={"Content-Type": "application/json"},
        )
        assert cpurge == 200 and purged["purged"] is True
        assert state.noop_receiver().status()["received_days"] == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_auto_effort_tiers_and_whoop_strain_rescale() -> None:
    import numpy as np
    import pandas as pd

    # WHOOP 0..21 Day Strain rescales to NOOP 0..100 Effort (`daily_strain`).
    whoop_csv = (
        "Cycle start time,Wake onset,Heart rate variability (ms),Resting heart rate (bpm),Day Strain\n"
        "2026-11-30 23:00:00,2026-12-01 07:00:00,60,50,7.0\n"
        "2026-12-01 23:00:00,2026-12-02 07:00:00,58,51,12.6\n"
        "2026-12-02 23:00:00,2026-12-03 07:00:00,50,55,16.8\n"
        "2026-12-03 23:00:00,2026-12-04 07:00:00,55,52,10.0\n"
    )
    wdf = parse_whoop_cycles_csv(whoop_csv)
    assert wdf["daily_strain"].iloc[0] == pytest.approx(33.33, abs=0.05)
    assert wdf["daily_strain"].iloc[1] == pytest.approx(60.0, abs=0.05)
    assert wdf["daily_strain"].iloc[2] == pytest.approx(80.0, abs=0.05)

    # Next day alignment: Effort on day d lands on wake date d + 1.
    derived = derive_effort_tier_entries(wdf)
    by_date = {e["date"]: e["tag"] for e in derived}
    assert by_date["2026-12-02"] == "prior_rest_day"
    assert by_date["2026-12-03"] == "prior_moderate_effort"
    assert by_date["2026-12-04"] == "prior_high_effort"

    # Fallback to workout_dur_min when daily_strain is absent.
    fb_df = pd.DataFrame(
        {
            "date": pd.date_range("2026-12-01", periods=4, freq="D"),
            "night_rmssd": [55.0, 56.0, 55.0, 54.0],
            "resting_hr": [52.0, 51.0, 52.0, 53.0],
            "workout_dur_min": [0.0, 35.0, 75.0, 20.0],
        }
    )
    fb_entries = {e["date"]: e["tag"] for e in derive_effort_tier_entries(fb_df)}
    assert fb_entries["2026-12-02"] == "prior_rest_day"
    assert fb_entries["2026-12-03"] == "prior_moderate_effort"
    assert fb_entries["2026-12-04"] == "prior_high_effort"

    # Full Honest Journal run with all three exhaustive Effort tiers stays full rank in OLS.
    rng = np.random.default_rng(12)
    n_days = 60
    dates = pd.date_range("2026-09-01", periods=n_days, freq="D")
    strains = np.tile([30.0, 58.0, 78.0], n_days // 3)
    rmssd = 56.0 + rng.normal(0.0, 2.0, size=n_days)
    rhr = 52.0 + rng.normal(0.0, 0.8, size=n_days)
    for i in range(1, n_days):
        if strains[i - 1] >= 67.0:
            rmssd[i] -= 7.0
            rhr[i] += 2.5
    jdf = pd.DataFrame({"date": dates, "night_rmssd": rmssd, "resting_hr": rhr, "daily_strain": strains})
    res_on = compute_journal_associations(
        jdf, [], forecaster=None, min_samples=5, n_resamples=400, include_auto_effort=True
    )
    by_tag = {r["tag"]: r for r in res_on["associations"]}
    assert by_tag["prior_high_effort"]["is_auto"] is True
    assert by_tag["prior_high_effort"]["verdict"] == "Likely strain (lower HRV and higher HR)"
    assert by_tag["prior_high_effort"]["ols_rmssd_effect"] is not None
    assert by_tag["prior_rest_day"]["ols_rmssd_effect"] is not None
    # Reference middle tier omitted from OLS to avoid intercept collinearity.
    assert by_tag["prior_moderate_effort"]["ols_rmssd_effect"] is None

    res_off = compute_journal_associations(
        jdf, [], forecaster=None, min_samples=5, n_resamples=400, include_auto_effort=False
    )
    assert res_off["associations"] == []
