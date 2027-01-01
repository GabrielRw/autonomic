"""Unit tests for the Overnight Sleep Curve Lab engine and HTTP endpoint."""

from __future__ import annotations

import json
import sqlite3
import threading
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from autonomic.overnight import (
    bin_noop_sleep_curves,
    generate_demo_overnight_curves,
    match_overnight_shapes,
    repair_overnight_curve,
    summarize_night_morphology,
    train_personal_overnight_adapter,
)
from autonomic.web import AutonomicAppState, build_server


class _StubOvernightEncoder:
    def __init__(self) -> None:
        self.last_shifts = None

    def extract_dense_views(self, context, shifts=(0,), **kwargs):  # noqa: ANN001, ANN003
        self.last_shifts = tuple(shifts)
        arr = np.asarray(context, dtype=np.float32)
        n = arr.shape[0]
        seq = np.zeros((n, 4, 3), dtype=np.float32)
        for i in range(n):
            seq[i, :, 0] = float(np.nanmean(arr[i, 0]))
            seq[i, :, 1] = float(np.nanmean(arr[i, 1]))
            seq[i, :, 2] = np.linspace(0.0, 0.3, 4, dtype=np.float32)
        return {"combined": seq}, np.ones((n, 4), dtype=bool)


def _create_raw_noop_db(db_path: Path) -> Path:
    base_ts = int(datetime(2026, 12, 1, 23, 0, tzinfo=timezone.utc).timestamp())
    end_ts = base_ts + 4 * 3600  # 4 hours = 48 x 5 min bins
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE sleepSession (deviceId TEXT, startTs INTEGER, endTs INTEGER);
            CREATE TABLE hrSample (deviceId TEXT, ts INTEGER, bpm INTEGER);
            CREATE TABLE rrInterval (deviceId TEXT, ts INTEGER, rrMs INTEGER, seq INTEGER);
            CREATE TABLE journal (deviceId TEXT, day TEXT, question TEXT, answeredYes INTEGER);
            """
        )
        conn.execute("INSERT INTO sleepSession VALUES ('strap-1', ?, ?)", (base_ts, end_ts))
        conn.execute("INSERT INTO journal VALUES ('strap-1', '2026-12-02', 'Had alcohol?', 1)")
        hr_rows = [("strap-1", base_ts + s, 58 if s < 7200 else 50) for s in range(0, 4 * 3600, 30)]
        conn.executemany("INSERT INTO hrSample VALUES (?, ?, ?)", hr_rows)
        # 1 Hz synthetic RR (~1000 ms alternating gently) with a 10 min dropout around bin 20.
        rr_rows = []
        seq = 0
        for s in range(0, 4 * 3600):
            if 6000 <= s < 6600:
                continue
            rr_ms = 1000 + (20 if s % 2 == 0 else -20)
            rr_rows.append(("strap-1", base_ts + s, rr_ms, seq))
            seq += 1
        conn.executemany("INSERT INTO rrInterval VALUES (?, ?, ?, ?)", rr_rows)
    return db_path


def test_bin_noop_sleep_curves_raw_streams(tmp_path: Path) -> None:
    db_p = _create_raw_noop_db(tmp_path / "raw_whoop.sqlite")
    nights = bin_noop_sleep_curves(db_p, max_nights=10, bin_minutes=5)
    assert len(nights) == 1
    ng = nights[0]
    assert ng["date"] == "2026-12-02"
    assert ng["tags"] == ["alcohol"]
    assert len(ng["hr"]) == 48
    assert ng["hr"][0] == pytest.approx(58.0)
    assert ng["hr"][-1] == pytest.approx(50.0)
    # Dropout bins 20..21 (6000..6600s) MUST remain None (never bridged).
    assert ng["rmssd"][20] is None
    assert ng["rmssd"][21] is None
    # Clean bin RMSSD of alternating 1020/980 is 40 ms.
    assert ng["rmssd"][5] == pytest.approx(40.0, abs=0.5)


def test_morphology_repair_matching_and_personal_adapter() -> None:
    nights = generate_demo_overnight_curves(n_nights=24, seed=42)
    last_hr = np.asarray([np.nan if v is None else float(v) for v in nights[-1]["hr"]], dtype=float)
    last_rm = np.asarray([np.nan if v is None else float(v) for v in nights[-1]["rmssd"]], dtype=float)

    morph = summarize_night_morphology(last_hr, last_rm)
    assert morph["missing_bins"] == 6
    assert morph["early_vs_late_hr_delta"] > 3.0

    rep_actual = repair_overnight_curve(last_hr, imputer=None, simulate_gap_bins=None)
    assert rep_actual["imputed_bins"] == 6
    assert rep_actual["engine"] == "linear_uncertainty_fallback"

    first_hr = np.asarray([float(v) for v in nights[0]["hr"]], dtype=float)
    rep_sim = repair_overnight_curve(first_hr, imputer=None, simulate_gap_bins=6)
    assert rep_sim["simulated"] is True
    assert rep_sim["metrics"]["gap_bins"] == 6
    assert 0.0 <= rep_sim["metrics"]["coverage_80"] <= 1.0

    # Zero torch fallback shape matching.
    sm_fb = match_overnight_shapes(nights, target_date=nights[-1]["date"], encoder=None, top_k=3)
    assert sm_fb["engine"] == "overnight_morphology_cosine"
    assert "not medical diagnosis" in sm_fb["disclaimer"]
    assert len(sm_fb["matches"]) == 3

    # Mock encoder without importing torch.
    enc = _StubOvernightEncoder()
    sm_enc = match_overnight_shapes(nights, target_date=nights[-1]["date"], encoder=enc, top_k=3)
    assert sm_enc["engine"] == "timestral_ops_overnight_4stat"
    assert enc.last_shifts == (0, 8, 16)

    # Guardrail rejects too few labeled nights.
    ad_short = train_personal_overnight_adapter(nights[:6], encoder=None, min_labeled=12)
    assert ad_short["ready"] is False

    # Full demo fits cleanly with honest LOO accuracy.
    ad_ok = train_personal_overnight_adapter(nights, target_date=nights[-1]["date"], encoder=None, min_labeled=12)
    assert ad_ok["ready"] is True
    assert 0.0 <= ad_ok["loo_accuracy"] <= 1.0
    assert len(ad_ok["probabilities"]) >= 2


def test_web_overnight_analyze_endpoint(tmp_path: Path) -> None:
    state = AutonomicAppState(pilot_dir=tmp_path / "pilot", enable_models=False)
    server = build_server("127.0.0.1", 0, state)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/overnight/analyze",
            data=json.dumps({"mode": "demo", "metric": "hr"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert data["source"] == "demo_overnight"
        assert data["repair"]["imputed_bins"] == 6
        assert len(data["shape_matches"]["matches"]) == 3
        assert data["personal_adapter"]["ready"] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
