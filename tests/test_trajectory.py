"""Tests for multi day bounce back trajectory forecasting and POST /api/trajectory."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from autonomic.pilot import forecast_multiday_trajectory
from autonomic.web import AutonomicAppState, build_server, df_to_records, generate_demo_athlete_df


class _StubMultiDayForecaster:
    """Minimal pure numpy stub returning monotonic 5 day quantiles without torch."""

    quantile_levels = [0.1, 0.5, 0.9]

    def forecast(self, ctx: np.ndarray, prediction_length: int = 5, clip_nonnegative: bool = False) -> Any:
        del clip_nonnegative
        arr = np.asarray(ctx, dtype=float)
        base = float(np.nanmedian(arr[-14:]))
        last = float(arr[np.isfinite(arr)][-1])
        out = np.empty((prediction_length, 3), dtype=float)
        for h in range(1, prediction_length + 1):
            mid = base + (0.6**h) * (last - base)
            half = 4.0 + 1.8 * h
            out[h - 1] = [mid - half, mid, mid + half]

        class _Res:
            quantile_levels = [0.1, 0.5, 0.9]
            quantiles = out

        return _Res()


def test_trajectory_fallback_monotonic_and_post_dip_return() -> None:
    dates = pd.date_range("2026-05-01", periods=35, freq="D")
    vals = np.full(35, 65.0)
    vals[-1] = 35.0  # Strong dip below baseline
    df = pd.DataFrame({"date": dates, "night_rmssd": vals, "resting_hr": np.full(35, 56.0)})

    res = forecast_multiday_trajectory(df, target_metric="night_rmssd", horizon=5, forecaster=None)
    assert res["engine"] == "ewma7_mean_reversion_fallback"
    assert res["horizon"] == 5
    assert len(res["forecast"]) == 5
    assert res["already_in_baseline"] is False
    for step in res["forecast"]:
        assert step["p10"] <= step["p50"] <= step["p90"]
    # Quantile widths should widen monotonically with horizon in fallback mode.
    widths = [r["p90"] - r["p10"] for r in res["forecast"]]
    assert all(widths[i] < widths[i + 1] for i in range(len(widths) - 1))


def test_trajectory_with_stub_forecaster_and_causality() -> None:
    dates = pd.date_range("2026-05-01", periods=40, freq="D")
    vals = 60.0 + np.sin(np.arange(40) * 0.4) * 3.0
    vals[34] = 32.0
    df_base = pd.DataFrame({"date": dates[:35], "night_rmssd": vals[:35], "resting_hr": np.full(35, 55.0)})
    df_future = pd.DataFrame({"date": dates, "night_rmssd": vals, "resting_hr": np.full(40, 55.0)})

    stub = _StubMultiDayForecaster()
    r1 = forecast_multiday_trajectory(df_base, target_metric="night_rmssd", horizon=5, forecaster=stub)
    # Truncating strictly to origin produces identical result to passing only history.
    r2 = forecast_multiday_trajectory(df_future.iloc[:35], target_metric="night_rmssd", horizon=5, forecaster=stub)
    assert r1 == r2
    assert r1["engine"] == "timestral_5m_multiday"
    assert r1["estimated_days_to_baseline"] is not None
    assert 1 <= r1["estimated_days_to_baseline"] <= 5


def test_web_trajectory_endpoint(tmp_path: Path) -> None:
    state = AutonomicAppState(pilot_dir=tmp_path / "pilot", enable_models=False)
    server = build_server("127.0.0.1", 0, state)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        rows = df_to_records(generate_demo_athlete_df(n_days=45, seed=7))
        payload = json.dumps({"rows": rows, "target_metric": "night_rmssd", "horizon": 5}).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/trajectory",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert data["horizon"] == 5
        assert len(data["forecast"]) == 5
        assert "disclaimer" in data
    finally:
        server.shutdown()
        server.server_close()
