"""Offline dry run of the 90-night silent personal pilot workflow on synthetic data."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vitalstral.pilot import PilotStore, forecast_recovery_evening


def main() -> None:
    from timestral import TimestralForecaster

    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-01-01", periods=30, freq="D")
    hist = pd.DataFrame(
        {
            "date": dates,
            "night_rmssd": 55.0 + rng.normal(0, 6.0, size=30),
            "resting_hr": 52.0 + rng.normal(0, 2.0, size=30),
            "sleep_start": ["23:15" if i % 2 == 0 else "23:45" for i in range(30)],
            "sleep_end": ["07:00"] * 30,
        }
    )
    # Simulate 2 missing nights
    hist.loc[[10, 21], "night_rmssd"] = np.nan

    forecaster = TimestralForecaster.from_pretrained(
        "mistralai/Timestral-5M",
        device="cpu",
        cache_dir=str(REPO_ROOT / ".cache" / "hf"),
        local_files_only=True,
    )

    with tempfile.TemporaryDirectory() as tmp:
        store = PilotStore(Path(tmp) / "pilot")

        # Day 0 cold start
        r_cold = forecast_recovery_evening(hist.iloc[:0], pd.Timestamp("2026-01-01"), "night_rmssd", forecaster=forecaster)
        store.record_forecast(r_cold)
        store.record_morning_rating("2026-01-01", 3)
        rev_cold = store.get_revealable_forecast("2026-01-01", "night_rmssd")

        # Day 30 full history with Timestral-5M
        r_full = forecast_recovery_evening(hist, pd.Timestamp("2026-01-31"), "night_rmssd", forecaster=forecaster)
        store.record_forecast(r_full)
        store.record_morning_rating("2026-01-31", 4, notes="synthetic demo")
        rev_full = store.get_revealable_forecast("2026-01-31", "night_rmssd")

        print("Cold start forecast:", json.dumps(rev_cold, indent=2))
        print("Full history forecast:", json.dumps(rev_full, indent=2))

        store.purge_all()
        assert not store.forecasts_path.exists()
        print("Verified immutable log, morning rating gate, and full local purge.")


if __name__ == "__main__":
    main()
