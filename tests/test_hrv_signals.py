"""Tests for HRV signal quality auditing and strict no-gap-bridging."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from autonomic.hrv_signals import QUALITY_RULES, compute_windowed_hrv


def _make_synthetic_beats(
    start: pd.Timestamp, rrs_ms: list[float], gap_after_idx: int | None = None, gap_ms: float = 0.0
) -> pd.DataFrame:
    rows = []
    t_ms = 0.0
    for i, rr in enumerate(rrs_ms):
        rows.append(
            {
                "ts": start + timedelta(milliseconds=t_ms),
                "QRS": t_ms,
                "RR": rr,
                "HR": 60000.0 / rr,
            }
        )
        t_ms += rr
        if gap_after_idx is not None and i == gap_after_idx:
            t_ms += gap_ms
    return pd.DataFrame(rows)


def test_rmssd_exact_on_clean_synthetic_window():
    start = pd.Timestamp("2105-06-10 00:00:00")
    # Alternating 1000 and 1040 ms -> every successive difference is +/-40 ms -> RMSSD = 40.0
    rrs = [1000.0 if i % 2 == 0 else 1040.0 for i in range(120)]
    beats = _make_synthetic_beats(start, rrs)
    res = compute_windowed_hrv(
        beats, start, start + timedelta(minutes=5), QUALITY_RULES["standard"], window_minutes=5
    )
    assert res["n_valid_windows"] == 1
    assert np.isclose(res["rmssd_median"], 40.0, atol=1e-6)
    assert np.isclose(res["hr_median"], 60.0, atol=2.5)


def test_rmssd_never_bridges_gap_or_window_boundary():
    start = pd.Timestamp("2105-06-10 00:00:00")
    # Two clean blocks separated by a 30-second gap where RR field falsely reports 1000 ms
    rrs_a = [1000.0 if i % 2 == 0 else 1020.0 for i in range(60)]
    rrs_b = [1000.0 if i % 2 == 0 else 1020.0 for i in range(60)]
    # Inject a huge fake RR jump right across the gap boundary
    rrs_b[0] = 1000.0
    beats = _make_synthetic_beats(start, rrs_a + rrs_b, gap_after_idx=59, gap_ms=30000.0)
    res = compute_windowed_hrv(
        beats, start, start + timedelta(minutes=5), QUALITY_RULES["standard"], window_minutes=5
    )
    assert res["n_valid_windows"] == 1
    # Must remain exact 20.0 ms (not inflated by the gap jump)
    assert np.isclose(res["rmssd_median"], 20.0, atol=1e-6)
    # Cross-window check: two separate 5-minute windows with different baseline RR (800 vs 1200)
    rrs_w1 = [800.0 if i % 2 == 0 else 810.0 for i in range(180)]
    rrs_w2 = [1200.0 if i % 2 == 0 else 1210.0 for i in range(180)]
    # Build continuously across 10 minutes
    beats_10 = _make_synthetic_beats(start, rrs_w1 + rrs_w2)
    res_10 = compute_windowed_hrv(
        beats_10, start, start + timedelta(minutes=10), QUALITY_RULES["standard"], window_minutes=5
    )
    assert res_10["n_valid_windows"] == 2
    assert np.isclose(res_10["rmssd_median"], 10.0, atol=1e-6)
