"""Unit tests for probabilistic scoring rules and paired participant bootstrap helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autonomic.metrics import (
    crps_from_quantiles,
    participant_bootstrap_loss_diff,
    pinball_loss,
    winkler_interval_score,
)


def test_pinball_loss_exact_values() -> None:
    y = np.array([10.0, 10.0])
    # Under-prediction at q=0.9 penalized 9x more than over-prediction at q=0.9.
    under = pinball_loss(y, np.array([8.0, 8.0]), 0.9)
    over = pinball_loss(y, np.array([12.0, 12.0]), 0.9)
    assert under == pytest.approx(1.8)
    assert over == pytest.approx(0.2)
    # At q=0.5 pinball loss equals half of MAE.
    assert pinball_loss(np.array([5.0, 9.0]), np.array([7.0, 7.0]), 0.5) == pytest.approx(1.0)


def test_crps_from_quantiles_monotonicity_and_median_reduction() -> None:
    qs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    y = np.array([50.0, 60.0])
    perfect = np.tile(y[:, None], (1, len(qs)))
    noisy = perfect + np.linspace(-6.0, 6.0, len(qs))[None, :]
    biased = perfect + 10.0

    c_perf = crps_from_quantiles(y, perfect, qs)
    c_noisy = crps_from_quantiles(y, noisy, qs)
    c_bias = crps_from_quantiles(y, biased, qs)

    assert np.allclose(c_perf, 0.0)
    assert np.all(c_noisy > c_perf)
    assert np.all(c_bias > c_noisy)


def test_winkler_interval_score_penalizes_miscoverage() -> None:
    y = np.array([50.0])
    # Inside interval: score == width.
    assert winkler_interval_score(y, np.array([45.0]), np.array([55.0]), alpha=0.2) == pytest.approx(10.0)
    # Above hi by 2 units at alpha=0.2: width (10) + (2/0.2)*2 (20) == 30.
    assert winkler_interval_score(y, np.array([38.0]), np.array([48.0]), alpha=0.2) == pytest.approx(30.0)
    # Below lo by 1 unit at alpha=0.2: width (10) + (2/0.2)*1 (10) == 20.
    assert winkler_interval_score(y, np.array([51.0]), np.array([61.0]), alpha=0.2) == pytest.approx(20.0)


def test_participant_bootstrap_loss_diff_sign_convention() -> None:
    df = pd.DataFrame(
        {
            "id": ["u1", "u1", "u2", "u2", "u3", "u3"],
            "cand": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
            "ref": [2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
        }
    )
    res = participant_bootstrap_loss_diff(df, "id", "cand", "ref", n_resamples=500, seed=7)
    assert res["diff"] == pytest.approx(-1.0)
    assert res["ci_lo"] == pytest.approx(-1.0)
    assert res["ci_hi"] == pytest.approx(-1.0)
    assert res["win_pct"] == pytest.approx(100.0)
    assert res["p_better"] == pytest.approx(1.0)
    assert res["n_participants"] == 3
