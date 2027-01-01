"""Unit tests for verified Tier 1 forecasting, Honest Journal, and episode retrieval upgrades."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from autonomic.journal import (
    compute_journal_associations,
    find_similar_episodes,
    generate_demo_journal_bundle,
)
from autonomic.pilot import (
    blend_quantile_forecasts,
    forecast_recovery_evening,
)


class _RecordingForecaster:
    """Deterministic stub recording calls and past_covariates without loading weights."""

    def __init__(self, p10: float = 42.0, p50: float = 65.0, p90: float = 68.0) -> None:
        self.p10 = p10
        self.p50 = p50
        self.p90 = p90
        self.calls: list[dict[str, object]] = []

    def forecast(self, context, prediction_length: int = 1, past_covariates=None, **kwargs):  # noqa: ANN001, ANN003
        ctx_arr = np.asarray(context, dtype=float)
        batch = 1 if ctx_arr.ndim == 1 else ctx_arr.shape[0]
        self.calls.append(
            {
                "context": ctx_arr.copy(),
                "prediction_length": prediction_length,
                "past_covariates": None if past_covariates is None else np.asarray(past_covariates, dtype=float).copy(),
            }
        )
        q = np.tile(np.array([self.p10, self.p50, self.p90], dtype=float), (batch, 1, prediction_length, 1))
        return SimpleNamespace(quantile_levels=[0.1, 0.5, 0.9], quantiles=q)


class _StubChronosPipeline:
    def predict_quantiles(self, inputs, prediction_length: int = 1, quantile_levels=None):  # noqa: ANN001
        q = np.array([[[40.0, 50.0, 60.0]]], dtype=float)
        return q, np.array([[50.0]], dtype=float)


class _StubEncoder:
    def __init__(self) -> None:
        self.last_shifts = None
        self.last_window_len = None

    def extract_dense_views(self, context, shifts=(0,), **kwargs):  # noqa: ANN001, ANN003
        import torch

        self.last_shifts = tuple(shifts)
        arr = np.asarray(context, dtype=np.float32)
        self.last_window_len = int(arr.shape[-1])
        n = arr.shape[0]
        # Build deterministic (N, T=4, D=3) embeddings differentiated by channel levels.
        means = np.nanmean(arr, axis=2)  # (N, 2)
        seq = np.zeros((n, 4, 3), dtype=np.float32)
        for i in range(n):
            seq[i, :, 0] = means[i, 0]
            seq[i, :, 1] = means[i, 1]
            seq[i, :, 2] = np.linspace(0.1, 0.4, 4, dtype=np.float32)
        valid = torch.ones((n, 4), dtype=torch.bool)
        return {"combined": torch.tensor(seq)}, valid


def _make_daily_df(n_days: int = 20) -> pd.DataFrame:
    dates = pd.date_range("2026-10-01", periods=n_days, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "night_rmssd": np.full(n_days, 50.0),
            "resting_hr": np.full(n_days, 52.0),
            "workout_dur_min": np.linspace(20.0, 60.0, n_days),
            "sleep_start": ["23:00"] * n_days,
            "rec_source": ["polar_app"] * n_days,
        }
    )


def test_adaptive_shrinkage_preserves_width_and_reacts_to_gap() -> None:
    df = _make_daily_df(20)
    fc = _RecordingForecaster(p10=45.0, p50=70.0, p90=85.0)
    t_date = pd.Timestamp("2026-10-21")

    raw_rec = forecast_recovery_evening(
        df,
        target_date=t_date,
        target_metric="night_rmssd",
        forecaster=fc,
        apply_adaptive_shrinkage=False,
    )
    shrunk_fresh = forecast_recovery_evening(
        df,
        target_date=t_date,
        target_metric="night_rmssd",
        forecaster=fc,
        apply_adaptive_shrinkage=True,
    )
    assert raw_rec.p50 == pytest.approx(70.0)
    assert raw_rec.p10 is not None and raw_rec.p90 is not None
    assert shrunk_fresh.p10 is not None and shrunk_fresh.p90 is not None
    # Width preserved exactly (40.0 ms).
    assert (shrunk_fresh.p90 - shrunk_fresh.p10) == pytest.approx(raw_rec.p90 - raw_rec.p10, abs=1e-2)
    # Pulled toward med7=50.0: w = 20/30 -> 2/3*70 + 1/3*50 = 63.333.
    assert shrunk_fresh.p50 == pytest.approx(63.333, abs=1e-2)

    # Introduce 2 day trailing gap (age_last = 3 >= 2 -> extra 0.7 factor).
    df_gap = df.copy()
    df_gap.loc[df_gap.index[-2:], "night_rmssd"] = np.nan
    shrunk_gap = forecast_recovery_evening(
        df_gap,
        target_date=t_date,
        target_metric="night_rmssd",
        forecaster=fc,
        apply_adaptive_shrinkage=True,
    )
    assert shrunk_gap.age_last_reading_days == 3
    assert shrunk_gap.p50 < shrunk_fresh.p50


def test_source_switch_detection() -> None:
    df_stable = _make_daily_df(12)
    fc = _RecordingForecaster()
    rec_ok = forecast_recovery_evening(df_stable, pd.Timestamp("2026-10-13"), forecaster=fc)
    assert rec_ok.source_switch_detected is False
    assert "source_switch" not in rec_ok.missing_fields

    df_sw = df_stable.copy()
    df_sw.loc[df_sw.index[-1], "rec_source"] = "kubios_export"
    rec_sw = forecast_recovery_evening(df_sw, pd.Timestamp("2026-10-13"), forecaster=fc)
    assert rec_sw.source_switch_detected is True
    assert "source_switch" in rec_sw.missing_fields


def test_causal_past_covariates_scope_and_leakage_invariance() -> None:
    df = _make_daily_df(20)
    # Append future rows that must NEVER leak into target_date=2026-10-21.
    future = pd.DataFrame(
        {
            "date": pd.date_range("2026-10-21", periods=3, freq="D"),
            "night_rmssd": [999.0, 999.0, 999.0],
            "resting_hr": [150.0, 150.0, 150.0],
            "workout_dur_min": [500.0, 500.0, 500.0],
            "sleep_start": ["23:00"] * 3,
            "rec_source": ["other_device"] * 3,
        }
    )
    df_with_future = pd.concat([df, future], ignore_index=True)

    fc = _RecordingForecaster()
    r_clean = forecast_recovery_evening(
        df, pd.Timestamp("2026-10-21"), target_metric="night_rmssd", forecaster=fc
    )
    r_mut = forecast_recovery_evening(
        df_with_future, pd.Timestamp("2026-10-21"), target_metric="night_rmssd", forecaster=fc
    )
    assert r_clean.p50 == r_mut.p50
    assert r_clean.source_switch_detected is False
    assert r_mut.source_switch_detected is False
    # Covariates passed for HRV target (resting_hr + workout_dur_min = 2 channels).
    cov_hrv = fc.calls[0]["past_covariates"]
    assert cov_hrv is not None and cov_hrv.shape == (1, 2, 20)
    assert np.allclose(cov_hrv, fc.calls[1]["past_covariates"])

    # Smooth resting_hr stays strictly univariate.
    fc_hr = _RecordingForecaster(p10=49.0, p50=52.0, p90=55.0)
    forecast_recovery_evening(df, pd.Timestamp("2026-10-21"), target_metric="resting_hr", forecaster=fc_hr)
    assert fc_hr.calls[0]["past_covariates"] is None


def test_quantile_blend_helper_and_ensemble_mode() -> None:
    b10, b50, b90 = blend_quantile_forecasts((40.0, 60.0, 80.0), (50.0, 50.0, 70.0), ts_weight=0.70)
    assert b10 == pytest.approx(43.0)
    assert b50 == pytest.approx(57.0)
    assert b90 == pytest.approx(77.0)

    df = _make_daily_df(20)
    fc = _RecordingForecaster(p10=40.0, p50=60.0, p90=80.0)
    rec = forecast_recovery_evening(
        df,
        pd.Timestamp("2026-10-21"),
        target_metric="night_rmssd",
        forecaster=fc,
        chronos_pipeline=_StubChronosPipeline(),
        apply_adaptive_shrinkage=False,
    )
    assert rec.mode == "timestral_chronos_ensemble"
    assert rec.p10 == pytest.approx(40.0)
    assert rec.p50 == pytest.approx(57.0)
    assert rec.p90 == pytest.approx(74.0)


def test_journal_dual_channel_frozen_composite_and_joint_ols() -> None:
    rng = np.random.default_rng(7)
    n_days = 100
    dates = pd.date_range("2026-08-01", periods=n_days, freq="D")
    rmssd = 56.0 + rng.normal(0.0, 1.8, size=n_days)
    rhr = 52.0 + rng.normal(0.0, 0.7, size=n_days)

    entries: list[dict[str, object]] = []

    # Tag 'elev_hr': raises RHR sharply (+4.5 bpm) while keeping HRV unchanged.
    for i in (12, 20, 28, 36, 44, 52):
        rhr[i] += 4.5
        entries.append({"date": str(dates[i].date()), "tag": "elev_hr", "value": 1})

    # Multi day 'illness' episode where Day 1 drops hard and stays depressed for 5 days.
    for start in (60, 80):
        rmssd[start : start + 5] -= np.array([12.0, 11.0, 10.0, 9.0, 8.0])
        rhr[start : start + 5] += np.array([4.0, 4.0, 3.8, 3.5, 3.0])
        for offset in range(5):
            entries.append({"date": str(dates[start + offset].date()), "tag": "illness", "value": 1})

    # Confounder test: 'alcohol' causes -8.0 ms; 'social' occurs mostly with alcohol + 2 clean nights.
    alc_days = [15, 23, 31, 39, 47, 55, 71, 75, 91, 95]
    for i in alc_days:
        rmssd[i] -= 8.0
        entries.append({"date": str(dates[i].date()), "tag": "alcohol", "value": 1})
        entries.append({"date": str(dates[i].date()), "tag": "social", "value": 1})
    for i in (17, 25, 33, 41):
        entries.append({"date": str(dates[i].date()), "tag": "social", "value": 1})

    df = pd.DataFrame({"date": dates, "night_rmssd": rmssd, "resting_hr": rhr})
    res = compute_journal_associations(df, entries, forecaster=None, min_samples=5, n_resamples=600, seed=42)
    by_tag = {r["tag"]: r for r in res["associations"]}

    # Dual channel RHR CI catches elevated HR missed by HRV alone.
    eh = by_tag["elev_hr"]
    assert eh["rhr_ci_lo"] > 0.0
    assert eh["verdict"] == "Likely elevated HR vs expected"

    # Frozen baseline prevents multi day EWMA adaptation washout.
    ill = by_tag["illness"]
    assert ill["n_episodes"] == 2
    assert ill["day1_rmssd_surprise"] < ill["rmssd_surprise_mean"]
    assert ill["frozen_rmssd_surprise"] < ill["rmssd_surprise_mean"]
    assert ill["composite_strain"] > 0.0
    assert ill["composite_ci_lo"] > 0.0

    # Joint OLS removes alcohol confounding from social.
    soc = by_tag["social"]
    assert soc["ols_rmssd_effect"] is not None
    assert abs(soc["ols_rmssd_effect"]) < abs(soc["rmssd_surprise_mean"])
    assert soc["ols_ci_lo"] <= 0.0 <= soc["ols_ci_hi"]


def test_find_similar_episodes_defaults_and_encoder_upgrade() -> None:
    sig = inspect.signature(find_similar_episodes)
    assert sig.parameters["window_len"].default == 28

    df, entries = generate_demo_journal_bundle(n_days=90, seed=42)
    target_date = str(df["date"].iloc[74].date())

    res_fb = find_similar_episodes(df, entries, target_date=target_date, encoder=None)
    assert res_fb["engine"] == "z_score_vector_cosine_6d"
    assert "Exploratory historical context only" in res_fb["disclaimer"]
    assert len(res_fb["matches"]) >= 1

    enc = _StubEncoder()
    res_enc = find_similar_episodes(df, entries, target_date=target_date, encoder=enc)
    assert res_enc["engine"] == "timestral_ops_win28_4stat"
    assert enc.last_shifts == (0, 8, 16)
    assert enc.last_window_len == 28
    assert "Exploratory historical context only" in res_enc["disclaimer"]
