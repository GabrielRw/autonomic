"""Tests for Long Term Aerobic Adaptation & Zone 2 scientific benchmark hygiene and calibration."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "scripts" / "14_benchmark_long_term_adaptation.py"
REPORT_JSON = ROOT / "reports" / "long_term_adaptation_benchmark.json"
FITNESS_AGE_SCRIPT = ROOT / "scripts" / "16_benchmark_fitness_age_negative_result.py"
FITNESS_AGE_JSON = ROOT / "reports" / "fitness_age_benchmark.json"


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("bench_long_term", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_strict_holdout_isolation_in_script_source() -> None:
    src = SCRIPT_PATH.read_text(encoding="utf-8")
    assert ".iloc[:845]" in src
    # Ensure holdout slice is never indexed in executable code
    code_lines = [
        ln for ln in src.splitlines() if not ln.strip().startswith("#") and "holdout" not in ln.lower()
    ]
    joined = "\n".join(code_lines)
    assert "845:1057" not in joined
    assert "[845:" not in joined


def test_null_fpr_first_differenced_blocks_calibrated() -> None:
    mod = _load_benchmark_module()
    res = mod.run_null_fpr_calibration(n_days=336, n_trials=250, seed=42)
    assert res["fpr_naive_sliding_daily_pct"] > 45.0
    assert res["fpr_28d_block_first_differenced_pct"] <= 11.0


def test_saved_benchmark_report_schema_and_honest_bounds() -> None:
    assert REPORT_JSON.exists()
    data = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    assert data["null_fpr_calibration"]["fpr_28d_block_first_differenced_pct"] < 10.0
    assert data["null_fpr_calibration"]["fpr_naive_sliding_daily_pct"] > 60.0

    pol = data["polar_dev_val"]
    assert pol["high_vs_low_zone2_rhr"]["delta_bpm"] < 0.0
    assert pol["high_vs_low_zone2_night_rmssd"]["delta_ms"] > 0.0
    assert "total_cardio_all_zones_vs_night_rmssd_raw_block" in pol["correlations"]

    mm = pol["multi_month_forecast_negative_result"]
    h3_hrv = mm["night_rmssd_ms"]["horizons"]["3_months"]
    assert h3_hrv["linear_slope_extrapolation_mae"] > h3_hrv["flat_current_baseline_mae"]

    asym = pol["heavy_training_rested_asymptote"]
    assert asym["rhr_bpm"]["timestral_5m_day5_asymptote_mae"] < asym["rhr_bpm"]["raw_fatigued_mornings_mae"]
    assert asym["rhr_bpm"]["timestral_5m_day5_asymptote_mae"] < asym["rhr_bpm"]["lone_single_rest_morning_mae"]
    assert (
        asym["night_rmssd_ms"]["timestral_5m_day5_asymptote_mae"]
        < asym["night_rmssd_ms"]["raw_fatigued_mornings_mae"]
    )


def test_fitness_age_negative_result_report_and_holdout_hygiene() -> None:
    src = FITNESS_AGE_SCRIPT.read_text(encoding="utf-8")
    assert ".iloc[:845]" in src
    code_lines = [
        ln for ln in src.splitlines() if not ln.strip().startswith("#") and "holdout" not in ln.lower()
    ]
    joined = "\n".join(code_lines)
    assert "845:1057" not in joined

    assert FITNESS_AGE_JSON.exists()
    data = json.loads(FITNESS_AGE_JSON.read_text(encoding="utf-8"))
    vo2 = data["lifesnaps_cross_sectional"]["vo2max_5fold_cv"]
    assert vo2["hunt_tabular_rhr_bmi_act_sex"]["mae_ml_kg_min"] < vo2["timestral_5m_embeddings_only"]["mae_ml_kg_min"]
    assert vo2["hunt_tabular_rhr_bmi_act_sex"]["r2"] > 0.7
    assert vo2["timestral_5m_embeddings_only"]["r2"] <= 0.05

    jit = data["hunt_input_cleanup"]["polar_dev_val_week_to_week_fitness_age_jitter_years"]
    assert jit["rested_28d_rhr_input"] < jit["raw_7d_rhr_input"]

