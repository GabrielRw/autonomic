"""Reproducible 3 way backtest: Original NOOP vs NOOP Fork (no ML) vs Full Autonomic (Timestral-5M).

Compares:
1. Original NOOP (`ryanbr/noop` main): raw EffectRanker (`lags={0,1,2}`), no auto Effort tiers,
   no co occurrence check, no source switch guard.
2. NOOP Fork (`GabrielRw/noop` 7970839e, zero ML weights): causal EWMA7 surprise (`lags={1,2}`),
   neutral "No clear pattern" gate, coOccurringBehaviors, deriveEffortTiers, sourceSwitch guard.
3. Full Autonomic (`GabrielRw/autonomic`): Timestral-5M causal surprise, calibrated 80% intervals,
   and joint OLS confounding adjustment.

Strict hygiene:
- Track A holdout `data/raw/polar.csv` `iloc[845:1057]` is NEVER touched for live tuning or tests;
  verified holdout aggregates are read read-only from `reports/holdout_results.json`.
- Saves only aggregate metrics to `reports/noop_vs_autonomic_benchmark.json`.
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from autonomic.adapters import parse_whoop_cycles_csv
from autonomic.journal import _causal_expected_series
from autonomic.metrics import winkler_interval_score

ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = ROOT / "reports" / "noop_vs_autonomic_benchmark.json"


def _shift_day_map(series: dict[str, float], lag: int) -> dict[str, float]:
    if lag == 0:
        return dict(series)
    out: dict[str, float] = {}
    for d, v in series.items():
        y, mo, da = map(int, d.split("-"))
        out[(date(y, mo, da) - timedelta(days=lag)).isoformat()] = v
    return out


def _causal_ewma_residuals(series: dict[str, float], span: int = 7, min_prior: int = 3) -> dict[str, float]:
    alpha = 2.0 / (span + 1.0)
    ewma: float | None = None
    count = 0
    out: dict[str, float] = {}
    for d in sorted(series):
        v = series[d]
        if not math.isfinite(v):
            continue
        if ewma is not None and count >= min_prior:
            out[d] = v - ewma
        ewma = v if ewma is None else alpha * v + (1.0 - alpha) * ewma
        count += 1
    return out


def _welch_student_p(m1: float, v1: float, n1: int, m2: float, v2: float, n2: int) -> float:
    """Two-sided Welch-Satterthwaite Student-t p-value via Wallace/Bailey t->z transform."""
    if n1 < 2 or n2 < 2:
        return 1.0
    s1 = v1 / n1
    s2 = v2 / n2
    se2 = s1 + s2
    if se2 <= 0:
        return 1.0 if m1 == m2 else 0.0
    t_abs = abs(m1 - m2) / math.sqrt(se2)
    denom = (s1 * s1) / (n1 - 1) + (s2 * s2) / (n2 - 1)
    df = (se2 * se2) / denom if denom > 0 else float(n1 + n2 - 2)
    if df <= 0:
        return 1.0
    z = (1.0 - 1.0 / (4.0 * df)) * math.sqrt(df * math.log(1.0 + (t_abs * t_abs) / df))
    return math.erfc(z / math.sqrt(2.0))


def _effect_welch(
    yes_days: set[str],
    no_days: set[str],
    outcome_by_day: dict[str, float],
    use_student_t: bool = False,
) -> dict[str, Any] | None:
    w = [v for d, v in outcome_by_day.items() if d in yes_days and math.isfinite(v)]
    wo = [v for d, v in outcome_by_day.items() if d in no_days and math.isfinite(v)]
    n1, n2 = len(w), len(wo)
    if n1 < 5 or n2 < 5:
        return None
    m1 = sum(w) / n1
    m2 = sum(wo) / n2
    delta = m1 - m2
    v1 = sum((x - m1) ** 2 for x in w) / (n1 - 1) if n1 > 1 else 0.0
    v2 = sum((x - m2) ** 2 for x in wo) / (n2 - 1) if n2 > 1 else 0.0
    pooled_var = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
    sp = math.sqrt(pooled_var) if pooled_var > 0 else 0.0
    cohens_d = (delta / sp) if sp > 0 else 0.0
    if use_student_t:
        p = _welch_student_p(m1, v1, n1, m2, v2, n2)
    else:
        se2 = v1 / n1 + v2 / n2
        if se2 <= 0:
            p = 1.0 if m1 == m2 else 0.0
        else:
            t = delta / math.sqrt(se2)
            p = math.erfc(abs(t) / math.sqrt(2.0))
    return {
        "mean_with": m1,
        "mean_without": m2,
        "delta": delta,
        "n_with": n1,
        "n_without": n2,
        "cohens_d": cohens_d,
        "p_approx": p,
        "significant": bool(p < 0.05 and min(n1, n2) >= 5),
    }


def _best_lag(
    yes_days: set[str],
    no_days: set[str],
    outcome_by_day: dict[str, float],
    lags: tuple[int, ...],
    use_student_t: bool = False,
) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for lag in lags:
        eff = _effect_welch(yes_days, no_days, _shift_day_map(outcome_by_day, lag), use_student_t=use_student_t)
        if eff is None:
            continue
        if best is None or abs(eff["cohens_d"]) > abs(best["cohens_d"]):
            best = {**eff, "lag": lag}
    return best


def _co_occurring(
    behaviors: dict[str, set[str]],
    min_days: int = 3,
    min_frac: float = 0.60,
) -> dict[str, list[dict[str, Any]]]:
    names = sorted(behaviors)
    out: dict[str, list[dict[str, Any]]] = {}
    for name in names:
        days = behaviors[name]
        if len(days) < min_days:
            continue
        partners: list[dict[str, Any]] = []
        for other in names:
            if other == name:
                continue
            ov = len(days & behaviors[other])
            frac = ov / len(days)
            if frac >= min_frac:
                partners.append({"tag": other, "overlap_fraction": round(frac, 3), "overlap_days": ov})
        if partners:
            out[name] = partners
    return out


def _ols_adjusted_effect(
    df: pd.DataFrame,
    y_col: str,
    tag_cols: list[str],
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    sub = df[[y_col, *tag_cols]].dropna(subset=[y_col]).copy()
    y = sub[y_col].to_numpy(dtype=float)
    X_raw = sub[tag_cols].fillna(0.0).to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(y)), X_raw])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, len(tag_cols)), dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, len(y), size=len(y))
        bb, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
        boots[b] = bb[1:]
    out: dict[str, dict[str, Any]] = {}
    for i, tag in enumerate(tag_cols):
        lo, hi = np.percentile(boots[:, i], [2.5, 97.5])
        out[tag] = {
            "coef": round(float(beta[i + 1]), 3),
            "ci95": [round(float(lo), 3), round(float(hi), 3)],
            "significant": bool(lo > 0 or hi < 0),
        }
    return out


def _load_timestral() -> Any | None:
    try:
        from timestral import TimestralForecaster
    except ImportError:
        return None
    cache_dir = ROOT / ".cache" / "hf"
    if cache_dir.exists():
        os.environ.setdefault("HF_HOME", str(cache_dir))
    snaps = sorted(cache_dir.glob("models--mistralai--Timestral-5M/snapshots/*")) if cache_dir.exists() else []
    model_path = str(snaps[-1]) if snaps else "mistralai/Timestral-5M"
    try:
        return TimestralForecaster.from_pretrained(model_path, device="cpu")
    except Exception:
        return None


def _forecast_eval(
    dates: list[str],
    values: np.ndarray,
    forecaster: Any | None,
    use_log: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    p10, p50, p90, engine = _causal_expected_series(values, forecaster, use_log=use_log, context_len=56)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    mask = np.isfinite(values) & np.isfinite(p50) & np.isfinite(p10) & np.isfinite(p90)
    # Require >= 14 prior index slots so EWMA7 and Timestral share the exact same scored days.
    idx_mask = np.arange(len(values)) >= 14
    m = mask & idx_mask
    y = values[m]
    med = p50[m]
    lo, hi = p10[m], p90[m]
    mae = float(np.mean(np.abs(y - med)))
    cov80 = float(np.mean((y >= lo) & (y <= hi)))
    wink80 = winkler_interval_score(y, lo, hi, alpha=0.2)
    bias = float(np.mean(med - y))
    resid_map = {d: float(v - e) for d, v, e in zip(dates, values, p50) if math.isfinite(v) and math.isfinite(e)}
    return {
        "engine": engine,
        "n_scored": int(np.sum(m)),
        "mae": round(mae, 3),
        "bias": round(bias, 3),
        "cov80": round(cov80, 3),
        "winkler80": round(wink80, 3),
        "total_latency_ms": round(elapsed_ms, 1),
        "residuals_by_day": resid_map,
    }


def _monte_carlo_null_rates(
    raw_map: dict[str, float],
    ewma_res_map: dict[str, float],
    ts_res_map: dict[str, float] | None,
    n_trials: int = 500,
    p_tag: float = 0.20,
    window_days: int = 40,
    seed: int = 2027,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    all_days = sorted(raw_map)
    tail = all_days[-window_days:] if len(all_days) >= window_days else all_days

    stats: dict[str, dict[str, int]] = {
        "original_noop_raw": {"eval": 0, "sig_fp": 0, "loud_misleading": 0, "same_day": 0},
        "noop_fork_ewma7": {"eval": 0, "sig_fp": 0, "loud_misleading": 0, "same_day": 0},
    }
    if ts_res_map is not None:
        stats["autonomic_timestral_5m"] = {"eval": 0, "sig_fp": 0, "loud_misleading": 0, "same_day": 0}

    for _ in range(n_trials):
        flags = rng.random(len(tail)) < p_tag
        yes = {d for d, f in zip(tail, flags) if f}
        no = {d for d, f in zip(tail, flags) if not f}

        r_orig = _best_lag(yes, no, raw_map, lags=(0, 1, 2))
        if r_orig is not None:
            s = stats["original_noop_raw"]
            s["eval"] += 1
            if r_orig["significant"]:
                s["sig_fp"] += 1
            # Original NOOP shows loud delta + magnitude word + lag even when NOT significant.
            if r_orig["significant"] or abs(r_orig["cohens_d"]) >= 0.5 or r_orig["lag"] == 0:
                s["loud_misleading"] += 1
            if r_orig["lag"] == 0:
                s["same_day"] += 1

        r_fork = _best_lag(yes, no, ewma_res_map, lags=(0, 1, 2), use_student_t=True)
        if r_fork is not None:
            s = stats["noop_fork_ewma7"]
            s["eval"] += 1
            p_lag_adj = min(1.0, r_fork["p_approx"] * 3.0)
            if p_lag_adj < 0.05:
                s["sig_fp"] += 1
                s["loud_misleading"] += 1  # Fork ONLY shows loud cards when BH/Bonferroni significant.
            if p_lag_adj < 0.05 and r_fork["lag"] == 0:
                s["same_day"] += 1

        if ts_res_map is not None:
            r_ts = _best_lag(yes, no, ts_res_map, lags=(0, 1, 2), use_student_t=True)
            if r_ts is not None:
                s = stats["autonomic_timestral_5m"]
                s["eval"] += 1
                p_ts_adj = min(1.0, r_ts["p_approx"] * 3.0)
                if p_ts_adj < 0.05:
                    s["sig_fp"] += 1
                    s["loud_misleading"] += 1
                if p_ts_adj < 0.05 and r_ts["lag"] == 0:
                    s["same_day"] += 1

    out: dict[str, Any] = {"n_trials": n_trials, "window_days": len(tail), "p_tag": p_tag}
    for k, s in stats.items():
        denom = max(s["eval"], 1)
        out[k] = {
            "evaluated_trials": s["eval"],
            "significant_fp_rate": round(s["sig_fp"] / denom, 4),
            "loud_misleading_card_rate": round(s["loud_misleading"] / denom, 4),
            "same_day_reverse_timing_rate": round(s["same_day"] / denom, 4),
        }
    return out


def _whoop_series(path: Path) -> pd.DataFrame:
    text = path.read_text(encoding="utf-8")
    df = parse_whoop_cycles_csv(text)
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    # Attach Recovery score % verbatim from the WHOOP CSV keyed by wake date.
    import csv as _csv
    import io as _io

    rec_by_day: dict[str, float] = {}
    for row in _csv.DictReader(_io.StringIO(text)):
        wake = (row.get("Wake onset") or row.get("Cycle end time") or "").strip()[:10]
        raw_rec = (row.get("Recovery score %") or "").strip()
        if not wake or not raw_rec:
            continue
        try:
            rec_by_day[wake] = float(raw_rec)
        except ValueError:
            continue
    df["recovery_score"] = [rec_by_day.get(str(d)[:10], np.nan) for d in df["date"]]
    return df


def main() -> None:
    forecaster = _load_timestral()
    print("Timestral-5M loaded:", forecaster is not None)

    # --- Load real WHOOP 4.0 & 5.0 ---
    w4 = _whoop_series(ROOT / "data/raw/whoop/user-69-7e79/physiological_cycles.csv")
    w5 = _whoop_series(ROOT / "data/raw/whoop/user-0002-1aad/physiological_cycles.csv")
    w4_dates = [str(d)[:10] for d in w4["date"]]
    w5_dates = [str(d)[:10] for d in w5["date"]]

    # --- Benchmark 4: With vs Without Timestral-5M on real WHOOP 4.0 & 5.0 ---
    w4_hrv = w4["night_rmssd"].to_numpy(dtype=float)
    w4_rhr = w4["resting_hr"].to_numpy(dtype=float)
    w4_rec = w4["recovery_score"].to_numpy(dtype=float)
    w5_hrv = w5["night_rmssd"].to_numpy(dtype=float)

    fc_w4_ewma_hrv = _forecast_eval(w4_dates, w4_hrv, None)
    fc_w4_ts_hrv = _forecast_eval(w4_dates, w4_hrv, forecaster)
    fc_w4_ewma_rhr = _forecast_eval(w4_dates, w4_rhr, None)
    fc_w4_ts_rhr = _forecast_eval(w4_dates, w4_rhr, forecaster)
    fc_w4_ewma_rec = _forecast_eval(w4_dates, w4_rec, None)
    fc_w4_ts_rec = _forecast_eval(w4_dates, w4_rec, forecaster)
    fc_w5_ewma_hrv = _forecast_eval(w5_dates, w5_hrv, None)
    fc_w5_ts_hrv = _forecast_eval(w5_dates, w5_hrv, forecaster)

    # --- Benchmark 1: Monte Carlo Null False Positive & Misleading Card Rates ---
    w4_rec_map = {d: float(v) for d, v in zip(w4_dates, w4_rec) if math.isfinite(v)}
    w4_hrv_map = {d: float(v) for d, v in zip(w4_dates, w4_hrv) if math.isfinite(v)}
    w4_rec_ewma_res = _causal_ewma_residuals(w4_rec_map)
    w4_hrv_ewma_res = _causal_ewma_residuals(w4_hrv_map)

    mc_w4_charge = _monte_carlo_null_rates(w4_rec_map, w4_rec_ewma_res, fc_w4_ts_rec["residuals_by_day"])
    mc_w4_hrv = _monte_carlo_null_rates(w4_hrv_map, w4_hrv_ewma_res, fc_w4_ts_hrv["residuals_by_day"])

    # --- Load 1000-days-of-hrv Dev+Val ONLY (NEVER touch holdout iloc[845:1057]) ---
    polar_dev = pd.read_csv(ROOT / "data/raw/polar.csv").iloc[:845].copy().reset_index(drop=True)
    p_dates = [str(d)[:10] for d in polar_dev["date"]]
    p_rmssd = polar_dev["rmssd"].to_numpy(dtype=float)
    p_rmssd_map = {d: float(v) for d, v in zip(p_dates, p_rmssd) if math.isfinite(v)}
    p_ewma_res = _causal_ewma_residuals(p_rmssd_map)
    fc_p_ts = _forecast_eval(p_dates, p_rmssd, forecaster)
    mc_polar_rmssd = _monte_carlo_null_rates(p_rmssd_map, p_ewma_res, fc_p_ts["residuals_by_day"])

    # --- Benchmark 2A: Real Human Signal Recovery & Confounding (polar Dev+Val) ---
    tag_defs = {
        "alcohol": lambda s: "alcohol" in s or "drink" in s,
        "poor_sleep": lambda s: "sleep" in s or "unrested" in s or "tired" in s,
        "social": lambda s: "social" in s or "guest" in s,
        "sick": lambda s: "sick" in s or "ill" in s,
    }
    behaviors: dict[str, set[str]] = {k: set() for k in tag_defs}
    for _, row in polar_dev.iterrows():
        cat = str(row.get("log_category") or "").lower()
        spec = str(row.get("log_specific") or "").lower()
        combined = f"{cat} {spec}"
        d_str = str(row["date"])[:10]
        for k, fn in tag_defs.items():
            if fn(combined):
                behaviors[k].add(d_str)
    all_p_days = set(p_rmssd_map)
    polar_signals: dict[str, Any] = {}
    for tag, yes in behaviors.items():
        no = all_p_days - yes
        polar_signals[tag] = {
            "n_tag_days": len(yes),
            "original_noop_raw_lag0": _effect_welch(yes, no, p_rmssd_map),
            "noop_fork_ewma_lag0": _effect_welch(yes, no, p_ewma_res),
            "autonomic_ts_lag0": _effect_welch(yes, no, fc_p_ts["residuals_by_day"]),
        }
    co_occ = _co_occurring(behaviors, min_days=3, min_frac=0.30)
    ols_df = pd.DataFrame({
        "date": p_dates,
        "resid_ewma": [p_ewma_res.get(d, np.nan) for d in p_dates],
        "resid_ts": [fc_p_ts["residuals_by_day"].get(d, np.nan) for d in p_dates],
        "alcohol": [1.0 if d in behaviors["alcohol"] else 0.0 for d in p_dates],
        "poor_sleep": [1.0 if d in behaviors["poor_sleep"] else 0.0 for d in p_dates],
        "social": [1.0 if d in behaviors["social"] else 0.0 for d in p_dates],
    })
    ols_ewma = _ols_adjusted_effect(ols_df, "resid_ewma", ["social", "alcohol", "poor_sleep"])
    ols_ts = _ols_adjusted_effect(ols_df, "resid_ts", ["social", "alcohol", "poor_sleep"])

    # Device source switch spikes in polar Dev+Val (rec_source transitions)
    valid_src = polar_dev[["date", "rec_source", "rmssd"]].dropna(subset=["rec_source", "rmssd"]).reset_index(drop=True)
    switch_errors: list[float] = []
    normal_errors: list[float] = []
    for i in range(1, len(valid_src)):
        d_cur = str(valid_src.loc[i, "date"])[:10]
        if d_cur not in p_ewma_res:
            continue
        err = abs(p_ewma_res[d_cur])
        if valid_src.loc[i, "rec_source"] != valid_src.loc[i - 1, "rec_source"]:
            switch_errors.append(err)
        else:
            normal_errors.append(err)

    # --- Benchmark 2B: LifeSnaps prior-day steps vs resting_hr (raw vs EWMA7 causal surprise) ---
    ls = pd.read_csv(ROOT / "data/raw/lifesnaps/daily_fitbit_sema_df_unprocessed.csv")
    ls["date"] = pd.to_datetime(ls["date"]).dt.strftime("%Y-%m-%d")
    ls_raw_diffs: list[float] = []
    ls_res_diffs: list[float] = []
    for _, g in ls.groupby("id"):
        g = g.sort_values("date").drop_duplicates(subset=["date"], keep="last")
        rhr_map = {str(d): float(v) for d, v in zip(g["date"], g["resting_hr"]) if pd.notna(v)}
        steps_map = {str(d): float(v) for d, v in zip(g["date"], g["steps"]) if pd.notna(v)}
        if len(rhr_map) < 20 or len(steps_map) < 20:
            continue
        med_steps = float(np.median(list(steps_map.values())))
        hi_steps = {d for d, v in steps_map.items() if v > med_steps}
        lo_steps = {d for d, v in steps_map.items() if v <= med_steps}
        res_map = _causal_ewma_residuals(rhr_map)
        er = _effect_welch(hi_steps, lo_steps, _shift_day_map(rhr_map, 1))
        es = _effect_welch(hi_steps, lo_steps, _shift_day_map(res_map, 1))
        if er is not None and es is not None:
            ls_raw_diffs.append(er["delta"])
            ls_res_diffs.append(es["delta"])

    # --- Benchmark 3: Zero Manual Journal Coverage on Real WHOOP 4.0 & 5.0 ---
    def effort_coverage(df: pd.DataFrame, dates: list[str]) -> dict[str, Any]:
        effort = {d: float(v) for d, v in zip(dates, df["daily_strain"].to_numpy(dtype=float)) if math.isfinite(v)}
        high_y = {d for d, v in effort.items() if v >= 67.0}
        high_n = {d for d, v in effort.items() if v < 67.0}
        rest_y = {d for d, v in effort.items() if v < 48.0}
        rest_n = {d for d, v in effort.items() if v >= 48.0}
        cards_fork = 0
        details: dict[str, Any] = {}
        for col, label in [("recovery_score", "Charge"), ("night_rmssd", "HRV"), ("resting_hr", "RHR")]:
            raw_m = {d: float(v) for d, v in zip(dates, df[col].to_numpy(dtype=float)) if math.isfinite(v)}
            res_m = _causal_ewma_residuals(raw_m)
            for tier, yset, nset in [("High effort day", high_y, high_n), ("Rest day", rest_y, rest_n)]:
                r = _best_lag(yset, nset, res_m, lags=(1, 2))
                if r is not None and r["significant"]:
                    cards_fork += 1
                details[f"{label}:{tier}"] = r
        return {
            "n_days": len(effort),
            "n_high_effort_days": len(high_y),
            "n_rest_days": len(rest_y),
            "original_noop_journal_cards": 0,
            "noop_fork_significant_effort_cards": cards_fork,
            "details": details,
        }

    # --- Read verified holdout & Track C aggregates (read-only) ---
    holdout_data = json.loads((ROOT / "reports/holdout_results.json").read_text())
    track_c_data = json.loads((ROOT / "reports/track_c_lifesnaps_results.json").read_text())

    def pick_models(rows: list[dict[str, Any]], names: set[str]) -> list[dict[str, Any]]:
        return [r for r in rows if r.get("model") in names]

    summary = {
        "benchmark_date": "2027-01-01",
        "timestral_loaded": forecaster is not None,
        "holdout_touched": False,
        "benchmark_1_monte_carlo_null_false_positives": {
            "whoop4_charge_user_69_7e79": mc_w4_charge,
            "whoop4_hrv_user_69_7e79": mc_w4_hrv,
            "polar_dev_val_rmssd": mc_polar_rmssd,
        },
        "benchmark_2_real_signal_and_confounding": {
            "polar_dev_val_signals_same_morning": polar_signals,
            "polar_dev_val_co_occurring_tags_min30pct": co_occ,
            "polar_dev_val_ols_ewma7": ols_ewma,
            "polar_dev_val_ols_timestral_5m": ols_ts,
            "polar_dev_val_source_switch_errors_ms": {
                "n_switches": len(switch_errors),
                "mean_abs_err_switch": round(float(np.mean(switch_errors)), 2) if switch_errors else None,
                "mean_abs_err_normal": round(float(np.mean(normal_errors)), 2) if normal_errors else None,
                "spike_ratio": (
                    round(float(np.mean(switch_errors) / np.mean(normal_errors)), 2)
                    if switch_errors and normal_errors
                    else None
                ),
            },
            "lifesnaps_high_steps_vs_next_morning_rhr": {
                "n_participants": len(ls_raw_diffs),
                "mean_raw_delta_bpm": round(float(np.mean(ls_raw_diffs)), 3),
                "mean_ewma7_causal_surprise_delta_bpm": round(float(np.mean(ls_res_diffs)), 3),
                "pct_participants_positive_raw": round(float(np.mean(np.array(ls_raw_diffs) > 0)), 3),
                "pct_participants_positive_causal": round(float(np.mean(np.array(ls_res_diffs) > 0)), 3),
            },
        },
        "benchmark_3_zero_manual_journal_coverage": {
            "whoop4_user_69_7e79": effort_coverage(w4, w4_dates),
            "whoop5_user_0002_1aad": effort_coverage(w5, w5_dates),
        },
        "benchmark_4_ewma7_vs_timestral_5m": {
            "whoop4_user_69_7e79_hrv": {
                "ewma7": {k: v for k, v in fc_w4_ewma_hrv.items() if k != "residuals_by_day"},
                "timestral_5m": {k: v for k, v in fc_w4_ts_hrv.items() if k != "residuals_by_day"},
            },
            "whoop4_user_69_7e79_rhr": {
                "ewma7": {k: v for k, v in fc_w4_ewma_rhr.items() if k != "residuals_by_day"},
                "timestral_5m": {k: v for k, v in fc_w4_ts_rhr.items() if k != "residuals_by_day"},
            },
            "whoop4_user_69_7e79_recovery": {
                "ewma7": {k: v for k, v in fc_w4_ewma_rec.items() if k != "residuals_by_day"},
                "timestral_5m": {k: v for k, v in fc_w4_ts_rec.items() if k != "residuals_by_day"},
            },
            "whoop5_user_0002_1aad_hrv": {
                "ewma7": {k: v for k, v in fc_w5_ewma_hrv.items() if k != "residuals_by_day"},
                "timestral_5m": {k: v for k, v in fc_w5_ts_hrv.items() if k != "residuals_by_day"},
            },
            "verified_track_a_holdout": {
                t: pick_models(
                    rows,
                    {
                        "baseline_ewma7",
                        "baseline_med7",
                        "timestral_5m_ctx56_nan",
                        "timestral_5m_ctx28_nan",
                        "timestral_5m_ctx112_log",
                    },
                )
                for t, rows in holdout_data["results"].items()
            },
            "verified_track_c_lifesnaps": {
                t: pick_models(
                    rows,
                    {
                        "baseline_ewma7",
                        "baseline_med7",
                        "baseline_last",
                        "timestral_5m_ctx56_nan",
                        "timestral_5m_ctx112_nan",
                    },
                )
                for t, rows in track_c_data["results"].items()
                if t in ("rmssd", "resting_hr")
            },
        },
    }

    REPORT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")
    b2 = summary["benchmark_2_real_signal_and_confounding"]
    print(json.dumps({
        "benchmark_1": summary["benchmark_1_monte_carlo_null_false_positives"],
        "benchmark_2_source_switch": b2["polar_dev_val_source_switch_errors_ms"],
        "benchmark_2_ols_ewma": b2["polar_dev_val_ols_ewma7"],
        "benchmark_2_ols_ts": b2["polar_dev_val_ols_timestral_5m"],
        "benchmark_2_lifesnaps": b2["lifesnaps_high_steps_vs_next_morning_rhr"],
        "benchmark_3_cards": {
            k: v["noop_fork_significant_effort_cards"]
            for k, v in summary["benchmark_3_zero_manual_journal_coverage"].items()
        },
        "benchmark_4_whoop4_hrv": summary["benchmark_4_ewma7_vs_timestral_5m"]["whoop4_user_69_7e79_hrv"],
        "benchmark_4_whoop5_hrv": summary["benchmark_4_ewma7_vs_timestral_5m"]["whoop5_user_0002_1aad_hrv"],
    }, indent=2))


if __name__ == "__main__":
    main()
