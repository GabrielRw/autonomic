"""Track A longitudinal forecasting benchmark on 1000-days-of-hrv.

Strictly respects split boundaries:
  - Development: iloc[0:634] (2023-01-01 to 2024-09-25)
  - Validation:  iloc[634:845] (2024-09-26 to 2025-04-24)
  - Holdout:     iloc[845:1057] (2025-04-25 to 2025-11-22) -- NEVER TOUCHED HERE.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vitalstral.data_polar import (
    DEV_END_IDX,
    HOLDOUT_START_IDX,
    TARGETS,
    VAL_END_IDX,
    VAL_START_IDX,
    audit_polar_dev,
    build_track_a_features,
    compute_baselines,
    eligible_val_mask,
    load_polar_dataframe,
)
from vitalstral.manifest import git_revision, save_json
from vitalstral.metrics import (
    interval_metrics,
    mae,
    moving_block_bootstrap_diff,
    per_month_mae,
    signed_bias,
)
from vitalstral.models_track_a import (
    compute_conformal_interval_delta,
    extract_quantile_indices,
    fit_predict_tabular,
)


def run_timestral_series_predictions(
    forecaster,
    q_idx: dict[float, int],
    target_series: np.ndarray,
    indices: np.ndarray,
    context_len: int,
    causal_ffill: bool = False,
    log_transform: bool = False,
    extra_variates: list[np.ndarray] | None = None,
    past_covariates_list: list[np.ndarray] | None = None,
    known_covariates_list: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Generate strictly causal 1-step-ahead (P10, P50, P90) predictions for each index.

    For origin index t, context uses ONLY indices [max(0, t-context_len) : t].
    `past_covariates_list` entries cover [lo:t]. `known_covariates_list` entries cover [lo:t+1].
    """
    n = len(indices)
    p10 = np.full(n, np.nan, dtype=float)
    p50 = np.full(n, np.nan, dtype=float)
    p90 = np.full(n, np.nan, dtype=float)

    work_y = np.log(target_series) if log_transform else target_series.astype(float)
    t0 = time.perf_counter()

    for out_i, t in enumerate(indices):
        lo = max(0, int(t) - context_len)
        ctx = work_y[lo:t].copy()
        if np.all(~np.isfinite(ctx)):
            continue
        if causal_ffill:
            s = pd.Series(ctx).ffill()
            first_valid = s.first_valid_index()
            if first_valid is None:
                continue
            ctx = s.iloc[first_valid:].to_numpy(dtype=float)

        t_len = len(ctx)
        past_cov = None
        if past_covariates_list is not None:
            past_arrs = [np.asarray(arr[lo:t], dtype=float)[-t_len:] for arr in past_covariates_list]
            past_cov = np.stack(past_arrs, axis=0)[None, :, :]  # (1, C_past, T)
        known_cov = None
        if known_covariates_list is not None:
            known_arrs = [np.asarray(arr[lo:t + 1], dtype=float)[-(t_len + 1):] for arr in known_covariates_list]
            known_cov = np.stack(known_arrs, axis=0)[None, :, :]  # (1, C_known, T+1)

        if extra_variates is not None:
            rows = [ctx]
            for ev in extra_variates:
                ev_slice = ev[lo:t].copy()
                if causal_ffill:
                    s_ev = pd.Series(ev_slice).ffill()
                    ev_slice = s_ev.to_numpy(dtype=float)
                rows.append(ev_slice)
            min_len = min(len(r) for r in rows)
            ctx_input = np.stack([r[-min_len:] for r in rows], axis=0)[None, :, :]  # (1, V, T)
            fc = forecaster.forecast(
                ctx_input,
                prediction_length=1,
                past_covariates=past_cov[..., -min_len:] if past_cov is not None else None,
                known_covariates=known_cov[..., -(min_len + 1):] if known_cov is not None else None,
            )
            q = np.asarray(fc.quantiles)
            if q.ndim == 4:
                q_row = q[0, 0, 0, :]
            elif q.ndim == 3:
                q_row = q[0, 0, :]
            else:
                raise RuntimeError(f"Unexpected multivariate quantile shape: {q.shape}")
        else:
            fc = forecaster.forecast(
                ctx,
                prediction_length=1,
                past_covariates=past_cov,
                known_covariates=known_cov,
            )
            q = np.asarray(fc.quantiles)
            q_row = q.reshape(-1, q.shape[-1])[0]

        v10 = float(q_row[q_idx[0.1]])
        v50 = float(q_row[q_idx[0.5]])
        v90 = float(q_row[q_idx[0.9]])
        if log_transform:
            v10, v50, v90 = float(np.exp(v10)), float(np.exp(v50)), float(np.exp(v90))
        p10[out_i] = v10
        p50[out_i] = v50
        p90[out_i] = v90

    elapsed = time.perf_counter() - t0
    return p10, p50, p90, elapsed


def evaluate_model_row(
    name: str,
    dates: pd.DatetimeIndex,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ref_pred: np.ndarray,
    lo: np.ndarray | None = None,
    hi: np.ndarray | None = None,
    latency_s: float | None = None,
    fallback_count: int = 0,
    extra: dict | None = None,
) -> dict:
    boot = moving_block_bootstrap_diff(y_true, y_pred, ref_pred, block_length=7, n_resamples=5000, seed=42)
    row: dict = {
        "model": name,
        "n": int(len(y_true)),
        "mae": round(mae(y_true, y_pred), 3),
        "bias": round(signed_bias(y_true, y_pred), 3),
        "diff_vs_med7": round(boot["diff"], 3),
        "ci_lo": round(boot["ci_lo"], 3),
        "ci_hi": round(boot["ci_hi"], 3),
        "p_better": round(boot["p_better"], 3),
        "fallback_rate": round(fallback_count / max(1, len(y_true)), 4),
        "latency_total_s": round(latency_s, 3) if latency_s is not None else None,
        "latency_per_call_ms": round(1000.0 * latency_s / max(1, len(y_true)), 2) if latency_s is not None else None,
        "monthly_mae": per_month_mae(dates, y_true, y_pred),
    }
    if lo is not None and hi is not None:
        iv = interval_metrics(y_true, lo, hi)
        row["iv_coverage"] = round(iv["coverage"], 3) if iv["coverage"] is not None else None
        row["iv_width"] = round(iv["mean_width"], 3) if iv["mean_width"] is not None else None
    else:
        row["iv_coverage"] = None
        row["iv_width"] = None
    if extra:
        row.update(extra)
    return row


def main() -> None:
    from timestral import TimestralForecaster

    polar_path = REPO_ROOT / "data" / "raw" / "polar.csv"
    df = load_polar_dataframe(polar_path)
    assert len(df) == 1057

    # Audit dev period strictly (plus metadata counts on val)
    dev_audit = audit_polar_dev(df)

    # Load Timestral-5M from local workspace cache (offline)
    hf_cache = str(REPO_ROOT / ".cache" / "hf")
    device = "cpu"
    print(f"Loading mistralai/Timestral-5M from {hf_cache} on device={device}...")
    t_load = time.perf_counter()
    forecaster = TimestralForecaster.from_pretrained(
        "mistralai/Timestral-5M",
        device=device,
        cache_dir=hf_cache,
        local_files_only=True,
    )
    load_s = time.perf_counter() - t_load
    print(
        f"Loaded Timestral-5M in {load_s:.2f}s "
        f"(supports_covariates={forecaster.supports_covariates}, "
        f"supports_known_covariates={forecaster.supports_known_covariates})"
    )

    # Quick API check on quantiles
    probe = forecaster.forecast(np.linspace(1.0, 2.0, 28), prediction_length=1)
    q_idx = extract_quantile_indices(probe.quantile_levels, (0.1, 0.5, 0.9))
    print("Probe quantile shape:", np.asarray(probe.quantiles).shape, "q_idx:", q_idx)

    # Compare CPU vs MPS latency on Apple M4 if available
    latency_bench = {"cpu_10calls_ms_per_call": None, "mps_10calls_ms_per_call": None}
    ctx_bench = np.random.default_rng(0).normal(50, 5, size=56)
    t0 = time.perf_counter()
    for _ in range(10):
        _ = forecaster.forecast(ctx_bench, prediction_length=1)
    latency_bench["cpu_10calls_ms_per_call"] = round(1000.0 * (time.perf_counter() - t0) / 10.0, 2)
    if torch.backends.mps.is_available():
        try:
            f_mps = TimestralForecaster.from_pretrained(
                "mistralai/Timestral-5M",
                device="mps",
                cache_dir=hf_cache,
                local_files_only=True,
            )
            # Warmup
            _ = f_mps.forecast(ctx_bench, prediction_length=1)
            t0 = time.perf_counter()
            for _ in range(10):
                _ = f_mps.forecast(ctx_bench, prediction_length=1)
            latency_bench["mps_10calls_ms_per_call"] = round(1000.0 * (time.perf_counter() - t0) / 10.0, 2)
        except Exception as e:
            latency_bench["mps_error"] = str(e)
    print("Latency bench:", latency_bench)

    # Restrict strictly to indices < HOLDOUT_START_IDX (never read holdout targets!)
    df_no_holdout = df.iloc[:HOLDOUT_START_IDX].copy()
    assert len(df_no_holdout) == 845

    all_results: dict[str, list[dict]] = {}
    pred_records: list[pd.DataFrame] = []

    for target in TARGETS:
        print(f"\n=== Track A Target: {target} ===")
        y_series = df_no_holdout[target].astype(float)
        baselines = compute_baselines(y_series)
        val_mask = eligible_val_mask(y_series, start=VAL_START_IDX, end=VAL_END_IDX)
        val_indices = np.where(val_mask.to_numpy())[0]
        val_dates = df_no_holdout.index[val_indices]
        y_val = y_series.iloc[val_indices].to_numpy(dtype=float)
        ref_med7 = baselines["med7"].iloc[val_indices].to_numpy(dtype=float)

        train_idx = np.arange(0, DEV_END_IDX)
        target_rows: list[dict] = []
        target_pred_df = pd.DataFrame({"date": val_dates, "target": target, "y_true": y_val})

        # 1. Baselines
        for bname in ("last", "med7", "med28", "ewma7"):
            bp = baselines[bname].iloc[val_indices].to_numpy(dtype=float)
            target_rows.append(evaluate_model_row(f"baseline_{bname}", val_dates, y_val, bp, ref_med7))
            target_pred_df[f"baseline_{bname}"] = bp

        # 2. Tabular models (history only and history + lagged training; raw, log, and residual)
        for include_train, label_tr in ((False, "hist"), (True, "hist_train")):
            X_raw = build_track_a_features(df_no_holdout, target, include_training=include_train, training_lag=1, log_transform=False)
            X_log = build_track_a_features(df_no_holdout, target, include_training=include_train, training_lag=1, log_transform=True)
            for mkind in ("ridge", "huber", "xgb"):
                p, lat = fit_predict_tabular(X_raw, y_series, train_idx, val_indices, model_kind=mkind, alpha=20.0)
                mname = f"{mkind}_{label_tr}_raw"
                target_rows.append(evaluate_model_row(mname, val_dates, y_val, p, ref_med7, latency_s=lat))
                target_pred_df[mname] = p

                if target != "mean_hr" or mkind == "ridge":
                    p_log, lat_log = fit_predict_tabular(X_log, y_series, train_idx, val_indices, model_kind=mkind, alpha=20.0, log_transform=True)
                    mname_log = f"{mkind}_{label_tr}_log"
                    target_rows.append(evaluate_model_row(mname_log, val_dates, y_val, p_log, ref_med7, latency_s=lat_log))
                    target_pred_df[mname_log] = p_log

                # Residual over med7
                p_res, lat_res = fit_predict_tabular(
                    X_raw, y_series, train_idx, val_indices, model_kind=mkind, alpha=50.0, residual_col="med7"
                )
                mname_res = f"{mkind}_{label_tr}_resid_med7"
                target_rows.append(evaluate_model_row(mname_res, val_dates, y_val, p_res, ref_med7, latency_s=lat_res))
                target_pred_df[mname_res] = p_res

        # 3. Timestral 5M zero-shot across context lengths 28, 56, 112 (native NaN) + ffill sensitivity + log
        y_arr = y_series.to_numpy(dtype=float)
        ts_val_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
        for ctx_len in (28, 56, 112):
            p10, p50, p90, lat = run_timestral_series_predictions(
                forecaster, q_idx, y_arr, val_indices, context_len=ctx_len, causal_ffill=False, log_transform=False
            )
            fb = int(np.sum(~np.isfinite(p50)))
            p50_f = np.where(np.isfinite(p50), p50, ref_med7)
            p10_f = np.where(np.isfinite(p10), p10, p50_f)
            p90_f = np.where(np.isfinite(p90), p90, p50_f)
            name = f"timestral_5m_ctx{ctx_len}_nan"
            target_rows.append(evaluate_model_row(name, val_dates, y_val, p50_f, ref_med7, p10_f, p90_f, lat, fb))
            target_pred_df[name] = p50_f
            ts_val_cache[name] = (p10_f, p50_f, p90_f, lat)

        # Causal forward-fill sensitivity at ctx=56
        p10, p50, p90, lat = run_timestral_series_predictions(
            forecaster, q_idx, y_arr, val_indices, context_len=56, causal_ffill=True, log_transform=False
        )
        fb = int(np.sum(~np.isfinite(p50)))
        p50_f = np.where(np.isfinite(p50), p50, ref_med7)
        p10_f = np.where(np.isfinite(p10), p10, p50_f)
        p90_f = np.where(np.isfinite(p90), p90, p50_f)
        target_rows.append(evaluate_model_row("timestral_5m_ctx56_ffill", val_dates, y_val, p50_f, ref_med7, p10_f, p90_f, lat, fb))

        # Log-space Timestral at ctx=56 and ctx=112
        for ctx_len in (56, 112):
            p10, p50, p90, lat = run_timestral_series_predictions(
                forecaster, q_idx, y_arr, val_indices, context_len=ctx_len, causal_ffill=False, log_transform=True
            )
            fb = int(np.sum(~np.isfinite(p50)))
            p50_f = np.where(np.isfinite(p50), p50, ref_med7)
            p10_f = np.where(np.isfinite(p10), p10, p50_f)
            p90_f = np.where(np.isfinite(p90), p90, p50_f)
            target_rows.append(evaluate_model_row(f"timestral_5m_ctx{ctx_len}_log", val_dates, y_val, p50_f, ref_med7, p10_f, p90_f, lat, fb))

        # Multivariate Timestral (pass all 3 physiological series jointly)
        other_vars = [df_no_holdout[c].to_numpy(dtype=float) for c in TARGETS if c != target]
        try:
            p10, p50, p90, lat = run_timestral_series_predictions(
                forecaster, q_idx, y_arr, val_indices, context_len=56, causal_ffill=False, log_transform=False, extra_variates=other_vars
            )
            fb = int(np.sum(~np.isfinite(p50)))
            p50_f = np.where(np.isfinite(p50), p50, ref_med7)
            p10_f = np.where(np.isfinite(p10), p10, p50_f)
            p90_f = np.where(np.isfinite(p90), p90, p50_f)
            target_rows.append(evaluate_model_row("timestral_5m_ctx56_multivar", val_dates, y_val, p50_f, ref_med7, p10_f, p90_f, lat, fb))
        except Exception as e:
            print(f"Multivariate Timestral skipped due to error: {e}")

        # Timestral with strictly lagged workout past covariates and known day-of-week covariates
        if forecaster.supports_covariates:
            # Workout values aligned to calendar day t-1 (strictly past for origin t)
            # In context [lo:t], index s holds workout recorded on day s (strictly before day t)
            past_workout = [
                df_no_holdout[c].to_numpy(dtype=float)
                for c in ("duration_s_cardio", "duration_s_not_cardio", "calories_cardio", "calories_not_cardio")
                if c in df_no_holdout.columns
            ]
            dow = df_no_holdout.index.dayofweek.to_numpy(dtype=float)
            known_dow = [np.sin(2.0 * np.pi * dow / 7.0), np.cos(2.0 * np.pi * dow / 7.0)]
            try:
                p10, p50, p90, lat = run_timestral_series_predictions(
                    forecaster,
                    q_idx,
                    y_arr,
                    val_indices,
                    context_len=56,
                    causal_ffill=False,
                    log_transform=False,
                    past_covariates_list=past_workout,
                )
                fb = int(np.sum(~np.isfinite(p50)))
                p50_f = np.where(np.isfinite(p50), p50, ref_med7)
                p10_f = np.where(np.isfinite(p10), p10, p50_f)
                p90_f = np.where(np.isfinite(p90), p90, p50_f)
                target_rows.append(evaluate_model_row("timestral_5m_ctx56_pastcov", val_dates, y_val, p50_f, ref_med7, p10_f, p90_f, lat, fb))
            except Exception as e:
                print(f"Timestral past_covariates skipped due to error: {e}")

            if forecaster.supports_known_covariates:
                try:
                    p10, p50, p90, lat = run_timestral_series_predictions(
                        forecaster,
                        q_idx,
                        y_arr,
                        val_indices,
                        context_len=56,
                        causal_ffill=False,
                        log_transform=False,
                        past_covariates_list=past_workout,
                        known_covariates_list=known_dow,
                    )
                    fb = int(np.sum(~np.isfinite(p50)))
                    p50_f = np.where(np.isfinite(p50), p50, ref_med7)
                    p10_f = np.where(np.isfinite(p10), p10, p50_f)
                    p90_f = np.where(np.isfinite(p90), p90, p50_f)
                    target_rows.append(evaluate_model_row("timestral_5m_ctx56_allcov", val_dates, y_val, p50_f, ref_med7, p10_f, p90_f, lat, fb))
                except Exception as e:
                    print(f"Timestral known_covariates skipped due to error: {e}")

        # 4. Hybrid stacking + conformal interval calibration on dev prefix forecasts
        # Generate strictly causal rolling prefix Timestral (ctx=56) forecasts on dev (starting idx 28)
        dev_cal_indices = np.where(y_series.iloc[28:DEV_END_IDX].notna().to_numpy())[0] + 28
        dp10, dp50, dp90, dlat = run_timestral_series_predictions(
            forecaster, q_idx, y_arr, dev_cal_indices, context_len=56, causal_ffill=False, log_transform=False
        )
        # Conformal calibration strictly from dev residuals
        cal_delta = compute_conformal_interval_delta(y_arr[dev_cal_indices], dp10, dp90, alpha=0.20)
        vp10, vp50, vp90, vlat = ts_val_cache["timestral_5m_ctx56_nan"]
        target_rows.append(
            evaluate_model_row(
                "timestral_5m_ctx56_conformal",
                val_dates,
                y_val,
                vp50,
                ref_med7,
                vp10 - cal_delta,
                vp90 + cal_delta,
                vlat,
                extra={"conformal_delta": round(cal_delta, 3)},
            )
        )

        # Build aligned Timestral quantile features for hybrid stacking (history-only and history+train)
        ts_p10_col = np.full(len(df_no_holdout), np.nan)
        ts_p50_col = np.full(len(df_no_holdout), np.nan)
        ts_p90_col = np.full(len(df_no_holdout), np.nan)
        ts_p10_col[dev_cal_indices] = dp10
        ts_p50_col[dev_cal_indices] = dp50
        ts_p90_col[dev_cal_indices] = dp90
        ts_p10_col[val_indices] = vp10
        ts_p50_col[val_indices] = vp50
        ts_p90_col[val_indices] = vp90

        for include_train, label_tr in ((False, "hist"), (True, "hist_train")):
            X_base = build_track_a_features(df_no_holdout, target, include_training=include_train, training_lag=1, log_transform=False)
            X_hyb = X_base.copy()
            X_hyb["ts_p10"] = ts_p10_col
            X_hyb["ts_p50"] = ts_p50_col
            X_hyb["ts_p90"] = ts_p90_col
            X_hyb["ts_width"] = ts_p90_col - ts_p10_col
            hyb_train_idx = dev_cal_indices
            for mkind in ("ridge", "huber", "xgb"):
                p_no_ts, lat_no = fit_predict_tabular(X_base, y_series, hyb_train_idx, val_indices, model_kind=mkind, alpha=20.0)
                p_hyb, lat_hyb = fit_predict_tabular(X_hyb, y_series, hyb_train_idx, val_indices, model_kind=mkind, alpha=20.0)
                target_rows.append(
                    evaluate_model_row(f"hybrid_ctl_{mkind}_{label_tr}", val_dates, y_val, p_no_ts, ref_med7, latency_s=lat_no)
                )
                target_rows.append(
                    evaluate_model_row(f"hybrid_ts_{mkind}_{label_tr}", val_dates, y_val, p_hyb, ref_med7, latency_s=lat_hyb)
                )

        # Sort summary display by MAE
        target_rows_sorted = sorted(target_rows, key=lambda r: r["mae"])
        print(f"Top 8 models for {target}:")
        for r in target_rows_sorted[:8]:
            print(f"  {r['model']:30s} MAE={r['mae']:.3f} diff={r['diff_vs_med7']:+.3f} [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}] cov={r['iv_coverage']}")

        all_results[target] = target_rows
        pred_records.append(target_pred_df)

    # Save JSON and predictions
    out_json = {
        "git_revision": git_revision(REPO_ROOT),
        "split": {
            "dev": [str(df.index[0].date()), str(df.index[DEV_END_IDX - 1].date())],
            "val": [str(df.index[VAL_START_IDX].date()), str(df.index[VAL_END_IDX - 1].date())],
            "holdout_untouched": [str(df.index[HOLDOUT_START_IDX].date()), str(df.index[-1].date())],
        },
        "timestral_load_s": round(load_s, 3),
        "latency_benchmark": latency_bench,
        "dev_audit": dev_audit,
        "results": all_results,
    }
    save_json(REPO_ROOT / "reports" / "track_a_results.json", out_json)
    pd.concat(pred_records, ignore_index=True).to_parquet(
        REPO_ROOT / "data" / "processed" / "track_a_val_predictions.parquet", index=False
    )

    # Generate reports/track_a_report.md (zero hyphens/dashes in prose)
    md = [
        "# Vitalstral Recovery: Track A Longitudinal Forecasting Report",
        "",
        "Dataset: `1000-days-of-hrv` (1,057 consecutive calendar dates, 2023 to 2025, single participant).",
        f"Development period: `{out_json['split']['dev'][0]}` through `{out_json['split']['dev'][1]}`.",
        f"Validation period: `{out_json['split']['val'][0]}` through `{out_json['split']['val'][1]}`.",
        f"Holdout period (untouched during all iterations): `{out_json['split']['holdout_untouched'][0]}` through `{out_json['split']['holdout_untouched'][1]}`.",
        "",
        "## 1. Development Audit and Date Convention Check",
        "",
        f"* Recording sources in dev: `{dev_audit['rec_source_dev']}`",
        f"* Recording sources in val: `{dev_audit['rec_source_val']}`",
        f"* Artifact column (dev): `{dev_audit['artifact_dev']}`",
        f"* Workout missingness in dev: `{dev_audit['workout_missing_dev']}`",
        f"* Timestral 5M load time (CPU): **{load_s:.2f} s**",
        f"* Apple M4 10 call microbenchmark: `{latency_bench}`",
        "",
        "### Date Alignment Correlations (Development Period Only)",
        "",
        "| Lag (days) | Night RMSSD vs cardio duration r | Night RMSSD vs cardio calories r | Morning HR vs cardio duration r | n pairs |",
        "|---|---:|---:|---:|---:|",
    ]
    for lag_key, vals in dev_audit["dev_date_alignment_correlations"].items():
        md.append(
            f"| {lag_key} | {vals['night_rmssd_vs_cardio_dur_r']} | {vals['night_rmssd_vs_cardio_cal_r']} | {vals['mean_hr_vs_cardio_dur_r']} | {vals['night_rmssd_vs_cardio_dur_n']} |"
        )

    for target in TARGETS:
        rows_sorted = sorted(all_results[target], key=lambda r: r["mae"])
        md.extend([
            "",
            f"## 2. Validation Results: `{target}` (n = {rows_sorted[0]['n']})",
            "",
            "| Model | MAE | Bias | Diff vs med7 | 95% CI | 80% Cov | Width | Latency (ms/call) |",
            "|---|---:|---:|---:|---|---:|---:|---:|",
        ])
        for r in rows_sorted:
            cov_s = f"{r['iv_coverage']:.3f}" if r["iv_coverage"] is not None else "n/a"
            wid_s = f"{r['iv_width']:.2f}" if r["iv_width"] is not None else "n/a"
            lat_s = f"{r['latency_per_call_ms']:.2f}" if r["latency_per_call_ms"] is not None else "n/a"
            md.append(
                f"| `{r['model']}` | {r['mae']:.3f} | {r['bias']:+.3f} | {r['diff_vs_med7']:+.3f} | [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | {cov_s} | {wid_s} | {lat_s} |"
            )

    md.extend([
        "",
        "## 3. Notes",
        "",
        "* Every model was evaluated on identical eligible validation dates per target.",
        "* Paired differences use a 7 day moving block bootstrap with 5,000 resamples; negative values indicate lower MAE than the 7 day median.",
        "* The holdout period starting 2025 to 04 to 25 remained strictly untouched during development and iteration.",
    ])
    report_path = REPO_ROOT / "reports" / "track_a_report.md"
    report_path.write_text("\n".join(md) + "\n")
    print(f"\nWrote {report_path}")


if __name__ == "__main__":
    main()
