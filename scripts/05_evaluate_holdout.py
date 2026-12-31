"""Single-shot holdout evaluation on polar.csv iloc[845:1057] (2025-04-25 onward).

Reads reports/frozen_config.json (selected strictly on validation iloc[634:845])
and evaluates ONCE on the untouched holdout period.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vitalstral.data_polar import (
    HOLDOUT_START_IDX,
    TARGETS,
    VAL_END_IDX,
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


def run_ts_one_step(forecaster, q_idx, y_arr, indices, context_len, log_transform=False):
    work_y = np.log(y_arr) if log_transform else y_arr.astype(float)
    p10 = np.full(len(indices), np.nan)
    p50 = np.full(len(indices), np.nan)
    p90 = np.full(len(indices), np.nan)
    t0 = time.perf_counter()
    for out_i, t in enumerate(indices):
        lo = max(0, int(t) - context_len)
        ctx = work_y[lo:t].copy()
        if np.all(~np.isfinite(ctx)):
            continue
        fc = forecaster.forecast(ctx, prediction_length=1)
        q = np.asarray(fc.quantiles).reshape(-1, np.asarray(fc.quantiles).shape[-1])[0]
        v10, v50, v90 = float(q[q_idx[0.1]]), float(q[q_idx[0.5]]), float(q[q_idx[0.9]])
        if log_transform:
            v10, v50, v90 = float(np.exp(v10)), float(np.exp(v50)), float(np.exp(v90))
        p10[out_i], p50[out_i], p90[out_i] = v10, v50, v90
    return p10, p50, p90, time.perf_counter() - t0


def main() -> None:
    cfg_path = REPO_ROOT / "reports" / "frozen_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing frozen config: {cfg_path}")
    cfg = json.loads(cfg_path.read_text())

    df = load_polar_dataframe(REPO_ROOT / "data" / "raw" / "polar.csv")
    assert len(df) == 1057

    from timestral import TimestralForecaster
    forecaster = TimestralForecaster.from_pretrained(
        "mistralai/Timestral-5M",
        device="cpu",
        cache_dir=str(REPO_ROOT / ".cache" / "hf"),
        local_files_only=True,
    )
    probe = forecaster.forecast(np.linspace(1.0, 2.0, 28), prediction_length=1)
    q_idx = extract_quantile_indices(probe.quantile_levels, (0.1, 0.5, 0.9))

    results: dict[str, list[dict]] = {}
    for target in TARGETS:
        y_series = df[target].astype(float)
        y_arr = y_series.to_numpy(dtype=float)
        baselines = compute_baselines(y_series)
        ho_mask = eligible_val_mask(y_series, start=HOLDOUT_START_IDX, end=len(df))
        ho_idx = np.where(ho_mask.to_numpy())[0]
        ho_dates = df.index[ho_idx]
        y_ho = y_series.iloc[ho_idx].to_numpy(dtype=float)
        ref_med7 = baselines["med7"].iloc[ho_idx].to_numpy(dtype=float)

        rows = []
        # Always score the 4 reference baselines
        for bname in ("last", "med7", "med28", "ewma7"):
            bp = baselines[bname].iloc[ho_idx].to_numpy(dtype=float)
            boot = moving_block_bootstrap_diff(y_ho, bp, ref_med7, block_length=7, n_resamples=5000, seed=42)
            rows.append({
                "model": f"baseline_{bname}",
                "n": int(len(y_ho)),
                "mae": round(mae(y_ho, bp), 3),
                "bias": round(signed_bias(y_ho, bp), 3),
                "diff_vs_med7": round(boot["diff"], 3),
                "ci_lo": round(boot["ci_lo"], 3),
                "ci_hi": round(boot["ci_hi"], 3),
            })

        # Evaluate frozen candidate models selected strictly on validation
        train_idx = np.arange(0, VAL_END_IDX)  # Refit on dev+val (strictly before holdout!)
        spec = cfg["targets"][target]
        for tab in spec.get("tabular_models", []):
            X = build_track_a_features(df, target, include_training=tab["include_training"], training_lag=1, log_transform=tab["log_transform"])
            pred, lat = fit_predict_tabular(
                X, y_series, train_idx, ho_idx,
                model_kind=tab["model_kind"],
                alpha=tab.get("alpha", 20.0),
                log_transform=tab["log_transform"],
                residual_col=tab.get("residual_col"),
            )
            boot = moving_block_bootstrap_diff(y_ho, pred, ref_med7, block_length=7, n_resamples=5000, seed=42)
            rows.append({
                "model": tab["name"],
                "n": int(len(y_ho)),
                "mae": round(mae(y_ho, pred), 3),
                "bias": round(signed_bias(y_ho, pred), 3),
                "diff_vs_med7": round(boot["diff"], 3),
                "ci_lo": round(boot["ci_lo"], 3),
                "ci_hi": round(boot["ci_hi"], 3),
                "latency_ms": round(1000.0 * lat / max(1, len(y_ho)), 2),
            })

        for ts in spec.get("timestral_models", []):
            p10, p50, p90, lat = run_ts_one_step(forecaster, q_idx, y_arr, ho_idx, ts["context_len"], ts["log_transform"])
            p50_f = np.where(np.isfinite(p50), p50, ref_med7)
            p10_f = np.where(np.isfinite(p10), p10, p50_f)
            p90_f = np.where(np.isfinite(p90), p90, p50_f)
            boot = moving_block_bootstrap_diff(y_ho, p50_f, ref_med7, block_length=7, n_resamples=5000, seed=42)
            iv = interval_metrics(y_ho, p10_f, p90_f)
            rows.append({
                "model": ts["name"],
                "n": int(len(y_ho)),
                "mae": round(mae(y_ho, p50_f), 3),
                "bias": round(signed_bias(y_ho, p50_f), 3),
                "diff_vs_med7": round(boot["diff"], 3),
                "ci_lo": round(boot["ci_lo"], 3),
                "ci_hi": round(boot["ci_hi"], 3),
                "iv_coverage": round(iv["coverage"], 3) if iv["coverage"] is not None else None,
                "iv_width": round(iv["mean_width"], 3) if iv["mean_width"] is not None else None,
                "latency_ms": round(1000.0 * lat / max(1, len(y_ho)), 2),
            })

        results[target] = rows
        print(f"\nHoldout results for {target} (n={len(y_ho)}):")
        for r in sorted(rows, key=lambda x: x["mae"]):
            print(f"  {r['model']:30s} MAE={r['mae']:.3f} diff={r['diff_vs_med7']:+.3f} [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]")

    save_json(
        REPO_ROOT / "reports" / "holdout_results.json",
        {
            "git_revision": git_revision(REPO_ROOT),
            "holdout_start": str(df.index[HOLDOUT_START_IDX].date()),
            "holdout_end": str(df.index[-1].date()),
            "frozen_config": cfg,
            "results": results,
        },
    )
    print("\nSaved reports/holdout_results.json")


if __name__ == "__main__":
    main()
