"""Strictly leak free rolling multi day (h=1..5) bounce back trajectory backtest.

Compares unmodified `mistralai/Timestral-5M` (`prediction_length=5`, raw space) against flat
`EWMA7` and flat `med7` baselines across horizons `h = 1, 2, 3, 4, 5` on:
  - Real WHOOP 4.0 `user-69-7e79` (`night_rmssd`, `resting_hr`)
  - Real WHOOP 5.0 `user-0002-1aad` (`night_rmssd`)
  - `1000-days-of-hrv` Dev+Val ONLY (`iloc[:845]`; holdout `iloc[845:1057]` is NEVER touched)

Reports both overall per horizon metrics and the post dip bounce back subset (origins where
the most recent reading `y[t-1]` sits at least 1 trailing SD away from the 28 day median in
the strained direction: lower for HRV, higher for RHR).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from autonomic.adapters import parse_whoop_cycles_csv
from autonomic.metrics import winkler_interval_score

ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = ROOT / "reports" / "multiday_trajectory_benchmark.json"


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


def _eval_series(
    values: np.ndarray,
    higher_is_better: bool,
    forecaster: Any | None,
    context_len: int = 56,
    horizon: int = 5,
    batch_size: int = 64,
) -> dict[str, Any]:
    n = len(values)
    origins = [
        t
        for t in range(14, n - horizon + 1)
        if np.sum(np.isfinite(values[max(0, t - context_len) : t])) >= 7
    ]
    if not origins:
        return {"n_origins": 0}

    y_true = np.full((len(origins), horizon), np.nan, dtype=float)
    ewma_p50 = np.full_like(y_true, np.nan)
    ewma_p10 = np.full_like(y_true, np.nan)
    ewma_p90 = np.full_like(y_true, np.nan)
    med7_p50 = np.full_like(y_true, np.nan)
    is_dip = np.zeros(len(origins), dtype=bool)
    ctx_mat = np.full((len(origins), context_len), np.nan, dtype=float)

    for row_i, t in enumerate(origins):
        hist = values[max(0, t - context_len) : t]
        ctx_mat[row_i, context_len - len(hist) :] = hist
        y_true[row_i] = values[t : t + horizon]

        s = pd.Series(hist, dtype=float)
        ew_val = float(s.ewm(span=7, min_periods=3, adjust=True).mean().iloc[-1])
        ewma_p50[row_i] = ew_val

        tail7 = hist[-7:]
        fin7 = tail7[np.isfinite(tail7)]
        med7_p50[row_i] = float(np.median(fin7)) if len(fin7) else ew_val

        tail28 = hist[-28:]
        fin28 = tail28[np.isfinite(tail28)]
        if len(fin28) >= 7:
            std28 = float(np.std(fin28, ddof=1))
            med28 = float(np.median(fin28))
            last_fin = hist[np.isfinite(hist)]
            if len(last_fin) and std28 > 0:
                last_v = float(last_fin[-1])
                if higher_is_better:
                    is_dip[row_i] = (last_v <= med28 - std28)
                else:
                    is_dip[row_i] = (last_v >= med28 + std28)
            spread = max(std28, 1.0)
        else:
            spread = 5.0
        for h_i in range(horizon):
            ewma_p10[row_i, h_i] = ew_val - 1.28155 * spread * np.sqrt(h_i + 1)
            ewma_p90[row_i, h_i] = ew_val + 1.28155 * spread * np.sqrt(h_i + 1)

    ts_p10 = np.full_like(y_true, np.nan)
    ts_p50 = np.full_like(y_true, np.nan)
    ts_p90 = np.full_like(y_true, np.nan)
    elapsed_ms = 0.0
    if forecaster is not None:
        t0 = time.perf_counter()
        probe = forecaster.forecast(np.linspace(1.0, 2.0, 28), prediction_length=horizon)
        q_levels = [float(q) for q in probe.quantile_levels]
        i10 = int(np.argmin([abs(lv - 0.1) for lv in q_levels]))
        i50 = int(np.argmin([abs(lv - 0.5) for lv in q_levels]))
        i90 = int(np.argmin([abs(lv - 0.9) for lv in q_levels]))
        for start in range(0, len(origins), batch_size):
            end = min(len(origins), start + batch_size)
            try:
                fc = forecaster.forecast(ctx_mat[start:end], prediction_length=horizon, clip_nonnegative=False)
            except TypeError:
                fc = forecaster.forecast(ctx_mat[start:end], prediction_length=horizon)
            q_arr = np.asarray(fc.quantiles, dtype=float)[:, 0, :, :]
            ts_p10[start:end] = q_arr[:, :, i10]
            ts_p50[start:end] = q_arr[:, :, i50]
            ts_p90[start:end] = q_arr[:, :, i90]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    def summarize(subset_mask: np.ndarray) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for h_i in range(horizon):
            m = subset_mask & np.isfinite(y_true[:, h_i]) & np.isfinite(ewma_p50[:, h_i])
            if np.sum(m) == 0:
                continue
            yt = y_true[m, h_i]
            row: dict[str, Any] = {
                "h": h_i + 1,
                "n": int(np.sum(m)),
                "ewma7_mae": round(float(np.mean(np.abs(yt - ewma_p50[m, h_i]))), 3),
                "ewma7_cov80": round(float(np.mean((yt >= ewma_p10[m, h_i]) & (yt <= ewma_p90[m, h_i]))), 3),
                "ewma7_winkler80": round(winkler_interval_score(yt, ewma_p10[m, h_i], ewma_p90[m, h_i], 0.2), 3),
                "med7_mae": round(float(np.mean(np.abs(yt - med7_p50[m, h_i]))), 3),
            }
            if forecaster is not None:
                mt = m & np.isfinite(ts_p50[:, h_i])
                yt_t = y_true[mt, h_i]
                row["timestral_mae"] = round(float(np.mean(np.abs(yt_t - ts_p50[mt, h_i]))), 3)
                row["timestral_cov80"] = round(float(np.mean((yt_t >= ts_p10[mt, h_i]) & (yt_t <= ts_p90[mt, h_i]))), 3)
                row["timestral_winkler80"] = round(
                    winkler_interval_score(yt_t, ts_p10[mt, h_i], ts_p90[mt, h_i], 0.2), 3
                )
            rows.append(row)
        return rows

    return {
        "n_origins": len(origins),
        "n_post_dip_origins": int(np.sum(is_dip)),
        "timestral_batch_ms": round(elapsed_ms, 1),
        "overall": summarize(np.ones(len(origins), dtype=bool)),
        "post_dip_bounce_back": summarize(is_dip),
    }


def _whoop_df(path: Path) -> pd.DataFrame:
    df = parse_whoop_cycles_csv(path.read_text(encoding="utf-8"))
    return df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)


def main() -> None:
    forecaster = _load_timestral()
    print("Timestral-5M loaded:", forecaster is not None)

    w4 = _whoop_df(ROOT / "data/raw/whoop/user-69-7e79/physiological_cycles.csv")
    w5 = _whoop_df(ROOT / "data/raw/whoop/user-0002-1aad/physiological_cycles.csv")
    # Strict hygiene: Dev+Val ONLY (NEVER touch holdout iloc[845:1057]).
    polar_dev = pd.read_csv(ROOT / "data/raw/polar.csv").iloc[:845].reset_index(drop=True)

    results = {
        "benchmark_date": "2027-01-01",
        "timestral_loaded": forecaster is not None,
        "holdout_touched": False,
        "horizon": 5,
        "series": {
            "whoop4_user_69_7e79_night_rmssd": _eval_series(w4["night_rmssd"].to_numpy(dtype=float), True, forecaster),
            "whoop4_user_69_7e79_resting_hr": _eval_series(w4["resting_hr"].to_numpy(dtype=float), False, forecaster),
            "whoop5_user_0002_1aad_night_rmssd": _eval_series(
                w5["night_rmssd"].to_numpy(dtype=float), True, forecaster
            ),
            "polar_dev_val_night_rmssd": _eval_series(polar_dev["night_rmssd"].to_numpy(dtype=float), True, forecaster),
            "polar_dev_val_rmssd": _eval_series(polar_dev["rmssd"].to_numpy(dtype=float), True, forecaster),
        },
    }
    REPORT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")
    for name, block in results["series"].items():
        print(f"\n=== {name} (origins={block['n_origins']}, dips={block['n_post_dip_origins']}) ===")
        for r in block["overall"]:
            print(
                f"  h={r['h']} | EWMA7={r['ewma7_mae']:6.3f} (cov={r['ewma7_cov80']:.3f}) "
                f"| TS={r.get('timestral_mae', float('nan')):6.3f} (cov={r.get('timestral_cov80', float('nan')):.3f})"
            )


if __name__ == "__main__":
    main()
