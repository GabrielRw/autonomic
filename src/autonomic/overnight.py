"""High frequency overnight sleep curve engine powered by optional timestral-ops.

Provides three local first workflows for 5 minute binned overnight HR and RMSSD curves:
  1. NOOP SQLite raw stream binning (`hrSample`, `rrInterval`, `sleepSession`, `journal`).
  2. Bidirectional overnight dropout imputation with calibrated 80% uncertainty bands.
  3. Whole night autonomic shape matching and personalized few shot exploratory adaptation.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

from autonomic.adapters import _normalize_tag_slug

DEFAULT_N_BINS = 84  # 7 hours at 5 minute resolution
DEFAULT_BIN_MIN = 5
OVERNIGHT_DISCLAIMER = "Exploratory overnight shape similarity only; not medical diagnosis."


def _to_numpy_float32(obj: Any) -> np.ndarray:
    if hasattr(obj, "detach"):
        return np.asarray(obj.detach().float().cpu().numpy(), dtype=np.float32)
    return np.asarray(obj, dtype=np.float32)


def _open_readonly_sqlite(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{db_path.expanduser().resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def _existing_tables(conn: sqlite3.Connection) -> set[str]:
    cur = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    return {str(row["name"]) for row in cur.fetchall()}


def _clean_rmssd_from_rr(rr_ts: np.ndarray, rr_ms: np.ndarray, min_pairs: int = 20) -> float:
    """Compute ectopic filtered RMSSD without bridging gaps inside one 5 minute bucket."""
    if len(rr_ms) < min_pairs + 1:
        return float("nan")
    order = np.argsort(rr_ts)
    ts = rr_ts[order].astype(float)
    rr = rr_ms[order].astype(float)
    phys_ok = np.isfinite(rr) & (rr >= 300.0) & (rr <= 2000.0)
    dt_s = np.diff(ts)
    adj_ok = np.isfinite(dt_s) & (dt_s >= 0.0) & (dt_s <= 2.5)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = rr[1:] / rr[:-1]
    ratio_ok = np.isfinite(ratio) & (ratio >= 0.80) & (ratio <= 1.20)
    pair_ok = phys_ok[1:] & phys_ok[:-1] & adj_ok & ratio_ok
    diffs = (rr[1:] - rr[:-1])[pair_ok]
    if len(diffs) < min_pairs:
        return float("nan")
    return float(np.sqrt(np.mean(diffs**2)))


def bin_noop_sleep_curves(
    db_path: Path,
    max_nights: int = 30,
    bin_minutes: int = DEFAULT_BIN_MIN,
) -> list[dict[str, Any]]:
    """Read NOOP raw `hrSample` and `rrInterval` inside `sleepSession` windows as 5 min curves."""
    target = Path(db_path).expanduser()
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"NOOP SQLite database not found at {target}")

    min_dur_s = 180 * 60
    bin_s = int(bin_minutes) * 60

    with _open_readonly_sqlite(target) as conn:
        tables = _existing_tables(conn)
        if "sleepSession" not in tables:
            raise ValueError("Database does not contain a NOOP sleepSession table.")
        has_hr = "hrSample" in tables
        has_rr = "rrInterval" in tables
        if not has_hr and not has_rr:
            raise ValueError("Database lacks hrSample and rrInterval raw streams.")

        journal_by_day: dict[str, list[str]] = {}
        if "journal" in tables:
            for jrow in conn.execute("SELECT day, question, answeredYes FROM journal"):
                if jrow["answeredYes"] and jrow["day"] and jrow["question"]:
                    slug = _normalize_tag_slug(str(jrow["question"]))
                    journal_by_day.setdefault(str(jrow["day"]), []).append(slug)

        sessions = conn.execute(
            "SELECT deviceId, startTs, endTs FROM sleepSession WHERE (endTs - startTs) >= ? "
            "ORDER BY endTs DESC LIMIT ?",
            (min_dur_s, int(max_nights)),
        ).fetchall()

        nights: list[dict[str, Any]] = []
        for srow in reversed(sessions):
            dev = str(srow["deviceId"])
            start_ts = int(srow["startTs"])
            end_ts = int(srow["endTs"])
            n_bins = max(1, (end_ts - start_ts) // bin_s)
            hr_bins: list[float | None] = [None] * n_bins
            rmssd_bins: list[float | None] = [None] * n_bins

            if has_hr:
                hr_rows = conn.execute(
                    "SELECT ts, bpm FROM hrSample WHERE deviceId = ? AND ts >= ? AND ts < ? ORDER BY ts ASC",
                    (dev, start_ts, end_ts),
                ).fetchall()
                hr_buckets: dict[int, list[float]] = {}
                for hrow in hr_rows:
                    bpm = float(hrow["bpm"])
                    if 30.0 <= bpm <= 220.0:
                        b_idx = (int(hrow["ts"]) - start_ts) // bin_s
                        if 0 <= b_idx < n_bins:
                            hr_buckets.setdefault(b_idx, []).append(bpm)
                for b_idx, vals in hr_buckets.items():
                    if len(vals) >= 3:
                        hr_bins[b_idx] = round(float(np.median(vals)), 2)

            if has_rr:
                rr_rows = conn.execute(
                    "SELECT ts, rrMs FROM rrInterval WHERE deviceId = ? AND ts >= ? AND ts < ? ORDER BY ts ASC",
                    (dev, start_ts, end_ts),
                ).fetchall()
                rr_buckets: dict[int, tuple[list[int], list[float]]] = {}
                for rrow in rr_rows:
                    b_idx = (int(rrow["ts"]) - start_ts) // bin_s
                    if 0 <= b_idx < n_bins:
                        ts_list, ms_list = rr_buckets.setdefault(b_idx, ([], []))
                        ts_list.append(int(rrow["ts"]))
                        ms_list.append(float(rrow["rrMs"]))
                for b_idx, (ts_l, ms_l) in rr_buckets.items():
                    val = _clean_rmssd_from_rr(
                        np.asarray(ts_l, dtype=float),
                        np.asarray(ms_l, dtype=float),
                        min_pairs=20,
                    )
                    if np.isfinite(val):
                        rmssd_bins[b_idx] = round(val, 2)

            wake_dt = datetime.fromtimestamp(end_ts, tz=timezone.utc)
            wake_day = wake_dt.strftime("%Y-%m-%d")
            tags = sorted(set(journal_by_day.get(wake_day, [])))
            nights.append(
                {
                    "date": wake_day,
                    "device_id": dev,
                    "bin_minutes": bin_minutes,
                    "hr": hr_bins,
                    "rmssd": rmssd_bins,
                    "tags": tags,
                }
            )
    return nights


def generate_demo_overnight_curves(
    n_nights: int = 24,
    n_bins: int = DEFAULT_N_BINS,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate deterministic synthetic 7 hour (84 x 5 min) overnight HR and RMSSD curves."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n_bins)
    start_date = datetime(2026, 11, 20, tzinfo=timezone.utc)

    # Balanced schedule of three recognizable physiological overnight shapes.
    schedule = [
        "restorative",
        "restorative",
        "alcohol",
        "restorative",
        "illness",
        "restorative",
        "alcohol",
        "restorative",
    ]
    nights: list[dict[str, Any]] = []
    for i in range(n_nights):
        kind = schedule[i % len(schedule)]
        if i == n_nights - 1:
            kind = "alcohol"  # Leave final night untagged with a realistic strap dropout.
        d_str = (start_date + timedelta(days=i)).strftime("%Y-%m-%d")
        if kind == "restorative":
            # Classic hammock: quick early HR drop to nadir around 35% of the night.
            hr = 52.0 - 5.2 * np.sin(np.pi * np.clip(t / 0.85, 0.0, 1.0)) + 2.8 * (t - 0.35) ** 2
            rmssd = 56.0 + 11.0 * np.sin(np.pi * t)
            tags = ["restorative"]
        elif kind == "alcohol":
            # Delayed HR drop: elevated early plateau descending only late in the night.
            hr = 61.5 - 9.0 * (t**1.6)
            rmssd = 34.0 + 14.0 * (t**1.5)
            tags = ["alcohol"]
        else:
            # Flat elevated strain curve across the entire night.
            hr = 63.0 - 1.2 * np.sin(np.pi * t)
            rmssd = 30.0 + 2.0 * np.sin(np.pi * t)
            tags = ["sick"]

        hr = hr + rng.normal(0.0, 0.9, size=n_bins)
        rmssd = np.maximum(12.0, rmssd + rng.normal(0.0, 2.2, size=n_bins))

        if i == n_nights - 1:
            # Realistic 30 minute (6 bin) mid night dropout.
            hr[34:40] = np.nan
            rmssd[34:40] = np.nan
            tags = []

        nights.append(
            {
                "date": d_str,
                "device_id": "demo",
                "bin_minutes": DEFAULT_BIN_MIN,
                "hr": [None if not np.isfinite(v) else round(float(v), 2) for v in hr],
                "rmssd": [None if not np.isfinite(v) else round(float(v), 2) for v in rmssd],
                "tags": tags,
            }
        )
    return nights


def _to_float_array(seq: list[float | None] | np.ndarray) -> np.ndarray:
    arr = np.asarray([np.nan if v is None else float(v) for v in seq], dtype=float)
    return arr


def summarize_night_morphology(hr: np.ndarray, rmssd: np.ndarray) -> dict[str, Any]:
    """Summarize interpretable overnight curve shape features without black box claims."""
    hr_f = np.asarray(hr, dtype=float)
    rm_f = np.asarray(rmssd, dtype=float)
    n = max(len(hr_f), 1)
    hr_valid = hr_f[np.isfinite(hr_f)]
    rm_valid = rm_f[np.isfinite(rm_f)]

    if len(hr_valid) < 6:
        return {
            "hr_nadir_pct": None,
            "early_vs_late_hr_delta": None,
            "early_vs_late_rmssd_ratio": None,
            "hr_mean": None,
            "rmssd_mean": None,
            "missing_bins": int(np.sum(~np.isfinite(hr_f))),
            "shape_label": "Insufficient data",
        }

    # 3 bin rolling median smoothed nadir location (% of night elapsed).
    hr_s = pd.Series(hr_f).interpolate(limit_direction="both").rolling(3, center=True, min_periods=1).median()
    nadir_idx = int(np.nanargmin(hr_s.to_numpy(dtype=float)))
    nadir_pct = round(100.0 * nadir_idx / max(1, n - 1), 1)

    t1 = max(1, n // 3)
    early_hr = hr_f[:t1]
    late_hr = hr_f[-t1:]
    e_hr = float(np.nanmean(early_hr)) if np.any(np.isfinite(early_hr)) else float("nan")
    l_hr = float(np.nanmean(late_hr)) if np.any(np.isfinite(late_hr)) else float("nan")
    hr_delta = float(e_hr - l_hr) if (np.isfinite(e_hr) and np.isfinite(l_hr)) else float("nan")

    early_rm = rm_f[:t1]
    late_rm = rm_f[-t1:]
    e_rm = float(np.nanmean(early_rm)) if np.any(np.isfinite(early_rm)) else float("nan")
    l_rm = float(np.nanmean(late_rm)) if np.any(np.isfinite(late_rm)) else float("nan")
    rm_ratio = float(l_rm / max(e_rm, 1e-3)) if (np.isfinite(e_rm) and np.isfinite(l_rm)) else float("nan")

    hr_range = float(np.nanmax(hr_s) - np.nanmin(hr_s))
    if np.isfinite(hr_delta) and hr_delta >= 3.5 and nadir_pct >= 62.0:
        label = "Delayed drop (high early HR)"
    elif nadir_pct <= 58.0 and hr_range >= 3.0:
        label = "Hammock (early HR drop)"
    elif hr_range < 3.0:
        label = "Flat steady curve"
    else:
        label = "Steady curve"

    return {
        "hr_nadir_pct": nadir_pct,
        "early_vs_late_hr_delta": round(hr_delta, 2) if np.isfinite(hr_delta) else None,
        "early_vs_late_rmssd_ratio": round(rm_ratio, 2) if np.isfinite(rm_ratio) else None,
        "hr_mean": round(float(np.mean(hr_valid)), 2),
        "rmssd_mean": round(float(np.mean(rm_valid)), 2) if len(rm_valid) else None,
        "missing_bins": int(np.sum(~np.isfinite(hr_f))),
        "shape_label": label,
    }


def _morphology_feature_vector(hr: np.ndarray, rmssd: np.ndarray) -> np.ndarray:
    """Compact 6D morphology vector for zero weight cosine similarity and fallback adaptation."""
    m = summarize_night_morphology(hr, rmssd)
    hr_valid = hr[np.isfinite(hr)]
    rm_valid = rmssd[np.isfinite(rmssd)]
    hr_std = float(np.std(hr_valid)) if len(hr_valid) >= 2 else 0.0
    hr_mean = float(np.mean(hr_valid)) if len(hr_valid) else 0.0
    rm_mean = float(np.mean(rm_valid)) if len(rm_valid) else 0.0
    return np.asarray(
        [
            float(m["hr_nadir_pct"] or 50.0) / 100.0,
            float(m["early_vs_late_hr_delta"] or 0.0) / 5.0,
            float(m["early_vs_late_rmssd_ratio"] or 1.0) - 1.0,
            hr_std / 3.0,
            (hr_mean - 55.0) / 8.0,
            (rm_mean - 45.0) / 15.0,
        ],
        dtype=np.float64,
    )


def _linear_uncertainty_band(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = pd.Series(values, dtype=float)
    med = s.interpolate(method="linear", limit_direction="both").to_numpy(dtype=float)
    obs = values[np.isfinite(values)]
    if len(obs) >= 4:
        diffs = np.diff(obs)
        sigma = float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else float(np.std(obs, ddof=1))
    else:
        sigma = 2.0
    sigma = max(sigma, 0.8)
    dist = np.zeros(len(values), dtype=float)
    obs_idx = np.where(np.isfinite(values))[0]
    if len(obs_idx) > 0:
        for i in range(len(values)):
            if not np.isfinite(values[i]):
                dist[i] = float(np.min(np.abs(obs_idx - i)))
    half = 1.2816 * sigma * np.sqrt(1.0 + 0.12 * dist)
    return med - half, med, med + half


def repair_overnight_curve(
    values: np.ndarray,
    imputer: Any | None = None,
    simulate_gap_bins: int | None = None,
) -> dict[str, Any]:
    """Repair interior overnight dropouts or benchmark a simulated gap using raw space TimestralImputer."""
    raw = np.asarray(values, dtype=float).copy()
    n = len(raw)
    work = raw.copy()
    truth_map: dict[int, float] = {}
    sim_range: list[int] | None = None

    if simulate_gap_bins is not None:
        g_len = max(2, min(24, int(simulate_gap_bins)))
        center = n // 2
        chosen: tuple[int, int] | None = None
        for off in range(n):
            for sgn in (1, -1):
                g0 = center + sgn * off - g_len // 2
                g1 = g0 + g_len
                if g0 >= 4 and g1 <= n - 4 and np.all(np.isfinite(work[g0:g1])):
                    if np.isfinite(work[g0 - 1]) and np.isfinite(work[g1]):
                        chosen = (g0, g1)
                        break
            if chosen is not None:
                break
        if chosen is not None:
            g0, g1 = chosen
            sim_range = [g0, g1]
            for k in range(g0, g1):
                truth_map[k] = float(work[k])
            work[g0:g1] = np.nan

    lin = pd.Series(work, dtype=float).interpolate(method="linear", limit_direction="both").to_numpy(dtype=float)
    ff = pd.Series(work, dtype=float).ffill().bfill().to_numpy(dtype=float)

    missing_mask = ~np.isfinite(work)
    t0 = time.perf_counter()
    if imputer is not None and np.any(missing_mask):
        out = imputer.impute(work, direction="bidirectional")
        qlv = [float(x) for x in out.quantile_levels]
        qa = np.asarray(out.quantiles, dtype=float)
        i10 = int(np.argmin([abs(lv - 0.1) for lv in qlv]))
        i90 = int(np.argmin([abs(lv - 0.9) for lv in qlv]))
        p10 = qa[:, i10]
        p50 = np.asarray(out.filled_median, dtype=float)
        p90 = qa[:, i90]
        engine = "timestral_imputer_bidirectional"
    elif np.any(missing_mask):
        p10, p50, p90 = _linear_uncertainty_band(work)
        engine = "linear_uncertainty_fallback"
    else:
        p10, p50, p90 = work.copy(), work.copy(), work.copy()
        engine = "no_gaps_detected"
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    def _clean(v: float | None) -> float | None:
        if v is None or not np.isfinite(v):
            return None
        return round(float(v), 2)

    points = [
        {
            "bin": int(i),
            "observed": None if missing_mask[i] else _clean(work[i]),
            "truth": _clean(truth_map.get(i)),
            "is_imputed": bool(missing_mask[i]),
            "p10": _clean(p10[i]) if missing_mask[i] else _clean(work[i]),
            "p50": _clean(p50[i]) if missing_mask[i] else _clean(work[i]),
            "p90": _clean(p90[i]) if missing_mask[i] else _clean(work[i]),
            "linear": _clean(lin[i]),
        }
        for i in range(n)
    ]

    metrics: dict[str, Any] | None = None
    if sim_range is not None and truth_map:
        idxs = sorted(truth_map.keys())
        yt = np.asarray([truth_map[k] for k in idxs], dtype=float)
        metrics = {
            "gap_bins": len(idxs),
            "imputer_mae": round(float(np.mean(np.abs(p50[idxs] - yt))), 3),
            "linear_mae": round(float(np.mean(np.abs(lin[idxs] - yt))), 3),
            "ffill_mae": round(float(np.mean(np.abs(ff[idxs] - yt))), 3),
            "coverage_80": round(float(np.mean((yt >= p10[idxs]) & (yt <= p90[idxs]))), 3),
        }

    return {
        "engine": engine,
        "latency_ms": latency_ms,
        "imputed_bins": int(np.sum(missing_mask)),
        "simulated": sim_range is not None,
        "metrics": metrics,
        "points": points,
    }


def _resample_curve(arr: np.ndarray, target_len: int = DEFAULT_N_BINS) -> np.ndarray:
    if len(arr) == target_len:
        return arr.astype(np.float32)
    if len(arr) == 0:
        return np.full(target_len, np.nan, dtype=np.float32)
    s = pd.Series(arr, dtype=float).interpolate(limit_direction="both").to_numpy(dtype=float)
    x_old = np.linspace(0.0, 1.0, len(s))
    x_new = np.linspace(0.0, 1.0, target_len)
    return np.interp(x_new, x_old, s).astype(np.float32)


def _four_stat_pool_3d(seq: np.ndarray, valid: np.ndarray) -> np.ndarray:
    n, _, d = seq.shape
    out = np.zeros((n, 4 * d), dtype=np.float64)
    for i in range(n):
        m = valid[i].astype(bool)
        if not np.any(m):
            continue
        x = seq[i, m].astype(np.float64)
        out[i, 0:d] = x.mean(axis=0)
        out[i, d : 2 * d] = x.max(axis=0)
        out[i, 2 * d : 3 * d] = x.std(axis=0)
        out[i, 3 * d : 4 * d] = x[-1]
    return out


def _extract_overnight_embeddings(
    nights: list[dict[str, Any]],
    encoder: Any | None = None,
    target_len: int = DEFAULT_N_BINS,
) -> tuple[np.ndarray, str]:
    """Return L2 normalized overnight embeddings using TimestralEncoder 4 stat pool or 6D morphology."""
    if encoder is not None:
        win_list = []
        for ng in nights:
            hr = _resample_curve(_to_float_array(ng["hr"]), target_len)
            rm = _resample_curve(_to_float_array(ng["rmssd"]), target_len)
            win_list.append(np.stack([hr, rm], axis=0))
        X_win = np.stack(win_list, axis=0).astype(np.float32)
        try:
            import torch

            ctx_mgr: Any = torch.inference_mode()
        except ImportError:
            ctx_mgr = nullcontext()

        with ctx_mgr:
            dense_views, valid = encoder.extract_dense_views(
                context=X_win,
                observation_mask=None,
                encoding_mode="dual_causal",
                shifts=(0, 8, 16),
                min_series_len=128,
                batch_size=32,
                global_norm=None,
            )
            seq_np = _to_numpy_float32(dense_views["combined"])
            val_np = valid.detach().cpu().numpy() if hasattr(valid, "detach") else np.asarray(valid)
            if seq_np.ndim == 4:
                from timestral_ops.encoder import _pool_patch_embeddings

                arr = _pool_patch_embeddings(seq_np, val_np).reshape(len(X_win), -1).astype(np.float64)
            elif seq_np.ndim == 3:
                if val_np.ndim == 2 and seq_np.shape[2] == val_np.shape[1] and seq_np.shape[1] != val_np.shape[1]:
                    seq_np = np.transpose(seq_np, (0, 2, 1))
                arr = _four_stat_pool_3d(seq_np, val_np)
            else:
                arr = seq_np.reshape(len(X_win), -1).astype(np.float64)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        return arr / norms, "timestral_ops_overnight_4stat"

    vecs = np.stack(
        [
            _morphology_feature_vector(_to_float_array(ng["hr"]), _to_float_array(ng["rmssd"]))
            for ng in nights
        ],
        axis=0,
    )
    mu = vecs.mean(axis=0, keepdims=True)
    sd = np.where(vecs.std(axis=0, keepdims=True) > 1e-6, vecs.std(axis=0, keepdims=True), 1.0)
    z = (vecs - mu) / sd
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    return z / norms, "overnight_morphology_cosine"


def match_overnight_shapes(
    nights: list[dict[str, Any]],
    target_date: str | None = None,
    encoder: Any | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Rank closest historical overnight HR/RMSSD curve shapes strictly as exploratory context."""
    t0 = time.perf_counter()
    if len(nights) < 2:
        return {
            "engine": "none",
            "latency_ms": 0.0,
            "disclaimer": OVERNIGHT_DISCLAIMER,
            "target": None,
            "matches": [],
        }

    embs, engine = _extract_overnight_embeddings(nights, encoder=encoder)
    if target_date is not None:
        idx_map = {str(ng["date"]): i for i, ng in enumerate(nights)}
        target_i = idx_map.get(str(target_date), len(nights) - 1)
    else:
        target_i = len(nights) - 1

    target_ng = nights[target_i]
    matches: list[dict[str, Any]] = []
    for j, cand in enumerate(nights):
        if j == target_i:
            continue
        morph = summarize_night_morphology(_to_float_array(cand["hr"]), _to_float_array(cand["rmssd"]))
        sim = float(np.dot(embs[target_i], embs[j]))
        matches.append(
            {
                "date": cand["date"],
                "tags": cand.get("tags", []),
                "shape_label": morph["shape_label"],
                "hr_nadir_pct": morph["hr_nadir_pct"],
                "hr_mean": morph["hr_mean"],
                "rmssd_mean": morph["rmssd_mean"],
                "cosine_similarity": round(sim, 3),
            }
        )
    matches.sort(key=lambda m: -m["cosine_similarity"])
    return {
        "engine": engine,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "disclaimer": OVERNIGHT_DISCLAIMER,
        "target": {
            "date": target_ng["date"],
            "tags": target_ng.get("tags", []),
        },
        "matches": matches[:top_k],
    }


def train_personal_overnight_adapter(
    nights: list[dict[str, Any]],
    target_date: str | None = None,
    encoder: Any | None = None,
    min_labeled: int = 12,
) -> dict[str, Any]:
    """Fit a few shot personal logistic probe over frozen overnight embeddings with strict guardrails."""
    t0 = time.perf_counter()
    if len(nights) < 2:
        return {
            "ready": False,
            "n_labeled": 0,
            "min_labeled": min_labeled,
            "message": "Need at least 2 nights to evaluate personal adaptation.",
        }

    if target_date is not None:
        idx_map = {str(ng["date"]): i for i, ng in enumerate(nights)}
        target_i = idx_map.get(str(target_date), len(nights) - 1)
    else:
        target_i = len(nights) - 1

    labeled_idx: list[int] = []
    labels: list[str] = []
    for i, ng in enumerate(nights):
        if i == target_i:
            continue
        tags = ng.get("tags") or []
        if tags:
            labeled_idx.append(i)
            labels.append(str(tags[0]))

    class_counts: dict[str, int] = {}
    for lbl in labels:
        class_counts[lbl] = class_counts.get(lbl, 0) + 1

    valid_classes = [c for c, cnt in class_counts.items() if cnt >= 4]
    if len(labeled_idx) < min_labeled or len(valid_classes) < 2:
        return {
            "ready": False,
            "n_labeled": len(labeled_idx),
            "min_labeled": min_labeled,
            "class_counts": class_counts,
            "message": (
                f"Needs {min_labeled} labeled past nights across at least 2 classes "
                f"(4+ each). Currently {len(labeled_idx)} labeled."
            ),
        }

    keep = [(i, lbl) for i, lbl in zip(labeled_idx, labels) if lbl in valid_classes]
    train_indices = [pair[0] for pair in keep]
    y = np.asarray([pair[1] for pair in keep])

    embs, engine = _extract_overnight_embeddings(nights, encoder=encoder)
    X_tr = embs[train_indices]
    X_te = embs[target_i : target_i + 1]

    # Honest leave one out accuracy inside labeled past nights.
    loo = LeaveOneOut()
    hits = 0
    for tr_i, va_i in loo.split(X_tr):
        sc = StandardScaler()
        x1 = sc.fit_transform(X_tr[tr_i])
        x2 = sc.transform(X_tr[va_i])
        clf_cv = LogisticRegression(max_iter=500, class_weight="balanced")
        clf_cv.fit(x1, y[tr_i])
        if clf_cv.predict(x2)[0] == y[va_i][0]:
            hits += 1
    loo_acc = hits / max(1, len(y))

    scaler = StandardScaler()
    clf = LogisticRegression(max_iter=500, class_weight="balanced")
    clf.fit(scaler.fit_transform(X_tr), y)
    probs_raw = clf.predict_proba(scaler.transform(X_te))[0]
    probs = [
        {"label": str(cls), "probability": round(float(p), 3)}
        for cls, p in sorted(zip(clf.classes_, probs_raw), key=lambda kv: -kv[1])
    ]

    return {
        "ready": True,
        "engine": engine,
        "n_labeled": len(y),
        "class_counts": {c: int(np.sum(y == c)) for c in sorted(set(y.tolist()))},
        "loo_accuracy": round(float(loo_acc), 3),
        "top_prompt": probs[0]["label"],
        "probabilities": probs,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "disclaimer": "Exploratory memory prompt trained only on your labeled nights; not a classifier or diagnosis.",
    }
