"""Local web application backend for Autonomic Studio.

Provides four privacy first workflows powered by unmodified Timestral-5M weights
and timestral-ops (with deterministic statistical fallbacks when torch, timestral,
or cached weights are unavailable):
  1. Blind morning check in with immutable local forecast storage and 1 to 5 rating gate.
  2. Retrospective wearable HRV history gap repair and simulated gap benchmarking.
  3. Contiguous stressor episode review using strictly causal 28 day z scores.
  4. Honest Journal: Garmin/Whoop imports, trend adjusted surprise associations, and
     nearest neighbor episode similarity via timestral-ops embeddings.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import secrets
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from autonomic.adapters import (
    WhoopOAuthConfig,
    build_whoop_auth_url,
    detect_and_parse_upload,
)
from autonomic.journal import (
    JournalStore,
    compute_journal_associations,
    find_similar_episodes,
    generate_demo_journal_bundle,
)
from autonomic.noop_connector import (
    MAX_ENCODED_BYTES,
    NoopPushReceiver,
    default_noop_db_path,
    detect_noop_sqlite,
    read_noop_sqlite,
)
from autonomic.overnight import (
    bin_noop_sleep_curves,
    generate_demo_overnight_curves,
    match_overnight_shapes,
    repair_overnight_curve,
    summarize_night_morphology,
    train_personal_overnight_adapter,
)
from autonomic.pilot import (
    PilotStore,
    forecast_multiday_trajectory,
    forecast_recovery_evening,
    parse_gadgetbridge_or_garmin_json,
    parse_generic_wearable_csv,
)
from autonomic.track_d_events import assign_contiguous_episodes

MODEL_REPO_ID = "mistralai/Timestral-5M"
MODEL_CACHE_DIRNAME = "models--mistralai--Timestral-5M"
REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


def _find_latest_snapshot_in_hub(hub_dir: Path) -> Path | None:
    snaps_root = hub_dir / MODEL_CACHE_DIRNAME / "snapshots"
    if not snaps_root.is_dir():
        return None
    candidates = [
        p
        for p in snaps_root.iterdir()
        if p.is_dir() and ((p / "config.json").exists() or any(p.glob("*.safetensors")))
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _resolve_model_source(cache_dir: Path, allow_download: bool = False) -> tuple[str | None, bool]:
    """Return (model_path_or_repo_id, local_files_only) checking custom and default HF caches."""
    search_roots = [cache_dir, Path.home() / ".cache" / "huggingface" / "hub"]
    for root in search_roots:
        snap = _find_latest_snapshot_in_hub(root)
        if snap is not None:
            return str(snap), True
    if allow_download:
        return MODEL_REPO_ID, False
    return None, True


@dataclass
class AutonomicAppState:
    """Thread safe state and lazy local model loader for Autonomic Studio."""

    pilot_dir: Path = field(default_factory=lambda: Path(".autonomic_pilot"))
    cache_dir: Path = field(default_factory=lambda: REPO_ROOT / ".cache" / "hf")
    enable_models: bool = True
    allow_download: bool = False

    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _forecaster: Any | None = field(default=None, init=False, repr=False)
    _forecaster_checked: bool = field(default=False, init=False, repr=False)
    _imputer: Any | None = field(default=None, init=False, repr=False)
    _imputer_checked: bool = field(default=False, init=False, repr=False)
    _encoder: Any | None = field(default=None, init=False, repr=False)
    _encoder_checked: bool = field(default=False, init=False, repr=False)

    def journal_store(self) -> JournalStore:
        return JournalStore(self.pilot_dir / "journal.db")

    def noop_receiver(self) -> NoopPushReceiver:
        return NoopPushReceiver(self.pilot_dir / "noop_push.db")

    def get_forecaster(self) -> Any | None:
        if not self.enable_models:
            return None
        with self._lock:
            if not self._forecaster_checked:
                self._forecaster_checked = True
                source, local_only = _resolve_model_source(self.cache_dir, allow_download=self.allow_download)
                if source is not None:
                    try:
                        from timestral import TimestralForecaster

                        self._forecaster = TimestralForecaster.from_pretrained(
                            source,
                            device="cpu",
                            cache_dir=str(self.cache_dir) if not local_only else None,
                            local_files_only=local_only,
                        )
                    except Exception:
                        self._forecaster = None
            return self._forecaster

    def get_imputer(self) -> Any | None:
        if not self.enable_models:
            return None
        with self._lock:
            if not self._imputer_checked:
                self._imputer_checked = True
                source, local_only = _resolve_model_source(self.cache_dir, allow_download=self.allow_download)
                if source is not None:
                    try:
                        from timestral_ops import TimestralImputer

                        self._imputer = TimestralImputer.from_pretrained(
                            source,
                            device="cpu",
                            cache_dir=str(self.cache_dir) if not local_only else None,
                            local_files_only=local_only,
                        )
                    except Exception:
                        self._imputer = None
            return self._imputer

    def get_encoder(self) -> Any | None:
        if not self.enable_models:
            return None
        with self._lock:
            if not self._encoder_checked:
                self._encoder_checked = True
                source, local_only = _resolve_model_source(self.cache_dir, allow_download=self.allow_download)
                if source is not None and local_only:
                    try:
                        from timestral_ops.encoder import TimestralEncoder

                        self._encoder = TimestralEncoder.from_pretrained(
                            source,
                            device="cpu",
                            local_files_only=True,
                        )
                    except Exception:
                        self._encoder = None
            return self._encoder

    def status(self) -> dict[str, Any]:
        source, local_only = _resolve_model_source(self.cache_dir, allow_download=self.allow_download)
        has_source = source is not None and self.enable_models
        has_timestral = False
        has_imputer = False
        if has_source:
            try:
                import timestral  # noqa: F401

                has_timestral = True
            except Exception:
                has_timestral = False
            try:
                import timestral_ops  # noqa: F401

                has_imputer = True
            except Exception:
                has_imputer = False

        store = PilotStore(self.pilot_dir)
        forecasts = store._read_jsonl(store.forecasts_path)
        ratings = store._read_jsonl(store.ratings_path)
        j_entries = self.journal_store().list_entries()
        whoop_cfg = WhoopOAuthConfig.from_env()
        return {
            "app": "Autonomic Studio",
            "mode": "timestral_5m_cpu" if has_timestral else "statistical_fallback",
            "weights_cached": source is not None and local_only,
            "allow_download": self.allow_download,
            "enable_models": self.enable_models,
            "forecaster_ready": has_timestral,
            "imputer_ready": has_imputer,
            "encoder_ready": has_imputer,
            "whoop_oauth_configured": whoop_cfg is not None,
            "pilot_forecasts_count": len(forecasts),
            "pilot_ratings_count": len(ratings),
            "journal_entries_count": len(j_entries),
            "pilot_dir": str(self.pilot_dir),
        }


def _clean_float(val: Any) -> float | None:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    return round(f, 3)


def df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Serialize normalized wearable DataFrame to JSON safe row dicts."""
    out: list[dict[str, Any]] = []
    if df.empty:
        return out
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()
    work = work.sort_values("date").reset_index(drop=True)
    for _, row in work.iterrows():
        ss = row.get("sleep_start")
        se = row.get("sleep_end")
        item: dict[str, Any] = {
            "date": str(row["date"].date()),
            "night_rmssd": _clean_float(row.get("night_rmssd")),
            "resting_hr": _clean_float(row.get("resting_hr")),
            "sleep_start": None if ss is None or str(ss).lower() in ("none", "nan", "nat", "") else str(ss),
            "sleep_end": None if se is None or str(se).lower() in ("none", "nan", "nat", "") else str(se),
            "workout_dur_min": _clean_float(row.get("workout_dur_min")),
        }
        for src_col in ("source", "rec_source"):
            if src_col in work.columns:
                sv = row.get(src_col)
                item[src_col] = None if sv is None or str(sv).lower() in ("none", "nan", "nat", "") else str(sv)
        for cov_col in ("sleep_duration", "sleep_efficiency", "steps", "daily_strain"):
            if cov_col in work.columns:
                item[cov_col] = _clean_float(row.get(cov_col))
        out.append(item)
    return out


def records_to_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert JSON row dicts into a sorted normalized daily DataFrame."""
    if not rows:
        return pd.DataFrame(
            columns=["date", "night_rmssd", "resting_hr", "sleep_start", "sleep_end", "workout_dur_min"]
        )
    df = pd.DataFrame(rows)
    if "date" not in df.columns:
        raise ValueError("Each row must include a 'date' field.")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    for col in ("night_rmssd", "resting_hr", "workout_dur_min"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    for cov_col in ("sleep_duration", "sleep_efficiency", "steps", "daily_strain"):
        if cov_col in df.columns:
            df[cov_col] = pd.to_numeric(df[cov_col], errors="coerce")
    for col in ("sleep_start", "sleep_end"):
        if col not in df.columns:
            df[col] = None
    return df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)


def generate_demo_athlete_df(n_days: int = 60, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic 60 day synthetic athlete series with a gap and illness dip."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-10-15", periods=n_days, freq="D")

    t = np.arange(n_days, dtype=float)
    seasonal_hrv = 3.2 * np.sin(2.0 * np.pi * t / 14.0)
    seasonal_hr = -1.1 * np.sin(2.0 * np.pi * t / 14.0)
    rmssd = 56.0 + seasonal_hrv + rng.normal(0.0, 3.6, size=n_days)
    rhr = 52.0 + seasonal_hr + rng.normal(0.0, 1.3, size=n_days)
    workout = np.where(t % 7 == 6, 0.0, np.clip(rng.normal(48.0, 18.0, size=n_days), 0.0, 110.0))

    # Realistic 4 day recovery dip (simulated illness episode around days 36 to 39)
    if n_days >= 42:
        rmssd[36:40] -= np.array([11.0, 16.5, 14.2, 8.5])
        rhr[36:40] += np.array([4.2, 6.8, 5.5, 3.0])
        workout[36:40] = 0.0

    # Mild 2 day travel/stress dip around days 49 to 50
    if n_days >= 52:
        rmssd[49:51] -= np.array([8.5, 7.2])
        rhr[49:51] += np.array([3.4, 2.8])

    # Realistic 4 day missing sensor gap (days 22 to 25)
    if n_days >= 28:
        rmssd[22:26] = np.nan
        rhr[22:26] = np.nan

    bedtimes = ["22:50" if int(i) % 3 == 0 else ("23:25" if int(i) % 3 == 1 else "23:10") for i in range(n_days)]
    waketimes = ["06:45" if int(i) % 2 == 0 else "07:10" for i in range(n_days)]

    return pd.DataFrame(
        {
            "date": dates,
            "night_rmssd": np.round(rmssd, 2),
            "resting_hr": np.round(rhr, 2),
            "sleep_start": bedtimes,
            "sleep_end": waketimes,
            "workout_dur_min": np.round(workout, 1),
        }
    )


def parse_uploaded_payload(filename: str, content: str) -> pd.DataFrame:
    """Parse uploaded CSV or Garmin/Gadgetbridge JSON content using existing pilot parsers."""
    suffix = Path(filename).suffix.lower()
    if suffix not in (".csv", ".json"):
        raise ValueError("Unsupported file type. Upload a .csv or .json file.")
    with tempfile.NamedTemporaryFile(mode="w", suffix=suffix, encoding="utf-8", delete=True) as tmp:
        tmp.write(content)
        tmp.flush()
        tmp_path = Path(tmp.name)
        if suffix == ".csv":
            return parse_generic_wearable_csv(tmp_path)
        return parse_gadgetbridge_or_garmin_json(tmp_path)


def _compute_history_ewma(df: pd.DataFrame, target_metric: str) -> list[dict[str, Any]]:
    if df.empty or target_metric not in df.columns:
        return []
    idx = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    s = pd.Series(
        pd.to_numeric(df[target_metric], errors="coerce").to_numpy(dtype=float),
        index=df["date"],
    )
    s = s.groupby(level=0).last().reindex(idx)
    ewma = s.ewm(span=7, min_periods=2, adjust=True).mean()
    tail_idx = idx[-30:]
    out: list[dict[str, Any]] = []
    for d in tail_idx:
        out.append(
            {
                "date": str(d.date()),
                "value": _clean_float(s.loc[d]),
                "ewma7": _clean_float(ewma.loc[d]),
            }
        )
    return out


def _statistical_fallback_interval(
    df: pd.DataFrame, target_metric: str
) -> tuple[float | None, float, float | None, float | None]:
    vals = pd.to_numeric(df[target_metric], errors="coerce").dropna().to_numpy(dtype=float)
    use_log = "rmssd" in target_metric.lower() or "hrv" in target_metric.lower()
    if len(vals) == 0:
        anchor = 54.0 if use_log else 56.0
        return None, anchor, None, None
    s = pd.Series(vals)
    ewma_val = float(s.ewm(span=7, min_periods=1, adjust=True).mean().iloc[-1])
    recent = vals[-28:]
    if len(recent) >= 5:
        spread = float(np.std(recent, ddof=1))
        half_w = 1.2816 * max(spread, 1.5 if use_log else 0.6)
        p10 = max(1.0, ewma_val - half_w) if use_log else ewma_val - half_w
        p90 = ewma_val + half_w
        return round(p10, 3), round(ewma_val, 3), round(p90, 3), round(ewma_val, 3)
    return None, round(ewma_val, 3), None, round(ewma_val, 3)


def run_blind_forecast(
    state: AutonomicAppState,
    rows: list[dict[str, Any]],
    target_metric: str = "night_rmssd",
) -> dict[str, Any]:
    """Generate and persist a locked forecast strictly hidden until morning rating."""
    if target_metric not in ("night_rmssd", "resting_hr"):
        raise ValueError("target_metric must be 'night_rmssd' or 'resting_hr'.")
    df = records_to_df(rows)
    if df.empty:
        raise ValueError("Load demo data or upload a CSV/JSON file before generating a forecast.")

    target_date = df["date"].max() + timedelta(days=1)
    d_str = str(target_date.date())
    store = PilotStore(state.pilot_dir)

    existing = [
        r
        for r in store._read_jsonl(store.forecasts_path)
        if r["target_date"] == d_str and r["target_metric"] == target_metric
    ]
    ratings = [r for r in store._read_jsonl(store.ratings_path) if r["target_date"] == d_str]
    history = _compute_history_ewma(df, target_metric)

    if existing:
        rec = existing[0]
        if ratings:
            revealed = store.get_revealable_forecast(d_str, target_metric)
            return {
                "locked": False,
                "already_existed": True,
                "forecast": revealed,
                "rating": ratings[-1],
                "latency_ms": 0.0,
                "history": history,
            }
        return {
            "locked": True,
            "already_existed": True,
            "forecast_id": rec["forecast_id"],
            "target_date": rec["target_date"],
            "target_metric": rec["target_metric"],
            "cutoff_ts": rec["cutoff_ts"],
            "mode": rec["mode"],
            "model_version": rec["model_version"],
            "prior_nights_count": rec["prior_nights_count"],
            "age_last_reading_days": rec["age_last_reading_days"],
            "source_switch_detected": bool(rec.get("source_switch_detected", False)),
            "latency_ms": 0.0,
            "history": history,
        }

    forecaster = state.get_forecaster()
    t0 = time.perf_counter()
    record = forecast_recovery_evening(
        df,
        target_date=target_date,
        target_metric=target_metric,
        forecaster=forecaster,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Provide calibrated statistical interval fallback when Timestral is disabled/missing.
    if forecaster is None and record.prior_nights_count >= 7:
        p10, p50, p90, ewma7 = _statistical_fallback_interval(df, target_metric)
        from dataclasses import replace

        record = replace(
            record,
            p10=p10,
            p50=p50,
            p90=p90,
            ewma7=ewma7,
            mode="ewma_interval_fallback",
            model_version="statistical_ewma7_interval_v1",
        )

    store.record_forecast(record)
    return {
        "locked": True,
        "already_existed": False,
        "forecast_id": record.forecast_id,
        "target_date": record.target_date,
        "target_metric": record.target_metric,
        "cutoff_ts": record.cutoff_ts,
        "mode": record.mode,
        "model_version": record.model_version,
        "prior_nights_count": record.prior_nights_count,
        "age_last_reading_days": record.age_last_reading_days,
        "source_switch_detected": bool(record.source_switch_detected),
        "latency_ms": latency_ms,
        "history": history,
    }


def submit_morning_rating(
    state: AutonomicAppState,
    target_date: str,
    rating: int,
    target_metric: str = "night_rmssd",
    notes: str = "",
) -> dict[str, Any]:
    """Record a 1 to 5 morning energy rating and unlock the saved forecast."""
    store = PilotStore(state.pilot_dir)
    rating_entry = store.record_morning_rating(target_date, int(rating), notes=notes)
    revealed = store.get_revealable_forecast(target_date, target_metric)
    return {
        "locked": False,
        "rating": rating_entry,
        "forecast": revealed,
        "pilot_forecasts_count": len(store._read_jsonl(store.forecasts_path)),
        "pilot_ratings_count": len(store._read_jsonl(store.ratings_path)),
    }


def _fallback_impute(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linear interpolation with local residual std band for offline CI fallback."""
    s = pd.Series(values, dtype=float)
    med = s.interpolate(method="linear", limit_direction="both").to_numpy(dtype=float)
    obs = values[np.isfinite(values)]
    if len(obs) >= 3:
        diffs = np.diff(obs)
        sigma = float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else float(np.std(obs, ddof=1))
    else:
        sigma = 2.0
    sigma = max(sigma, 1.0)
    # Widen uncertainty slightly in the center of missing runs.
    dist = np.zeros(len(values), dtype=float)
    obs_idx = np.where(np.isfinite(values))[0]
    if len(obs_idx) > 0:
        for i in range(len(values)):
            if not np.isfinite(values[i]):
                dist[i] = float(np.min(np.abs(obs_idx - i)))
    half = 1.2816 * sigma * np.sqrt(1.0 + 0.15 * dist)
    return med - half, med, med + half


def run_gap_repair(
    state: AutonomicAppState,
    rows: list[dict[str, Any]],
    metric: str = "night_rmssd",
    simulate_gap_len: int | None = None,
) -> dict[str, Any]:
    """Repair real interior missing gaps or run a simulated gap benchmark."""
    if metric not in ("night_rmssd", "resting_hr"):
        raise ValueError("metric must be 'night_rmssd' or 'resting_hr'.")
    df = records_to_df(rows)
    if len(df) < 10:
        raise ValueError("Need at least 10 days of history for gap repair.")

    idx = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    s_raw = pd.Series(
        pd.to_numeric(df[metric], errors="coerce").to_numpy(dtype=float),
        index=df["date"],
    )
    s_raw = s_raw.groupby(level=0).last().reindex(idx)
    values = s_raw.to_numpy(dtype=float)

    truth_vals: dict[int, float] = {}
    sim_range: list[int] | None = None
    work_vals = values.copy()

    if simulate_gap_len is not None:
        g_len = max(2, min(10, int(simulate_gap_len)))
        # Choose a clean interior window ending roughly 70% into the series.
        target_end = int(len(work_vals) * 0.72)
        chosen: tuple[int, int] | None = None
        for offset in range(len(work_vals)):
            for sign in (1, -1):
                g1 = target_end + sign * offset
                g0 = g1 - g_len
                if g0 >= 5 and g1 <= len(work_vals) - 4:
                    if np.all(np.isfinite(work_vals[g0:g1])) and np.isfinite(work_vals[g0 - 1]) and np.isfinite(
                        work_vals[g1]
                    ):
                        chosen = (g0, g1)
                        break
            if chosen is not None:
                break
        if chosen is None:
            raise ValueError("Could not find a clean observed interior window to simulate a gap.")
        g0, g1 = chosen
        sim_range = [g0, g1]
        for k in range(g0, g1):
            truth_vals[k] = float(work_vals[k])
        work_vals[g0:g1] = np.nan

    s_work = pd.Series(work_vals, dtype=float)
    lin = s_work.interpolate(method="linear", limit_direction="both").to_numpy(dtype=float)
    ff = s_work.ffill().bfill().to_numpy(dtype=float)

    imputer = state.get_imputer()
    t0 = time.perf_counter()
    if imputer is not None and np.sum(~np.isfinite(work_vals)) > 0:
        out = imputer.impute(work_vals, direction="bidirectional")
        q_levels = [float(x) for x in out.quantile_levels]
        q_arr = np.asarray(out.quantiles, dtype=float)
        i10 = int(np.argmin([abs(lv - 0.1) for lv in q_levels]))
        i90 = int(np.argmin([abs(lv - 0.9) for lv in q_levels]))
        p10 = q_arr[:, i10]
        p50 = np.asarray(out.filled_median, dtype=float)
        p90 = q_arr[:, i90]
        engine = "timestral_imputer_bidirectional"
    elif np.sum(~np.isfinite(work_vals)) > 0:
        p10, p50, p90 = _fallback_impute(work_vals)
        engine = "linear_uncertainty_fallback"
    else:
        p10, p50, p90 = work_vals.copy(), work_vals.copy(), work_vals.copy()
        engine = "no_gaps_detected"
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    missing_mask = ~np.isfinite(work_vals)
    points: list[dict[str, Any]] = []
    csv_buf = io.StringIO()
    csv_buf.write("date,observed,is_imputed,imputed_p10,imputed_p50,imputed_p90,linear_baseline\n")
    for i, d in enumerate(idx):
        d_str = str(d.date())
        is_imp = bool(missing_mask[i])
        obs = None if is_imp else _clean_float(work_vals[i])
        t_val = _clean_float(truth_vals.get(i))
        imp10 = _clean_float(p10[i]) if is_imp else obs
        imp50 = _clean_float(p50[i]) if is_imp else obs
        imp90 = _clean_float(p90[i]) if is_imp else obs
        lin_v = _clean_float(lin[i])
        points.append(
            {
                "date": d_str,
                "observed": obs,
                "truth": t_val,
                "is_imputed": is_imp,
                "p10": imp10,
                "p50": imp50,
                "p90": imp90,
                "linear": lin_v,
            }
        )
        csv_buf.write(
            f"{d_str},{'' if obs is None else obs},{int(is_imp)},"
            f"{'' if imp10 is None else imp10},{'' if imp50 is None else imp50},"
            f"{'' if imp90 is None else imp90},{'' if lin_v is None else lin_v}\n"
        )

    metrics: dict[str, Any] | None = None
    if sim_range is not None and truth_vals:
        idxs = sorted(truth_vals.keys())
        y_true = np.array([truth_vals[k] for k in idxs], dtype=float)
        y_imp = p50[idxs]
        y_lin = lin[idxs]
        y_ff = ff[idxs]
        y_lo = p10[idxs]
        y_hi = p90[idxs]
        metrics = {
            "gap_len_days": len(idxs),
            "gap_start": str(idx[idxs[0]].date()),
            "gap_end": str(idx[idxs[-1]].date()),
            "imputer_mae": round(float(np.mean(np.abs(y_imp - y_true))), 3),
            "linear_mae": round(float(np.mean(np.abs(y_lin - y_true))), 3),
            "ffill_mae": round(float(np.mean(np.abs(y_ff - y_true))), 3),
            "coverage_80": round(float(np.mean((y_true >= y_lo) & (y_true <= y_hi))), 3),
        }

    return {
        "metric": metric,
        "engine": engine,
        "latency_ms": latency_ms,
        "imputed_days_count": int(np.sum(missing_mask)),
        "simulated": sim_range is not None,
        "metrics": metrics,
        "points": points,
        "csv": csv_buf.getvalue(),
    }


def run_episode_review(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Detect contiguous stressor dip episodes using strictly causal 28 day z scores."""
    df = records_to_df(rows)
    if len(df) < 10:
        raise ValueError("Need at least 10 days of history for episode review.")

    idx = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    work = df.set_index("date").reindex(idx)
    rmssd = pd.to_numeric(work["night_rmssd"], errors="coerce").to_numpy(dtype=float)
    rhr = pd.to_numeric(work["resting_hr"], errors="coerce").to_numpy(dtype=float)

    rmssd_z = np.full(len(idx), np.nan, dtype=float)
    rhr_z = np.full(len(idx), np.nan, dtype=float)
    flags = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        lo = max(0, i - 28)
        hist_h = rmssd[lo:i]
        fin_h = hist_h[np.isfinite(hist_h)]
        if len(fin_h) >= 7 and np.isfinite(rmssd[i]):
            med_h = float(np.median(fin_h))
            std_h = max(float(np.std(fin_h, ddof=1)), 1.0)
            rmssd_z[i] = (rmssd[i] - med_h) / std_h

        hist_r = rhr[lo:i]
        fin_r = hist_r[np.isfinite(hist_r)]
        if len(fin_r) >= 7 and np.isfinite(rhr[i]):
            med_r = float(np.median(fin_r))
            std_r = max(float(np.std(fin_r, ddof=1)), 0.5)
            rhr_z[i] = (rhr[i] - med_r) / std_r

        low_hrv = np.isfinite(rmssd_z[i]) and rmssd_z[i] <= -1.5
        high_rhr = np.isfinite(rhr_z[i]) and rhr_z[i] >= 1.5
        flags[i] = bool(low_hrv or high_rhr)

    label_series = pd.Series(["flagged" if f else "normal" for f in flags])
    ep_ids = assign_contiguous_episodes(pd.Series(idx), label_series)

    episodes: list[dict[str, Any]] = []
    for eid in sorted(set(int(x) for x in ep_ids)):
        mask = (ep_ids == eid) & flags
        if not np.any(mask):
            continue
        pos = np.where(mask)[0]
        hz = rmssd_z[pos]
        rz = rhr_z[pos]
        nadir_h = _clean_float(np.nanmin(hz)) if np.any(np.isfinite(hz)) else None
        peak_r = _clean_float(np.nanmax(rz)) if np.any(np.isfinite(rz)) else None
        if nadir_h is not None and nadir_h <= -2.0 and peak_r is not None and peak_r >= 2.0:
            pattern = "Sustained dip (strong HRV drop and elevated HR)"
        elif len(pos) >= 3:
            pattern = "Multi day recovery strain"
        else:
            pattern = "Brief single or two day deviation"
        episodes.append(
            {
                "episode_id": int(eid),
                "start_date": str(idx[pos[0]].date()),
                "end_date": str(idx[pos[-1]].date()),
                "duration_days": int(len(pos)),
                "nadir_rmssd_z": nadir_h,
                "peak_rhr_z": peak_r,
                "pattern": pattern,
            }
        )

    series = [
        {
            "date": str(idx[i].date()),
            "night_rmssd": _clean_float(rmssd[i]),
            "resting_hr": _clean_float(rhr[i]),
            "rmssd_z": _clean_float(rmssd_z[i]),
            "rhr_z": _clean_float(rhr_z[i]),
            "flagged": bool(flags[i]),
        }
        for i in range(len(idx))
    ]
    return {
        "n_days": len(idx),
        "flagged_days": int(np.sum(flags)),
        "method": "Causal 28 day median z score (HRV <= -1.5 or RHR >= +1.5)",
        "episodes": episodes,
        "series": series,
    }


def make_handler(state: AutonomicAppState) -> type[BaseHTTPRequestHandler]:
    """Create an HTTP handler bound to the provided AutonomicAppState."""

    class AutonomicHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            if length > 20 * 1024 * 1024:
                raise ValueError("Payload exceeds 20 MB limit.")
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/" or path == "/index.html":
                if not STATIC_INDEX.exists():
                    self._send_json({"error": "Frontend asset not found."}, HTTPStatus.NOT_FOUND)
                    return
                html = STATIC_INDEX.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return
            if path == "/api/status":
                self._send_json(state.status())
                return
            if path == "/api/noop/status":
                local_info = detect_noop_sqlite()
                push_info = state.noop_receiver().status()
                self._send_json(
                    {
                        "local_sqlite": local_info,
                        "push_path": "/api/noop/push",
                        **push_info,
                    }
                )
                return
            if path == "/api/noop/push":
                code, payload = state.noop_receiver().handle_capabilities(
                    auth_header=self.headers.get("Authorization"),
                    accept_version_header=self.headers.get("NOOP-Push-Accept-Version"),
                )
                self._send_json(payload, HTTPStatus(code))
                return
            if path == "/api/whoop/status":
                cfg = WhoopOAuthConfig.from_env()
                if cfg is not None:
                    auth_url = build_whoop_auth_url(cfg, secrets.token_urlsafe(16))
                    self._send_json(
                        {
                            "configured": True,
                            "auth_url": auth_url,
                            "redirect_uri": cfg.redirect_uri,
                            "message": "Whoop OAuth2 credentials detected. Ready to connect.",
                        }
                    )
                else:
                    self._send_json(
                        {
                            "configured": False,
                            "auth_url": None,
                            "message": (
                                "Set WHOOP_CLIENT_ID and WHOOP_CLIENT_SECRET for live OAuth2 sync, "
                                "or upload physiological_cycles.csv and journal_entries.csv directly."
                            ),
                        }
                    )
                return
            if path == "/api/demo":
                df, demo_entries = generate_demo_journal_bundle(n_days=90, seed=42)
                self._send_json(
                    {
                        "name": "Synthetic 90 day Garmin/Whoop athlete",
                        "source": "demo",
                        "rows": df_to_records(df),
                        "journal_entries": demo_entries,
                    }
                )
                return
            self._send_json({"error": f"Unknown route: {path}"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/api/noop/push":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(
                        {"type": "error", "protocolVersion": "1.0", "code": "invalid_content_length"},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                if length < 0:
                    self._send_json(
                        {"type": "error", "protocolVersion": "1.0", "code": "invalid_content_length"},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                if length > MAX_ENCODED_BYTES:
                    self._send_json(
                        {"type": "error", "protocolVersion": "1.0", "code": "payload_too_large"},
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    )
                    return
                raw_body = self.rfile.read(length) if length > 0 else b""
                code, payload = state.noop_receiver().handle_push_batch(
                    auth_header=self.headers.get("Authorization"),
                    raw_body=raw_body,
                    content_encoding=self.headers.get("Content-Encoding"),
                )
                self._send_json(payload, HTTPStatus(code))
                return
            try:
                body = self._read_json()
                if path == "/api/noop/connect-sqlite":
                    raw_p = body.get("path")
                    target_p = Path(str(raw_p)).expanduser() if raw_p else default_noop_db_path()
                    dev_filter = str(body["device_id"]) if body.get("device_id") else None
                    bundle = read_noop_sqlite(target_p, device_id=dev_filter)
                    if bundle["journal_entries"]:
                        state.journal_store().upsert_many(bundle["journal_entries"])
                    self._send_json(
                        {
                            "name": f"NOOP SQLite ({target_p.name})",
                            "source": bundle["source"],
                            "devices": bundle["devices"],
                            "rows": df_to_records(bundle["df"]),
                            "journal_entries": state.journal_store().list_entries(),
                        }
                    )
                    return
                if path == "/api/noop/upload-sqlite":
                    fname = str(body.get("filename", "whoop.sqlite"))
                    b64 = str(body.get("content_base64", ""))
                    if not b64:
                        raise ValueError("Missing content_base64 payload for SQLite upload.")
                    raw_bytes = base64.b64decode(b64, validate=True)
                    if len(raw_bytes) > 50 * 1024 * 1024:
                        raise ValueError("SQLite file exceeds 50 MB limit.")
                    suffix = Path(fname).suffix.lower()
                    if suffix not in (".sqlite", ".db"):
                        raise ValueError("Unsupported SQLite extension. Upload a .sqlite or .db file.")
                    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
                        tmp.write(raw_bytes)
                        tmp.flush()
                        bundle = read_noop_sqlite(Path(tmp.name))
                    if bundle["journal_entries"]:
                        state.journal_store().upsert_many(bundle["journal_entries"])
                    self._send_json(
                        {
                            "name": f"NOOP SQLite ({fname})",
                            "source": bundle["source"],
                            "devices": bundle["devices"],
                            "rows": df_to_records(bundle["df"]),
                            "journal_entries": state.journal_store().list_entries(),
                        }
                    )
                    return
                if path == "/api/noop/load-pushed":
                    dev_filter = str(body["device_id"]) if body.get("device_id") else None
                    bundle = state.noop_receiver().load_canonical_dataset(device_id=dev_filter)
                    if bundle["journal_entries"]:
                        state.journal_store().upsert_many(bundle["journal_entries"])
                    self._send_json(
                        {
                            "name": "NOOP Push Receiver (v1.0)",
                            "source": bundle["source"],
                            "devices": bundle["devices"],
                            "rows": df_to_records(bundle["df"]),
                            "journal_entries": state.journal_store().list_entries(),
                        }
                    )
                    return
                if path == "/api/parse":
                    fname = str(body.get("filename", ""))
                    content = str(body.get("content", ""))
                    parsed = detect_and_parse_upload(fname, content)
                    if parsed["kind"] == "journal":
                        entries = parsed["entries"]
                        added = state.journal_store().upsert_many(entries)
                        self._send_json(
                            {
                                "kind": "journal",
                                "name": fname,
                                "source": parsed["source"],
                                "imported_count": added,
                                "journal_entries": state.journal_store().list_entries(),
                            }
                        )
                        return
                    self._send_json(
                        {
                            "kind": "physiology",
                            "name": fname,
                            "source": parsed["source"],
                            "rows": df_to_records(parsed["df"]),
                        }
                    )
                    return
                if path == "/api/journal/tag":
                    entry = state.journal_store().upsert_entry(
                        date=str(body.get("date", "")),
                        tag=str(body.get("tag", "")),
                        value=int(body.get("value", 1)),
                        notes=str(body.get("notes", "")),
                        source="manual",
                    )
                    self._send_json(
                        {
                            "entry": entry,
                            "journal_entries": state.journal_store().list_entries(),
                        }
                    )
                    return
                if path == "/api/journal/associations":
                    df = records_to_df(list(body.get("rows", [])))
                    entries = list(body.get("journal_entries", []))
                    # Merge persisted manual tags if caller passed none or wants combined view.
                    persisted = state.journal_store().list_entries()
                    combined_map: dict[tuple[str, str], dict[str, Any]] = {}
                    for e in entries + persisted:
                        combined_map[(str(e["date"]), str(e["tag"]))] = e
                    res = compute_journal_associations(
                        df,
                        list(combined_map.values()),
                        forecaster=state.get_forecaster(),
                        min_samples=int(body.get("min_samples", 5)),
                        include_auto_effort=bool(body.get("include_auto_effort", True)),
                    )
                    self._send_json(res)
                    return
                if path == "/api/journal/similar":
                    df = records_to_df(list(body.get("rows", [])))
                    entries = list(body.get("journal_entries", []))
                    persisted = state.journal_store().list_entries()
                    combined_map = {(str(e["date"]), str(e["tag"])): e for e in entries + persisted}
                    t_date = body.get("target_date")
                    res = find_similar_episodes(
                        df,
                        list(combined_map.values()),
                        target_date=str(t_date) if t_date else None,
                        encoder=state.get_encoder(),
                    )
                    self._send_json(res)
                    return
                if path == "/api/trajectory":
                    df = records_to_df(list(body.get("rows", [])))
                    metric = str(body.get("target_metric", "night_rmssd"))
                    if metric not in ("night_rmssd", "resting_hr"):
                        raise ValueError("target_metric must be 'night_rmssd' or 'resting_hr'.")
                    raw_h = int(body.get("horizon", 5))
                    horizon = max(1, min(raw_h, 7))
                    res = forecast_multiday_trajectory(
                        df,
                        target_metric=metric,
                        horizon=horizon,
                        forecaster=state.get_forecaster(),
                    )
                    self._send_json(res)
                    return
                if path == "/api/overnight/analyze":
                    mode = str(body.get("mode", "demo"))
                    if mode == "noop_sqlite":
                        raw_p = body.get("noop_db_path")
                        target_p = Path(str(raw_p)).expanduser() if raw_p else default_noop_db_path()
                        nights = bin_noop_sleep_curves(target_p, max_nights=30)
                        source_label = "noop_sqlite_raw"
                    else:
                        nights = generate_demo_overnight_curves(n_nights=24, seed=42)
                        source_label = "demo_overnight"
                    if not nights:
                        raise ValueError("No overnight sleep sessions with raw HR/RR curves found.")

                    t_date = body.get("target_date")
                    if t_date:
                        idx_map = {str(ng["date"]): i for i, ng in enumerate(nights)}
                        sel_i = idx_map.get(str(t_date), len(nights) - 1)
                    else:
                        sel_i = len(nights) - 1
                    sel_ng = nights[sel_i]
                    metric = str(body.get("metric", "hr"))
                    if metric not in ("hr", "rmssd"):
                        raise ValueError("metric must be 'hr' or 'rmssd'.")
                    sim_bins_raw = body.get("simulate_gap_bins")
                    sim_bins = int(sim_bins_raw) if sim_bins_raw is not None else None

                    hr_arr = np.asarray([np.nan if v is None else float(v) for v in sel_ng["hr"]], dtype=float)
                    rm_arr = np.asarray([np.nan if v is None else float(v) for v in sel_ng["rmssd"]], dtype=float)
                    morph = summarize_night_morphology(hr_arr, rm_arr)
                    repaired = repair_overnight_curve(
                        hr_arr if metric == "hr" else rm_arr,
                        imputer=state.get_imputer(),
                        simulate_gap_bins=sim_bins,
                    )
                    encoder = state.get_encoder()
                    shape_matches = match_overnight_shapes(
                        nights, target_date=str(sel_ng["date"]), encoder=encoder, top_k=3
                    )
                    adapter = train_personal_overnight_adapter(
                        nights, target_date=str(sel_ng["date"]), encoder=encoder, min_labeled=12
                    )
                    self._send_json(
                        {
                            "source": source_label,
                            "metric": metric,
                            "nights": [
                                {"date": ng["date"], "tags": ng.get("tags", []), "n_bins": len(ng["hr"])}
                                for ng in nights
                            ],
                            "selected": {
                                "date": sel_ng["date"],
                                "tags": sel_ng.get("tags", []),
                                "bin_minutes": sel_ng.get("bin_minutes", 5),
                                "hr": sel_ng["hr"],
                                "rmssd": sel_ng["rmssd"],
                            },
                            "morphology": morph,
                            "repair": repaired,
                            "shape_matches": shape_matches,
                            "personal_adapter": adapter,
                        }
                    )
                    return
                if path == "/api/forecast":
                    res = run_blind_forecast(
                        state,
                        list(body.get("rows", [])),
                        target_metric=str(body.get("target_metric", "night_rmssd")),
                    )
                    self._send_json(res)
                    return
                if path == "/api/rate":
                    res = submit_morning_rating(
                        state,
                        target_date=str(body.get("target_date", "")),
                        rating=int(body.get("rating", 0)),
                        target_metric=str(body.get("target_metric", "night_rmssd")),
                        notes=str(body.get("notes", "")),
                    )
                    self._send_json(res)
                    return
                if path == "/api/purge":
                    PilotStore(state.pilot_dir).purge_all()
                    state.journal_store().purge_all()
                    state.noop_receiver().purge_all()
                    self._send_json({"purged": True, **state.status()})
                    return
                if path == "/api/repair":
                    sim = body.get("simulate_gap_len")
                    sim_int = int(sim) if sim is not None else None
                    res = run_gap_repair(
                        state,
                        list(body.get("rows", [])),
                        metric=str(body.get("metric", "night_rmssd")),
                        simulate_gap_len=sim_int,
                    )
                    self._send_json(res)
                    return
                if path == "/api/episodes":
                    res = run_episode_review(list(body.get("rows", [])))
                    self._send_json(res)
                    return
                self._send_json({"error": f"Unknown route: {path}"}, HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError, PermissionError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": f"Server error: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return AutonomicHandler


def build_server(host: str, port: int, state: AutonomicAppState) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(state))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Autonomic Studio local web app.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host address.")
    parser.add_argument("--port", type=int, default=8765, help="Bind port number.")
    parser.add_argument("--pilot-dir", default=".autonomic_pilot", help="Directory for local JSONL pilot logs.")
    parser.add_argument("--cache-dir", default=str(REPO_ROOT / ".cache" / "hf"), help="Hugging Face cache directory.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download Timestral-5M weights from Hugging Face if not cached locally.",
    )
    parser.add_argument(
        "--no-models",
        action="store_true",
        help="Use fast statistical fallback without loading weights.",
    )
    args = parser.parse_args(argv)

    state = AutonomicAppState(
        pilot_dir=Path(args.pilot_dir),
        cache_dir=Path(args.cache_dir),
        enable_models=not args.no_models,
        allow_download=bool(args.download),
    )
    server = build_server(args.host, args.port, state)
    info = state.status()
    print(f"Autonomic Studio running at http://{args.host}:{args.port} (engine: {info['mode']})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Autonomic Studio.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
