"""Local first personal pilot engine for open source wearable recovery forecasting.

Features:
* Parsers for generic wearable CSV exports and Gadgetbridge/Garmin JSON exports.
* Bedtime relative evening cutoff calculation (strictly causal from past sleep onsets).
* Silent evening forecast generator using Timestral-5M (raw space default, causal past
  covariates for noisy HRV targets, optional Chronos-Bolt-Mini 0.70/0.30 quantile blend,
  causal adaptive shrinkage toward med7, and device provenance switch detection).
* Append only local JSONL store enforcing:
    1. Immutable forecast records (no overwrite for the same target date).
    2. Morning 1 to 5 subjective readiness rating gate BEFORE revealing the forecast.
    3. Straightforward full local deletion via `purge_all()`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MODEL_VERSION_TIMESTRAL = "mistralai/Timestral-5M@bdd20cfc15a3"
MODEL_VERSION_ENSEMBLE = "timestral_5m_070_chronos_bolt_mini_030"
MODEL_VERSION_COLD_START = "cold_start_shrinkage_v1"

HRV_PAST_COVARIATE_COLS = (
    "resting_hr",
    "nremhr",
    "steps",
    "sleep_duration",
    "very_active_minutes",
    "sleep_efficiency",
    "workout_dur_min",
)


def blend_quantile_forecasts(
    ts_q: tuple[float, float, float],
    cb_q: tuple[float, float, float],
    ts_weight: float = 0.70,
) -> tuple[float, float, float]:
    """Blend (p10, p50, p90) quantile triplets from Timestral and Chronos Bolt Mini."""
    cb_weight = 1.0 - ts_weight
    return (
        ts_weight * ts_q[0] + cb_weight * cb_q[0],
        ts_weight * ts_q[1] + cb_weight * cb_q[1],
        ts_weight * ts_q[2] + cb_weight * cb_q[2],
    )


def _detect_source_switch(past: pd.DataFrame) -> bool:
    """Return True if rec_source or source changed across the last two non null entries."""
    for col in ("rec_source", "source"):
        if col not in past.columns:
            continue
        vals: list[str] = []
        for raw in past[col].tolist():
            if raw is None or (isinstance(raw, float) and not np.isfinite(raw)):
                continue
            s = str(raw).strip().lower()
            if s in ("", "none", "nan", "nat"):
                continue
            vals.append(s)
        if len(vals) >= 2 and vals[-1] != vals[-2]:
            return True
    return False


def _assemble_past_covariates(
    past: pd.DataFrame,
    daily_idx: pd.DatetimeIndex,
    context_len: int,
    min_finite: int = 7,
) -> np.ndarray | None:
    """Build strictly causal (1, K, context_len) past covariates aligned to daily_idx."""
    if past.empty or len(daily_idx) == 0:
        return None
    dates_norm = pd.to_datetime(past["date"]).dt.normalize()
    arrays: list[np.ndarray] = []
    for col in HRV_PAST_COVARIATE_COLS:
        if col not in past.columns:
            continue
        c_vals = pd.to_numeric(past[col], errors="coerce").to_numpy(dtype=float)
        ser = pd.Series(c_vals, index=dates_norm).groupby(level=0).last().reindex(daily_idx)
        arr = ser.to_numpy(dtype=float)[-context_len:]
        if int(np.sum(np.isfinite(arr))) >= min_finite:
            arrays.append(arr)
    if not arrays:
        return None
    return np.stack(arrays, axis=0)[np.newaxis, :, :]


def _apply_causal_adaptive_shrinkage(
    v10: float,
    v50: float,
    v90: float,
    ctx: np.ndarray,
    age_last: int | None,
) -> tuple[float, float, float]:
    """Shrink median toward recent med7 on sparse or post gap contexts while preserving width."""
    n_valid_ctx = int(np.sum(np.isfinite(ctx)))
    recent7 = ctx[-7:]
    fin7 = recent7[np.isfinite(recent7)]
    if len(fin7) == 0:
        return v10, v50, v90
    med7 = float(np.median(fin7))
    age_factor = 0.7 if (age_last is not None and age_last >= 2) else 1.0
    w = (n_valid_ctx / (n_valid_ctx + 10.0)) * age_factor
    v50_shrunk = w * v50 + (1.0 - w) * med7
    delta = v50_shrunk - v50
    return v10 + delta, v50_shrunk, v90 + delta


@dataclass(frozen=True)
class ForecastRecord:
    """Immutable daily silent forecast saved at the evening cutoff."""

    forecast_id: str
    target_date: str  # YYYY-MM-DD (wake date of the upcoming night)
    cutoff_ts: str  # ISO local timestamp
    created_at_utc: str
    target_metric: str  # e.g. 'night_rmssd' or 'resting_hr'
    model_version: str
    mode: str  # 'timestral_5m', 'timestral_chronos_ensemble', or 'cold_start'
    p10: float | None
    p50: float
    p90: float | None
    ewma7: float | None
    age_last_reading_days: int | None
    prior_nights_count: int
    missing_fields: list[str]
    sync_state: str
    revealed: bool = False
    source_switch_detected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_generic_wearable_csv(path: Path) -> pd.DataFrame:
    """Normalize a wearable daily summary CSV into a standard schema.

    Accepts flexible column aliases without mutating the source file:
    date, night_rmssd / hrv_rmssd / hrv, resting_hr / mean_hr / rhr,
    sleep_start, sleep_end, workout_dur_min.
    """
    df = pd.read_csv(path)
    col_map = {c.lower().strip(): c for c in df.columns}

    def pick(aliases: tuple[str, ...]) -> pd.Series | None:
        for a in aliases:
            if a in col_map:
                return df[col_map[a]]
        return None

    date_s = pick(("date", "wake_date", "calendar_date", "day"))
    if date_s is None:
        raise ValueError(f"No date column found in {path}; columns={list(df.columns)}")

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(date_s).dt.normalize()

    hrv_s = pick(("night_rmssd", "hrv_rmssd", "rmssd", "overnight_hrv", "hrv"))
    out["night_rmssd"] = pd.to_numeric(hrv_s, errors="coerce") if hrv_s is not None else np.nan

    hr_s = pick(("resting_hr", "mean_hr", "rhr", "night_hr", "avg_sleep_hr"))
    out["resting_hr"] = pd.to_numeric(hr_s, errors="coerce") if hr_s is not None else np.nan

    ss = pick(("sleep_start", "bedtime", "sleep_onset"))
    se = pick(("sleep_end", "wake_time", "sleep_offset"))
    out["sleep_start"] = ss.astype(str) if ss is not None else None
    out["sleep_end"] = se.astype(str) if se is not None else None

    wd = pick(("workout_dur_min", "exercise_min", "training_min"))
    out["workout_dur_min"] = pd.to_numeric(wd, errors="coerce") if wd is not None else np.nan

    out = out.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    return out


def parse_gadgetbridge_or_garmin_json(path: Path) -> pd.DataFrame:
    """Normalize a Gadgetbridge or Garmin-style JSON list export into standard daily rows."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        # Support wrapper dicts such as {"daily": [...]} or {"records": [...]}
        for key in ("daily", "records", "sleep", "data", "items"):
            if key in raw and isinstance(raw[key], list):
                raw = raw[key]
                break
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON array or wrapped list in {path}")

    rows = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        d_val = item.get("date") or item.get("calendarDate") or item.get("wakeDate") or item.get("timestamp")
        if not d_val:
            continue
        hrv_val = (
            item.get("night_rmssd")
            or item.get("hrv_rmssd")
            or item.get("lastNightAvg")
            or item.get("avgOvernightHrv")
            or item.get("rmssd")
        )
        hr_val = item.get("resting_hr") or item.get("restingHeartRate") or item.get("mean_hr") or item.get("avgSleepHr")
        rows.append(
            {
                "date": pd.to_datetime(d_val).normalize(),
                "night_rmssd": pd.to_numeric(hrv_val, errors="coerce") if hrv_val is not None else np.nan,
                "resting_hr": pd.to_numeric(hr_val, errors="coerce") if hr_val is not None else np.nan,
                "sleep_start": item.get("sleep_start") or item.get("sleepStartTimestampLocal"),
                "sleep_end": item.get("sleep_end") or item.get("sleepEndTimestampLocal"),
                "workout_dur_min": pd.to_numeric(item.get("workout_dur_min"), errors="coerce")
                if item.get("workout_dur_min") is not None
                else np.nan,
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=["date", "night_rmssd", "resting_hr", "sleep_start", "sleep_end", "workout_dur_min"]
        )
    return pd.DataFrame(rows).sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)


def _clock_to_evening_minutes(ts_str: str) -> float | None:
    """Convert a sleep onset timestamp or HH:MM clock into minutes since 12:00 noon.

    Examples:
      22:30 -> +630 min (10.5 hours after noon)
      00:45 -> +765 min (12.75 hours after noon, past midnight)
      20:00 -> +480 min
    """
    if ts_str is None or str(ts_str).lower() in ("none", "nan", "nat", ""):
        return None
    s = str(ts_str).strip()
    try:
        dt = pd.to_datetime(s)
        total_min = dt.hour * 60.0 + dt.minute + dt.second / 60.0
    except Exception:
        parts = s.split(":")
        if len(parts) < 2:
            return None
        try:
            total_min = float(parts[0]) * 60.0 + float(parts[1])
        except ValueError:
            return None
    # Shift hours [00:00..11:59] past midnight (+24h) relative to 12:00 noon
    if total_min < 12.0 * 60.0:
        total_min += 24.0 * 60.0
    return total_min - 12.0 * 60.0


def compute_bedtime_cutoff(
    sleep_history_df: pd.DataFrame,
    as_of_date: pd.Timestamp,
    lead_hours: float = 2.0,
    fallback_hour: int = 20,
    lookback_days: int = 14,
    min_nights: int = 3,
) -> pd.Timestamp:
    """Compute a strictly causal bedtime-relative evening cutoff timestamp for `as_of_date`.

    Uses only sleep onset records with `date < as_of_date`.
    Addresses the BUT CGM finding that 68.9% of days contain meals at or after 20:00.
    """
    evening_day = pd.Timestamp(as_of_date).normalize() - timedelta(days=1)
    default_cutoff = evening_day + timedelta(hours=fallback_hour)
    if sleep_history_df.empty or "sleep_start" not in sleep_history_df.columns:
        return default_cutoff

    past = sleep_history_df[
        pd.to_datetime(sleep_history_df["date"]).dt.normalize() < pd.Timestamp(as_of_date).normalize()
    ].copy()
    past = past.tail(lookback_days)
    mins = [m for m in (_clock_to_evening_minutes(x) for x in past["sleep_start"]) if m is not None]
    if len(mins) < min_nights:
        return default_cutoff

    median_onset_min_after_noon = float(np.median(mins))
    cutoff_min_after_noon = median_onset_min_after_noon - lead_hours * 60.0
    # Clamp sensibly between 18:00 (360 min after noon) and 23:30 (690 min after noon)
    cutoff_min_after_noon = max(360.0, min(690.0, cutoff_min_after_noon))
    return evening_day + timedelta(hours=12) + timedelta(minutes=cutoff_min_after_noon)


def forecast_recovery_evening(
    history_df: pd.DataFrame,
    target_date: pd.Timestamp,
    target_metric: str = "night_rmssd",
    forecaster: Any | None = None,
    cold_start_pop_prior: float | None = None,
    daytime_phys_estimate: float | None = None,
    context_len: int = 56,
    lead_hours: float = 2.0,
    sync_state: str = "synced",
    use_log: bool = False,
    chronos_pipeline: Any | None = None,
    apply_adaptive_shrinkage: bool = True,
) -> ForecastRecord:
    """Generate a single immutable evening forecast strictly from rows with date < target_date."""
    t_date = pd.Timestamp(target_date).normalize()
    past = history_df[pd.to_datetime(history_df["date"]).dt.normalize() < t_date].copy()
    past = past.sort_values("date").reset_index(drop=True)

    cutoff_ts = compute_bedtime_cutoff(past, as_of_date=t_date, lead_hours=lead_hours)
    missing_fields: list[str] = []
    source_switch_detected = _detect_source_switch(past)
    if source_switch_detected:
        missing_fields.append("source_switch")

    daily_idx = pd.DatetimeIndex([])
    if target_metric not in past.columns:
        arr = np.array([], dtype=float)
        valid_vals = arr
        age_last: int | None = None
        ewma7: float | None = None
        missing_fields.append(target_metric)
    else:
        # Build consecutive daily calendar ending strictly at t_date - 1
        y_col = pd.to_numeric(past[target_metric], errors="coerce")
        if len(past) > 0:
            daily_idx = pd.date_range(past["date"].min(), t_date - timedelta(days=1), freq="D")
            s = pd.Series(y_col.to_numpy(dtype=float), index=pd.to_datetime(past["date"]).dt.normalize())
            s = s.groupby(level=0).last().reindex(daily_idx)
            valid_idx = s.dropna().index
            if len(valid_idx) > 0:
                age_last = int((t_date - valid_idx[-1]).days)
            else:
                age_last = None
                missing_fields.append(target_metric)
            ewma_s = s.ewm(span=7, min_periods=2, adjust=True).mean()
            ewma7 = float(ewma_s.iloc[-1]) if np.isfinite(ewma_s.iloc[-1]) else None
            arr = s.to_numpy(dtype=float)
            valid_vals = arr[np.isfinite(arr)]
        else:
            arr = np.array([], dtype=float)
            valid_vals = arr
            age_last = None
            ewma7 = None
            missing_fields.append(target_metric)

    prior_n = int(len(valid_vals))
    if prior_n == 0 or (age_last is not None and age_last > 3):
        missing_fields.append("recent_target_obs")

    is_hrv = "rmssd" in target_metric.lower() or "hrv" in target_metric.lower()

    if prior_n >= 7 and forecaster is not None:
        ctx = arr[-context_len:].copy()
        work_ctx = np.log(np.where(ctx > 0, ctx, np.nan)) if use_log else ctx
        # Enable causal past covariates strictly on noisy HRV targets; keep resting_hr univariate.
        past_cov = (
            _assemble_past_covariates(past, daily_idx, context_len=context_len)
            if (is_hrv and len(daily_idx) > 0)
            else None
        )
        fc_input = np.asarray(work_ctx, dtype=float).reshape(1, -1) if past_cov is not None else work_ctx
        if past_cov is not None:
            try:
                fc = forecaster.forecast(fc_input, prediction_length=1, past_covariates=past_cov)
            except TypeError:
                fc = forecaster.forecast(work_ctx, prediction_length=1)
        else:
            fc = forecaster.forecast(work_ctx, prediction_length=1)

        q_levels = [float(x) for x in fc.quantile_levels]
        q_arr = np.asarray(fc.quantiles, dtype=float).reshape(-1, len(q_levels))[0]
        i10 = int(np.argmin([abs(lv - 0.1) for lv in q_levels]))
        i50 = int(np.argmin([abs(lv - 0.5) for lv in q_levels]))
        i90 = int(np.argmin([abs(lv - 0.9) for lv in q_levels]))
        v10, v50, v90 = float(q_arr[i10]), float(q_arr[i50]), float(q_arr[i90])
        if use_log:
            v10, v50, v90 = float(np.exp(v10)), float(np.exp(v50)), float(np.exp(v90))

        mode = "timestral_5m"
        model_version = MODEL_VERSION_TIMESTRAL

        if chronos_pipeline is not None:
            try:
                import torch

                ctx_in: Any = torch.tensor(ctx, dtype=torch.float32).unsqueeze(0)
                with torch.inference_mode():
                    cb_q, _ = chronos_pipeline.predict_quantiles(
                        ctx_in,
                        prediction_length=1,
                        quantile_levels=[0.1, 0.5, 0.9],
                    )
            except ImportError:
                cb_q, _ = chronos_pipeline.predict_quantiles(
                    ctx[np.newaxis, :].astype(np.float32),
                    prediction_length=1,
                    quantile_levels=[0.1, 0.5, 0.9],
                )
            cb_arr = np.asarray(cb_q, dtype=float).reshape(-1, 3)[0]
            v10, v50, v90 = blend_quantile_forecasts(
                (v10, v50, v90),
                (float(cb_arr[0]), float(cb_arr[1]), float(cb_arr[2])),
                ts_weight=0.70,
            )
            mode = "timestral_chronos_ensemble"
            model_version = MODEL_VERSION_ENSEMBLE

        if apply_adaptive_shrinkage:
            v10, v50, v90 = _apply_causal_adaptive_shrinkage(v10, v50, v90, ctx, age_last)

        p10, p50, p90 = round(v10, 3), round(v50, 3), round(v90, 3)
    else:
        # Cold start shrinkage: blend personal median (if any), daytime physiology, and prior
        if cold_start_pop_prior is None:
            cold_start_pop_prior = 54.0 if is_hrv else 56.0
        if prior_n > 0:
            personal_med = float(np.median(valid_vals))
            w_personal = prior_n / (prior_n + 2.0)
            anchor = w_personal * personal_med + (1.0 - w_personal) * cold_start_pop_prior
        elif daytime_phys_estimate is not None and np.isfinite(daytime_phys_estimate):
            anchor = float(daytime_phys_estimate)
        else:
            anchor = float(cold_start_pop_prior)
            missing_fields.append("daytime_physiology")
        p10 = None
        p50 = round(anchor, 3)
        p90 = None
        mode = "cold_start"
        model_version = MODEL_VERSION_COLD_START

    fid_raw = f"{t_date.date()}|{target_metric}|{cutoff_ts.isoformat()}|{model_version}"
    forecast_id = hashlib.sha256(fid_raw.encode("utf-8")).hexdigest()[:16]
    return ForecastRecord(
        forecast_id=forecast_id,
        target_date=str(t_date.date()),
        cutoff_ts=cutoff_ts.isoformat(),
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        target_metric=target_metric,
        model_version=model_version,
        mode=mode,
        p10=p10,
        p50=p50,
        p90=p90,
        ewma7=round(ewma7, 3) if ewma7 is not None else None,
        age_last_reading_days=age_last,
        prior_nights_count=prior_n,
        missing_fields=sorted(set(missing_fields)),
        sync_state=sync_state,
        revealed=False,
        source_switch_detected=source_switch_detected,
    )


class PilotStore:
    """Append-only local JSONL store enforcing immutability and morning rating gating."""

    def __init__(self, store_dir: Path) -> None:
        self.store_dir = Path(store_dir)
        self.forecasts_path = self.store_dir / "forecasts.jsonl"
        self.ratings_path = self.store_dir / "morning_ratings.jsonl"

    def _read_jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def _append_jsonl(self, path: Path, payload: dict[str, Any]) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")

    def record_forecast(self, record: ForecastRecord) -> None:
        """Persist an immutable forecast; refuses to overwrite an existing date+metric entry."""
        existing = self._read_jsonl(self.forecasts_path)
        for row in existing:
            if row["target_date"] == record.target_date and row["target_metric"] == record.target_metric:
                raise ValueError(f"Immutable forecast already exists for {record.target_date} ({record.target_metric})")
        self._append_jsonl(self.forecasts_path, record.to_dict())

    def record_morning_rating(self, target_date: str, rating_1_to_5: int, notes: str = "") -> dict[str, Any]:
        """Log subjective morning recovery rating (integer 1 to 5) before revealing forecast."""
        if not isinstance(rating_1_to_5, int) or not (1 <= rating_1_to_5 <= 5):
            raise ValueError(f"rating_1_to_5 must be an integer in [1, 5], got {rating_1_to_5!r}")
        entry = {
            "target_date": str(pd.Timestamp(target_date).date()),
            "rating_1_to_5": int(rating_1_to_5),
            "notes": str(notes),
            "logged_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self._append_jsonl(self.ratings_path, entry)
        return entry

    def get_revealable_forecast(self, target_date: str, target_metric: str = "night_rmssd") -> dict[str, Any]:
        """Return saved forecast ONLY if a morning rating has already been logged for target_date."""
        d_str = str(pd.Timestamp(target_date).date())
        ratings = self._read_jsonl(self.ratings_path)
        has_rating = any(r["target_date"] == d_str for r in ratings)
        if not has_rating:
            raise PermissionError(f"Cannot reveal forecast for {d_str} before a morning 1 to 5 rating is logged")
        forecasts = self._read_jsonl(self.forecasts_path)
        for row in forecasts:
            if row["target_date"] == d_str and row["target_metric"] == target_metric:
                out = dict(row)
                out["revealed"] = True
                return out
        raise KeyError(f"No forecast found for {d_str} ({target_metric})")

    def purge_all(self) -> None:
        """Delete all local pilot logs cleanly."""
        if self.forecasts_path.exists():
            self.forecasts_path.unlink()
        if self.ratings_path.exists():
            self.ratings_path.unlink()
        if self.store_dir.exists() and not any(self.store_dir.iterdir()):
            self.store_dir.rmdir()


def forecast_multiday_trajectory(
    df: pd.DataFrame,
    target_metric: str = "night_rmssd",
    horizon: int = 5,
    forecaster: Any | None = None,
    context_len: int = 56,
) -> dict[str, Any]:
    """Forecast a strictly causal multi day recovery trajectory with widening 80% bands.

    Uses unmodified `Timestral-5M` (`prediction_length = horizon`, raw space) when `forecaster`
    is supplied, or a deterministic mean reverting `EWMA7` + `sqrt(h)` uncertainty fallback when
    running without PyTorch or model weights. Never reads values after the latest row.
    """
    h = max(1, min(int(horizon), 7))
    if df.empty or target_metric not in df.columns:
        raise ValueError(f"Missing target metric '{target_metric}' in dataframe.")

    ordered = df.copy()
    ordered["date"] = pd.to_datetime(ordered["date"]).dt.normalize()
    ordered = ordered.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    if ordered.empty:
        raise ValueError("No valid dates available for trajectory forecasting.")

    last_date = pd.Timestamp(ordered["date"].iloc[-1]).normalize()
    start_date = pd.Timestamp(ordered["date"].iloc[0]).normalize()
    full_idx = pd.date_range(start_date, last_date, freq="D")
    series = ordered.set_index("date")[target_metric].reindex(full_idx).astype(float)
    vals = series.to_numpy(dtype=float)

    finite = vals[np.isfinite(vals)]
    if len(finite) == 0:
        raise ValueError(f"No finite observations available for '{target_metric}'.")

    tail28 = vals[-28:]
    fin28 = tail28[np.isfinite(tail28)]
    if len(fin28) >= 3:
        med28 = float(np.median(fin28))
        std28 = float(np.std(fin28, ddof=1)) if len(fin28) > 1 else 2.0
    else:
        med28 = float(np.median(finite))
        std28 = float(np.std(finite, ddof=1)) if len(finite) > 1 else 2.0
    min_spread = 1.0 if target_metric != "resting_hr" else 0.5
    spread = max(std28, min_spread)
    band_lo = round(med28 - 0.5 * spread, 3)
    band_hi = round(med28 + 0.5 * spread, 3)

    # Strictly causal history ending at last_date (display trailing 14 calendar days).
    hist_tail = vals[-14:]
    hist_idx = full_idx[-len(hist_tail) :]
    history = [
        {"date": str(d.date()), "value": (round(float(v), 3) if np.isfinite(v) else None)}
        for d, v in zip(hist_idx, hist_tail)
    ]

    ctx = vals[-context_len:].copy()
    n_valid = int(np.sum(np.isfinite(ctx)))
    ew_series = pd.Series(ctx, dtype=float).ewm(span=7, min_periods=1, adjust=True).mean()
    ew_val = float(ew_series.iloc[-1])

    p10_arr: np.ndarray
    p50_arr: np.ndarray
    p90_arr: np.ndarray
    engine: str

    if forecaster is not None and n_valid >= 7:
        try:
            fc = forecaster.forecast(ctx, prediction_length=h, clip_nonnegative=False)
        except TypeError:
            fc = forecaster.forecast(ctx, prediction_length=h)
        q_levels = [float(x) for x in fc.quantile_levels]
        q_mat = np.asarray(fc.quantiles, dtype=float).reshape(h, len(q_levels))
        i10 = int(np.argmin([abs(lv - 0.1) for lv in q_levels]))
        i50 = int(np.argmin([abs(lv - 0.5) for lv in q_levels]))
        i90 = int(np.argmin([abs(lv - 0.9) for lv in q_levels]))
        p10_arr = q_mat[:, i10]
        p50_arr = q_mat[:, i50]
        p90_arr = q_mat[:, i90]
        engine = "timestral_5m_multiday"
    else:
        # Deterministic mean reverting EWMA7 + sqrt(h) uncertainty fallback.
        p10_arr = np.empty(h, dtype=float)
        p50_arr = np.empty(h, dtype=float)
        p90_arr = np.empty(h, dtype=float)
        for step in range(1, h + 1):
            decay = 0.72**step
            mid = med28 + decay * (ew_val - med28)
            half = 1.28155 * spread * float(np.sqrt(step))
            p50_arr[step - 1] = mid
            p10_arr[step - 1] = mid - half
            p90_arr[step - 1] = mid + half
        engine = "ewma7_mean_reversion_fallback"

    # Guarantee monotonic quantile ordering (p10 <= p50 <= p90).
    fc_rows: list[dict[str, Any]] = []
    est_days_to_baseline: int | None = None
    last_obs = float(finite[-1])
    already_in_band = band_lo <= last_obs <= band_hi
    if already_in_band:
        est_days_to_baseline = 0
    for step in range(1, h + 1):
        lo_v = float(min(p10_arr[step - 1], p50_arr[step - 1]))
        hi_v = float(max(p90_arr[step - 1], p50_arr[step - 1]))
        mid_v = float(p50_arr[step - 1])
        if est_days_to_baseline is None and band_lo <= mid_v <= band_hi:
            est_days_to_baseline = step
        fc_rows.append(
            {
                "date": str((last_date.date() + timedelta(days=step))),
                "day_offset": step,
                "p10": round(lo_v, 3),
                "p50": round(mid_v, 3),
                "p90": round(hi_v, 3),
            }
        )

    return {
        "target_metric": target_metric,
        "origin_date": str(last_date.date()),
        "horizon": h,
        "engine": engine,
        "history": history,
        "baseline": {
            "med28": round(med28, 3),
            "std28": round(spread, 3),
            "band_lo": band_lo,
            "band_hi": band_hi,
        },
        "latest_value": round(last_obs, 3),
        "already_in_baseline": bool(already_in_band),
        "estimated_days_to_baseline": est_days_to_baseline,
        "forecast": fc_rows,
        "disclaimer": "Exploratory multi day trajectory; uncertainty widens past day 2.",
    }
