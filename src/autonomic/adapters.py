"""Canonical wearable data adapters for Garmin, Whoop, and generic exports.

Maps vendor specific files and API payloads into two unified schemas:
  1. Daily physiology: date, source, night_rmssd, resting_hr, sleep_start, sleep_end, workout_dur_min
  2. Journal entries:  date, tag, value, notes, source
"""

from __future__ import annotations

import io
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from autonomic.pilot import parse_gadgetbridge_or_garmin_json, parse_generic_wearable_csv

CANONICAL_PHYS_COLS = [
    "date",
    "source",
    "night_rmssd",
    "resting_hr",
    "sleep_start",
    "sleep_end",
    "workout_dur_min",
]

WHOOP_AUTH_BASE = "https://api.prod.whoop.com/oauth/oauth2/auth"
WHOOP_SCOPES = "read:recovery read:sleep read:cycles read:workout"

_TAG_ALIAS_PATTERNS: list[tuple[str, str]] = [
    ("alcohol", "alcohol"),
    ("drink", "alcohol"),
    ("late", "late_meal"),
    ("meal", "late_meal"),
    ("ate ", "late_meal"),
    ("eat ", "late_meal"),
    ("caffeine", "caffeine"),
    ("coffee", "caffeine"),
    ("magnesium", "magnesium"),
    ("melatonin", "melatonin"),
    ("sauna", "sauna"),
    ("cold plunge", "cold_plunge"),
    ("ice bath", "cold_plunge"),
    ("sick", "sick"),
    ("illness", "sick"),
    ("fever", "sick"),
    ("travel", "travel"),
    ("jet lag", "travel"),
    ("flight", "travel"),
    ("stress", "stress"),
    ("screen", "late_screen"),
    ("hard training", "hard_training"),
    ("workout", "workout"),
]


def _normalize_tag_slug(raw_text: str) -> str:
    low = str(raw_text).strip().lower()
    for needle, slug in _TAG_ALIAS_PATTERNS:
        if needle in low:
            return slug
    cleaned = re.sub(r"[^a-z0-9]+", "_", low).strip("_")
    return cleaned[:32] if cleaned else "custom_tag"


def _empty_phys_df() -> pd.DataFrame:
    return pd.DataFrame(columns=CANONICAL_PHYS_COLS)


def _finalize_phys_df(rows: list[dict[str, Any]], source: str) -> pd.DataFrame:
    if not rows:
        return _empty_phys_df()
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["source"] = source
    for col in ("night_rmssd", "resting_hr", "workout_dur_min"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    for col in ("sleep_start", "sleep_end"):
        if col not in df.columns:
            df[col] = None
    optional_cov_cols = [c for c in ("sleep_duration", "sleep_efficiency", "steps", "daily_strain") if c in df.columns]
    for c in optional_cov_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Prefer rows with more observed core fields when two cycles collide on the same calendar date.
    df["_obs_score"] = (
        df["night_rmssd"].notna().astype(int) * 4
        + df["resting_hr"].notna().astype(int) * 4
        + df["workout_dur_min"].notna().astype(int) * 1
        + (df["sleep_duration"].notna().astype(int) if "sleep_duration" in df.columns else 0)
    )
    df["_sleep_end_sort"] = df["sleep_end"].fillna("").astype(str)
    df["_strain_sort"] = df["workout_dur_min"].fillna(-1.0)
    out_cols = CANONICAL_PHYS_COLS + optional_cov_cols
    return (
        df.sort_values(["date", "_obs_score", "_sleep_end_sort", "_strain_sort"])
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)[out_cols]
    )


def _parse_yes_value(val: Any) -> int:
    s = str(val).strip().lower()
    if s in ("true", "yes", "1", "y"):
        return 1
    return 0


def parse_whoop_cycles_csv(content: str) -> pd.DataFrame:
    """Parse official Whoop app `physiological_cycles.csv` export into canonical daily rows."""
    df = pd.read_csv(io.StringIO(content))
    col_map = {c.lower().strip(): c for c in df.columns}

    def pick(*names: str) -> pd.Series | None:
        for name in names:
            key = name.lower().strip()
            if key in col_map:
                return df[col_map[key]]
        return None

    wake_s = pick("wake onset", "cycle end time")
    end_s = pick("cycle end time")
    cycle_s = pick("cycle start time", "date")
    if wake_s is None and end_s is None and cycle_s is None:
        raise ValueError("Whoop cycles CSV must include 'Wake onset' or 'Cycle start time'.")

    hrv_s = pick("heart rate variability (ms)", "hrv", "rmssd")
    rhr_s = pick("resting heart rate (bpm)", "rhr", "resting_hr")
    ss_s = pick("sleep onset", "sleep_start")
    se_s = pick("wake onset", "sleep_end")
    strain_s = pick("day strain", "workout_dur_min")
    sleep_dur_s = pick("asleep duration (min)", "sleep_duration")
    sleep_eff_s = pick("sleep efficiency %", "sleep_efficiency")

    rows: list[dict[str, Any]] = []
    for i in range(len(df)):
        hrv_val = hrv_s.iloc[i] if hrv_s is not None else np.nan
        rhr_val = rhr_s.iloc[i] if rhr_s is not None else np.nan
        strain_val = strain_s.iloc[i] if strain_s is not None else np.nan
        # Skip completely empty open in progress cycle rows.
        if pd.isna(hrv_val) and pd.isna(rhr_val) and pd.isna(strain_val):
            continue

        # Per row date fallback: Wake onset, then Cycle end time, then Cycle start time.
        raw_date: Any = None
        for cand_s in (wake_s, end_s, cycle_s):
            if cand_s is None:
                continue
            cand_v = cand_s.iloc[i]
            if not pd.isna(cand_v) and str(cand_v).strip() != "":
                raw_date = cand_v
                break
        if raw_date is None:
            continue
        dt = pd.to_datetime(raw_date, errors="coerce")
        if pd.isna(dt):
            continue

        item: dict[str, Any] = {
            "date": dt.normalize(),
            "night_rmssd": hrv_val,
            "resting_hr": rhr_val,
            "sleep_start": None if ss_s is None or pd.isna(ss_s.iloc[i]) else str(ss_s.iloc[i]),
            "sleep_end": None if se_s is None or pd.isna(se_s.iloc[i]) else str(se_s.iloc[i]),
            "workout_dur_min": strain_val,
        }
        if sleep_dur_s is not None:
            item["sleep_duration"] = sleep_dur_s.iloc[i]
        if sleep_eff_s is not None:
            item["sleep_efficiency"] = sleep_eff_s.iloc[i]
        if strain_s is not None and pd.notna(strain_val):
            try:
                eff_val = max(0.0, min(100.0, float(strain_val) * (100.0 / 21.0)))
                item["daily_strain"] = round(eff_val, 2)
            except (TypeError, ValueError):
                item["daily_strain"] = np.nan
        elif strain_s is not None:
            item["daily_strain"] = np.nan
        rows.append(item)
    return _finalize_phys_df(rows, source="whoop_csv")


def parse_whoop_journal_csv(content: str) -> list[dict[str, Any]]:
    """Parse official Whoop app `journal_entries.csv` into canonical journal entries."""
    df = pd.read_csv(io.StringIO(content))
    col_map = {c.lower().strip(): c for c in df.columns}

    def pick_name(*names: str) -> str | None:
        for name in names:
            key = name.lower().strip()
            if key in col_map:
                return col_map[key]
        return None

    date_col = pick_name("cycle start time", "date", "wake onset")
    q_col = pick_name("question text", "tag", "behavior", "entry")
    ans_col = pick_name("answered yes", "value", "answer")
    notes_col = pick_name("notes", "note", "comment")
    if date_col is None or q_col is None:
        raise ValueError("Whoop journal CSV must include 'Cycle start time' and 'Question text'.")

    entries: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        raw_date = row.get(date_col)
        raw_q = row.get(q_col)
        if pd.isna(raw_date) or pd.isna(raw_q):
            continue
        dt = pd.to_datetime(raw_date, errors="coerce")
        if pd.isna(dt):
            continue
        val = _parse_yes_value(row.get(ans_col)) if ans_col is not None else 1
        note_raw = row.get(notes_col) if notes_col is not None else None
        notes = "" if note_raw is None or pd.isna(note_raw) else str(note_raw).strip()
        entries.append(
            {
                "date": str(dt.normalize().date()),
                "tag": _normalize_tag_slug(str(raw_q)),
                "value": int(val),
                "notes": notes,
                "source": "whoop_journal",
            }
        )
    return entries


def parse_garmin_export_content(filename: str, content: str) -> pd.DataFrame:
    """Parse Garmin GDPR DI_CONNECT JSON (HRV, Sleep, summary) or Garmin CSV exports."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(io.StringIO(content))
        col_map = {c.lower().strip(): c for c in df.columns}

        def pick(*names: str) -> pd.Series | None:
            for name in names:
                key = name.lower().strip()
                if key in col_map:
                    return df[col_map[key]]
            return None

        date_s = pick("calendar date", "date", "wake_date", "day")
        if date_s is None:
            raise ValueError(f"No date column found in Garmin CSV {filename}.")
        hrv_s = pick("last night avg", "overnight hrv", "hrv_rmssd", "night_rmssd", "hrv", "rmssd")
        rhr_s = pick("resting heart rate", "rhr", "resting_hr", "mean_hr", "avg_sleep_hr")
        ss_s = pick("sleep start", "sleep_start", "bedtime")
        se_s = pick("sleep end", "sleep_end", "wake_time")
        wd_s = pick("workout_dur_min", "duration", "exercise_min")
        rows = []
        for i in range(len(df)):
            dt = pd.to_datetime(date_s.iloc[i], errors="coerce")
            if pd.isna(dt):
                continue
            rows.append(
                {
                    "date": dt.normalize(),
                    "night_rmssd": hrv_s.iloc[i] if hrv_s is not None else np.nan,
                    "resting_hr": rhr_s.iloc[i] if rhr_s is not None else np.nan,
                    "sleep_start": None if ss_s is None or pd.isna(ss_s.iloc[i]) else str(ss_s.iloc[i]),
                    "sleep_end": None if se_s is None or pd.isna(se_s.iloc[i]) else str(se_s.iloc[i]),
                    "workout_dur_min": wd_s.iloc[i] if wd_s is not None else np.nan,
                }
            )
        return _finalize_phys_df(rows, source="garmin")

    if suffix == ".json":
        raw = json.loads(content)
        items: list[dict[str, Any]] = []
        if isinstance(raw, list):
            items = [x for x in raw if isinstance(x, dict)]
        elif isinstance(raw, dict):
            for key in ("hrvSummaries", "sleepSummaries", "daily", "records", "sleep", "data", "items"):
                if key in raw and isinstance(raw[key], list):
                    items = [x for x in raw[key] if isinstance(x, dict)]
                    break
            if not items and ("calendarDate" in raw or "date" in raw):
                items = [raw]
        else:
            raise ValueError(f"Unsupported Garmin JSON payload in {filename}.")

        rows = []
        for item in items:
            d_val = (
                item.get("calendarDate")
                or item.get("date")
                or item.get("wakeDate")
                or item.get("timestamp")
            )
            if not d_val:
                continue
            dt = pd.to_datetime(d_val, errors="coerce")
            if pd.isna(dt):
                continue
            hrv_summary_raw = item.get("hrvSummary")
            hrv_summary: dict[str, Any] = hrv_summary_raw if isinstance(hrv_summary_raw, dict) else {}
            hrv_val = (
                item.get("lastNightAvg")
                if item.get("lastNightAvg") is not None
                else item.get("avgOvernightHrv")
                if item.get("avgOvernightHrv") is not None
                else hrv_summary.get("lastNightAvg")
                if hrv_summary.get("lastNightAvg") is not None
                else item.get("night_rmssd")
                if item.get("night_rmssd") is not None
                else item.get("hrv_rmssd")
                if item.get("hrv_rmssd") is not None
                else item.get("rmssd")
            )
            rhr_val = (
                item.get("restingHeartRate")
                if item.get("restingHeartRate") is not None
                else item.get("resting_hr")
                if item.get("resting_hr") is not None
                else item.get("mean_hr")
                if item.get("mean_hr") is not None
                else item.get("avgSleepHr")
            )
            ss = item.get("sleepStartTimestampLocal") or item.get("sleepStartTimestampGMT") or item.get("sleep_start")
            se = item.get("sleepEndTimestampLocal") or item.get("sleepEndTimestampGMT") or item.get("sleep_end")
            rows.append(
                {
                    "date": dt.normalize(),
                    "night_rmssd": hrv_val if hrv_val is not None else np.nan,
                    "resting_hr": rhr_val if rhr_val is not None else np.nan,
                    "sleep_start": None if ss is None else str(ss),
                    "sleep_end": None if se is None else str(se),
                    "workout_dur_min": item.get("workout_dur_min")
                    if item.get("workout_dur_min") is not None
                    else np.nan,
                }
            )
        if rows:
            return _finalize_phys_df(rows, source="garmin")

        # Fallback to legacy Gadgetbridge parser if needed.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=True) as tmp:
            tmp.write(content)
            tmp.flush()
            parsed = parse_gadgetbridge_or_garmin_json(Path(tmp.name))
            parsed["source"] = "garmin"
            return _finalize_phys_df(parsed.to_dict(orient="records"), source="garmin")

    raise ValueError("Unsupported Garmin export format. Use .json or .csv.")


@dataclass(frozen=True)
class WhoopOAuthConfig:
    """Configuration for official Whoop Developer OAuth2 API v2."""

    client_id: str
    client_secret: str
    redirect_uri: str = "http://127.0.0.1:8765/api/whoop/callback"

    @classmethod
    def from_env(cls) -> WhoopOAuthConfig | None:
        cid = os.environ.get("WHOOP_CLIENT_ID", "").strip()
        secret = os.environ.get("WHOOP_CLIENT_SECRET", "").strip()
        redirect = os.environ.get("WHOOP_REDIRECT_URI", "http://127.0.0.1:8765/api/whoop/callback").strip()
        if not cid or not secret:
            return None
        return cls(client_id=cid, client_secret=secret, redirect_uri=redirect)


def build_whoop_auth_url(config: WhoopOAuthConfig, state_token: str) -> str:
    """Build official Whoop OAuth2 authorization URL."""
    params = {
        "client_id": config.client_id,
        "redirect_uri": config.redirect_uri,
        "response_type": "code",
        "scope": WHOOP_SCOPES,
        "state": state_token,
    }
    return f"{WHOOP_AUTH_BASE}?{urlencode(params)}"


def parse_whoop_api_records(
    recovery_records: list[dict[str, Any]],
    sleep_records: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Normalize Whoop API v2 recovery and sleep JSON payloads into canonical daily rows."""
    sleep_by_id: dict[str, dict[str, Any]] = {}
    for rec in sleep_records or []:
        sid = rec.get("id")
        if sid is not None:
            sleep_by_id[str(sid)] = rec

    rows: list[dict[str, Any]] = []
    for rec in recovery_records:
        score_raw = rec.get("score")
        score: dict[str, Any] = score_raw if isinstance(score_raw, dict) else {}
        ts_val = rec.get("created_at") or rec.get("updated_at")
        sleep_ref = sleep_by_id.get(str(rec.get("sleep_id", "")), {})
        if sleep_ref.get("end"):
            ts_val = sleep_ref.get("end")
        if not ts_val:
            continue
        dt = pd.to_datetime(ts_val, errors="coerce")
        if pd.isna(dt):
            continue
        rows.append(
            {
                "date": dt.normalize(),
                "night_rmssd": score.get("hrv_rmssd_milli", np.nan),
                "resting_hr": score.get("resting_heart_rate", np.nan),
                "sleep_start": sleep_ref.get("start"),
                "sleep_end": sleep_ref.get("end"),
                "workout_dur_min": np.nan,
            }
        )
    return _finalize_phys_df(rows, source="whoop_api")


def fetch_garmin_connect_recent(days: int = 60) -> pd.DataFrame:
    """Optional local Garmin Connect sync helper using the `garminconnect` package.

    Credentials are read from GARMIN_EMAIL and GARMIN_PASSWORD environment variables.
    """
    try:
        from garminconnect import Garmin
    except ImportError as exc:
        raise ImportError(
            "Optional package 'garminconnect' is not installed. "
            "Install it locally or upload a Garmin GDPR JSON/CSV export instead."
        ) from exc

    email = os.environ.get("GARMIN_EMAIL", "").strip()
    password = os.environ.get("GARMIN_PASSWORD", "").strip()
    if not email or not password:
        raise ValueError("Set GARMIN_EMAIL and GARMIN_PASSWORD in your local shell environment.")

    from datetime import date, timedelta

    client = Garmin(email, password)
    client.login()

    rows: list[dict[str, Any]] = []
    today = date.today()
    for offset in range(days):
        d = today - timedelta(days=offset)
        d_str = d.isoformat()
        try:
            hrv = client.get_hrv_data(d_str) or {}
            summary = hrv.get("hrvSummary") or {}
            rhr_data = client.get_rhr_day(d_str) or {}
            rhr_val = None
            if isinstance(rhr_data, dict):
                metrics = rhr_data.get("allMetrics", {}).get("metricsMap", {})
                rhr_list = metrics.get("WELLNESS_RESTING_HEART_RATE", [])
                if rhr_list:
                    rhr_val = rhr_list[0].get("value")
            rows.append(
                {
                    "date": d_str,
                    "night_rmssd": summary.get("lastNightAvg", np.nan),
                    "resting_hr": rhr_val if rhr_val is not None else np.nan,
                    "sleep_start": None,
                    "sleep_end": None,
                    "workout_dur_min": np.nan,
                }
            )
        except Exception:
            continue
    return _finalize_phys_df(rows, source="garmin_connect")


def detect_and_parse_upload(filename: str, content: str) -> dict[str, Any]:
    """Auto detect wearable file format (Whoop journal, Whoop cycles, Garmin, or generic)."""
    suffix = Path(filename).suffix.lower()
    if suffix not in (".csv", ".json"):
        raise ValueError("Unsupported file type. Upload a .csv or .json file.")

    if suffix == ".csv":
        header_line = content.splitlines()[0].lower() if content.splitlines() else ""
        if "question text" in header_line and "answered yes" in header_line:
            return {
                "kind": "journal",
                "source": "whoop_journal",
                "entries": parse_whoop_journal_csv(content),
            }
        if "heart rate variability (ms)" in header_line and "cycle start time" in header_line:
            return {
                "kind": "physiology",
                "source": "whoop_csv",
                "df": parse_whoop_cycles_csv(content),
            }
        if "last night avg" in header_line or "overnight hrv" in header_line or "garmin" in filename.lower():
            return {
                "kind": "physiology",
                "source": "garmin",
                "df": parse_garmin_export_content(filename, content),
            }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", encoding="utf-8", delete=True) as tmp:
            tmp.write(content)
            tmp.flush()
            df = parse_generic_wearable_csv(Path(tmp.name))
            df["source"] = "generic_csv"
            return {
                "kind": "physiology",
                "source": "generic_csv",
                "df": _finalize_phys_df(df.to_dict("records"), "generic_csv"),
            }

    # JSON export: Garmin GDPR HRV/Sleep/Gadgetbridge
    df = parse_garmin_export_content(filename, content)
    return {"kind": "physiology", "source": "garmin", "df": df}
