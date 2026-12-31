"""BUT CGM cohort loading, schema auditing, and evening table alignment."""

from __future__ import annotations

import hashlib
import re
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from autonomic.hrv_signals import QUALITY_RULES, QualityRule, compute_windowed_hrv

HR_FILE_RE = re.compile(r"^(\d{6})_(\d{4}-\d{2}-\d{2})_HR\.csv$")

STRENGTH_KEYWORDS = (
    "strength",
    "weight",
    "gym",
    "fitness",
    "crossfit",
    "calisthenics",
    "boulder",
    "climb",
    "yoga",
    "pilates",
    "core",
    "mobility",
    "posilov",
)

ENDURANCE_KEYWORDS = (
    "run",
    "cycl",
    "bike",
    "swim",
    "row",
    "walk",
    "hik",
    "ski",
    "skate",
    "elliptical",
    "cardio",
    "aerobic",
    "spinning",
    "beh",
    "kolo",
)


def parse_sha256sums(sums_path: Path) -> dict[str, str]:
    sums: dict[str, str] = {}
    for line in sums_path.read_text().splitlines():
        if not line.strip():
            continue
        sha, path = line.split()
        sums[path] = sha
    return sums


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_but_csv(path: Path) -> pd.DataFrame:
    """Read a semicolon-delimited UTF-8-SIG BUT CGM CSV file."""
    return pd.read_csv(path, sep=";", encoding="utf-8-sig")


def parse_duration_to_minutes(val: object) -> float:
    """Parse HH:MM:SS or numeric duration into minutes."""
    if pd.isna(val):
        return float("nan")
    s = str(val).strip()
    if not s:
        return float("nan")
    if ":" in s:
        parts = s.split(":")
        try:
            if len(parts) == 3:
                return float(parts[0]) * 60.0 + float(parts[1]) + float(parts[2]) / 60.0
            if len(parts) == 2:
                return float(parts[0]) * 60.0 + float(parts[1])
        except ValueError:
            return float("nan")
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return float("nan")


def classify_activity_type(activity_type: object) -> str:
    if pd.isna(activity_type):
        return "unknown"
    low = str(activity_type).strip().lower()
    if any(k in low for k in STRENGTH_KEYWORDS):
        return "strength"
    if any(k in low for k in ENDURANCE_KEYWORDS):
        return "endurance"
    return "other"


def load_recording_beats(rec_dir: Path, rec_id: str) -> tuple[pd.DataFrame, list[str]]:
    """Load all daily *_HR.csv files for a recording and compute absolute timestamps."""
    hr_files = sorted(rec_dir.glob(f"{rec_id}_*_HR.csv"))
    frames: list[pd.DataFrame] = []
    issues: list[str] = []
    for f in hr_files:
        m = HR_FILE_RE.match(f.name)
        if not m:
            issues.append(f"unexpected_hr_name:{f.name}")
            continue
        day_str = m.group(2)
        try:
            df = read_but_csv(f)
        except Exception as e:
            issues.append(f"hr_read_error:{f.name}:{e}")
            continue
        if not {"HR", "RR", "QRS"}.issubset(df.columns):
            issues.append(f"hr_missing_cols:{f.name}:{list(df.columns)}")
            continue
        if df.empty:
            continue
        qrs_ms = pd.to_numeric(df["QRS"], errors="coerce")
        df["ts"] = pd.Timestamp(day_str) + pd.to_timedelta(qrs_ms, unit="ms")
        df["HR"] = pd.to_numeric(df["HR"], errors="coerce")
        df["RR"] = pd.to_numeric(df["RR"], errors="coerce")
        df = df.dropna(subset=["ts"])
        frames.append(df[["ts", "HR", "RR", "QRS"]])
    if not frames:
        return pd.DataFrame(columns=["ts", "HR", "RR", "QRS"]), issues
    beats = pd.concat(frames, ignore_index=True).sort_values("ts").reset_index(drop=True)
    return beats, issues


def load_recording_sleep(rec_dir: Path, rec_id: str) -> tuple[pd.DataFrame, list[str]]:
    """Parse sleep CSV and reconstruct exact start/end timestamps across midnight."""
    path = rec_dir / f"{rec_id}_sleep.csv"
    issues: list[str] = []
    if not path.exists():
        return pd.DataFrame(), ["missing_sleep_file"]
    try:
        df = read_but_csv(path)
    except Exception as e:
        return pd.DataFrame(), [f"sleep_read_error:{e}"]
    req = {"Date", "Sleep_Start", "Sleep_End", "Duration_Minutes"}
    if not req.issubset(df.columns):
        return pd.DataFrame(), [f"sleep_missing_cols:{list(df.columns)}"]

    rows = []
    for i, r in df.iterrows():
        d_str = str(r["Date"]).strip() if pd.notna(r["Date"]) else ""
        s_str = str(r["Sleep_Start"]).strip() if pd.notna(r["Sleep_Start"]) else ""
        e_str = str(r["Sleep_End"]).strip() if pd.notna(r["Sleep_End"]) else ""
        if not d_str or not s_str or not e_str or d_str.lower() == "nan":
            issues.append(f"sleep_missing_field:row_{i}")
            continue
        try:
            end = pd.Timestamp(f"{d_str} {e_str}")
            start = pd.Timestamp(f"{d_str} {s_str}")
            if start > end:
                start = start - timedelta(days=1)
        except Exception as e:
            issues.append(f"sleep_parse_error:row_{i}:{e}")
            continue
        dur_reported = pd.to_numeric(r["Duration_Minutes"], errors="coerce")
        span_min = (end - start).total_seconds() / 60.0
        rows.append(
            {
                "wake_date": pd.Timestamp(d_str).normalize(),
                "sleep_start": start,
                "sleep_end": end,
                "duration_reported_min": float(dur_reported) if np.isfinite(dur_reported) else np.nan,
                "duration_span_min": float(span_min),
                "duration_diff_min": float(span_min - dur_reported) if np.isfinite(dur_reported) else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("sleep_start").reset_index(drop=True)
    return out, issues


def load_recording_meals(rec_dir: Path, rec_id: str) -> tuple[pd.DataFrame, list[str]]:
    path = rec_dir / f"{rec_id}_meals.csv"
    issues: list[str] = []
    if not path.exists():
        return pd.DataFrame(), ["missing_meals_file"]
    try:
        df = read_but_csv(path)
    except Exception as e:
        return pd.DataFrame(), [f"meals_read_error:{e}"]
    req = {"Time", "Calories", "Protein", "Carbs", "Sugar", "Fats"}
    if not req.issubset(df.columns):
        return pd.DataFrame(), [f"meals_missing_cols:{list(df.columns)}"]

    out = df.copy()
    out["ts"] = pd.to_datetime(out["Time"], errors="coerce")
    n_bad_ts = int(out["ts"].isna().sum())
    if n_bad_ts > 0:
        issues.append(f"meals_bad_ts:{n_bad_ts}")
    out = out.dropna(subset=["ts"]).copy()
    for col in ("Calories", "Protein", "Carbs", "Sugar", "Fats"):
        out[col] = pd.to_numeric(out[col].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    out = out.sort_values("ts").reset_index(drop=True)
    return out, issues


def aggregate_meal_events(meals: pd.DataFrame) -> pd.DataFrame:
    """Aggregate food rows sharing an exact timestamp into a single timestamped event."""
    if meals.empty:
        return pd.DataFrame(columns=["ts", "Calories", "Protein", "Carbs", "Sugar", "Fats", "n_rows"])
    agg = (
        meals.groupby("ts", as_index=False, sort=True)
        .agg(
            Calories=("Calories", lambda s: s.sum(min_count=1)),
            Protein=("Protein", lambda s: s.sum(min_count=1)),
            Carbs=("Carbs", lambda s: s.sum(min_count=1)),
            Sugar=("Sugar", lambda s: s.sum(min_count=1)),
            Fats=("Fats", lambda s: s.sum(min_count=1)),
            n_rows=("Calories", "size"),
        )
        .sort_values("ts")
        .reset_index(drop=True)
    )
    return agg


def load_recording_activities(rec_dir: Path, rec_id: str) -> tuple[pd.DataFrame, list[str]]:
    path = rec_dir / f"{rec_id}_activities.csv"
    issues: list[str] = []
    if not path.exists():
        return pd.DataFrame(), ["missing_activities_file"]
    try:
        df = read_but_csv(path)
    except Exception as e:
        return pd.DataFrame(), [f"activities_read_error:{e}"]
    if df.empty:
        return pd.DataFrame(
            columns=[
                "start_ts",
                "end_ts",
                "duration_min",
                "activity_class",
                "zone1_min",
                "zone2_min",
                "zone3_min",
                "activity_type",
                "note",
            ]
        ), issues
    req = {"Activity Type", "Date", "Duration"}
    if not req.issubset(df.columns):
        return pd.DataFrame(), [f"activities_missing_cols:{list(df.columns)}"]

    rows = []
    for i, r in df.iterrows():
        start_ts = pd.to_datetime(r["Date"], errors="coerce")
        dur_min = parse_duration_to_minutes(r["Duration"])
        if pd.isna(start_ts) or not np.isfinite(dur_min) or dur_min < 0:
            issues.append(f"activity_bad_row:{i}")
            continue
        end_ts = start_ts + timedelta(minutes=dur_min)
        z1 = (
            pd.to_numeric(str(r.get("Zone 1", "")).replace(",", "."), errors="coerce")
            if "Zone 1" in df.columns
            else np.nan
        )
        z2 = (
            pd.to_numeric(str(r.get("Zone 2", "")).replace(",", "."), errors="coerce")
            if "Zone 2" in df.columns
            else np.nan
        )
        z3 = (
            pd.to_numeric(str(r.get("Zone 3", "")).replace(",", "."), errors="coerce")
            if "Zone 3" in df.columns
            else np.nan
        )
        rows.append(
            {
                "start_ts": start_ts,
                "end_ts": end_ts,
                "duration_min": float(dur_min),
                "activity_class": classify_activity_type(r["Activity Type"]),
                "activity_type": str(r["Activity Type"]).strip(),
                "zone1_min": float(z1) if np.isfinite(z1) else np.nan,
                "zone2_min": float(z2) if np.isfinite(z2) else np.nan,
                "zone3_min": float(z3) if np.isfinite(z3) else np.nan,
                "note": str(r["Note"]).strip() if "Note" in df.columns and pd.notna(r["Note"]) else "",
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("start_ts").reset_index(drop=True)
    return out, issues


def detect_overlapping_sleep(sleep_df: pd.DataFrame) -> np.ndarray:
    """Return boolean mask marking rows involved in any duplicate or overlapping sleep window."""
    n = len(sleep_df)
    bad = np.zeros(n, dtype=bool)
    if n <= 1:
        return bad
    s = sleep_df.sort_values("sleep_start")
    orig_idx = s.index.to_numpy()
    starts = s["sleep_start"].to_numpy()
    ends = s["sleep_end"].to_numpy()
    for i in range(n - 1):
        if ends[i] > starts[i + 1]:
            bad[orig_idx[i]] = True
            bad[orig_idx[i + 1]] = True
    # Also mark duplicate wake dates
    dup_dates = sleep_df["wake_date"].duplicated(keep=False).to_numpy()
    return bad | dup_dates


def build_recording_night_rows(
    rec_id: str,
    rec_dir: Path,
    cutoff_hour: int = 20,
    rule_name: str = "standard",
    sleep_handling_flag: str = "NA",
) -> tuple[list[dict], dict[str, int], dict]:
    """Build audited candidate evening rows for one recording at a fixed local cutoff."""
    rule: QualityRule = QUALITY_RULES[rule_name]
    participant_id = rec_id[:3]
    exclusions: dict[str, int] = {}

    def bump(reason: str, k: int = 1) -> None:
        exclusions[reason] = exclusions.get(reason, 0) + k

    sleep_df, sleep_issues = load_recording_sleep(rec_dir, rec_id)
    meals_raw, meal_issues = load_recording_meals(rec_dir, rec_id)
    acts_df, act_issues = load_recording_activities(rec_dir, rec_id)
    beats_df, hr_issues = load_recording_beats(rec_dir, rec_id)

    meta = {
        "rec_id": rec_id,
        "participant_id": participant_id,
        "sleep_handling": sleep_handling_flag,
        "n_sleep_rows": int(len(sleep_df)),
        "n_meal_rows": int(len(meals_raw)),
        "n_activity_rows": int(len(acts_df)),
        "n_beats": int(len(beats_df)),
        "issues": sleep_issues + meal_issues + act_issues + hr_issues,
    }

    if sleep_df.empty:
        bump("missing_sleep_records")
        return [], exclusions, meta

    meals_agg = aggregate_meal_events(meals_raw)
    overlap_mask = detect_overlapping_sleep(sleep_df)

    # First compute overnight targets for all valid sleep windows (for prior history)
    rows: list[dict] = []
    for idx, r in sleep_df.iterrows():
        start = r["sleep_start"]
        end = r["sleep_end"]
        dur_span = r["duration_span_min"]
        wake_date = r["wake_date"]
        evening_date = wake_date - timedelta(days=1)
        cutoff = evening_date + timedelta(hours=cutoff_hour)
        morning_bound = wake_date + timedelta(hours=6)

        status = "eligible"
        if overlap_mask[idx]:
            status = "excluded_overlap_or_duplicate_sleep"
        elif (
            not np.isfinite(dur_span)
            or dur_span < rule.min_sleep_duration_min
            or dur_span > rule.max_sleep_duration_min
        ):
            status = "excluded_implausible_sleep_duration"
        elif start <= cutoff:
            status = "excluded_sleep_started_before_cutoff"
        elif start >= morning_bound:
            status = "excluded_sleep_started_at_or_after_06"

        if status != "eligible":
            bump(status)
            continue

        # Compute sleep target HRV from beats strictly inside [start, end)
        hrv_res = compute_windowed_hrv(beats_df, start, end, rule=rule, window_minutes=5, mode="sleep")
        has_beats = hrv_res["n_raw_beats"] > 0
        if not has_beats:
            bump("excluded_no_beats_in_sleep")
            continue
        if hrv_res["n_valid_windows"] < rule.min_valid_5min_windows_night or not np.isfinite(hrv_res["rmssd_median"]):
            bump("excluded_insufficient_clean_windows")
            continue

        # Check meal and activity coverage for this calendar day [00:00, cutoff)
        day_start = evening_date
        meals_pre = (
            meals_agg[(meals_agg["ts"] >= day_start) & (meals_agg["ts"] < cutoff)] if not meals_agg.empty else meals_agg
        )
        meals_same_day_all = (
            meals_agg[(meals_agg["ts"] >= day_start) & (meals_agg["ts"] < day_start + timedelta(days=1))]
            if not meals_agg.empty
            else meals_agg
        )
        meals_post_cutoff = (
            meals_same_day_all[meals_same_day_all["ts"] >= cutoff]
            if not meals_same_day_all.empty
            else meals_same_day_all
        )

        rows.append(
            {
                "rec_id": rec_id,
                "participant_id": participant_id,
                "sleep_handling": sleep_handling_flag,
                "evening_date": evening_date,
                "wake_date": wake_date,
                "cutoff_ts": cutoff,
                "sleep_start": start,
                "sleep_end": end,
                "duration_span_min": float(dur_span),
                "duration_reported_min": float(r["duration_reported_min"]),
                "duration_diff_min": float(r["duration_diff_min"]),
                "target_rmssd_5m_med": float(hrv_res["rmssd_median"]),
                "target_rmssd_5m_iqr": float(hrv_res["rmssd_iqr"]),
                "target_hr_med": float(hrv_res["hr_median"]),
                "target_hr_mean": float(hrv_res["hr_mean"]),
                "n_raw_beats_sleep": int(hrv_res["n_raw_beats"]),
                "n_valid_beats_sleep": int(hrv_res["n_valid_beats"]),
                "n_valid_pairs_sleep": int(hrv_res["n_valid_pairs"]),
                "n_expected_windows_sleep": int(hrv_res["n_expected_windows"]),
                "n_valid_windows_sleep": int(hrv_res["n_valid_windows"]),
                "valid_window_frac_sleep": float(hrv_res["valid_window_frac"]),
                "beat_valid_frac_sleep": float(hrv_res["beat_valid_frac"]),
                "pair_valid_frac_sleep": float(hrv_res["pair_valid_frac"]),
                "n_meal_events_pre_cutoff": int(len(meals_pre)),
                "n_meal_events_post_cutoff": int(len(meals_post_cutoff)),
                "has_meals_file": not meals_raw.empty,
                "has_activities_file": not acts_df.empty,
            }
        )

    return rows, exclusions, meta
