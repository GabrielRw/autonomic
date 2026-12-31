"""Audit the full BUT CGM lightweight CSV cohort and generate reports/dataset_audit.md."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vitalstral.data_but_cgm import (
    aggregate_meal_events,
    build_recording_night_rows,
    load_recording_activities,
    load_recording_meals,
    parse_sha256sums,
    read_but_csv,
    sha256_file,
)
from vitalstral.hrv_signals import QUALITY_RULES
from vitalstral.manifest import save_json


def verify_downloaded_hashes(but_root: Path) -> dict:
    sums = parse_sha256sums(but_root / "SHA256SUMS.txt")
    verified = 0
    mismatched = []
    missing_target = 0
    allowed_suffixes = (
        "_HR.csv",
        "_sleep.csv",
        "_meals.csv",
        "_activities.csv",
        "_daily_steps_summary.csv",
        "_daily_meal_summary.csv",
    )
    allowed_root = {
        "daily_questionnaire.csv",
        "daily_questionnaire_code.csv",
        "measurement_starts_and_ends.csv",
        "subject-info.csv",
        "subject-info_code.csv",
    }
    for rel, expected in sums.items():
        if not (rel.endswith(allowed_suffixes) or rel in allowed_root):
            continue
        p = but_root / rel
        if not p.exists():
            missing_target += 1
            continue
        actual = sha256_file(p)
        if actual == expected:
            verified += 1
        else:
            mismatched.append(rel)
    return {
        "verified_files": verified,
        "missing_target_files": missing_target,
        "mismatched_files": mismatched,
    }


def analyze_meal_timing_distribution(but_root: Path, rec_ids: list[str]) -> dict:
    """Measure meal event timestamps relative to 20:00 and 22:00 cutoffs."""
    hours = []
    day_last_meal_hours = []
    n_days_with_meals = 0
    n_days_after_20 = 0
    n_days_after_22 = 0
    for rid in rec_ids:
        meals_raw, _ = load_recording_meals(but_root / rid, rid)
        if meals_raw.empty:
            continue
        agg = aggregate_meal_events(meals_raw)
        h = agg["ts"].dt.hour + agg["ts"].dt.minute / 60.0
        hours.extend(h.tolist())
        agg["day"] = agg["ts"].dt.normalize()
        for _, grp in agg.groupby("day"):
            n_days_with_meals += 1
            last_h = float((grp["ts"].dt.hour + grp["ts"].dt.minute / 60.0).max())
            day_last_meal_hours.append(last_h)
            if last_h >= 20.0:
                n_days_after_20 += 1
            if last_h >= 22.0:
                n_days_after_22 += 1
    arr = np.array(day_last_meal_hours) if day_last_meal_hours else np.array([])
    return {
        "n_meal_events": int(len(hours)),
        "n_days_with_meals": int(n_days_with_meals),
        "days_with_meal_at_or_after_20": int(n_days_after_20),
        "pct_days_with_meal_at_or_after_20": round(100.0 * n_days_after_20 / max(1, n_days_with_meals), 1),
        "days_with_meal_at_or_after_22": int(n_days_after_22),
        "pct_days_with_meal_at_or_after_22": round(100.0 * n_days_after_22 / max(1, n_days_with_meals), 1),
        "median_last_meal_hour": round(float(np.median(arr)), 2) if len(arr) else None,
        "p75_last_meal_hour": round(float(np.percentile(arr, 75)), 2) if len(arr) else None,
        "p90_last_meal_hour": round(float(np.percentile(arr, 90)), 2) if len(arr) else None,
    }


def analyze_activity_schemas(but_root: Path, rec_ids: list[str]) -> dict:
    classes = Counter()
    total_acts = 0
    with_zones = 0
    top_types = Counter()
    for rid in rec_ids:
        acts, _ = load_recording_activities(but_root / rid, rid)
        if acts.empty:
            continue
        total_acts += len(acts)
        for _, r in acts.iterrows():
            classes[r["activity_class"]] += 1
            top_types[r["activity_type"]] += 1
            if pd.notna(r["zone1_min"]) or pd.notna(r["zone2_min"]) or pd.notna(r["zone3_min"]):
                with_zones += 1
    return {
        "total_activities": int(total_acts),
        "with_any_zone": int(with_zones),
        "pct_with_zones": round(100.0 * with_zones / max(1, total_acts), 1),
        "activity_classes": dict(classes),
        "top_10_types": dict(top_types.most_common(10)),
    }


def main() -> None:
    but_root = REPO_ROOT / "data" / "raw" / "but"
    hash_summary = verify_downloaded_hashes(but_root)
    print("Hash check:", hash_summary)
    if hash_summary["mismatched_files"]:
        raise RuntimeError(f"SHA256 mismatch on: {hash_summary['mismatched_files'][:5]}")

    comp = read_but_csv(but_root / "data_completness.csv")
    comp["ID"] = comp["ID"].astype(str)
    sleep_handling_map = dict(zip(comp["ID"], comp["sleep handling"].fillna("NA").astype(str)))
    rec_ids = sorted(comp["ID"].tolist())
    participant_ids = sorted({rid[:3] for rid in rec_ids})
    repeat_counts = Counter(rid[:3] for rid in rec_ids)
    repeated_participants = {k: v for k, v in repeat_counts.items() if v > 1}

    # Check subject info smartwatch brands if present
    watch_brands = {}
    sub_info_path = but_root / "subject-info.csv"
    if sub_info_path.exists():
        si = read_but_csv(sub_info_path)
        for c in si.columns:
            if "watch" in c.lower() or "brand" in c.lower() or "device" in c.lower():
                watch_brands[c] = si[c].fillna("MISSING").astype(str).value_counts().to_dict()

    # Run cohort audit for 20:00 and 22:00 cutoffs across standard, strict, and loose rules
    audit_results = {}
    standard_20_df = None
    for cutoff_hour in (20, 22):
        for rule_name in ("standard", "strict", "loose"):
            if cutoff_hour == 22 and rule_name != "standard":
                continue
            all_rows = []
            excl_total = Counter()
            all_issues = []
            for rid in rec_ids:
                rec_dir = but_root / rid
                rows, excl, meta = build_recording_night_rows(
                    rec_id=rid,
                    rec_dir=rec_dir,
                    cutoff_hour=cutoff_hour,
                    rule_name=rule_name,
                    sleep_handling_flag=sleep_handling_map.get(rid, "NA"),
                )
                all_rows.extend(rows)
                excl_total.update(excl)
                if cutoff_hour == 20 and rule_name == "standard" and meta["issues"]:
                    all_issues.append({"rec_id": rid, "issues": meta["issues"]})

            df_nights = pd.DataFrame(all_rows)
            if not df_nights.empty:
                df_nights = df_nights.sort_values(["participant_id", "rec_id", "evening_date"]).reset_index(drop=True)
                # Count nights with at least 1 strictly prior eligible night for same participant
                df_nights["prior_nights_count"] = df_nights.groupby("participant_id").cumcount()
                with_prior = df_nights[df_nights["prior_nights_count"] >= 1]
                with_prior_and_meal = with_prior[with_prior["n_meal_events_pre_cutoff"] >= 1]
            else:
                with_prior = df_nights
                with_prior_and_meal = df_nights

            key = f"cutoff_{cutoff_hour}_{rule_name}"
            audit_results[key] = {
                "cutoff_hour": cutoff_hour,
                "rule": rule_name,
                "eligible_nights_clean_beats": int(len(df_nights)),
                "eligible_participants_clean_beats": int(df_nights["participant_id"].nunique()) if not df_nights.empty else 0,
                "eligible_recordings_clean_beats": int(df_nights["rec_id"].nunique()) if not df_nights.empty else 0,
                "nights_with_prior_history": int(len(with_prior)),
                "participants_with_prior_history": int(with_prior["participant_id"].nunique()) if not with_prior.empty else 0,
                "nights_with_prior_and_pre_cutoff_meal": int(len(with_prior_and_meal)),
                "participants_with_prior_and_pre_cutoff_meal": int(with_prior_and_meal["participant_id"].nunique()) if not with_prior_and_meal.empty else 0,
                "exclusions": dict(excl_total),
                "median_rmssd_5m": round(float(df_nights["target_rmssd_5m_med"].median()), 2) if not df_nights.empty else None,
                "median_hr": round(float(df_nights["target_hr_med"].median()), 2) if not df_nights.empty else None,
                "median_valid_window_frac": round(float(df_nights["valid_window_frac_sleep"].median()), 3) if not df_nights.empty else None,
            }
            if cutoff_hour == 20 and rule_name == "standard":
                standard_20_df = df_nights
                out_parquet = REPO_ROOT / "data" / "processed" / "but_nights_cutoff20_standard.parquet"
                out_parquet.parent.mkdir(parents=True, exist_ok=True)
                df_nights.to_parquet(out_parquet, index=False)
                issue_summary = all_issues
            elif cutoff_hour == 22 and rule_name == "standard":
                out_parquet = REPO_ROOT / "data" / "processed" / "but_nights_cutoff22_standard.parquet"
                df_nights.to_parquet(out_parquet, index=False)
            elif cutoff_hour == 20:
                out_parquet = REPO_ROOT / "data" / "processed" / f"but_nights_cutoff20_{rule_name}.parquet"
                df_nights.to_parquet(out_parquet, index=False)

    meal_dist = analyze_meal_timing_distribution(but_root, rec_ids)
    act_stats = analyze_activity_schemas(but_root, rec_ids)

    sleep_handling_counts = {}
    if standard_20_df is not None and not standard_20_df.empty:
        sleep_handling_counts = standard_20_df["sleep_handling"].value_counts().to_dict()
        dur_diff_nonzero = int((standard_20_df["duration_diff_min"].abs() > 1.0).sum())
    else:
        dur_diff_nonzero = 0

    manifest = {
        "but_cgm_version": "1.0.0",
        "license": "CC BY 4.0",
        "hash_check": hash_summary,
        "total_recordings": len(rec_ids),
        "unique_participants": len(participant_ids),
        "repeated_participants": repeated_participants,
        "watch_brands": watch_brands,
        "meal_timing": meal_dist,
        "activity_stats": act_stats,
        "sleep_handling_eligible_nights": sleep_handling_counts,
        "sleep_duration_diff_gt_1min": dur_diff_nonzero,
        "cohort_audit": audit_results,
        "n_recordings_with_parse_issues": len(issue_summary),
        "sample_parse_issues": issue_summary[:15],
    }
    save_json(REPO_ROOT / "reports" / "data_manifest.json", manifest)

    # Render reports/dataset_audit.md with zero hyphens/dashes in prose
    std20 = audit_results["cutoff_20_standard"]
    str20 = audit_results["cutoff_20_strict"]
    loo20 = audit_results["cutoff_20_loose"]
    std22 = audit_results["cutoff_22_standard"]

    md_lines = [
        "# Vitalstral Recovery: Dataset Audit Report",
        "",
        "Generated from verified local CSV downloads of `1000-days-of-hrv` and `BUT CGM v1.0.0` (CC BY 4.0). Raw binary ECG and accelerometer HDF5 files were intentionally excluded.",
        "",
        "## 1. BUT CGM Download Verification",
        "",
        f"* Verified lightweight CSV files matching `SHA256SUMS.txt`: **{hash_summary['verified_files']}**",
        f"* Missing target CSV files: **{hash_summary['missing_target_files']}**",
        f"* Hash mismatches: **{len(hash_summary['mismatched_files'])}**",
        f"* Recordings in completeness table: **{len(rec_ids)}** across **{len(participant_ids)}** unique participants",
        f"* Repeated participants (grouped together in all cross validation folds): `{repeated_participants}`",
        "",
        "## 2. Joint Coverage Funnel (Clean Beats + Sleep + History + Meals)",
        "",
        "| Cutoff and quality rule | Eligible nights (clean beats) | Participants | Nights with prior night | Participants (prior) | Nights with prior + meal before cutoff | Participants (prior + meal) | Median valid 5 min window fraction |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| 20:00 standard | {std20['eligible_nights_clean_beats']} | {std20['eligible_participants_clean_beats']} | {std20['nights_with_prior_history']} | {std20['participants_with_prior_history']} | {std20['nights_with_prior_and_pre_cutoff_meal']} | {std20['participants_with_prior_and_pre_cutoff_meal']} | {std20['median_valid_window_frac']} |",
        f"| 20:00 strict | {str20['eligible_nights_clean_beats']} | {str20['eligible_participants_clean_beats']} | {str20['nights_with_prior_history']} | {str20['participants_with_prior_history']} | {str20['nights_with_prior_and_pre_cutoff_meal']} | {str20['participants_with_prior_and_pre_cutoff_meal']} | {str20['median_valid_window_frac']} |",
        f"| 20:00 loose | {loo20['eligible_nights_clean_beats']} | {loo20['eligible_participants_clean_beats']} | {loo20['nights_with_prior_history']} | {loo20['participants_with_prior_history']} | {loo20['nights_with_prior_and_pre_cutoff_meal']} | {loo20['participants_with_prior_and_pre_cutoff_meal']} | {loo20['median_valid_window_frac']} |",
        f"| 22:00 standard | {std22['eligible_nights_clean_beats']} | {std22['eligible_participants_clean_beats']} | {std22['nights_with_prior_history']} | {std22['participants_with_prior_history']} | {std22['nights_with_prior_and_pre_cutoff_meal']} | {std22['participants_with_prior_and_pre_cutoff_meal']} | {std22['median_valid_window_frac']} |",
        "",
        "### Exclusion Breakdown (20:00 Standard Rule)",
        "",
        "| Exclusion reason | Count |",
        "|---|---:|",
    ]
    for reason, cnt in sorted(std20["exclusions"].items(), key=lambda x: -x[1]):
        md_lines.append(f"| `{reason}` | {cnt} |")

    md_lines.extend([
        "",
        "## 3. Target Distributions (20:00 Standard Rule)",
        "",
        f"* Overnight median 5 minute RMSSD across eligible nights: **{std20['median_rmssd_5m']} ms**",
        f"* Overnight median HR across eligible nights: **{std20['median_hr']} bpm**",
        f"* Sleep handling counts on eligible nights (`0`=automatic, `1`=manual): `{sleep_handling_counts}`",
        f"* Eligible nights where reconstructed span differs from reported duration by over 1 minute: **{dur_diff_nonzero}**",
        "",
        "## 4. Dinner Timing Relative to Evening Cutoffs",
        "",
        f"* Total timestamped meal events (rows sharing a timestamp aggregated): **{meal_dist['n_meal_events']}** across **{meal_dist['n_days_with_meals']}** logged days",
        f"* Days with a meal at or after 20:00: **{meal_dist['days_with_meal_at_or_after_20']}** ({meal_dist['pct_days_with_meal_at_or_after_20']}%)",
        f"* Days with a meal at or after 22:00: **{meal_dist['days_with_meal_at_or_after_22']}** ({meal_dist['pct_days_with_meal_at_or_after_22']}%)",
        f"* Last meal hour quantiles: median **{meal_dist['median_last_meal_hour']}**, 75th percentile **{meal_dist['p75_last_meal_hour']}**, 90th percentile **{meal_dist['p90_last_meal_hour']}**",
        "",
        "## 5. Activity Log Coverage",
        "",
        f"* Total parsed activity records: **{act_stats['total_activities']}**",
        f"* Activities with at least one CPET intensity zone recorded: **{act_stats['with_any_zone']}** ({act_stats['pct_with_zones']}%)",
        f"* Activity class breakdown: `{act_stats['activity_classes']}`",
        f"* Top 10 activity types: `{act_stats['top_10_types']}`",
        "",
        "## 6. Comparison of Open Source Wearable Dataset Candidates",
        "",
        "| Dataset | Participants | Duration | Overnight HRV target | Meal logs | Exercise logs | Role in Vitalstral |",
        "|---|---:|---|---|---|---|---|",
        "| `1000-days-of-hrv` | 1 | 1,057 consecutive days | Polar nightly RMSSD + morning RMSSD and HR | None | Daily cardio and noncardio summaries (no intraday timestamps) | Primary Track A longitudinal benchmark |",
        "| `BUT CGM v1.0.0` | 60 (65 recordings) | ~10 days each | ECG derived beat to beat RR at 1,000 Hz | Timestamped foods and macros | Timestamped sports watch activities with CPET zones | Primary Track B combined food, training, and physiology benchmark |",
        "| `CGMacros` | ~45 | ~10 days each | None verified (Fitbit activity + CGM) | Photos and nutrient logs | Fitbit steps and activity | Optional nutrition feature extraction check only |",
        "| Zenodo Garmin Vivosmart 5 | Small cohort / single | Multi month | Wearable daily HRV and sleep summaries | None | Wearable activity logs | Optional secondary check for Garmin schema alignment |",
        "| PhysioNet BIG IDEAs Lab | ~16 | ~10 days each | Empatica E4 wearable signals + CGM | Logged meals (diet focus) | Accelerometry | Secondary backup only if BUT CGM overlap is insufficient |",
        "",
        "## 7. Notes on Date Conventions and Limitations",
        "",
        "* All BUT CGM calendar dates are shifted per participant by random whole weeks into years 2100 to 2199. Local clock times and within participant order are preserved. Never pool records by shifted year.",
        "* Because food ingestion timestamps (when a user actually opened the app to log a meal) are absent, Track B treats meal records as retrospective and repeats evaluation with 30 minute and 60 minute logging delays.",
        "* Beat to beat RR intervals come from an automated three detector QRS algorithm on single lead ECG. Quality checks enforce physiological bounds, QRS sample adjacency so gaps are never bridged, and an ectopic ratio rule.",
    ])

    report_path = REPO_ROOT / "reports" / "dataset_audit.md"
    report_path.write_text("\n".join(md_lines) + "\n")
    print(f"Wrote {report_path}")
    print(json.dumps(audit_results["cutoff_20_standard"], indent=2))


if __name__ == "__main__":
    main()
