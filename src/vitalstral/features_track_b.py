"""Track B feature engineering and grouped participant-level modeling.

Every feature for an evening row uses strictly information available at or before
`cutoff_ts` on `evening_date`. Post-cutoff meals, activities, sleep boundaries,
and overnight beats are NEVER touched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from vitalstral.data_but_cgm import (
    aggregate_meal_events,
    load_recording_activities,
    load_recording_beats,
    load_recording_meals,
    load_recording_sleep,
)
from vitalstral.hrv_signals import QUALITY_RULES, compute_windowed_hrv

FEATURE_GROUPS: dict[str, list[str]] = {
    "H": [
        "h_prior_nights_cnt",
        "h_prev_rmssd",
        "h_prior_med_rmssd",
        "h_prev_hr",
        "h_prior_med_hr",
        "h_prev_sleep_dur_min",
        "h_hours_since_wake",
        "h_prev_rmssd_missing",
        "h_prev_hr_missing",
        "h_prev_sleep_missing",
    ],
    "T": [
        "t_total_dur_min",
        "t_endurance_dur_min",
        "t_strength_dur_min",
        "t_n_activities",
        "t_zone1_min",
        "t_zone2_min",
        "t_zone3_min",
        "t_zone_missing",
        "t_hours_since_end",
        "t_had_activity",
        "t_activities_file_missing",
    ],
    "F": [
        "f_kcal_total",
        "f_protein_g",
        "f_carbs_g",
        "f_sugar_g",
        "f_fats_g",
        "f_n_meal_events",
        "f_hours_since_last_food",
        "f_frac_kcal_last3h",
        "f_frac_carbs_last3h",
        "f_kcal_last3h",
        "f_carbs_last3h",
        "f_no_meal_before_cutoff",
        "f_meals_file_missing",
    ],
    "P": [
        "p_hr_med_last2h",
        "p_hr_med_last4h",
        "p_hr_med_day",
        "p_hr_slope_4h",
        "p_rmssd_med_last2h",
        "p_rmssd_med_last4h",
        "p_rmssd_med_day",
        "p_rmssd_slope_4h",
        "p_valid_frac_last4h",
        "p_phys_last2h_missing",
        "p_phys_day_missing",
    ],
}


def get_block_cols(blocks: tuple[str, ...]) -> list[str]:
    cols: list[str] = []
    for b in blocks:
        cols.extend(FEATURE_GROUPS[b])
    return cols


def build_track_b_features_table(
    nights_df: pd.DataFrame,
    but_root: Path,
    rule_name: str = "standard",
    meal_delay_minutes: int = 0,
    compute_phys_15m: bool = False,
) -> tuple[pd.DataFrame, dict[tuple[str, str], pd.DataFrame]]:
    """Build strictly past-only features for every night in `nights_df`.

    `meal_delay_minutes`: simulates retrospective logging delay by excluding meals
    whose timestamp is within `meal_delay_minutes` before `cutoff_ts` (i.e. keeps
    only meals with ts < cutoff_ts - delay).
    Returns:
      - feature DataFrame aligned with nights_df
      - optional dict mapping (rec_id, str(evening_date.date())) -> 15-min pre-cutoff
        physiological window table (up to 48 windows = 12 hours ending at cutoff).
    """
    rule = QUALITY_RULES[rule_name]
    df = nights_df.sort_values(["participant_id", "rec_id", "evening_date"]).reset_index(drop=True)

    # Cache per-recording data
    rec_cache: dict[str, dict[str, Any]] = {}
    for rid in df["rec_id"].unique():
        rdir = but_root / rid
        sleep_df, _ = load_recording_sleep(rdir, rid)
        meals_raw, _ = load_recording_meals(rdir, rid)
        meals_agg = aggregate_meal_events(meals_raw)
        acts_df, _ = load_recording_activities(rdir, rid)
        beats_df, _ = load_recording_beats(rdir, rid)
        rec_cache[rid] = {
            "sleep": sleep_df,
            "meals_agg": meals_agg,
            "has_meals_file": not meals_raw.empty,
            "acts": acts_df,
            "has_acts_file": (rdir / f"{rid}_activities.csv").exists(),
            "beats": beats_df,
        }

    # Build strictly prior participant history from nights_df sorted chronologically
    # Note: for a given participant row i at evening_date d, ONLY rows with
    # sleep_end <= cutoff_ts (i.e. strictly completed prior nights) enter history.
    feat_rows: list[dict[str, Any]] = []
    phys_15m_map: dict[tuple[str, str], pd.DataFrame] = {}

    for pid, p_grp in df.groupby("participant_id", sort=True):
        p_grp = p_grp.sort_values("cutoff_ts").reset_index(drop=True)
        for i, row in p_grp.iterrows():
            rid = row["rec_id"]
            cutoff = pd.Timestamp(row["cutoff_ts"])
            day_start = pd.Timestamp(row["evening_date"]).normalize()
            cache = rec_cache[rid]

            # --- H: History (strictly completed prior sleep before cutoff) ---
            prior_nights = p_grp.iloc[:i]
            prior_nights = prior_nights[prior_nights["sleep_end"] <= cutoff]
            h_cnt = len(prior_nights)
            if h_cnt > 0:
                last_n = prior_nights.iloc[-1]
                h_prev_rmssd = float(last_n["target_rmssd_5m_med"])
                h_prior_med_rmssd = float(prior_nights["target_rmssd_5m_med"].median())
                h_prev_hr = float(last_n["target_hr_med"])
                h_prior_med_hr = float(prior_nights["target_hr_med"].median())
                h_prev_sleep_dur = float(last_n["duration_span_min"])
                h_hours_since_wake = float((cutoff - pd.Timestamp(last_n["sleep_end"])).total_seconds() / 3600.0)
            else:
                h_prev_rmssd = np.nan
                h_prior_med_rmssd = np.nan
                h_prev_hr = np.nan
                h_prior_med_hr = np.nan
                h_prev_sleep_dur = np.nan
                h_hours_since_wake = np.nan

            # If this recording's sleep file has an earlier wake on evening_date, use it for hours_since_wake
            sleep_df = cache["sleep"]
            if not sleep_df.empty and not np.isfinite(h_hours_since_wake):
                same_day_wakes = sleep_df[(sleep_df["sleep_end"] >= day_start) & (sleep_df["sleep_end"] <= cutoff)]
                if not same_day_wakes.empty:
                    latest_wake = same_day_wakes["sleep_end"].max()
                    h_hours_since_wake = float((cutoff - latest_wake).total_seconds() / 3600.0)
                    h_prev_sleep_dur = float(same_day_wakes.iloc[-1]["duration_span_min"])

            # --- T: Training (only activities confirmed ENDED by cutoff) ---
            acts = cache["acts"]
            has_acts_file = cache["has_acts_file"]
            if not acts.empty:
                acts_pre = acts[(acts["end_ts"] >= day_start) & (acts["end_ts"] <= cutoff)]
            else:
                acts_pre = acts
            if len(acts_pre) > 0:
                t_total = float(acts_pre["duration_min"].sum())
                t_end = float(acts_pre.loc[acts_pre["activity_class"] == "endurance", "duration_min"].sum())
                t_str = float(acts_pre.loc[acts_pre["activity_class"] == "strength", "duration_min"].sum())
                t_n = float(len(acts_pre))
                z1_vals = acts_pre["zone1_min"].dropna()
                z2_vals = acts_pre["zone2_min"].dropna()
                z3_vals = acts_pre["zone3_min"].dropna()
                any_zone = (len(z1_vals) + len(z2_vals) + len(z3_vals)) > 0
                t_z1 = float(z1_vals.sum()) if any_zone else np.nan
                t_z2 = float(z2_vals.sum()) if any_zone else np.nan
                t_z3 = float(z3_vals.sum()) if any_zone else np.nan
                t_zone_miss = 0.0 if any_zone else 1.0
                t_hrs_end = float((cutoff - acts_pre["end_ts"].max()).total_seconds() / 3600.0)
                t_had = 1.0
            else:
                t_total = 0.0 if has_acts_file else np.nan
                t_end = 0.0 if has_acts_file else np.nan
                t_str = 0.0 if has_acts_file else np.nan
                t_n = 0.0 if has_acts_file else np.nan
                t_z1 = np.nan
                t_z2 = np.nan
                t_z3 = np.nan
                t_zone_miss = 1.0
                t_hrs_end = np.nan
                t_had = 0.0 if has_acts_file else np.nan

            # --- F: Food (strictly before cutoff minus simulated logging delay) ---
            meal_cutoff = cutoff - pd.Timedelta(minutes=meal_delay_minutes)
            meals_agg = cache["meals_agg"]
            has_meals_file = cache["has_meals_file"]
            if not meals_agg.empty:
                m_pre = meals_agg[(meals_agg["ts"] >= day_start) & (meals_agg["ts"] < meal_cutoff)]
            else:
                m_pre = meals_agg
            last3h_start = cutoff - pd.Timedelta(hours=3)
            if len(m_pre) > 0:
                f_kcal = float(m_pre["Calories"].sum(min_count=1)) if m_pre["Calories"].notna().any() else np.nan
                f_prot = float(m_pre["Protein"].sum(min_count=1)) if m_pre["Protein"].notna().any() else np.nan
                f_carb = float(m_pre["Carbs"].sum(min_count=1)) if m_pre["Carbs"].notna().any() else np.nan
                f_sug = float(m_pre["Sugar"].sum(min_count=1)) if m_pre["Sugar"].notna().any() else np.nan
                f_fat = float(m_pre["Fats"].sum(min_count=1)) if m_pre["Fats"].notna().any() else np.nan
                f_n = float(len(m_pre))
                f_hrs_last = float((cutoff - m_pre["ts"].max()).total_seconds() / 3600.0)
                m_l3 = m_pre[m_pre["ts"] >= last3h_start]
                f_kcal_l3 = float(m_l3["Calories"].fillna(0.0).sum()) if len(m_l3) else 0.0
                f_carb_l3 = float(m_l3["Carbs"].fillna(0.0).sum()) if len(m_l3) else 0.0
                f_frac_kcal_l3 = float(f_kcal_l3 / f_kcal) if (np.isfinite(f_kcal) and f_kcal > 0) else 0.0
                f_frac_carb_l3 = float(f_carb_l3 / f_carb) if (np.isfinite(f_carb) and f_carb > 0) else 0.0
                f_no_meal = 0.0
            else:
                f_kcal = np.nan
                f_prot = np.nan
                f_carb = np.nan
                f_sug = np.nan
                f_fat = np.nan
                f_n = 0.0 if has_meals_file else np.nan
                f_hrs_last = np.nan
                f_kcal_l3 = np.nan
                f_carb_l3 = np.nan
                f_frac_kcal_l3 = np.nan
                f_frac_carb_l3 = np.nan
                f_no_meal = 1.0

            # --- P: Pre-cutoff Physiology (last 12 hours ending at cutoff) ---
            beats_df = cache["beats"]
            win_12h_start = cutoff - pd.Timedelta(hours=12)
            hrv_day = compute_windowed_hrv(
                beats_df, win_12h_start, cutoff, rule=rule, window_minutes=5, mode="pre_cutoff"
            )
            wdf = hrv_day["window_table"]
            if not wdf.empty:
                wdf_valid = wdf.dropna(subset=["rmssd", "hr_median"])
                w_l2 = wdf_valid[wdf_valid["win_start"] >= cutoff - pd.Timedelta(hours=2)]
                w_l4 = wdf_valid[wdf_valid["win_start"] >= cutoff - pd.Timedelta(hours=4)]
                p_hr_l2 = float(w_l2["hr_median"].median()) if len(w_l2) else np.nan
                p_hr_l4 = float(w_l4["hr_median"].median()) if len(w_l4) else np.nan
                p_hr_day = float(wdf_valid["hr_median"].median()) if len(wdf_valid) else np.nan
                p_rm_l2 = float(w_l2["rmssd"].median()) if len(w_l2) else np.nan
                p_rm_l4 = float(w_l4["rmssd"].median()) if len(w_l4) else np.nan
                p_rm_day = float(wdf_valid["rmssd"].median()) if len(wdf_valid) else np.nan
                if len(w_l4) >= 4:
                    t_hrs = (w_l4["win_start"] - w_l4["win_start"].min()).dt.total_seconds().to_numpy() / 3600.0
                    p_hr_slope = float(np.polyfit(t_hrs, w_l4["hr_median"].to_numpy(), 1)[0]) if np.std(t_hrs) > 0 else 0.0
                    p_rm_slope = float(np.polyfit(t_hrs, w_l4["rmssd"].to_numpy(), 1)[0]) if np.std(t_hrs) > 0 else 0.0
                else:
                    p_hr_slope = np.nan
                    p_rm_slope = np.nan
                w_l4_all = wdf[wdf["win_start"] >= cutoff - pd.Timedelta(hours=4)]
                p_val_frac_l4 = float(w_l4_all["rmssd"].notna().mean()) if len(w_l4_all) else 0.0
            else:
                p_hr_l2 = p_hr_l4 = p_hr_day = p_hr_slope = np.nan
                p_rm_l2 = p_rm_l4 = p_rm_day = p_rm_slope = np.nan
                p_val_frac_l4 = 0.0

            if compute_phys_15m:
                hrv_15m = compute_windowed_hrv(
                    beats_df, win_12h_start, cutoff, rule=rule, window_minutes=15, mode="pre_cutoff"
                )
                key = (rid, str(day_start.date()))
                phys_15m_map[key] = hrv_15m["window_table"]

            feat = dict(row)
            feat.update(
                {
                    "h_prior_nights_cnt": float(h_cnt),
                    "h_prev_rmssd": h_prev_rmssd,
                    "h_prior_med_rmssd": h_prior_med_rmssd,
                    "h_prev_hr": h_prev_hr,
                    "h_prior_med_hr": h_prior_med_hr,
                    "h_prev_sleep_dur_min": h_prev_sleep_dur,
                    "h_hours_since_wake": h_hours_since_wake,
                    "h_prev_rmssd_missing": float(not np.isfinite(h_prev_rmssd)),
                    "h_prev_hr_missing": float(not np.isfinite(h_prev_hr)),
                    "h_prev_sleep_missing": float(not np.isfinite(h_prev_sleep_dur)),
                    "t_total_dur_min": t_total,
                    "t_endurance_dur_min": t_end,
                    "t_strength_dur_min": t_str,
                    "t_n_activities": t_n,
                    "t_zone1_min": t_z1,
                    "t_zone2_min": t_z2,
                    "t_zone3_min": t_z3,
                    "t_zone_missing": t_zone_miss,
                    "t_hours_since_end": t_hrs_end,
                    "t_had_activity": t_had,
                    "t_activities_file_missing": float(not has_acts_file),
                    "f_kcal_total": f_kcal,
                    "f_protein_g": f_prot,
                    "f_carbs_g": f_carb,
                    "f_sugar_g": f_sug,
                    "f_fats_g": f_fat,
                    "f_n_meal_events": f_n,
                    "f_hours_since_last_food": f_hrs_last,
                    "f_frac_kcal_last3h": f_frac_kcal_l3,
                    "f_frac_carbs_last3h": f_frac_carb_l3,
                    "f_kcal_last3h": f_kcal_l3,
                    "f_carbs_last3h": f_carb_l3,
                    "f_no_meal_before_cutoff": f_no_meal,
                    "f_meals_file_missing": float(not has_meals_file),
                    "p_hr_med_last2h": p_hr_l2,
                    "p_hr_med_last4h": p_hr_l4,
                    "p_hr_med_day": p_hr_day,
                    "p_hr_slope_4h": p_hr_slope,
                    "p_rmssd_med_last2h": p_rm_l2,
                    "p_rmssd_med_last4h": p_rm_l4,
                    "p_rmssd_med_day": p_rm_day,
                    "p_rmssd_slope_4h": p_rm_slope,
                    "p_valid_frac_last4h": p_val_frac_l4,
                    "p_phys_last2h_missing": float(not np.isfinite(p_hr_l2)),
                    "p_phys_day_missing": float(not np.isfinite(p_hr_day)),
                }
            )
            feat_rows.append(feat)

    return pd.DataFrame(feat_rows), phys_15m_map


def run_grouped_cv_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    model_kind: str = "ridge",
    n_splits: int = 5,
    log_transform: bool = False,
    residual_base_col: str | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Out-of-fold predictions using GroupKFold by participant_id with inner grouped tuning."""
    groups = df["participant_id"].to_numpy()
    y_raw = df[target_col].to_numpy(dtype=float)
    y_work = np.log(y_raw) if log_transform else y_raw
    X_raw = df[feature_cols].to_numpy(dtype=float)

    if residual_base_col is not None:
        base_raw = df[residual_base_col].to_numpy(dtype=float)
        base_work = np.log(base_raw) if log_transform else base_raw
    else:
        base_work = None

    unique_groups = np.unique(groups)
    k = min(n_splits, len(unique_groups))
    outer = GroupKFold(n_splits=k)
    oof_preds = np.full(len(df), np.nan, dtype=float)

    for tr_idx, te_idx in outer.split(X_raw, y_work, groups):
        X_tr, X_te = X_raw[tr_idx], X_raw[te_idx]
        y_tr = y_work[tr_idx]
        g_tr = groups[tr_idx]

        if base_work is not None:
            tr_global_med = float(np.nanmedian(y_tr))
            b_tr = np.where(np.isfinite(base_work[tr_idx]), base_work[tr_idx], tr_global_med)
            b_te = np.where(np.isfinite(base_work[te_idx]), base_work[te_idx], tr_global_med)
            fit_y = y_tr - b_tr
        else:
            b_te = None
            fit_y = y_tr

        if model_kind in ("ridge", "huber"):
            alpha_grid = (1.0, 10.0, 100.0, 500.0)
            inner_k = min(3, len(np.unique(g_tr)))
            best_alpha = 100.0
            best_mae = float("inf")
            if inner_k >= 2:
                inner = GroupKFold(n_splits=inner_k)
                for alpha in alpha_grid:
                    inner_errs = []
                    for itr, iva in inner.split(X_tr, fit_y, g_tr):
                        est = (
                            Ridge(alpha=alpha)
                            if model_kind == "ridge"
                            else HuberRegressor(alpha=alpha, max_iter=500)
                        )
                        pipe = Pipeline(
                            [
                                ("imp", SimpleImputer(strategy="median")),
                                ("sc", StandardScaler()),
                                ("est", est),
                            ]
                        )
                        pipe.fit(X_tr[itr], fit_y[itr])
                        pred_iva = pipe.predict(X_tr[iva])
                        inner_errs.append(float(np.mean(np.abs(fit_y[iva] - pred_iva))))
                    mean_err = float(np.mean(inner_errs))
                    if mean_err < best_mae:
                        best_mae = mean_err
                        best_alpha = alpha

            final_est = (
                Ridge(alpha=best_alpha)
                if model_kind == "ridge"
                else HuberRegressor(alpha=best_alpha, max_iter=500)
            )
            pipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("est", final_est),
                ]
            )
            pipe.fit(X_tr, fit_y)
            pred_work = pipe.predict(X_te)

        elif model_kind == "xgb":
            model = XGBRegressor(
                max_depth=2,
                n_estimators=80,
                learning_rate=0.05,
                reg_lambda=10.0,
                reg_alpha=1.0,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:absoluteerror",
                random_state=seed,
                n_jobs=1,
                verbosity=0,
            )
            model.fit(X_tr, fit_y)
            pred_work = model.predict(X_te)
        else:
            raise ValueError(f"Unknown model_kind: {model_kind}")

        if b_te is not None:
            pred_work = pred_work + b_te
        oof_preds[te_idx] = np.exp(pred_work) if log_transform else pred_work

    return oof_preds


def run_shrunk_personal_baseline(
    df: pd.DataFrame,
    target_col: str,
    prior_med_col: str,
    prior_cnt_col: str = "h_prior_nights_cnt",
    shrink_k: float = 2.0,
    n_splits: int = 5,
) -> np.ndarray:
    """Simple out-of-fold empirical Bayes baseline shrinking personal prior median to fold mean."""
    groups = df["participant_id"].to_numpy()
    y = df[target_col].to_numpy(dtype=float)
    pm = df[prior_med_col].to_numpy(dtype=float)
    cnt = df[prior_cnt_col].to_numpy(dtype=float)

    outer = GroupKFold(n_splits=min(n_splits, len(np.unique(groups))))
    oof = np.full(len(df), np.nan, dtype=float)
    for tr_idx, te_idx in outer.split(y, y, groups):
        g_med = float(np.nanmedian(y[tr_idx]))
        w = cnt[te_idx] / (cnt[te_idx] + shrink_k)
        pm_te = np.where(np.isfinite(pm[te_idx]), pm[te_idx], g_med)
        oof[te_idx] = w * pm_te + (1.0 - w) * g_med
    return oof
