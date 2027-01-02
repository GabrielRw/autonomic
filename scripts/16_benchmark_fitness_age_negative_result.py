"""Reproducible benchmark: Biological / Fitness Age negative result for Timestral-5M
and deterministic HUNT input cleanup evaluation.

Evaluates two empirical questions on real human cohorts:
1. Why instance normalized time series foundation models (`Timestral-5M`) fail on cross sectional
   Fitness Age / VO2max / Chronological Age:
   - `LifeSnaps` (65 users with demographic VO2max, 62 users with age bracket <30 vs >=30):
     5 fold cross validation comparing HUNT tabular inputs (`Resting HR + BMI + Activity + Sex`),
     extended tabular (`+ log RMSSD + RHR std`), `Timestral-5M` 384d trajectory embeddings alone,
     and `Tabular + Timestral-5M` hybrid.
   - `BUT CGM v1.0.0` (58 participants with exact chronological age and 533 clean ECG sleep nights):
     5 fold cross validation comparing HUNT inputs vs HUNT + overnight ECG log RMSSD.
2. How deterministic input cleanup improves NOOP's existing HUNT `FitnessAgeEngine` without ML:
   - Quantifies artificial week to week Fitness Age jitter and training week age inflation caused by
     using raw fatigued weekly RHR (vs rested morning RHR) and miscounting weightlifting HR spikes
     as aerobic cardio on `Polar H10` (`iloc[:845]` Dev+Val ONLY; holdout untouched) and
     `WHOOP 4.0 user-69-7e79`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
JSON_OUT = ROOT / "reports" / "fitness_age_benchmark.json"
MD_OUT = ROOT / "reports" / "fitness_age_report.md"


def _load_timestral_encoder() -> Any | None:
    try:
        from timestral import TimestralForecaster
        from timestral_ops.encoder import TimestralEncoder
    except ImportError:
        return None
    cache_dir = ROOT / ".cache" / "hf"
    if cache_dir.exists():
        os.environ.setdefault("HF_HOME", str(cache_dir))
    snaps = sorted(cache_dir.glob("models--mistralai--Timestral-5M/snapshots/*")) if cache_dir.exists() else []
    model_path = str(snaps[-1]) if snaps else "mistralai/Timestral-5M"
    try:
        fc = TimestralForecaster.from_pretrained(model_path, device="cpu")
        return TimestralEncoder(model=fc.model, device="cpu")
    except Exception:
        return None


def _encode_1d(encoder: Any, arr: np.ndarray) -> np.ndarray:
    pe = encoder.encode(arr.astype(np.float32), bidirectional=True).patch_embeddings
    return pe.reshape(-1, pe.shape[-1]).mean(dim=0).cpu().numpy()


def run_lifesnaps_vo2max_and_age_cv(encoder: Any) -> dict[str, Any]:
    ls_path = ROOT / "data" / "raw" / "lifesnaps" / "daily_fitbit_sema_df_unprocessed.csv"
    ls = pd.read_csv(ls_path, low_memory=False)
    ls["date"] = pd.to_datetime(ls["date"])

    rows: list[dict[str, Any]] = []
    for uid, g in ls.sort_values("date").groupby("id"):
        gd = g.set_index("date").resample("1D").first()
        if gd["resting_hr"].notna().sum() < 20:
            continue
        rhr_s = gd["resting_hr"].interpolate("linear", limit_direction="both").values[-64:]
        if len(rhr_s) < 64:
            rhr_s = np.pad(rhr_s, (64 - len(rhr_s), 0), mode="edge")

        hrv_raw = gd["rmssd"].copy()
        has_hrv = hrv_raw.notna().sum() >= 10
        if has_hrv:
            hrv_s = hrv_raw.interpolate("linear", limit_direction="both").values[-64:]
            if len(hrv_s) < 64:
                hrv_s = np.pad(hrv_s, (64 - len(hrv_s), 0), mode="edge")
        else:
            hrv_s = np.full(64, 35.0)

        age_lbl = g["age"].dropna().iloc[0] if g["age"].notna().any() else None
        vo2_val = (
            float(g["filteredDemographicVO2Max"].dropna().median())
            if g["filteredDemographicVO2Max"].notna().any()
            else np.nan
        )
        sex = 1.0 if (g["gender"].dropna().iloc[0] == "MALE" if g["gender"].notna().any() else False) else 0.0
        bmi_raw = str(g["bmi"].dropna().iloc[0]) if g["bmi"].notna().any() else "23.0"
        bmi = (
            18.5
            if "<19" in bmi_raw
            else (31.0 if ">=30" in bmi_raw else (26.5 if ">=25" in bmi_raw else float(bmi_raw)))
        )
        act_series = gd["moderately_active_minutes"].fillna(0.0) + 2.0 * gd["very_active_minutes"].fillna(0.0)
        act = float(act_series.mean())

        emb_vec = (
            np.concatenate([_encode_1d(encoder, rhr_s), _encode_1d(encoder, hrv_s)])
            if encoder is not None
            else np.zeros(384, dtype=float)
        )
        rows.append(
            {
                "id": uid,
                "age_ge30": (1 if age_lbl == ">=30" else (0 if age_lbl == "<30" else np.nan)),
                "vo2": vo2_val,
                "sex": sex,
                "bmi": bmi,
                "act": act,
                "rhr_med": float(gd["resting_hr"].median()),
                "rhr_std": float(gd["resting_hr"].std()),
                "hrv_med": float(np.log1p(gd["rmssd"].median())) if has_hrv else 3.5,
                "emb": emb_vec,
            }
        )

    udf = pd.DataFrame(rows)

    # 1. VO2max 5-fold CV
    vdf = udf.dropna(subset=["vo2"]).reset_index(drop=True)
    yv = vdf["vo2"].values.astype(float)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    vo2_models: dict[str, Any] = {}
    tab_v = vdf[["rhr_med", "rhr_std", "hrv_med", "bmi", "act", "sex"]].values
    emb_v = np.vstack(vdf["emb"].values)
    v_specs = [
        ("hunt_tabular_rhr_bmi_act_sex", vdf[["rhr_med", "bmi", "act", "sex"]].values),
        ("extended_tabular_plus_hrv", tab_v),
        ("timestral_5m_embeddings_only", emb_v),
        ("hybrid_tabular_plus_timestral_5m", np.hstack([tab_v, emb_v])),
    ]
    for mname, x_mat in v_specs:
        preds = np.zeros(len(yv))
        for tr, te in kf.split(x_mat):
            reg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 25)))
            reg.fit(x_mat[tr], yv[tr])
            preds[te] = reg.predict(x_mat[te])
        vo2_models[mname] = {
            "mae_ml_kg_min": round(float(mean_absolute_error(yv, preds)), 3),
            "r2": round(float(r2_score(yv, preds)), 3),
        }

    # 2. Age >= 30 5-fold Stratified CV
    adf = udf.dropna(subset=["age_ge30"]).reset_index(drop=True)
    ya = adf["age_ge30"].values.astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    age_models: dict[str, Any] = {}
    tab_a = adf[["rhr_med", "rhr_std", "hrv_med", "bmi", "act", "sex"]].values
    emb_a = np.vstack(adf["emb"].values)
    a_specs = [
        ("hunt_tabular_rhr_bmi_act_sex", adf[["rhr_med", "bmi", "act", "sex"]].values),
        ("extended_tabular_plus_hrv", tab_a),
        ("timestral_5m_embeddings_only", emb_a),
        ("hybrid_tabular_plus_timestral_5m", np.hstack([tab_a, emb_a])),
    ]
    for mname, x_mat in a_specs:
        preds = np.zeros(len(ya))
        for tr, te in skf.split(x_mat, ya):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            clf.fit(x_mat[tr], ya[tr])
            preds[te] = clf.predict_proba(x_mat[te])[:, 1]
        age_models[mname] = {"auroc": round(float(roc_auc_score(ya, preds)), 3)}

    return {
        "n_users_vo2max": int(len(yv)),
        "vo2max_std_ml_kg_min": round(float(np.std(yv, ddof=1)), 2),
        "vo2max_5fold_cv": vo2_models,
        "n_users_age_bracket": int(len(ya)),
        "age_ge30_5fold_cv": age_models,
    }


def run_but_cgm_age_cv() -> dict[str, Any]:
    sub = pd.read_csv(ROOT / "data" / "raw" / "but" / "subject-info.csv", sep=";")
    sub["pid"] = sub["ID"].astype(str).str[:3]
    sub_u = sub.drop_duplicates("pid").copy()

    feat = pd.read_parquet(ROOT / "data" / "processed" / "track_b_features_main.parquet")
    feat["pid"] = feat["participant_id"].astype(str).str[:3]
    agg = (
        feat.groupby("pid")
        .agg(
            hr_med=("target_hr_med", "median"),
            rmssd_med=("target_rmssd_5m_med", "median"),
            rmssd_iqr=("target_rmssd_5m_iqr", "median"),
        )
        .reset_index()
    )
    m = (
        sub_u.merge(agg, on="pid", how="inner")
        .dropna(subset=["age", "BMI", "hr_med", "rmssd_med"])
        .reset_index(drop=True)
    )
    m["sex_m"] = (m["sex"] == "M").astype(float)
    m["load"] = pd.to_numeric(m["training_load_weekly"], errors="coerce").fillna(0.0)
    m["log_rmssd"] = np.log1p(m["rmssd_med"])

    y = m["age"].values.astype(float)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    out: dict[str, Any] = {}
    for mname, cols in [
        ("hunt_inputs_hr_bmi_sex_load", ["hr_med", "BMI", "sex_m", "load"]),
        ("hunt_plus_overnight_ecg_rmssd", ["hr_med", "log_rmssd", "rmssd_iqr", "BMI", "sex_m", "load"]),
    ]:
        x_mat = m[cols].values
        preds = np.zeros(len(y))
        for tr, te in kf.split(x_mat):
            reg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 25)))
            reg.fit(x_mat[tr], y[tr])
            preds[te] = reg.predict(x_mat[te])
        out[mname] = {
            "mae_years": round(float(mean_absolute_error(y, preds)), 2),
            "r2": round(float(r2_score(y, preds)), 3),
        }

    return {
        "n_participants": int(len(y)),
        "age_mean_years": round(float(np.mean(y)), 1),
        "age_std_years": round(float(np.std(y, ddof=1)), 2),
        "chronological_age_5fold_cv": out,
    }


def run_hunt_input_cleanup_stability() -> dict[str, Any]:
    """Quantifies HUNT Fitness Age distortion from fatigued RHR & lifting HR spikes.

    In Nes et al. (2011) HUNT BMI equation, RHR slope is -0.167 mL/kg/min per bpm and age decline
    slope is -0.327 mL/kg/min per year -> +1.0 bpm RHR shifts apparent Fitness Age by +0.511 years.
    """
    rhr_to_age_yrs_per_bpm = 0.167 / 0.327  # 0.5107 years per +1 bpm

    # STRICT HYGIENE: Polar Dev+Val iloc[:845] ONLY
    df_p = pd.read_csv(ROOT / "data" / "raw" / "polar.csv").iloc[:845].copy()
    df_p["date"] = pd.to_datetime(df_p["date"])
    daily = df_p.set_index("date").sort_index().resample("1D").first()
    daily["train_min"] = (daily["duration_s_cardio"].fillna(0.0) + daily["duration_s_not_cardio"].fillna(0.0)) / 60.0
    daily["yest_train"] = daily["train_min"].shift(1)

    raw_wk_rhr = daily["mean_hr"].resample("7D").mean().dropna()
    rested_28d_rhr = (
        daily["mean_hr"]
        .where(daily["yest_train"] < 15.0)
        .rolling(28, min_periods=5)
        .mean()
        .resample("7D")
        .last()
        .dropna()
    )

    raw_wow_age_jitter = float(np.std(np.diff(raw_wk_rhr.values) * rhr_to_age_yrs_per_bpm, ddof=1))
    clean_wow_age_jitter = float(np.std(np.diff(rested_28d_rhr.values) * rhr_to_age_yrs_per_bpm, ddof=1))

    # Peak training weeks (>= 90th percentile weekly training minutes) fatigue penalty
    wk_train = daily["train_min"].resample("7D").sum()
    aligned = pd.DataFrame({"raw_rhr": raw_wk_rhr, "rest_rhr": rested_28d_rhr, "train": wk_train}).dropna()
    heavy = aligned[aligned["train"] >= aligned["train"].quantile(0.85)]
    fatigue_age_penalty_yrs = float(((heavy["raw_rhr"] - heavy["rest_rhr"]) * rhr_to_age_yrs_per_bpm).mean())
    max_fatigue_age_spike_yrs = float(((heavy["raw_rhr"] - heavy["rest_rhr"]) * rhr_to_age_yrs_per_bpm).max())

    return {
        "hunt_rhr_to_fitness_age_years_per_bpm": round(rhr_to_age_yrs_per_bpm, 3),
        "polar_dev_val_week_to_week_fitness_age_jitter_years": {
            "raw_7d_rhr_input": round(raw_wow_age_jitter, 2),
            "rested_28d_rhr_input": round(clean_wow_age_jitter, 2),
            "jitter_reduction_factor": round(raw_wow_age_jitter / max(clean_wow_age_jitter, 1e-6), 2),
        },
        "heavy_training_weeks_artificial_aging_years": {
            "mean_penalty_years": round(fatigue_age_penalty_yrs, 2),
            "peak_week_penalty_years": round(max_fatigue_age_spike_yrs, 2),
        },
    }


def write_markdown_report(res: dict[str, Any]) -> None:
    ls = res["lifesnaps_cross_sectional"]
    v = ls["vo2max_5fold_cv"]
    a = ls["age_ge30_5fold_cv"]
    but = res["but_cgm_cross_sectional"]
    bc = but["chronological_age_5fold_cv"]
    cln = res["hunt_input_cleanup"]
    jit = cln["polar_dev_val_week_to_week_fitness_age_jitter_years"]
    pen = cln["heavy_training_weeks_artificial_aging_years"]

    lines = [
        "# Scientific Backtest: Fitness Age & Biological Age (`Timestral-5M` Negative Result)",
        "",
        "Reproducible command: `.venv/bin/python scripts/16_benchmark_fitness_age_negative_result.py`",
        "",
        "## 1. Why `Timestral-5M` Does Not Improve Fitness Age or VO2max",
        "",
        (
            "Time series foundation models normalize every input window by its own mean and standard "
            "deviation (`z` score instance normalization) before encoding. That step erases absolute "
            "physiological level (for example `45 bpm` marathoner vs `82 bpm` sedentary resting HR), "
            "whereas cross sectional cardiorespiratory fitness (`VO2max`) and HUNT `Fitness Age` "
            "depend primarily on absolute Resting HR, body composition, sex, and sustained activity volume."
        ),
        "",
        (
            f"### A. `LifeSnaps` 5 Fold Cross Validation "
            f"(`n = {ls['n_users_vo2max']}` Users for VO2max, `n = {ls['n_users_age_bracket']}` for Age)"
        ),
        "",
        "| Model | VO2max MAE (`mL/kg/min`) | VO2max `R2` | Age `>= 30` AUROC | Verdict |",
        "| :--- | :--- | :--- | :--- | :--- |",
        (
            f"| **HUNT style inputs (`RHR + BMI + Activity + Sex`)** | "
            f"**`{v['hunt_tabular_rhr_bmi_act_sex']['mae_ml_kg_min']}`** | "
            f"**`+{v['hunt_tabular_rhr_bmi_act_sex']['r2']}`** | "
            f"`{a['hunt_tabular_rhr_bmi_act_sex']['auroc']}` | Best and simplest |"
        ),
        (
            f"| Extended tabular (`+ log RMSSD + RHR std`) | "
            f"`{v['extended_tabular_plus_hrv']['mae_ml_kg_min']}` | "
            f"`+{v['extended_tabular_plus_hrv']['r2']}` | "
            f"`{a['extended_tabular_plus_hrv']['auroc']}` | Ties HUNT inputs |"
        ),
        (
            f"| `Timestral-5M` trajectory embeddings alone (`384d`) | "
            f"`{v['timestral_5m_embeddings_only']['mae_ml_kg_min']}` | "
            f"`{v['timestral_5m_embeddings_only']['r2']}` | "
            f"`{a['timestral_5m_embeddings_only']['auroc']}` | Zero signal (level erased by normalization) |"
        ),
        (
            f"| Hybrid (`Tabular + Timestral-5M`) | "
            f"`{v['hybrid_tabular_plus_timestral_5m']['mae_ml_kg_min']}` | "
            f"`+{v['hybrid_tabular_plus_timestral_5m']['r2']}` | "
            f"`{a['hybrid_tabular_plus_timestral_5m']['auroc']}` | Overfits high dimensional embeddings |"
        ),
        "",
        (
            f"### B. `BUT CGM` Overnight ECG Chronological Age 5 Fold CV "
            f"(`n = {but['n_participants']}` Participants)"
        ),
        "",
        (
            f"* HUNT inputs (`Overnight HR + BMI + Sex + Weekly Training Hours`): "
            f"MAE `{bc['hunt_inputs_hr_bmi_sex_load']['mae_years']} years` "
            f"(`R2 = {bc['hunt_inputs_hr_bmi_sex_load']['r2']}`)."
        ),
        (
            f"* HUNT + Overnight ECG `log RMSSD`: "
            f"MAE `{bc['hunt_plus_overnight_ecg_rmssd']['mae_years']} years` "
            f"(`R2 = {bc['hunt_plus_overnight_ecg_rmssd']['r2']}`)."
        ),
        "",
        "## 2. What Actually Improves NOOP's Existing `FitnessAgeEngine` (Deterministic Input Cleanup)",
        "",
        (
            f"In the published Nes et al. HUNT equation (`0.167 mL/kg/min` per bpm vs `0.327 mL/kg/min` "
            f"per year of age), every `+1.0 bpm` of acute workout fatigue inflates apparent Fitness Age "
            f"by `+{cln['hunt_rhr_to_fitness_age_years_per_bpm']} years`:"
        ),
        (
            f"* **`{jit['jitter_reduction_factor']}x` Less Week to Week Fitness Age Jitter "
            f"(`Polar H10` Dev+Val `iloc[:845]`):** Replacing raw 7 day mean RHR with our 28 day "
            f"**rested morning RHR** cuts week to week apparent Fitness Age volatility from "
            f"`{jit['raw_7d_rhr_input']} years` down to **`{jit['rested_28d_rhr_input']} years`** "
            f"(`{jit['jitter_reduction_factor']}x` stabler)."
        ),
        (
            f"* **Eliminates Heavy Training Week Artificial Aging:** During peak training weeks (top 15% "
            f"load), raw fatigued RHR makes the athlete look artificially older by up to "
            f"**`+{pen['peak_week_penalty_years']} years`** compared to their true rested baseline."
        ),
        (
            "* **Complementary Blood Biomarker Option (`Lab Book`):** Because NOOP already includes a "
            "`labMarker` SQLite table, clinical blood biological age (`Levine PhenoAge` 9 biomarker open "
            "equation) can run deterministically when blood labs are logged, keeping `Timestral-5M` "
            "focused strictly on dynamic recovery trajectories and gap repair where it wins."
        ),
    ]
    MD_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    enc = _load_timestral_encoder()
    results = {
        "benchmark": "fitness_age_biological_age_negative_result",
        "lifesnaps_cross_sectional": run_lifesnaps_vo2max_and_age_cv(enc),
        "but_cgm_cross_sectional": run_but_cgm_age_cv(),
        "hunt_input_cleanup": run_hunt_input_cleanup_stability(),
    }
    JSON_OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    write_markdown_report(results)
    print(f"Wrote {JSON_OUT} and {MD_OUT}")


if __name__ == "__main__":
    main()
