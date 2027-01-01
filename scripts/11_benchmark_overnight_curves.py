"""Benchmark high frequency timestral-ops overnight curve tasks on real BUT CGM v1.0.0 data.

Evaluates three workflows strictly offline with zero participant leakage:
  1. Overnight 5 minute dropout imputation (30 min and 60 min masked interior gaps).
  2. Whole night shape classification vs daily summary baselines (StratifiedGroupKFold).
  3. Personal BidirectionalTimestralLoRA fine tuning check on the longest single participant.

Writes aggregate metrics only to reports/overnight_curves_benchmark.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from autonomic.data_but_cgm import load_recording_beats
from autonomic.hrv_signals import QUALITY_RULES, compute_windowed_hrv
from autonomic.overnight import (
    DEFAULT_N_BINS,
    _extract_overnight_embeddings,
    _morphology_feature_vector,
    _resample_curve,
)
from autonomic.web import AutonomicAppState

REPO_ROOT = Path(__file__).resolve().parents[1]
BUT_DIR = REPO_ROOT / "data" / "raw" / "but"
FEAT_PARQUET = REPO_ROOT / "data" / "processed" / "track_b_features_main.parquet"
OUT_JSON = REPO_ROOT / "reports" / "overnight_curves_benchmark.json"


def _load_clean_but_curves(max_nights: int = 100) -> list[dict[str, Any]]:
    df = pd.read_parquet(FEAT_PARQUET)
    # Keep clean nights with >= 72 valid 5 minute windows and known activity/meal labels.
    cand = df[
        (df["n_valid_windows_sleep"] >= 72)
        & df["has_meals_file"].astype(bool)
        & df["has_activities_file"].astype(bool)
    ].copy()
    cand = cand.sort_values(["participant_id", "rec_id", "wake_date"]).reset_index(drop=True)

    # First reserve all clean nights of the participant with the most nights (for LoRA test).
    top_pid = str(cand["participant_id"].value_counts().index[0])
    top_rows = cand[cand["participant_id"].astype(str) == top_pid]
    rest_rows = cand[cand["participant_id"].astype(str) != top_pid]

    # Sample up to 2 nights per remaining participant until max_nights is reached.
    picked_rest = rest_rows.groupby("participant_id", sort=False).head(2)
    selected = pd.concat([top_rows, picked_rest], ignore_index=True).head(max_nights)

    beats_cache: dict[str, pd.DataFrame] = {}
    rule = QUALITY_RULES["standard"]
    nights: list[dict[str, Any]] = []

    for _, row in selected.iterrows():
        rec_id = str(row["rec_id"])
        if rec_id not in beats_cache:
            beats_df, _ = load_recording_beats(BUT_DIR / rec_id, rec_id)
            beats_cache[rec_id] = beats_df
        beats = beats_cache[rec_id]
        ws = pd.Timestamp(row["sleep_start"])
        we = pd.Timestamp(row["sleep_end"])
        res = compute_windowed_hrv(beats, ws, we, rule=rule, window_minutes=5)
        wdf = res["window_table"]
        if wdf.empty or len(wdf) < 72:
            continue

        n_exp = int(res["n_expected_windows"])
        hr_arr = np.full(n_exp, np.nan, dtype=float)
        rm_arr = np.full(n_exp, np.nan, dtype=float)
        for _, wr in wdf.iterrows():
            wi = int(wr["win_idx"])
            if 0 <= wi < n_exp:
                hr_arr[wi] = float(wr["hr_median"]) if pd.notna(wr["hr_median"]) else np.nan
                rm_arr[wi] = float(wr["rmssd"]) if pd.notna(wr["rmssd"]) else np.nan

        if int(np.sum(np.isfinite(hr_arr))) < 60 or int(np.sum(np.isfinite(rm_arr))) < 60:
            continue

        nights.append(
            {
                "rec_id": rec_id,
                "participant_id": str(row["participant_id"]),
                "date": str(pd.Timestamp(row["wake_date"]).date()),
                "hr": _resample_curve(hr_arr, DEFAULT_N_BINS),
                "rmssd": _resample_curve(rm_arr, DEFAULT_N_BINS),
                "hr_med": float(row["target_hr_med"]),
                "rmssd_med": float(row["target_rmssd_5m_med"]),
                "rmssd_iqr": float(row["target_rmssd_5m_iqr"]),
                "had_post_cutoff_meal": int(float(row["n_meal_events_post_cutoff"]) > 0),
                "had_activity": int(float(row["t_had_activity"]) > 0),
            }
        )
    return nights


def _bench_imputation(nights: list[dict[str, Any]], imputer: Any) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for metric in ("hr", "rmssd"):
        for gap_bins in (6, 12):
            imp_errs, lin_errs, ff_errs, cov_hits = [], [], [], []
            lat_ms = []
            for ng in nights:
                raw = np.asarray(ng[metric], dtype=float)
                if not np.all(np.isfinite(raw)):
                    continue
                g0 = (len(raw) - gap_bins) // 2
                g1 = g0 + gap_bins
                truth = raw[g0:g1].copy()
                work = raw.copy()
                work[g0:g1] = np.nan

                s = pd.Series(work, dtype=float)
                lin = s.interpolate(method="linear", limit_direction="both").to_numpy(dtype=float)[g0:g1]
                ff = s.ffill().bfill().to_numpy(dtype=float)[g0:g1]

                t0 = time.perf_counter()
                out = imputer.impute(work, direction="bidirectional")
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                qlv = [float(x) for x in out.quantile_levels]
                qa = np.asarray(out.quantiles, dtype=float)
                i10 = int(np.argmin([abs(lv - 0.1) for lv in qlv]))
                i90 = int(np.argmin([abs(lv - 0.9) for lv in qlv]))
                p10 = qa[g0:g1, i10]
                p50 = np.asarray(out.filled_median, dtype=float)[g0:g1]
                p90 = qa[g0:g1, i90]

                imp_errs.extend(np.abs(p50 - truth).tolist())
                lin_errs.extend(np.abs(lin - truth).tolist())
                ff_errs.extend(np.abs(ff - truth).tolist())
                cov_hits.extend(((truth >= p10) & (truth <= p90)).tolist())

            key = f"{metric}_gap{gap_bins}bins_{gap_bins * 5}min"
            results[key] = {
                "n_nights": len(lat_ms),
                "n_points": len(imp_errs),
                "imputer_mae": round(float(np.mean(imp_errs)), 3),
                "linear_mae": round(float(np.mean(lin_errs)), 3),
                "ffill_mae": round(float(np.mean(ff_errs)), 3),
                "mae_delta_vs_linear": round(float(np.mean(imp_errs) - np.mean(lin_errs)), 3),
                "cov80": round(float(np.mean(cov_hits)), 3),
                "median_ms_per_night": round(float(np.median(lat_ms)), 2),
            }
            print(f"  [Impute {key}] {results[key]}", flush=True)
    return results


def _cv_auroc(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[float, np.ndarray]:
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof = np.zeros(len(y), dtype=float)
    for tr, va in sgkf.split(X, y, groups):
        sc = StandardScaler()
        xtr = sc.fit_transform(X[tr])
        xva = sc.transform(X[va])
        clf = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced")
        clf.fit(xtr, y[tr])
        oof[va] = clf.predict_proba(xva)[:, 1]
    return float(roc_auc_score(y, oof)), oof


def _bench_classification(nights: list[dict[str, Any]], encoder: Any) -> dict[str, Any]:
    X_daily = np.asarray([[ng["hr_med"], ng["rmssd_med"], ng["rmssd_iqr"]] for ng in nights], dtype=float)
    X_morph = np.stack([_morphology_feature_vector(ng["hr"], ng["rmssd"]) for ng in nights], axis=0)
    t0 = time.perf_counter()
    X_enc, enc_name = _extract_overnight_embeddings(nights, encoder=encoder, target_len=DEFAULT_N_BINS)
    enc_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    groups = np.asarray([ng["participant_id"] for ng in nights])

    out: dict[str, Any] = {"encoder": enc_name, "encode_total_ms": enc_ms, "tasks": {}}
    for task in ("had_post_cutoff_meal", "had_activity"):
        y = np.asarray([ng[task] for ng in nights], dtype=int)
        auc_daily, _ = _cv_auroc(X_daily, y, groups)
        auc_morph, oof_morph = _cv_auroc(X_morph, y, groups)
        auc_enc, oof_enc = _cv_auroc(X_enc, y, groups)
        auc_fuse = float(roc_auc_score(y, 0.5 * oof_morph + 0.5 * oof_enc))
        out["tasks"][task] = {
            "n_nights": int(len(y)),
            "n_participants": int(len(set(groups.tolist()))),
            "pos_rate": round(float(np.mean(y)), 3),
            "daily_summary_auroc": round(auc_daily, 3),
            "morphology_6d_auroc": round(auc_morph, 3),
            "timestral_enc_4stat_auroc": round(auc_enc, 3),
            "fusion_50_50_auroc": round(auc_fuse, 3),
        }
        print(f"  [Classify {task}] {out['tasks'][task]}", flush=True)
    return out


def _bench_lora_check(nights: list[dict[str, Any]], imputer: Any, model_source: str) -> dict[str, Any]:
    counts = pd.Series([ng["participant_id"] for ng in nights]).value_counts()
    top_pid = str(counts.index[0])
    p_nights = sorted([ng for ng in nights if ng["participant_id"] == top_pid], key=lambda x: x["date"])
    if len(p_nights) < 8:
        return {"skipped": True, "reason": f"Max participant nights = {len(p_nights)} (< 8)"}

    split = max(4, int(round(len(p_nights) * 0.7)))
    train_ng = p_nights[:split]
    test_ng = p_nights[split:]

    train_series = np.stack([np.asarray(ng["hr"], dtype=np.float32) for ng in train_ng], axis=0)
    # Zero shot baseline on held out nights (30 min = 6 bin gap).
    zs_errs = []
    for ng in test_ng:
        raw = np.asarray(ng["hr"], dtype=float)
        g0 = (len(raw) - 6) // 2
        g1 = g0 + 6
        truth = raw[g0:g1].copy()
        work = raw.copy()
        work[g0:g1] = np.nan
        out = imputer.impute(work, direction="bidirectional")
        p50 = np.asarray(out.filled_median, dtype=float)[g0:g1]
        zs_errs.extend(np.abs(p50 - truth).tolist())

    try:
        import torch
        from timestral_ops import BidirectionalTimestralLoRA, LoRAConfig, train_bidirectional_imputer

        t0 = time.perf_counter()
        lora_cfg = LoRAConfig(rank=4, alpha=8.0)
        lora_model = BidirectionalTimestralLoRA.from_pretrained(
            model_source,
            lora_config=lora_cfg,
            device="cpu",
            local_files_only=True,
        )
        losses = train_bidirectional_imputer(
            lora_model,
            train_series,
            epochs=2,
            batch_size=min(4, len(train_series)),
            lr=2e-4,
            min_block=6,
            max_block=12,
            use_amp=False,
        )
        train_s = round(time.perf_counter() - t0, 2)

        lora_model.eval()
        q_lv = [float(x) for x in lora_model.quantile_levels]
        mid_i = int(np.argmin([abs(lv - 0.5) for lv in q_lv]))
        lora_errs = []
        with torch.inference_mode():
            for ng in test_ng:
                raw = np.asarray(ng["hr"], dtype=np.float32)
                g0 = (len(raw) - 6) // 2
                g1 = g0 + 6
                truth = raw[g0:g1].copy()
                obs_t = torch.tensor(np.isfinite(raw), dtype=torch.bool).unsqueeze(0)
                imp_t = torch.zeros_like(obs_t)
                imp_t[0, g0:g1] = True
                x_t = torch.tensor(np.nan_to_num(raw, nan=0.0), dtype=torch.float32).unsqueeze(0)
                q_pred = lora_model(x_t, obs_t, imp_t)[0, g0:g1, mid_i].detach().cpu().numpy()
                lora_errs.extend(np.abs(q_pred - truth).tolist())
        return {
            "participant_id": top_pid,
            "n_train": len(train_ng),
            "n_test": len(test_ng),
            "train_seconds_cpu": train_s,
            "losses": [round(float(x), 4) for x in losses],
            "zero_shot_mae": round(float(np.mean(zs_errs)), 3),
            "lora_mae": round(float(np.mean(lora_errs)), 3),
            "mae_delta": round(float(np.mean(lora_errs) - np.mean(zs_errs)), 3),
        }
    except Exception as exc:
        return {
            "participant_id": top_pid,
            "n_train": len(train_ng),
            "n_test": len(test_ng),
            "zero_shot_mae": round(float(np.mean(zs_errs)), 3),
            "error": str(exc),
        }


def main() -> None:
    print("Loading clean BUT CGM 5 minute overnight curves...", flush=True)
    nights = _load_clean_but_curves(max_nights=100)
    n_parts = len({ng["participant_id"] for ng in nights})
    print(f"Loaded {len(nights)} clean nights across {n_parts} participants.", flush=True)

    state = AutonomicAppState(enable_models=True)
    imputer = state.get_imputer()
    encoder = state.get_encoder()
    assert imputer is not None and encoder is not None

    from autonomic.web import _resolve_model_source

    model_src, _ = _resolve_model_source(state.cache_dir, allow_download=False)
    assert model_src is not None

    print("\n=== 1. Overnight 5 min dropout imputation ===", flush=True)
    imp_res = _bench_imputation(nights, imputer)

    print("\n=== 2. Whole night shape classification (5 fold StratifiedGroupKFold) ===", flush=True)
    cls_res = _bench_classification(nights, encoder)

    print("\n=== 3. Personal BidirectionalTimestralLoRA check ===", flush=True)
    lora_res = _bench_lora_check(nights, imputer, model_src)
    print(f"  [LoRA] {lora_res}", flush=True)

    payload = {
        "dataset": "BUT CGM v1.0.0 (5 minute ECG overnight curves)",
        "n_nights": len(nights),
        "n_participants": n_parts,
        "imputation": imp_res,
        "classification": cls_res,
        "personal_lora_check": lora_res,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
