"""Track B feature ablations (H, T, F, P) and Timestral 15-min physiology check on BUT CGM."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vitalstral.features_track_b import (
    build_track_b_features_table,
    get_block_cols,
    run_grouped_cv_model,
    run_shrunk_personal_baseline,
)
from vitalstral.manifest import git_revision, save_json
from vitalstral.metrics import participant_bootstrap_diff
from vitalstral.models_track_a import extract_quantile_indices

BLOCK_CONFIGS: dict[str, tuple[str, ...]] = {
    "H": ("H",),
    "H+T": ("H", "T"),
    "H+F": ("H", "F"),
    "H+T+F": ("H", "T", "F"),
    "H+T+P": ("H", "T", "P"),
    "H+T+F+P": ("H", "T", "F", "P"),
}

TARGETS_B = (
    ("target_rmssd_5m_med", "h_prior_med_rmssd", True),
    ("target_hr_med", "h_prior_med_hr", False),
)


def evaluate_block_suite(
    feat_df: pd.DataFrame,
    target_col: str,
    prior_med_col: str,
    use_log: bool = False,
    label: str = "main",
) -> dict:
    # Restrict to identical eligible rows (require at least 1 strictly prior night)
    eval_df = feat_df[(feat_df["h_prior_nights_cnt"] >= 1) & feat_df[target_col].notna()].copy().reset_index(drop=True)
    if len(eval_df) < 20 or eval_df["participant_id"].nunique() < 5:
        return {"label": label, "n_nights": int(len(eval_df)), "n_participants": int(eval_df["participant_id"].nunique()), "error": "insufficient_sample"}

    pred_df = eval_df[["participant_id", "rec_id", "evening_date", target_col]].copy()
    pred_df["baseline_shrunk"] = run_shrunk_personal_baseline(eval_df, target_col, prior_med_col, shrink_k=2.0)

    summary_rows = []
    # Baseline equal-weight participant MAE
    g = pred_df.groupby("participant_id").apply(
        lambda x: float(np.mean(np.abs(x[target_col] - x["baseline_shrunk"]))), include_groups=False
    )
    summary_rows.append(
        {
            "config": "baseline_shrunk_med",
            "model": "baseline",
            "eq_participant_mae": round(float(g.mean()), 3),
            "n_nights": int(len(eval_df)),
            "n_participants": int(eval_df["participant_id"].nunique()),
        }
    )

    for mkind in ("ridge", "huber", "xgb"):
        for bname, blocks in BLOCK_CONFIGS.items():
            cols = get_block_cols(blocks)
            col_key = f"{mkind}__{bname}"
            preds = run_grouped_cv_model(
                eval_df,
                cols,
                target_col,
                model_kind=mkind,
                n_splits=5,
                log_transform=use_log,
                residual_base_col=prior_med_col,
            )
            pred_df[col_key] = preds
            per_p = pred_df.groupby("participant_id").apply(
                lambda x: float(np.mean(np.abs(x[target_col] - x[col_key]))), include_groups=False
            )
            b_vs_base = participant_bootstrap_diff(pred_df, "participant_id", target_col, col_key, "baseline_shrunk")
            summary_rows.append(
                {
                    "config": bname,
                    "model": mkind,
                    "eq_participant_mae": round(float(per_p.mean()), 3),
                    "diff_vs_base": round(b_vs_base["diff"], 3),
                    "ci_lo": round(b_vs_base["ci_lo"], 3),
                    "ci_hi": round(b_vs_base["ci_hi"], 3),
                    "n_nights": int(len(eval_df)),
                    "n_participants": int(eval_df["participant_id"].nunique()),
                }
            )

    # Key decision contrasts: H+T vs H+T+F and H+T+P vs H+T+F+P
    contrasts = {}
    for mkind in ("ridge", "huber", "xgb"):
        c1 = participant_bootstrap_diff(pred_df, "participant_id", target_col, f"{mkind}__H+T+F", f"{mkind}__H+T")
        c2 = participant_bootstrap_diff(pred_df, "participant_id", target_col, f"{mkind}__H+T+F+P", f"{mkind}__H+T+P")
        c3 = participant_bootstrap_diff(pred_df, "participant_id", target_col, f"{mkind}__H+T", f"{mkind}__H")
        c4 = participant_bootstrap_diff(pred_df, "participant_id", target_col, f"{mkind}__H+T+P", f"{mkind}__H+T")
        contrasts[mkind] = {
            "food_over_HT_(H+T+F_minus_H+T)": {k: round(v, 3) if isinstance(v, float) else v for k, v in c1.items()},
            "food_over_HTP_(H+T+F+P_minus_H+T+P)": {k: round(v, 3) if isinstance(v, float) else v for k, v in c2.items()},
            "training_over_H_(H+T_minus_H)": {k: round(v, 3) if isinstance(v, float) else v for k, v in c3.items()},
            "phys_over_HT_(H+T+P_minus_H+T)": {k: round(v, 3) if isinstance(v, float) else v for k, v in c4.items()},
        }

    return {
        "label": label,
        "target": target_col,
        "use_log": use_log,
        "n_nights": int(len(eval_df)),
        "n_participants": int(eval_df["participant_id"].nunique()),
        "rows": summary_rows,
        "contrasts": contrasts,
        "predictions": pred_df,
    }


def run_timestral_phys15m_check(
    eval_df: pd.DataFrame,
    phys_15m_map: dict[tuple[str, str], pd.DataFrame],
) -> dict:
    """Compare Timestral 5M forecasts on 15-min pre-cutoff HR/RMSSD vs simple rolling equivalents."""
    from timestral import TimestralForecaster

    forecaster = TimestralForecaster.from_pretrained(
        "mistralai/Timestral-5M",
        device="cpu",
        cache_dir=str(REPO_ROOT / ".cache" / "hf"),
        local_files_only=True,
    )
    probe = forecaster.forecast(np.linspace(50.0, 60.0, 24), prediction_length=1)
    q_idx = extract_quantile_indices(probe.quantile_levels, (0.1, 0.5, 0.9))

    rows = []
    t0 = time.perf_counter()
    for _, r in eval_df.iterrows():
        key = (r["rec_id"], str(pd.Timestamp(r["evening_date"]).date()))
        wdf = phys_15m_map.get(key)
        if wdf is None or wdf.empty:
            continue
        hr_seq = wdf["hr_median"].to_numpy(dtype=float)
        rm_seq = wdf["rmssd"].to_numpy(dtype=float)
        if np.sum(np.isfinite(hr_seq)) < 12 or np.sum(np.isfinite(rm_seq)) < 12:
            continue
        # Last 2h median (8 x 15-min windows) and 4h median (16 x 15-min windows)
        fc_hr = forecaster.forecast(hr_seq, prediction_length=1)
        fc_rm = forecaster.forecast(rm_seq, prediction_length=1)
        q_hr = np.asarray(fc_hr.quantiles).reshape(-1, np.asarray(fc_hr.quantiles).shape[-1])[0]
        q_rm = np.asarray(fc_rm.quantiles).reshape(-1, np.asarray(fc_rm.quantiles).shape[-1])[0]
        rows.append(
            {
                "participant_id": r["participant_id"],
                "target_rmssd_5m_med": r["target_rmssd_5m_med"],
                "target_hr_med": r["target_hr_med"],
                "h_prior_nights_cnt": r["h_prior_nights_cnt"],
                "h_prior_med_rmssd": r["h_prior_med_rmssd"],
                "h_prior_med_hr": r["h_prior_med_hr"],
                "ts_hr_p50": float(q_hr[q_idx[0.5]]),
                "ts_hr_width": float(q_hr[q_idx[0.9]] - q_hr[q_idx[0.1]]),
                "ts_rmssd_p50": float(q_rm[q_idx[0.5]]),
                "ts_rmssd_width": float(q_rm[q_idx[0.9]] - q_rm[q_idx[0.1]]),
                "roll_hr_2h": float(np.nanmedian(hr_seq[-8:])) if np.any(np.isfinite(hr_seq[-8:])) else np.nan,
                "roll_hr_4h": float(np.nanmedian(hr_seq[-16:])) if np.any(np.isfinite(hr_seq[-16:])) else np.nan,
                "roll_rmssd_2h": float(np.nanmedian(rm_seq[-8:])) if np.any(np.isfinite(rm_seq[-8:])) else np.nan,
                "roll_rmssd_4h": float(np.nanmedian(rm_seq[-16:])) if np.any(np.isfinite(rm_seq[-16:])) else np.nan,
            }
        )
    elapsed = time.perf_counter() - t0
    sub = pd.DataFrame(rows)
    if len(sub) < 20 or sub["participant_id"].nunique() < 5:
        return {"n_nights": int(len(sub)), "error": "insufficient_15m_windows"}

    out = {"n_nights": int(len(sub)), "n_participants": int(sub["participant_id"].nunique()), "latency_total_s": round(elapsed, 2), "targets": {}}
    for tcol, pcol, ts_cols, roll_cols in (
        ("target_rmssd_5m_med", "h_prior_med_rmssd", ["ts_rmssd_p50", "ts_rmssd_width"], ["roll_rmssd_2h", "roll_rmssd_4h"]),
        ("target_hr_med", "h_prior_med_hr", ["ts_hr_p50", "ts_hr_width"], ["roll_hr_2h", "roll_hr_4h"]),
    ):
        use_log = tcol == "target_rmssd_5m_med"
        pred_roll = run_grouped_cv_model(sub, [pcol, *roll_cols], tcol, model_kind="ridge", log_transform=use_log, residual_base_col=pcol)
        pred_ts = run_grouped_cv_model(sub, [pcol, *ts_cols], tcol, model_kind="ridge", log_transform=use_log, residual_base_col=pcol)
        pred_both = run_grouped_cv_model(sub, [pcol, *roll_cols, *ts_cols], tcol, model_kind="ridge", log_transform=use_log, residual_base_col=pcol)
        pdf = sub[["participant_id", tcol]].copy()
        pdf["roll"] = pred_roll
        pdf["ts"] = pred_ts
        pdf["both"] = pred_both
        d_ts_vs_roll = participant_bootstrap_diff(pdf, "participant_id", tcol, "ts", "roll")
        d_both_vs_roll = participant_bootstrap_diff(pdf, "participant_id", tcol, "both", "roll")
        out["targets"][tcol] = {
            "ts_minus_roll": {k: round(v, 3) if isinstance(v, float) else v for k, v in d_ts_vs_roll.items()},
            "both_minus_roll": {k: round(v, 3) if isinstance(v, float) else v for k, v in d_both_vs_roll.items()},
        }
    return out


def main() -> None:
    but_root = REPO_ROOT / "data" / "raw" / "but"
    nights_20_std = pd.read_parquet(REPO_ROOT / "data" / "processed" / "but_nights_cutoff20_standard.parquet")
    nights_20_strict = pd.read_parquet(REPO_ROOT / "data" / "processed" / "but_nights_cutoff20_strict.parquet")
    nights_20_loose = pd.read_parquet(REPO_ROOT / "data" / "processed" / "but_nights_cutoff20_loose.parquet")
    nights_22_std = pd.read_parquet(REPO_ROOT / "data" / "processed" / "but_nights_cutoff22_standard.parquet")

    print("Building main Track B feature table (20:00 standard, delay=0, with 15-min phys)...")
    t0 = time.perf_counter()
    feat_main, phys_15m_map = build_track_b_features_table(
        nights_20_std, but_root, rule_name="standard", meal_delay_minutes=0, compute_phys_15m=True
    )
    print(f"Built main table ({len(feat_main)} rows) in {time.perf_counter() - t0:.1f}s")
    feat_main.to_parquet(REPO_ROOT / "data" / "processed" / "track_b_features_main.parquet", index=False)

    # Also build delay sensitivities (30 min and 60 min), 22:00 cutoff, strict/loose rules
    print("Building sensitivity feature tables (delay 30/60m, 22:00 cutoff, strict/loose)...")
    feat_d30, _ = build_track_b_features_table(nights_20_std, but_root, rule_name="standard", meal_delay_minutes=30)
    feat_d60, _ = build_track_b_features_table(nights_20_std, but_root, rule_name="standard", meal_delay_minutes=60)
    feat_22, _ = build_track_b_features_table(nights_22_std, but_root, rule_name="standard", meal_delay_minutes=0)
    feat_strict, _ = build_track_b_features_table(nights_20_strict, but_root, rule_name="strict", meal_delay_minutes=0)
    feat_loose, _ = build_track_b_features_table(nights_20_loose, but_root, rule_name="loose", meal_delay_minutes=0)

    suite_results: dict[str, dict] = {}
    for tcol, pcol, use_log in TARGETS_B:
        print(f"\n=== Track B Target: {tcol} ===")
        res_main = evaluate_block_suite(feat_main, tcol, pcol, use_log=use_log, label="cutoff20_standard_log" if use_log else "cutoff20_standard_raw")
        res_main.pop("predictions", None)
        suite_results[f"{tcol}__main"] = res_main

        # Also compare raw vs log on RMSSD
        if use_log:
            res_raw = evaluate_block_suite(feat_main, tcol, pcol, use_log=False, label="cutoff20_standard_raw")
            res_raw.pop("predictions", None)
            suite_results[f"{tcol}__raw_check"] = res_raw

        # Sensitivities
        for sname, sdf in (
            ("delay30m", feat_d30),
            ("delay60m", feat_d60),
            ("cutoff22", feat_22),
            ("strict_qc", feat_strict),
            ("loose_qc", feat_loose),
        ):
            r = evaluate_block_suite(sdf, tcol, pcol, use_log=use_log, label=sname)
            r.pop("predictions", None)
            suite_results[f"{tcol}__{sname}"] = r

        print("Main contrasts (ridge):")
        print(json.dumps(res_main.get("contrasts", {}).get("ridge", {}), indent=2))

    # Timestral 15-min pre-cutoff physiological check
    print("\n=== Track B Timestral 15-min Physiology Check ===")
    eval_eligible = feat_main[feat_main["h_prior_nights_cnt"] >= 1].reset_index(drop=True)
    ts_phys_res = run_timestral_phys15m_check(eval_eligible, phys_15m_map)
    print(json.dumps(ts_phys_res, indent=2))

    payload = {
        "git_revision": git_revision(REPO_ROOT),
        "suites": suite_results,
        "timestral_15m_phys": ts_phys_res,
    }
    save_json(REPO_ROOT / "reports" / "track_b_results.json", payload)

    # Render reports/track_b_report.md (zero hyphens/dashes in prose)
    md = [
        "# Vitalstral Recovery: Track B Food, Training, and Physiology Ablations",
        "",
        "Dataset: `BUT CGM v1.0.0` (CC BY 4.0). All cross validation folds are grouped strictly by 3 digit participant ID so repeated recordings for participants 154 and 155 always stay in the same fold.",
        "Metric: equal weight per participant MAE (lower is better). Uncertainty: paired participant bootstrap with 5,000 resamples (95% CI).",
        "",
    ]
    for tcol, _, use_log in TARGETS_B:
        r = suite_results[f"{tcol}__main"]
        md.extend([
            f"## Target: `{tcol}` ({r['n_nights']} nights across {r['n_participants']} participants, log transform: {use_log})",
            "",
            "| Model | Feature block | Equal participant MAE | Diff vs shrunk median | 95% CI |",
            "|---|---|---:|---:|---|",
        ])
        for row in r.get("rows", []):
            diff_s = f"{row['diff_vs_base']:+.3f}" if "diff_vs_base" in row else "0.000"
            ci_s = f"[{row['ci_lo']:+.3f}, {row['ci_hi']:+.3f}]" if "ci_lo" in row else "n/a"
            md.append(f"| `{row['model']}` | `{row['config']}` | {row['eq_participant_mae']:.3f} | {diff_s} | {ci_s} |")

        md.extend([
            "",
            "### Key Decision Contrasts (Ridge, Huber, XGBoost)",
            "",
            "| Model | Contrast | MAE A | MAE B | Diff (A minus B) | 95% CI |",
            "|---|---|---:|---:|---:|---|",
        ])
        for mkind, cmap in r.get("contrasts", {}).items():
            for cname, cv in cmap.items():
                md.append(
                    f"| `{mkind}` | `{cname}` | {cv['mae_cand']:.3f} | {cv['mae_ref']:.3f} | {cv['diff']:+.3f} | [{cv['ci_lo']:+.3f}, {cv['ci_hi']:+.3f}] |"
                )

        md.extend(["", "### Sensitivity Checks (Ridge, `H+T+F` minus `H+T` and `H+T+F+P` minus `H+T+P`)", "", "| Sensitivity | Nights | Participants | Food over H+T diff (95% CI) | Food over H+T+P diff (95% CI) |", "|---|---:|---:|---|---|"])
        for sname in ("delay30m", "delay60m", "cutoff22", "strict_qc", "loose_qc"):
            sr = suite_results[f"{tcol}__{sname}"]
            if "error" in sr:
                md.append(f"| `{sname}` | {sr['n_nights']} | {sr.get('n_participants', 0)} | insufficient | insufficient |")
                continue
            rc = sr["contrasts"]["ridge"]
            c1 = rc["food_over_HT_(H+T+F_minus_H+T)"]
            c2 = rc["food_over_HTP_(H+T+F+P_minus_H+T+P)"]
            md.append(
                f"| `{sname}` | {sr['n_nights']} | {sr['n_participants']} | {c1['diff']:+.3f} [{c1['ci_lo']:+.3f}, {c1['ci_hi']:+.3f}] | {c2['diff']:+.3f} [{c2['ci_lo']:+.3f}, {c2['ci_hi']:+.3f}] |"
            )
        md.append("")

    md.extend([
        "## Timestral 5M Pre Cutoff 15 Minute Physiology Check",
        "",
        f"* Evaluated nights: **{ts_phys_res.get('n_nights', 0)}** across **{ts_phys_res.get('n_participants', 0)}** participants",
    ])
    for tcol, tv in ts_phys_res.get("targets", {}).items():
        d1 = tv["ts_minus_roll"]
        d2 = tv["both_minus_roll"]
        md.append(
            f"* `{tcol}`: Timestral minus rolling = **{d1['diff']:+.3f}** [{d1['ci_lo']:+.3f}, {d1['ci_hi']:+.3f}]; Combined minus rolling = **{d2['diff']:+.3f}** [{d2['ci_lo']:+.3f}, {d2['ci_hi']:+.3f}]"
        )

    report_path = REPO_ROOT / "reports" / "track_b_report.md"
    report_path.write_text("\n".join(md) + "\n")
    print(f"\nWrote {report_path}")


if __name__ == "__main__":
    main()
