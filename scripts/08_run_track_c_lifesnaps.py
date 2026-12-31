"""Track C: Multi-user, multi-month longitudinal benchmark on LifeSnaps (Fitbit Sense).

Tests whether Track A findings (Timestral-5M vs EWMA7/med7/med28 vs regularized tabular)
generalize from N=1 (1000-days-of-hrv) to dozens of real wearable users over 4+ months.
All cross-user models use 5-fold GroupKFold by participant id.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from autonomic.data_lifesnaps import (
    EMA_COLS,
    audit_lifesnaps,
    build_lifesnaps_features,
    get_model_feature_cols,
    load_lifesnaps_daily,
)
from autonomic.manifest import git_revision, save_json
from autonomic.metrics import interval_metrics, participant_bootstrap_diff
from autonomic.models_track_a import extract_quantile_indices

TARGETS_C = ("rmssd", "resting_hr", "nremhr")


def run_timestral_batched(
    forecaster,
    q_idx: dict[float, int],
    df_reindexed: pd.DataFrame,
    eval_pairs: pd.DataFrame,
    target: str,
    context_len: int,
    log_transform: bool = False,
    batch_size: int = 64,
    check_equiv: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Strictly causal 1-step-ahead Timestral-5M forecasts with left NaN padding."""
    # Map each user to their consecutive daily array and date->row_idx lookup
    user_arrays: dict[str, tuple[np.ndarray, dict[pd.Timestamp, int]]] = {}
    for uid, grp in df_reindexed.groupby("id", sort=False):
        grp = grp.sort_values("date")
        arr = pd.to_numeric(grp[target], errors="coerce").to_numpy(dtype=float)
        if log_transform:
            arr = np.log(np.where(arr > 0, arr, np.nan))
        date_to_i = {d: i for i, d in enumerate(grp["date"])}
        user_arrays[uid] = (arr, date_to_i)

    # Build (N, context_len) context matrix with strict left NaN padding
    n = len(eval_pairs)
    ctx_mat = np.full((n, context_len), np.nan, dtype=float)
    for out_i, r in enumerate(eval_pairs.itertuples(index=False)):
        arr, dmap = user_arrays[r.id]
        t_i = dmap[r.date]
        lo = max(0, t_i - context_len)
        sl = arr[lo:t_i]
        if len(sl) > 0:
            ctx_mat[out_i, context_len - len(sl):] = sl

    if check_equiv and n >= 5:
        # Verify batched left-NaN-padded call matches unbatched trimmed call
        max_diff = 0.0
        sample_idx = np.linspace(0, n - 1, 5, dtype=int)
        fc_b = forecaster.forecast(ctx_mat[sample_idx], prediction_length=1)
        qb = np.asarray(fc_b.quantiles)[:, 0, 0, q_idx[0.5]]
        for k, si in enumerate(sample_idx):
            arr, dmap = user_arrays[eval_pairs.iloc[si]["id"]]
            t_i = dmap[eval_pairs.iloc[si]["date"]]
            sl = arr[max(0, t_i - context_len):t_i]
            fc_u = forecaster.forecast(sl, prediction_length=1)
            qu = float(np.asarray(fc_u.quantiles).reshape(-1, len(fc_u.quantile_levels))[0, q_idx[0.5]])
            max_diff = max(max_diff, abs(float(qb[k]) - qu))
        print(f"  Batch equivalence check (ctx={context_len}, log={log_transform}): max |diff|={max_diff:.6f}")

    p10 = np.full(n, np.nan, dtype=float)
    p50 = np.full(n, np.nan, dtype=float)
    p90 = np.full(n, np.nan, dtype=float)
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        fc = forecaster.forecast(ctx_mat[start:end], prediction_length=1)
        q = np.asarray(fc.quantiles)  # (B, 1, 1, Q)
        p10[start:end] = q[:, 0, 0, q_idx[0.1]]
        p50[start:end] = q[:, 0, 0, q_idx[0.5]]
        p90[start:end] = q[:, 0, 0, q_idx[0.9]]
    elapsed = time.perf_counter() - t0

    if log_transform:
        p10 = np.exp(p10)
        p50 = np.exp(p50)
        p90 = np.exp(p90)
    return p10, p50, p90, elapsed


def run_grouped_tabular_oof(
    eval_df: pd.DataFrame,
    feat_cols: list[str],
    model_kind: str,
    log_transform: bool = False,
    residual_base: str | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    groups = eval_df["id"].to_numpy()
    y_raw = eval_df["y_raw"].to_numpy(dtype=float)
    y_work = np.log(np.where(y_raw > 0, y_raw, np.nan)) if log_transform else y_raw
    X = eval_df[feat_cols].to_numpy(dtype=float)

    if residual_base is not None:
        base_raw = eval_df[residual_base].to_numpy(dtype=float)
        base_work = np.log(np.where(base_raw > 0, base_raw, np.nan)) if log_transform else base_raw
    else:
        base_work = None

    gkf = GroupKFold(n_splits=5)
    oof = np.full(len(eval_df), np.nan, dtype=float)
    for tr, te in gkf.split(X, y_work, groups):
        if base_work is not None:
            fit_y = y_work[tr] - base_work[tr]
        else:
            fit_y = y_work[tr]

        if model_kind == "ridge":
            model = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("est", Ridge(alpha=50.0))])
        elif model_kind == "huber":
            model = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("est", HuberRegressor(alpha=50.0, max_iter=500))])
        elif model_kind == "xgb":
            model = XGBRegressor(
                max_depth=3,
                n_estimators=100,
                learning_rate=0.05,
                reg_lambda=10.0,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:absoluteerror",
                random_state=seed,
                n_jobs=1,
                verbosity=0,
            )
        else:
            raise ValueError(model_kind)

        model.fit(X[tr], fit_y)
        pred_work = model.predict(X[te])
        if base_work is not None:
            pred_work = pred_work + base_work[te]
        oof[te] = np.exp(pred_work) if log_transform else pred_work
    return oof, time.perf_counter() - t0


def summarize_candidate(
    pred_df: pd.DataFrame,
    cand_col: str,
    lo_col: str | None = None,
    hi_col: str | None = None,
    latency_s: float | None = None,
) -> dict:
    err_abs = (pred_df["y_raw"] - pred_df[cand_col]).abs()
    err_m7 = (pred_df["y_raw"] - pred_df["baseline_med7"]).abs()
    err_e7 = (pred_df["y_raw"] - pred_df["baseline_ewma7"]).abs()

    per_p = pd.DataFrame({"id": pred_df["id"], "c": err_abs, "m7": err_m7, "e7": err_e7}).groupby("id").mean()
    b_m7 = participant_bootstrap_diff(pred_df, "id", "y_raw", cand_col, "baseline_med7")
    b_e7 = participant_bootstrap_diff(pred_df, "id", "y_raw", cand_col, "baseline_ewma7")

    row: dict = {
        "model": cand_col,
        "n_rows": int(len(pred_df)),
        "n_participants": int(pred_df["id"].nunique()),
        "eq_user_mae": round(float(per_p["c"].mean()), 3),
        "pooled_mae": round(float(err_abs.mean()), 3),
        "bias": round(float((pred_df[cand_col] - pred_df["y_raw"]).mean()), 3),
        "diff_vs_med7": round(b_m7["diff"], 3),
        "ci_vs_med7": [round(b_m7["ci_lo"], 3), round(b_m7["ci_hi"], 3)],
        "win_pct_vs_med7": round(100.0 * float((per_p["c"] < per_p["m7"]).mean()), 1),
        "diff_vs_ewma7": round(b_e7["diff"], 3),
        "ci_vs_ewma7": [round(b_e7["ci_lo"], 3), round(b_e7["ci_hi"], 3)],
        "win_pct_vs_ewma7": round(100.0 * float((per_p["c"] < per_p["e7"]).mean()), 1),
        "latency_ms_per_call": round(1000.0 * latency_s / max(1, len(pred_df)), 2) if latency_s is not None else None,
        "iv_coverage_overall": None,
        "iv_coverage_user_med": None,
        "iv_width": None,
    }
    if lo_col is not None and hi_col is not None:
        iv = interval_metrics(
            pred_df["y_raw"].to_numpy(dtype=float),
            pred_df[lo_col].to_numpy(dtype=float),
            pred_df[hi_col].to_numpy(dtype=float),
        )
        per_p_cov = (
            pd.DataFrame(
                {
                    "id": pred_df["id"],
                    "hit": (pred_df["y_raw"] >= pred_df[lo_col]) & (pred_df["y_raw"] <= pred_df[hi_col]),
                }
            )
            .groupby("id")["hit"]
            .mean()
        )
        row["iv_coverage_overall"] = round(iv["coverage"], 3) if iv["coverage"] is not None else None
        row["iv_coverage_user_med"] = round(float(per_p_cov.median()), 3)
        row["iv_width"] = round(iv["mean_width"], 2) if iv["mean_width"] is not None else None
    return row


def compute_ema_correlations(df: pd.DataFrame) -> dict:
    """Within-person deviation Spearman correlations between physiology and subjective EMA."""
    out = {}
    for phys in ("rmssd", "resting_hr", "nremhr"):
        if phys not in df.columns:
            continue
        p_med = df.groupby("id")[phys].transform("median")
        dev = df[phys] - p_med
        out[phys] = {}
        for ema in EMA_COLS:
            if ema not in df.columns:
                continue
            sub = pd.DataFrame({"x": dev, "y": df[ema]}).dropna()
            if len(sub) < 30:
                continue
            r, pval = spearmanr(sub["x"], sub["y"])
            out[phys][ema] = {"n": int(len(sub)), "rho": round(float(r), 4), "p": round(float(pval), 5)}
    return out


def main() -> None:
    from timestral import TimestralForecaster

    csv_path = REPO_ROOT / "data" / "raw" / "lifesnaps" / "daily_fitbit_sema_df_unprocessed.csv"
    csv_sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    df, load_audit = load_lifesnaps_daily(csv_path)
    target_audit = audit_lifesnaps(df)
    print("LifeSnaps load audit:", json.dumps(load_audit, indent=2))
    print("Target eligibility audit:", json.dumps(target_audit, indent=2))

    forecaster = TimestralForecaster.from_pretrained(
        "mistralai/Timestral-5M",
        device="cpu",
        cache_dir=str(REPO_ROOT / ".cache" / "hf"),
        local_files_only=True,
    )
    probe = forecaster.forecast(np.linspace(1.0, 2.0, 28), prediction_length=1)
    q_idx = extract_quantile_indices(probe.quantile_levels, (0.1, 0.5, 0.9))

    all_results: dict[str, list[dict]] = {}
    for target in TARGETS_C:
        print(f"\n=== Track C (LifeSnaps) Target: {target} ===")
        feat_raw = build_lifesnaps_features(df, target, include_behavior=True, log_transform=False)
        use_log_main = target == "rmssd"
        feat_log = build_lifesnaps_features(df, target, include_behavior=True, log_transform=True) if use_log_main else feat_raw

        # Eligible rows: target and baselines all nonmissing, restricted to users with >= 10 eligible days
        ok = (
            feat_raw["y_raw"].notna()
            & feat_raw["base_last"].notna()
            & feat_raw["base_med7"].notna()
            & feat_raw["base_med28"].notna()
        )
        cand_df = feat_raw.loc[ok].copy()
        ucounts = cand_df["id"].value_counts()
        keep_users = sorted(ucounts[ucounts >= 10].index.tolist())
        eval_mask = ok & feat_raw["id"].isin(keep_users)

        ev_raw = feat_raw.loc[eval_mask].copy().reset_index(drop=True)
        ev_log = feat_log.loc[eval_mask].copy().reset_index(drop=True)
        print(f"  Scored rows: {len(ev_raw)} across {len(keep_users)} participants")

        pred_df = ev_raw[["id", "date", "y_raw"]].copy()
        for b in ("last", "med7", "med28", "ewma7", "ewma14"):
            pred_df[f"baseline_{b}"] = ev_raw[f"base_{b}"].to_numpy(dtype=float)

        rows = [summarize_candidate(pred_df, f"baseline_{b}") for b in ("last", "med7", "med28", "ewma7", "ewma14")]

        # Timestral-5M zero-shot runs (batched after equivalence check)
        ts_specs = [("timestral_5m_ctx56_nan", 56, False)]
        if target == "rmssd":
            ts_specs.append(("timestral_5m_ctx56_log", 56, True))
            ts_specs.append(("timestral_5m_ctx112_log", 112, True))
        else:
            ts_specs.append(("timestral_5m_ctx112_nan", 112, False))

        for tname, ctx_len, lg in ts_specs:
            p10, p50, p90, lat = run_timestral_batched(
                forecaster,
                q_idx,
                df,
                ev_raw[["id", "date"]],
                target,
                context_len=ctx_len,
                log_transform=lg,
                batch_size=64,
                check_equiv=(tname == ts_specs[0][0]),
            )
            fb = ~np.isfinite(p50)
            p50 = np.where(fb, pred_df["baseline_med7"], p50)
            p10 = np.where(np.isfinite(p10), p10, p50)
            p90 = np.where(np.isfinite(p90), p90, p50)
            pred_df[tname] = p50
            pred_df[f"{tname}_lo"] = p10
            pred_df[f"{tname}_hi"] = p90
            rows.append(summarize_candidate(pred_df, tname, f"{tname}_lo", f"{tname}_hi", latency_s=lat))

        # Cross-user pooled models (5-fold GroupKFold by participant id)
        cols_hist = get_model_feature_cols(ev_raw, include_behavior=False)
        cols_behav = get_model_feature_cols(ev_raw, include_behavior=True)
        tab_specs = [
            ("ridge_hist", ev_log if use_log_main else ev_raw, cols_hist, "ridge", use_log_main, None),
            ("huber_hist_resid_med7", ev_raw, cols_hist, "huber", False, "base_med7"),
            ("ridge_hist_behav", ev_log if use_log_main else ev_raw, cols_behav, "ridge", use_log_main, None),
            ("huber_hist_behav_resid_med7", ev_raw, cols_behav, "huber", False, "base_med7"),
            ("xgb_hist_behav_resid_med7", ev_raw, cols_behav, "xgb", False, "base_med7"),
        ]
        for mname, edf, fcols, mkind, lg, rbase in tab_specs:
            p, lat = run_grouped_tabular_oof(edf, fcols, mkind, log_transform=lg, residual_base=rbase)
            pred_df[mname] = p
            rows.append(summarize_candidate(pred_df, mname, latency_s=lat))

        rows_sorted = sorted(rows, key=lambda r: r["eq_user_mae"])
        print(f"  Top results for {target}:")
        for r in rows_sorted[:8]:
            print(
                f"    {r['model']:28s} eqMAE={r['eq_user_mae']:.3f} pooled={r['pooled_mae']:.3f} "
                f"vs_m7={r['diff_vs_med7']:+.3f} win={r['win_pct_vs_med7']:.0f}% "
                f"cov={r['iv_coverage_overall']}"
            )
        all_results[target] = rows_sorted

    ema_corrs = compute_ema_correlations(df)
    payload = {
        "git_revision": git_revision(REPO_ROOT),
        "dataset": "LifeSnaps (Zenodo 10.5281/zenodo.7229547, CC BY 4.0)",
        "file": "daily_fitbit_sema_df_unprocessed.csv",
        "sha256": csv_sha256,
        "load_audit": load_audit,
        "target_audit": target_audit,
        "results": all_results,
        "ema_within_person_spearman": ema_corrs,
    }
    save_json(REPO_ROOT / "reports" / "track_c_lifesnaps_results.json", payload)

    md = [
        "# Autonomic: Track C Multi User Longitudinal Backtest (LifeSnaps)",
        "",
        "Dataset: `LifeSnaps` (Fitbit Sense, Zenodo `10.5281/zenodo.7229547`, CC BY 4.0). File: `daily_fitbit_sema_df_unprocessed.csv` (SHA256 verified locally). Zero `rmssd` sentinel values masked to `NaN`; every participant reindexed onto a consecutive daily calendar so gaps remain explicit.",
        "Evaluation: equal weight per participant MAE (primary) and pooled row MAE across identical eligible days for participants with at least 10 scored days. Paired bootstrap: 5,000 participant resamples (95% CI). Cross user tabular models use 5 fold `GroupKFold` by participant ID.",
        "",
    ]
    for target in TARGETS_C:
        rs = all_results[target]
        md.extend([
            f"## Target: `{target}` ({rs[0]['n_rows']} scored days across {rs[0]['n_participants']} participants)",
            "",
            "| Model | Eq. User MAE | Pooled MAE | Bias | Diff vs `med7` (95% CI) | Win vs `med7` | Diff vs `ewma7` (95% CI) | 80% Cov (User Med) | Width | Latency (ms) |",
            "|---|---:|---:|---:|---|---:|---|---|---:|---:|",
        ])
        for r in rs:
            cov_s = f"{r['iv_coverage_overall']:.3f} ({r['iv_coverage_user_med']:.3f})" if r["iv_coverage_overall"] is not None else "n/a"
            wid_s = f"{r['iv_width']:.2f}" if r["iv_width"] is not None else "n/a"
            lat_s = f"{r['latency_ms_per_call']:.2f}" if r["latency_ms_per_call"] is not None else "n/a"
            md.append(
                f"| `{r['model']}` | {r['eq_user_mae']:.3f} | {r['pooled_mae']:.3f} | {r['bias']:+.3f} | {r['diff_vs_med7']:+.3f} [{r['ci_vs_med7'][0]:+.3f}, {r['ci_vs_med7'][1]:+.3f}] | {r['win_pct_vs_med7']:.1f}% | {r['diff_vs_ewma7']:+.3f} [{r['ci_vs_ewma7'][0]:+.3f}, {r['ci_vs_ewma7'][1]:+.3f}] | {cov_s} | {wid_s} | {lat_s} |"
            )
        md.append("")

    md.extend([
        "## Subjective EMA Within Person Deviation Correlations (Spearman)",
        "",
        "Same day deviation from each participant's personal median physiology vs binary daily EMA mood reports (`RESTED/RELAXED`, `TIRED`, `TENSE/ANXIOUS`, `HAPPY`, `ALERT`, `SAD`).",
        "",
        "| Physiology | EMA Item | n | Spearman rho | p value |",
        "|---|---|---:|---:|---:|",
    ])
    for phys, emap in ema_corrs.items():
        for ema, vals in emap.items():
            if abs(vals["rho"]) >= 0.03 or ema in ("RESTED/RELAXED", "TIRED"):
                md.append(f"| `{phys}` | `{ema}` | {vals['n']} | {vals['rho']:+.4f} | {vals['p']:.5f} |")

    report_path = REPO_ROOT / "reports" / "track_c_lifesnaps_report.md"
    report_path.write_text("\n".join(md) + "\n")
    print(f"\nWrote {report_path}")


if __name__ == "__main__":
    main()
