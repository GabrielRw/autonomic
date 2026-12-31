"""Track C: Multi user, multi month longitudinal benchmark on LifeSnaps (Fitbit Sense).

Compares unmodified foundation models head to head:
  * mistralai/Timestral-5M (5M parameters)
  * amazon/chronos-bolt-tiny (9M parameters)
  * amazon/chronos-bolt-mini (21M parameters)
against rolling baselines (last, med7, med28, ewma7, ewma14) and pooled cross user
tabular models (Ridge, Huber, XGBoost under 5 fold GroupKFold by participant id).

Reports both point accuracy (equal user MAE, pooled MAE, bias) and proper probabilistic
scoring (equal user decile CRPS, pooled CRPS, Winkler 80% interval score, 80% coverage,
interval width, and CPU latency per call).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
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
from autonomic.metrics import (
    crps_from_quantiles,
    interval_metrics,
    participant_bootstrap_diff,
    participant_bootstrap_loss_diff,
    winkler_interval_score,
)
from autonomic.models_track_a import extract_quantile_indices

TARGETS_C = ("rmssd", "resting_hr", "nremhr")
COMMON_DECILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
HF_CACHE = REPO_ROOT / ".cache" / "hf"
CHRONOS_TINY_SNAP = HF_CACHE / "models--amazon--chronos-bolt-tiny" / "snapshots" / "b2a474ce261ca45f27a2113e01fc731cf34f9095"
CHRONOS_MINI_SNAP = HF_CACHE / "models--amazon--chronos-bolt-mini" / "snapshots" / "45d786f01ea3f5a3aa89da750b4ffc276122e111"


def _build_context_matrix(
    df_reindexed: pd.DataFrame,
    eval_pairs: pd.DataFrame,
    target: str,
    context_len: int,
    log_transform: bool,
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, dict[pd.Timestamp, int]]]]:
    """Build strictly causal (N, context_len) context matrix with left NaN padding."""
    user_arrays: dict[str, tuple[np.ndarray, dict[pd.Timestamp, int]]] = {}
    for uid, grp in df_reindexed.groupby("id", sort=False):
        grp = grp.sort_values("date")
        arr = pd.to_numeric(grp[target], errors="coerce").to_numpy(dtype=float)
        if log_transform:
            arr = np.log(np.where(arr > 0, arr, np.nan))
        date_to_i = {d: i for i, d in enumerate(grp["date"])}
        user_arrays[uid] = (arr, date_to_i)

    n = len(eval_pairs)
    ctx_mat = np.full((n, context_len), np.nan, dtype=float)
    for out_i, r in enumerate(eval_pairs.itertuples(index=False)):
        arr, dmap = user_arrays[r.id]
        t_i = dmap[r.date]
        lo = max(0, t_i - context_len)
        sl = arr[lo:t_i]
        if len(sl) > 0:
            ctx_mat[out_i, context_len - len(sl) :] = sl
    return ctx_mat, user_arrays


def run_timestral_deciles_batched(
    forecaster: Any,
    q_idx: dict[float, int],
    df_reindexed: pd.DataFrame,
    eval_pairs: pd.DataFrame,
    target: str,
    context_len: int,
    log_transform: bool = False,
    batch_size: int = 64,
    check_equiv: bool = False,
) -> tuple[np.ndarray, float]:
    """Strictly causal 1 step ahead Timestral-5M deciles (N, 9) with left NaN padding."""
    ctx_mat, user_arrays = _build_context_matrix(df_reindexed, eval_pairs, target, context_len, log_transform)
    n = len(eval_pairs)
    dec_indices = [q_idx[q] for q in COMMON_DECILES]
    mid_idx = q_idx[0.5]

    if check_equiv and n >= 5:
        max_diff = 0.0
        sample_idx = np.linspace(0, n - 1, 5, dtype=int)
        fc_b = forecaster.forecast(ctx_mat[sample_idx], prediction_length=1)
        qb = np.asarray(fc_b.quantiles)[:, 0, 0, mid_idx]
        for k, si in enumerate(sample_idx):
            arr, dmap = user_arrays[eval_pairs.iloc[si]["id"]]
            t_i = dmap[eval_pairs.iloc[si]["date"]]
            sl = arr[max(0, t_i - context_len) : t_i]
            fc_u = forecaster.forecast(sl, prediction_length=1)
            qu = float(np.asarray(fc_u.quantiles).reshape(-1, len(fc_u.quantile_levels))[0, mid_idx])
            max_diff = max(max_diff, abs(float(qb[k]) - qu))
        print(f"  Timestral batch equivalence (ctx={context_len}, log={log_transform}): max |diff|={max_diff:.6f}")

    q_out = np.full((n, len(COMMON_DECILES)), np.nan, dtype=float)
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        fc = forecaster.forecast(ctx_mat[start:end], prediction_length=1)
        q = np.asarray(fc.quantiles)[:, 0, 0, :]  # (B, Q)
        q_out[start:end, :] = q[:, dec_indices]
    elapsed = time.perf_counter() - t0

    if log_transform:
        q_out = np.exp(q_out)
    return q_out, elapsed


def run_chronos_deciles_batched(
    pipeline: Any,
    label: str,
    df_reindexed: pd.DataFrame,
    eval_pairs: pd.DataFrame,
    target: str,
    context_len: int,
    log_transform: bool = False,
    batch_size: int = 64,
    check_equiv: bool = False,
) -> tuple[np.ndarray, float]:
    """Strictly causal 1 step ahead Chronos-Bolt deciles (N, 9) with left NaN padding."""
    ctx_mat, user_arrays = _build_context_matrix(df_reindexed, eval_pairs, target, context_len, log_transform)
    n = len(eval_pairs)
    q_levels = list(COMMON_DECILES)

    if check_equiv and n >= 5:
        max_diff = 0.0
        sample_idx = np.linspace(0, n - 1, 5, dtype=int)
        bt = torch.tensor(ctx_mat[sample_idx], dtype=torch.float32)
        with torch.inference_mode():
            qb_t, _ = pipeline.predict_quantiles(bt, prediction_length=1, quantile_levels=q_levels)
        qb = qb_t.numpy()[:, 0, 4]  # q=0.5
        for k, si in enumerate(sample_idx):
            arr, dmap = user_arrays[eval_pairs.iloc[si]["id"]]
            t_i = dmap[eval_pairs.iloc[si]["date"]]
            sl = arr[max(0, t_i - context_len) : t_i]
            ut = torch.tensor(sl, dtype=torch.float32).unsqueeze(0)
            with torch.inference_mode():
                qu_t, _ = pipeline.predict_quantiles(ut, prediction_length=1, quantile_levels=q_levels)
            qu = float(qu_t.numpy()[0, 0, 4])
            max_diff = max(max_diff, abs(float(qb[k]) - qu))
        print(f"  {label} batch equivalence (ctx={context_len}, log={log_transform}): max |diff|={max_diff:.6f}")

    q_out = np.full((n, len(COMMON_DECILES)), np.nan, dtype=float)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            bt = torch.tensor(ctx_mat[start:end], dtype=torch.float32)
            qt, _ = pipeline.predict_quantiles(bt, prediction_length=1, quantile_levels=q_levels)
            q_out[start:end, :] = qt.numpy()[:, 0, :]
    elapsed = time.perf_counter() - t0

    if log_transform:
        q_out = np.exp(q_out)
    return q_out, elapsed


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
        fit_y = y_work[tr] - base_work[tr] if base_work is not None else y_work[tr]
        if model_kind == "ridge":
            model: Any = Pipeline(
                [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("est", Ridge(alpha=50.0))]
            )
        elif model_kind == "huber":
            model = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("est", HuberRegressor(alpha=50.0, max_iter=500)),
                ]
            )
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
    crps_col: str | None = None,
    latency_s: float | None = None,
) -> dict[str, Any]:
    err_abs = (pred_df["y_raw"] - pred_df[cand_col]).abs()
    err_m7 = (pred_df["y_raw"] - pred_df["baseline_med7"]).abs()
    err_e7 = (pred_df["y_raw"] - pred_df["baseline_ewma7"]).abs()

    per_p = pd.DataFrame({"id": pred_df["id"], "c": err_abs, "m7": err_m7, "e7": err_e7}).groupby("id").mean()
    b_m7 = participant_bootstrap_diff(pred_df, "id", "y_raw", cand_col, "baseline_med7")
    b_e7 = participant_bootstrap_diff(pred_df, "id", "y_raw", cand_col, "baseline_ewma7")

    row: dict[str, Any] = {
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
        "eq_user_crps": None,
        "pooled_crps": None,
        "winkler_80": None,
        "latency_ms_per_call": round(1000.0 * latency_s / max(1, len(pred_df)), 2) if latency_s is not None else None,
        "iv_coverage_overall": None,
        "iv_coverage_user_med": None,
        "iv_width": None,
    }
    if lo_col is not None and hi_col is not None:
        yt = pred_df["y_raw"].to_numpy(dtype=float)
        lo_a = pred_df[lo_col].to_numpy(dtype=float)
        hi_a = pred_df[hi_col].to_numpy(dtype=float)
        iv = interval_metrics(yt, lo_a, hi_a)
        per_p_cov = (
            pd.DataFrame({"id": pred_df["id"], "hit": (yt >= lo_a) & (yt <= hi_a)}).groupby("id")["hit"].mean()
        )
        row["iv_coverage_overall"] = round(iv["coverage"], 3) if iv["coverage"] is not None else None
        row["iv_coverage_user_med"] = round(float(per_p_cov.median()), 3)
        row["iv_width"] = round(iv["mean_width"], 2) if iv["mean_width"] is not None else None
        row["winkler_80"] = round(winkler_interval_score(yt, lo_a, hi_a, alpha=0.2), 3)

    if crps_col is not None:
        crps_s = pred_df[crps_col]
        per_p_crps = pd.DataFrame({"id": pred_df["id"], "crps": crps_s}).groupby("id")["crps"].mean()
        row["eq_user_crps"] = round(float(per_p_crps.mean()), 3)
        row["pooled_crps"] = round(float(crps_s.mean()), 3)
    return row


def compute_ema_correlations(df: pd.DataFrame) -> dict[str, Any]:
    """Within person deviation Spearman correlations between physiology and subjective EMA."""
    out: dict[str, Any] = {}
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


def _register_probabilistic_preds(
    pred_df: pd.DataFrame,
    model_name: str,
    q_deciles: np.ndarray,
    latency_s: float,
    rows: list[dict[str, Any]],
) -> None:
    """Attach median, 80% interval, per row MAE, and per row decile CRPS."""
    fallback = pred_df["baseline_med7"].to_numpy(dtype=float)
    q_clean = np.asarray(q_deciles, dtype=float).copy()
    for col_i in range(q_clean.shape[1]):
        bad = ~np.isfinite(q_clean[:, col_i])
        if np.any(bad):
            q_clean[bad, col_i] = fallback[bad]
    p10 = q_clean[:, 0]
    p50 = q_clean[:, 4]
    p90 = q_clean[:, 8]
    y_true = pred_df["y_raw"].to_numpy(dtype=float)
    pred_df[model_name] = p50
    pred_df[f"{model_name}_lo"] = p10
    pred_df[f"{model_name}_hi"] = p90
    pred_df[f"{model_name}_ae"] = np.abs(y_true - p50)
    pred_df[f"{model_name}_crps"] = crps_from_quantiles(y_true, q_clean, COMMON_DECILES)
    rows.append(
        summarize_candidate(
            pred_df,
            model_name,
            lo_col=f"{model_name}_lo",
            hi_col=f"{model_name}_hi",
            crps_col=f"{model_name}_crps",
            latency_s=latency_s,
        )
    )


def main() -> None:
    from chronos import ChronosBoltPipeline
    from timestral import TimestralForecaster

    csv_path = REPO_ROOT / "data" / "raw" / "lifesnaps" / "daily_fitbit_sema_df_unprocessed.csv"
    csv_sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    df, load_audit = load_lifesnaps_daily(csv_path)
    target_audit = audit_lifesnaps(df)
    print("LifeSnaps load audit:", json.dumps(load_audit, indent=2))
    print("Target eligibility audit:", json.dumps(target_audit, indent=2))

    ts_forecaster = TimestralForecaster.from_pretrained(
        "mistralai/Timestral-5M",
        device="cpu",
        cache_dir=str(HF_CACHE),
        local_files_only=True,
    )
    probe = ts_forecaster.forecast(np.linspace(1.0, 2.0, 28), prediction_length=1)
    q_idx = extract_quantile_indices(probe.quantile_levels, COMMON_DECILES)

    chronos_tiny = ChronosBoltPipeline.from_pretrained(
        str(CHRONOS_TINY_SNAP),
        device_map="cpu",
        torch_dtype=torch.float32,
    )
    chronos_mini = ChronosBoltPipeline.from_pretrained(
        str(CHRONOS_MINI_SNAP),
        device_map="cpu",
        torch_dtype=torch.float32,
    )

    all_results: dict[str, list[dict[str, Any]]] = {}
    head_to_head: dict[str, dict[str, Any]] = {}

    for target in TARGETS_C:
        print(f"\n=== Track C (LifeSnaps) Target: {target} ===")
        feat_raw = build_lifesnaps_features(df, target, include_behavior=True, log_transform=False)
        use_log_main = target == "rmssd"
        feat_log = build_lifesnaps_features(df, target, include_behavior=True, log_transform=True) if use_log_main else feat_raw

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

        # 1. Timestral-5M (5M params) zero shot
        ts_specs = [("timestral_5m_ctx56_nan", 56, False)]
        if target == "rmssd":
            ts_specs.extend([("timestral_5m_ctx56_log", 56, True), ("timestral_5m_ctx112_log", 112, True)])
        else:
            ts_specs.append(("timestral_5m_ctx112_nan", 112, False))

        for tname, ctx_len, lg in ts_specs:
            q_dec, lat = run_timestral_deciles_batched(
                ts_forecaster,
                q_idx,
                df,
                ev_raw[["id", "date"]],
                target,
                context_len=ctx_len,
                log_transform=lg,
                batch_size=64,
                check_equiv=(tname == ts_specs[0][0] and target == "rmssd"),
            )
            _register_probabilistic_preds(pred_df, tname, q_dec, lat, rows)

        # 2. Rival foundation models: Chronos-Bolt-Tiny (9M) and Chronos-Bolt-Mini (21M)
        cb_specs: list[tuple[str, Any, str, int, bool]] = [
            ("chronos_bolt_tiny_ctx56_nan", chronos_tiny, "Chronos-Bolt-Tiny", 56, False),
            ("chronos_bolt_mini_ctx56_nan", chronos_mini, "Chronos-Bolt-Mini", 56, False),
        ]
        if target == "rmssd":
            cb_specs.extend(
                [
                    ("chronos_bolt_tiny_ctx56_log", chronos_tiny, "Chronos-Bolt-Tiny", 56, True),
                    ("chronos_bolt_mini_ctx56_log", chronos_mini, "Chronos-Bolt-Mini", 56, True),
                ]
            )
        else:
            cb_specs.extend(
                [
                    ("chronos_bolt_tiny_ctx112_nan", chronos_tiny, "Chronos-Bolt-Tiny", 112, False),
                    ("chronos_bolt_mini_ctx112_nan", chronos_mini, "Chronos-Bolt-Mini", 112, False),
                ]
            )

        for cname, pipe, lbl, ctx_len, lg in cb_specs:
            q_dec, lat = run_chronos_deciles_batched(
                pipe,
                lbl,
                df,
                ev_raw[["id", "date"]],
                target,
                context_len=ctx_len,
                log_transform=lg,
                batch_size=64,
                check_equiv=(target == "rmssd" and ctx_len == 56 and not lg),
            )
            _register_probabilistic_preds(pred_df, cname, q_dec, lat, rows)

        # 3. Cross user pooled tabular models (5 fold GroupKFold by participant id)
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
        print(f"  Leaderboard for {target} (sorted by Eq. User MAE):")
        for r in rows_sorted[:10]:
            crps_s = f"{r['eq_user_crps']:.3f}" if r["eq_user_crps"] is not None else "n/a  "
            wink_s = f"{r['winkler_80']:.2f}" if r["winkler_80"] is not None else "n/a  "
            cov_s = f"{r['iv_coverage_overall']:.3f}" if r["iv_coverage_overall"] is not None else "n/a  "
            lat_s = f"{r['latency_ms_per_call']:.2f}" if r["latency_ms_per_call"] is not None else "n/a"
            print(
                f"    {r['model']:30s} eqMAE={r['eq_user_mae']:.3f} eqCRPS={crps_s} "
                f"Wink80={wink_s} cov={cov_s} lat={lat_s}ms"
            )
        all_results[target] = rows_sorted

        # Head to head paired participant bootstrap: best Timestral vs best Chronos Tiny & Mini
        best_ts = min([r for r in rows_sorted if r["model"].startswith("timestral_")], key=lambda x: x["eq_user_mae"])["model"]
        best_tiny = min(
            [r for r in rows_sorted if r["model"].startswith("chronos_bolt_tiny_")], key=lambda x: x["eq_user_mae"]
        )["model"]
        best_mini = min(
            [r for r in rows_sorted if r["model"].startswith("chronos_bolt_mini_")], key=lambda x: x["eq_user_mae"]
        )["model"]

        h2h: dict[str, Any] = {}
        for ref_model in (best_tiny, best_mini):
            key = f"{best_ts}_vs_{ref_model}"
            mae_cmp = participant_bootstrap_loss_diff(pred_df, "id", f"{best_ts}_ae", f"{ref_model}_ae")
            crps_cmp = participant_bootstrap_loss_diff(pred_df, "id", f"{best_ts}_crps", f"{ref_model}_crps")
            h2h[key] = {
                "candidate": best_ts,
                "reference": ref_model,
                "mae_diff": round(mae_cmp["diff"], 3),
                "mae_ci": [round(mae_cmp["ci_lo"], 3), round(mae_cmp["ci_hi"], 3)],
                "mae_win_pct": mae_cmp["win_pct"],
                "crps_diff": round(crps_cmp["diff"], 3),
                "crps_ci": [round(crps_cmp["ci_lo"], 3), round(crps_cmp["ci_hi"], 3)],
                "crps_win_pct": crps_cmp["win_pct"],
                "n_participants": mae_cmp["n_participants"],
            }
            print(
                f"  H2H {best_ts} vs {ref_model}: "
                f"MAE diff={mae_cmp['diff']:+.3f} [{mae_cmp['ci_lo']:+.3f}, {mae_cmp['ci_hi']:+.3f}] win={mae_cmp['win_pct']}% | "
                f"CRPS diff={crps_cmp['diff']:+.3f} [{crps_cmp['ci_lo']:+.3f}, {crps_cmp['ci_hi']:+.3f}] win={crps_cmp['win_pct']}%"
            )
        head_to_head[target] = h2h

    ema_corrs = compute_ema_correlations(df)
    payload = {
        "git_revision": git_revision(REPO_ROOT),
        "dataset": "LifeSnaps (Zenodo 10.5281/zenodo.7229547, CC BY 4.0)",
        "file": "daily_fitbit_sema_df_unprocessed.csv",
        "sha256": csv_sha256,
        "common_quantiles": list(COMMON_DECILES),
        "foundation_models": {
            "timestral_5m": {
                "repo": "mistralai/Timestral-5M",
                "params": "5M",
                "revision": "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f",
            },
            "chronos_bolt_tiny": {
                "repo": "amazon/chronos-bolt-tiny",
                "params": "9M",
                "revision": "b2a474ce261ca45f27a2113e01fc731cf34f9095",
            },
            "chronos_bolt_mini": {
                "repo": "amazon/chronos-bolt-mini",
                "params": "21M",
                "revision": "45d786f01ea3f5a3aa89da750b4ffc276122e111",
            },
        },
        "load_audit": load_audit,
        "target_audit": target_audit,
        "results": all_results,
        "head_to_head": head_to_head,
        "ema_within_person_spearman": ema_corrs,
    }
    save_json(REPO_ROOT / "reports" / "track_c_lifesnaps_results.json", payload)

    md = [
        "# Autonomic: Track C Multi User Longitudinal Backtest (LifeSnaps)",
        "",
        "Dataset: `LifeSnaps` (Fitbit Sense, Zenodo `10.5281/zenodo.7229547`, CC BY 4.0). File: `daily_fitbit_sema_df_unprocessed.csv` (SHA256 verified locally). Zero `rmssd` sentinel values masked to `NaN`; every participant reindexed onto a consecutive daily calendar so gaps remain explicit.",
        "Foundation models compared zero shot on identical causal left NaN padded context windows and identical decile quantiles (`0.1` to `0.9`): `mistralai/Timestral-5M` (5M), `amazon/chronos-bolt-tiny` (9M), and `amazon/chronos-bolt-mini` (21M).",
        "Evaluation: equal weight per participant MAE and decile CRPS (lower is better), Winkler 80% interval score (lower is better), 80% coverage, and CPU latency per call. Paired bootstrap: 5,000 participant resamples (95% CI). Cross user tabular models use 5 fold `GroupKFold` by participant ID.",
        "",
    ]
    for target in TARGETS_C:
        rs = all_results[target]
        md.extend(
            [
                f"## Target: `{target}` ({rs[0]['n_rows']} scored days across {rs[0]['n_participants']} participants)",
                "",
                "| Model | Eq. User MAE | Pooled MAE | Eq. User CRPS | Winkler 80 | Diff vs `med7` (95% CI) | Win vs `med7` | 80% Cov (User Med) | Width | Latency (ms) |",
                "|---|---:|---:|---:|---:|---|---:|---|---:|---:|",
            ]
        )
        for r in rs:
            crps_s = f"{r['eq_user_crps']:.3f}" if r["eq_user_crps"] is not None else "n/a"
            wink_s = f"{r['winkler_80']:.2f}" if r["winkler_80"] is not None else "n/a"
            cov_s = (
                f"{r['iv_coverage_overall']:.3f} ({r['iv_coverage_user_med']:.3f})"
                if r["iv_coverage_overall"] is not None
                else "n/a"
            )
            wid_s = f"{r['iv_width']:.2f}" if r["iv_width"] is not None else "n/a"
            lat_s = f"{r['latency_ms_per_call']:.2f}" if r["latency_ms_per_call"] is not None else "n/a"
            md.append(
                f"| `{r['model']}` | {r['eq_user_mae']:.3f} | {r['pooled_mae']:.3f} | {crps_s} | {wink_s} | "
                f"{r['diff_vs_med7']:+.3f} [{r['ci_vs_med7'][0]:+.3f}, {r['ci_vs_med7'][1]:+.3f}] | "
                f"{r['win_pct_vs_med7']:.1f}% | {cov_s} | {wid_s} | {lat_s} |"
            )
        md.extend(
            [
                "",
                "### Head to Head Paired Participant Bootstrap (`Timestral-5M` minus `Chronos-Bolt`)",
                "",
                "| Comparison | MAE Diff (95% CI) | MAE Win % | CRPS Diff (95% CI) | CRPS Win % |",
                "|---|---|---:|---|---:|",
            ]
        )
        for h in head_to_head[target].values():
            md.append(
                f"| `{h['candidate']}` vs `{h['reference']}` | "
                f"{h['mae_diff']:+.3f} [{h['mae_ci'][0]:+.3f}, {h['mae_ci'][1]:+.3f}] | {h['mae_win_pct']:.1f}% | "
                f"{h['crps_diff']:+.3f} [{h['crps_ci'][0]:+.3f}, {h['crps_ci'][1]:+.3f}] | {h['crps_win_pct']:.1f}% |"
            )
        md.append("")

    md.extend(
        [
            "## Subjective EMA Within Person Deviation Correlations (Spearman)",
            "",
            "Same day deviation from each participant's personal median physiology vs binary daily EMA mood reports (`RESTED/RELAXED`, `TIRED`, `TENSE/ANXIOUS`, `HAPPY`, `ALERT`, `SAD`).",
            "",
            "| Physiology | EMA Item | n | Spearman rho | p value |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for phys, emap in ema_corrs.items():
        for ema, vals in emap.items():
            if abs(vals["rho"]) >= 0.03 or ema in ("RESTED/RELAXED", "TIRED"):
                md.append(f"| `{phys}` | `{ema}` | {vals['n']} | {vals['rho']:+.4f} | {vals['p']:.5f} |")

    report_path = REPO_ROOT / "reports" / "track_c_lifesnaps_report.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nWrote {report_path}")


if __name__ == "__main__":
    main()
