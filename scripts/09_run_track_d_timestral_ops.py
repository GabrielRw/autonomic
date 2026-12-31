"""Track D: Event detection, categorization, and gap imputation using GabrielRw/timestral-ops.

Evaluates:
  - D1a: 1000-days-of-hrv binary stressor detection (purged 5-block chronological CV, 7-day gap)
  - D1b: 1000-days-of-hrv 4-class event categorization (episode-grouped CV: sick, stress, travel, alcohol)
  - D2a/D2b: BUT CGM 24h 15-min (HR, RMSSD) curves for sport_activity_today and illness_symptoms
    (5-fold StratifiedGroupKFold by participant ID)
  - D3: Retrospective 3-day and 7-day interior gap imputation on 1000-days-of-hrv and LifeSnaps
    (forward vs bidirectional TimestralImputer vs linear interpolation vs forward fill)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from autonomic.data_lifesnaps import load_lifesnaps_daily
from autonomic.data_polar import load_polar_dataframe
from autonomic.manifest import git_revision, save_json
from autonomic.track_d_events import (
    MULTICLASS_CATEGORIES,
    build_but_daily_24h_windows,
    build_polar_event_windows,
    purged_chronological_splits,
    sample_interior_gap_windows,
)

SNAP_PATH = str(
    (
        REPO_ROOT
        / ".cache"
        / "hf"
        / "models--mistralai--Timestral-5M"
        / "snapshots"
        / "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f"
    ).resolve()
)


def make_logreg() -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(alpha=2.0, class_weight="balanced", max_iter=1000, random_state=42)),
    ])


def make_xgb_clf() -> XGBClassifier:
    return XGBClassifier(
        max_depth=3,
        n_estimators=80,
        learning_rate=0.05,
        reg_lambda=5.0,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=1,
        verbosity=0,
        eval_metric="logloss",
    )


def eval_binary_cv(name: str, y: np.ndarray, probs: np.ndarray, elapsed_s: float, extra: dict | None = None) -> dict:
    valid = np.isfinite(probs)
    yt, pt = y[valid], probs[valid]
    preds = (pt >= 0.5).astype(int)
    row = {
        "model": name,
        "n": int(len(yt)),
        "pos": int(yt.sum()),
        "auroc": round(float(roc_auc_score(yt, pt)), 4),
        "pr_auc": round(float(average_precision_score(yt, pt)), 4),
        "balanced_acc": round(float(balanced_accuracy_score(yt, preds)), 4),
        "time_s": round(elapsed_s, 2),
    }
    if extra:
        row.update(extra)
    return row


def eval_multiclass_cv(
    name: str,
    y: np.ndarray,
    preds: np.ndarray,
    classes: list[str],
    elapsed_s: float,
    extra: dict | None = None,
) -> dict:
    cm = confusion_matrix(y, preds, labels=list(range(len(classes))))
    per_cls_rec = {}
    for i, c in enumerate(classes):
        denom = int(cm[i].sum())
        per_cls_rec[c] = round(float(cm[i, i] / denom), 3) if denom > 0 else 0.0
    row = {
        "model": name,
        "n": int(len(y)),
        "macro_f1": round(float(f1_score(y, preds, average="macro", zero_division=0)), 4),
        "balanced_acc": round(float(balanced_accuracy_score(y, preds)), 4),
        "accuracy": round(float(accuracy_score(y, preds)), 4),
        "per_class_recall": per_cls_rec,
        "confusion_matrix": cm.tolist(),
        "time_s": round(elapsed_s, 2),
    }
    if extra:
        row.update(extra)
    return row


def extract_frozen_dense_once(
    X_win: np.ndarray,
    shifts: tuple[int, ...],
    label: str,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    from timestral_ops.encoder import TimestralEncoder

    t0 = time.perf_counter()
    encoder = TimestralEncoder.from_pretrained(SNAP_PATH, device="cpu", local_files_only=True)
    with torch.inference_mode():
        dense_views, valid = encoder.extract_dense_views(
            context=X_win,
            observation_mask=None,
            encoding_mode="dual_causal",
            shifts=shifts,
            min_series_len=128,
            batch_size=64,
            global_norm=None,
        )
    dt = time.perf_counter() - t0
    seq_tensor = dense_views["combined"].detach()
    val_tensor = valid.detach()
    print(f"    [{label}] Extracted frozen views {tuple(seq_tensor.shape)} shifts={shifts} in {dt:.1f}s", flush=True)
    return seq_tensor, val_tensor, dt


def run_cv_on_frozen_views(
    seq_tensor: torch.Tensor,
    val_tensor: torch.Tensor,
    X_win: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    preset: str = "pure",
    qconv_out_channels: int = 16,
    multiclass: bool = False,
    label: str = "task",
) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Fit qconv/rconv/scalers/LOO heads strictly inside each fold's training split."""
    from timestral_ops.classifier import (
        LOOKernelRidgeClassifier,
        LOORidgeClassifier,
        _apply_block_scaler,
        _fit_block_scaler,
    )
    from timestral_ops.encoder import (
        QuantileConvFeatureExtractor,
        RawMultiScaleConvExtractor,
        _pool_patch_embeddings,
    )

    t0 = time.perf_counter()
    seq_np = seq_tensor.numpy().astype(np.float32)
    val_np = val_tensor.numpy()
    pooled = _pool_patch_embeddings(seq_np, val_np).reshape(len(y), -1).astype(np.float32)

    n = len(y)
    probs = np.full(n, np.nan, dtype=np.float64) if not multiclass else None
    preds = np.full(n, -1, dtype=int)

    for fold_i, (tr, te) in enumerate(splits):
        with torch.inference_mode():
            qconv = QuantileConvFeatureExtractor(
                in_channels=seq_np.shape[-1],
                out_channels=qconv_out_channels,
                kernel_sizes=(3, 5, 7),
                dilations=(1, 2, 4),
                seed=42,
            )
            qconv.fit(seq_tensor[tr], val_tensor[tr], device="cpu")
            cf_tr = qconv.transform(seq_tensor[tr], val_tensor[tr], device="cpu", batch_size=128).reshape(len(tr), -1)
            cf_te = qconv.transform(seq_tensor[te], val_tensor[te], device="cpu", batch_size=128).reshape(len(te), -1)
        e_tr = np.concatenate([pooled[tr], cf_tr], axis=-1).astype(np.float32)
        e_te = np.concatenate([pooled[te], cf_te], axis=-1).astype(np.float32)
        em, es = _fit_block_scaler(e_tr)
        m_tr = _apply_block_scaler(e_tr, em, es, weight=1.0)
        m_te = _apply_block_scaler(e_te, em, es, weight=1.0)

        if preset == "hybrid":
            with torch.inference_mode():
                rconv = RawMultiScaleConvExtractor(seed=42)
                rconv.fit(X_win[tr], observation_mask=None, device="cpu")
                r_tr = rconv.transform(X_win[tr], observation_mask=None, device="cpu")
                r_te = rconv.transform(X_win[te], observation_mask=None, device="cpu")
            rm, rs = _fit_block_scaler(r_tr)
            rs_tr = _apply_block_scaler(r_tr, rm, rs, weight=1.0)
            rs_te = _apply_block_scaler(r_te, rm, rs, weight=1.0)
            w_emb = 1.0 / np.sqrt(max(m_tr.shape[1], 1))
            w_raw = 1.0 / np.sqrt(max(rs_tr.shape[1], 1))
            m_tr = np.concatenate([m_tr * w_emb, rs_tr * w_raw], axis=-1)
            m_te = np.concatenate([m_te * w_emb, rs_te * w_raw], axis=-1)

        head_lin = LOORidgeClassifier(scoring="accuracy", device="cpu").fit(m_tr, y[tr])
        head_ker = LOOKernelRidgeClassifier(scoring="accuracy", device="cpu").fit(m_tr, y[tr])
        head = head_ker if (head_ker.loo_accuracy_ or 0.0) > (head_lin.loo_accuracy_ or 0.0) else head_lin
        p_te = head.predict_proba(m_te)
        preds[te] = head.classes_[np.argmax(p_te, axis=1)].astype(int)
        if probs is not None:
            pos_idx = list(head.classes_).index(1)
            probs[te] = p_te[:, pos_idx]
        print(f"    [{label}/{preset}] fold {fold_i + 1}/{len(splits)} done ({time.perf_counter() - t0:.1f}s)", flush=True)

    return preds, probs, time.perf_counter() - t0


def run_polar_d1() -> dict:
    polar_df = load_polar_dataframe(REPO_ROOT / "data" / "raw" / "polar.csv")
    ds = build_polar_event_windows(polar_df, window_len=28)
    meta = ds["meta"]
    X_win = ds["X_win"]
    X_z = ds["X_z"]
    X_tab = ds["X_tab"]
    print(f"D1 Polar windows: shape={X_win.shape}, stressors={meta['is_stressor'].sum()}/{len(meta)}", flush=True)

    splits_d1a = list(purged_chronological_splits(meta["date"], n_blocks=5, purge_days=7))
    y_bin = meta["is_stressor"].to_numpy(dtype=int)
    d1a_rows = []

    for mname, X_use in (("rolling_28d_zscore_logreg", X_z), ("tabular_window_logreg", X_tab)):
        t0 = time.perf_counter()
        probs = np.full(len(y_bin), np.nan)
        for tr, te in splits_d1a:
            m = make_logreg()
            m.fit(X_use[tr], y_bin[tr])
            probs[te] = m.predict_proba(X_use[te])[:, 1]
        d1a_rows.append(eval_binary_cv(mname, y_bin, probs, time.perf_counter() - t0))

    t0 = time.perf_counter()
    probs = np.full(len(y_bin), np.nan)
    for tr, te in splits_d1a:
        pos = max(1, int(y_bin[tr].sum()))
        neg = max(1, int(len(tr) - pos))
        m = make_xgb_clf()
        m.set_params(scale_pos_weight=neg / pos)
        m.fit(X_tab[tr], y_bin[tr])
        probs[te] = m.predict_proba(X_tab[te])[:, 1]
    d1a_rows.append(eval_binary_cv("tabular_window_xgb", y_bin, probs, time.perf_counter() - t0))

    # Extract frozen views ONCE for D1a (shifts=(0, 16), qconv_out_channels=16) and reuse across pure/hybrid
    seq_d1a, val_d1a, enc_dt_d1a = extract_frozen_dense_once(X_win, shifts=(0, 16), label="D1a")
    for preset in ("pure", "hybrid"):
        _, pr, head_dt = run_cv_on_frozen_views(
            seq_d1a, val_d1a, X_win, y_bin, splits_d1a,
            preset=preset, qconv_out_channels=16, multiclass=False, label="D1a",
        )
        d1a_rows.append(
            eval_binary_cv(
                f"timestral_ops_{preset}", y_bin, pr, enc_dt_d1a + head_dt,
                extra={"shifts": [0, 16], "qconv_out_channels": 16},
            )
        )

    print("D1a Binary Stressor Detection (purged 5-block chronological CV):", flush=True)
    for r in sorted(d1a_rows, key=lambda x: -x["auroc"]):
        print(f"  {r['model']:28s} AUROC={r['auroc']:.4f} PR-AUC={r['pr_auc']:.4f} BalAcc={r['balanced_acc']:.4f} t={r['time_s']}s", flush=True)

    # D1b: 4-class event categorization with FULL 4-shift + out_channels=48
    mask_mc = meta["category"].isin(MULTICLASS_CATEGORIES).to_numpy()
    m_mc = meta.loc[mask_mc].reset_index(drop=True)
    cat_to_id = {c: i for i, c in enumerate(MULTICLASS_CATEGORIES)}
    y_mc = np.array([cat_to_id[c] for c in m_mc["category"]], dtype=int)
    ep_mc = m_mc["episode_id"].to_numpy(dtype=int)
    X_win_mc = X_win[mask_mc]
    X_z_mc = X_z[mask_mc]
    X_tab_mc = X_tab[mask_mc]

    n_eps_per_cls = {c: int(m_mc.loc[m_mc["category"] == c, "episode_id"].nunique()) for c in MULTICLASS_CATEGORIES}
    n_splits_mc = min(5, min(n_eps_per_cls.values())) if min(n_eps_per_cls.values()) >= 2 else 3
    sgkf = StratifiedGroupKFold(n_splits=n_splits_mc)
    mc_splits = list(sgkf.split(X_win_mc, y_mc, ep_mc))
    print(f"\nD1b 4-class events: n={len(y_mc)}, episodes_per_class={n_eps_per_cls}, n_splits={n_splits_mc}", flush=True)

    d1b_rows = []
    for mname, X_use in (("rolling_28d_zscore_logreg", X_z_mc), ("tabular_window_logreg", X_tab_mc)):
        t0 = time.perf_counter()
        preds = np.full(len(y_mc), -1, dtype=int)
        for tr, te in mc_splits:
            m = make_logreg()
            m.fit(X_use[tr], y_mc[tr])
            preds[te] = m.predict(X_use[te])
        d1b_rows.append(eval_multiclass_cv(mname, y_mc, preds, list(MULTICLASS_CATEGORIES), time.perf_counter() - t0))

    seq_d1b, val_d1b, enc_dt_d1b = extract_frozen_dense_once(X_win_mc, shifts=(0, 8, 16, 24), label="D1b")
    for preset in ("pure", "hybrid"):
        preds, _, head_dt = run_cv_on_frozen_views(
            seq_d1b, val_d1b, X_win_mc, y_mc, mc_splits,
            preset=preset, qconv_out_channels=48, multiclass=True, label="D1b",
        )
        d1b_rows.append(
            eval_multiclass_cv(
                f"timestral_ops_{preset}", y_mc, preds, list(MULTICLASS_CATEGORIES), enc_dt_d1b + head_dt,
                extra={"shifts": [0, 8, 16, 24], "qconv_out_channels": 48},
            )
        )

    print("D1b 4-Class Event Categorization (episode-grouped CV):", flush=True)
    for r in sorted(d1b_rows, key=lambda x: -x["macro_f1"]):
        print(f"  {r['model']:28s} MacroF1={r['macro_f1']:.4f} BalAcc={r['balanced_acc']:.4f} Acc={r['accuracy']:.4f} rec={r['per_class_recall']}", flush=True)

    return {
        "d1a_stressor_detection": d1a_rows,
        "d1b_multiclass_categorization": d1b_rows,
        "d1b_classes": list(MULTICLASS_CATEGORIES),
        "d1b_episodes_per_class": n_eps_per_cls,
        "d1b_n_splits": n_splits_mc,
    }


def run_but_d2() -> dict:
    but_root = REPO_ROOT / "data" / "raw" / "but"
    print("\nBuilding BUT CGM 24h 15-min (HR, RMSSD) curves...", flush=True)
    t0 = time.perf_counter()
    ds = build_but_daily_24h_windows(but_root, rule_name="standard", min_valid_bins=48)
    print(f"Built {len(ds['meta'])} 24h windows across {ds['meta']['participant_id'].nunique()} participants in {time.perf_counter() - t0:.1f}s", flush=True)

    meta = ds["meta"]
    X_win = ds["X_win"]
    X_tab = ds["X_tab"]

    seq_all, val_all, enc_dt = extract_frozen_dense_once(X_win, shifts=(0, 16), label="D2_all")

    out = {}
    for label_col in ("sport_activity_today", "illness_symptoms"):
        mask = meta[label_col].isin([0, 1]).to_numpy()
        y = meta.loc[mask, label_col].to_numpy(dtype=int)
        groups = meta.loc[mask, "participant_id"].to_numpy()
        Xw = X_win[mask]
        Xt = X_tab[mask]
        mask_t = torch.from_numpy(mask)
        seq_sub = seq_all[mask_t]
        val_sub = val_all[mask_t]
        sgkf = StratifiedGroupKFold(n_splits=5)
        splits = list(sgkf.split(Xw, y, groups))
        print(f"\nD2 {label_col}: n={len(y)}, pos={int(y.sum())}, participants={len(np.unique(groups))}", flush=True)

        rows = []
        t0 = time.perf_counter()
        probs = np.full(len(y), np.nan)
        for tr, te in splits:
            m = make_logreg()
            m.fit(Xt[tr], y[tr])
            probs[te] = m.predict_proba(Xt[te])[:, 1]
        rows.append(eval_binary_cv("tabular_summary_logreg", y, probs, time.perf_counter() - t0))

        t0 = time.perf_counter()
        probs = np.full(len(y), np.nan)
        for tr, te in splits:
            pos = max(1, int(y[tr].sum()))
            neg = max(1, int(len(tr) - pos))
            m = make_xgb_clf()
            m.set_params(scale_pos_weight=neg / pos)
            m.fit(Xt[tr], y[tr])
            probs[te] = m.predict_proba(Xt[te])[:, 1]
        rows.append(eval_binary_cv("tabular_summary_xgb", y, probs, time.perf_counter() - t0))

        for preset in ("pure", "hybrid"):
            _, pr, head_dt = run_cv_on_frozen_views(
                seq_sub, val_sub, Xw, y, splits,
                preset=preset, qconv_out_channels=16, multiclass=False, label=f"D2_{label_col}",
            )
            rows.append(
                eval_binary_cv(
                    f"timestral_ops_{preset}", y, pr, enc_dt + head_dt,
                    extra={"shifts": [0, 16], "qconv_out_channels": 16},
                )
            )

        for r in sorted(rows, key=lambda x: -x["auroc"]):
            print(f"  {r['model']:28s} AUROC={r['auroc']:.4f} PR-AUC={r['pr_auc']:.4f} BalAcc={r['balanced_acc']:.4f} t={r['time_s']}s", flush=True)
        out[label_col] = rows

    return out


def run_imputation_d3() -> dict:
    from timestral_ops import TimestralImputer

    imputer = TimestralImputer.from_pretrained(SNAP_PATH, device="cpu", local_files_only=True)
    q_levels = None

    polar_df = load_polar_dataframe(REPO_ROOT / "data" / "raw" / "polar.csv")
    ls_df, _ = load_lifesnaps_daily(
        REPO_ROOT / "data" / "raw" / "lifesnaps" / "daily_fitbit_sema_df_unprocessed.csv"
    )

    datasets = {
        "polar_night_rmssd": [polar_df["night_rmssd"].to_numpy(dtype=float)],
        "lifesnaps_rmssd": [g.sort_values("date")["rmssd"].to_numpy(dtype=float) for _, g in ls_df.groupby("id")],
        "lifesnaps_resting_hr": [g.sort_values("date")["resting_hr"].to_numpy(dtype=float) for _, g in ls_df.groupby("id")],
    }

    results = {}
    for dname, series_list in datasets.items():
        results[dname] = {}
        for gap_len in (3, 7):
            samples = sample_interior_gap_windows(series_list, window_len=96, gap_len=gap_len, max_windows=30, seed=42)
            if not samples:
                continue
            errs = {k: [] for k in ("ffill", "linear", "ts_forward", "ts_bidirectional")}
            covs = {"ts_forward": [], "ts_bidirectional": []}
            t_fwd = t_bid = 0.0

            for masked, truth, g0, g1 in samples:
                s = pd.Series(masked)
                p_ff = s.ffill().to_numpy(dtype=float)[g0:g1]
                p_lin = s.interpolate(method="linear").to_numpy(dtype=float)[g0:g1]
                errs["ffill"].extend((p_ff - truth).tolist())
                errs["linear"].extend((p_lin - truth).tolist())

                t0 = time.perf_counter()
                out_f = imputer.impute(masked, direction="forward")
                t_fwd += time.perf_counter() - t0
                qf = np.asarray(out_f.quantiles)
                if q_levels is None:
                    q_levels = [float(x) for x in out_f.quantile_levels]
                i10 = int(np.argmin([abs(x - 0.1) for x in q_levels]))
                i90 = int(np.argmin([abs(x - 0.9) for x in q_levels]))
                p_f = np.asarray(out_f.filled_median)[g0:g1]
                errs["ts_forward"].extend((p_f - truth).tolist())
                covs["ts_forward"].extend(((truth >= qf[g0:g1, i10]) & (truth <= qf[g0:g1, i90])).tolist())

                t0 = time.perf_counter()
                out_b = imputer.impute(masked, direction="bidirectional")
                t_bid += time.perf_counter() - t0
                qb = np.asarray(out_b.quantiles)
                p_b = np.asarray(out_b.filled_median)[g0:g1]
                errs["ts_bidirectional"].extend((p_b - truth).tolist())
                covs["ts_bidirectional"].extend(((truth >= qb[g0:g1, i10]) & (truth <= qb[g0:g1, i90])).tolist())

            block = {"n_windows": len(samples), "n_points": len(samples) * gap_len, "methods": {}}
            for mkey, elist in errs.items():
                ea = np.asarray(elist, dtype=float)
                block["methods"][mkey] = {
                    "mae": round(float(np.mean(np.abs(ea))), 3),
                    "rmse": round(float(np.sqrt(np.mean(ea ** 2))), 3),
                    "cov_80": round(float(np.mean(covs[mkey])), 3) if mkey in covs else None,
                    "time_s": round(t_fwd if mkey == "ts_forward" else (t_bid if mkey == "ts_bidirectional" else 0.0), 2),
                }
            results[dname][f"gap_{gap_len}d"] = block
            print(
                f"D3 {dname} gap={gap_len}d (n={len(samples)} win): "
                f"ffill={block['methods']['ffill']['mae']:.3f} "
                f"lin={block['methods']['linear']['mae']:.3f} "
                f"fwd={block['methods']['ts_forward']['mae']:.3f} "
                f"bidir={block['methods']['ts_bidirectional']['mae']:.3f} "
                f"(cov={block['methods']['ts_bidirectional']['cov_80']})",
                flush=True,
            )
    return results


def main() -> None:
    d1 = run_polar_d1()
    d2 = run_but_d2()
    d3 = run_imputation_d3()

    payload = {
        "git_revision": git_revision(REPO_ROOT),
        "library": "GabrielRw/timestral-ops v0.2.1 (ea3727b1d693e161ba740e7473d1f3f25bc2f7ae)",
        "backbone": "mistralai/Timestral-5M (bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f)",
        "config_notes": {
            "D1a": "shifts=(0, 16), qconv_out_channels=16, frozen dense views computed once and reused",
            "D1b": "shifts=(0, 8, 16, 24), qconv_out_channels=48, frozen dense views computed once and reused",
            "D2": "shifts=(0, 16), qconv_out_channels=16, frozen dense views computed once across both labels",
        },
        "d1": d1,
        "d2_but_24h": d2,
        "d3_imputation": d3,
    }
    save_json(REPO_ROOT / "reports" / "track_d_events_results.json", payload)

    md = [
        "# Autonomic: Track D Event Categorization and Gap Imputation (`timestral-ops`)",
        "",
        "Library: `GabrielRw/timestral-ops` v0.2.1 (Apache 2.0) running unmodified frozen `mistralai/Timestral-5M` weights locally on CPU.",
        "Configuration: frozen dual causal dense views extracted once per dataset and reused across presets and labels while fitting quantile PPV convolutions, raw multiscale convolutions, block scalers, and LOO heads strictly inside each fold's training split. `D1a` and `D2` used `shifts=(0, 16)` with `qconv_out_channels=16` for fast CPU turnaround; `D1b` used full `shifts=(0, 8, 16, 24)` with `qconv_out_channels=48`.",
        "Note on causal separation: Track D1 and D2 use strictly causal windows or same day completed 24 hour traces with purged or grouped cross validation. Track D3 bidirectional imputation is evaluated strictly for **retrospective historical gap filling**, never live causal forecasting.",
        "",
        "## D1a. `1000-days-of-hrv`: Binary Stressor Detection (5 Block Chronological CV, 7 Day Purge Gap)",
        "",
        "| Model | n | Stressors | AUROC | PR AUC | Balanced Acc | Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(d1["d1a_stressor_detection"], key=lambda x: -x["auroc"]):
        md.append(f"| `{r['model']}` | {r['n']} | {r['pos']} | {r['auroc']:.4f} | {r['pr_auc']:.4f} | {r['balanced_acc']:.4f} | {r['time_s']:.2f} |")

    md.extend([
        "",
        f"## D1b. `1000-days-of-hrv`: 4 Class Event Categorization (Episode Grouped CV, {d1['d1b_n_splits']} Folds)",
        "",
        f"Classes and contiguous episode counts: `{d1['d1b_episodes_per_class']}`",
        "",
        "| Model | n | Macro F1 | Balanced Acc | Accuracy | Per Class Recall | Time (s) |",
        "|---|---:|---:|---:|---:|---|---:|",
    ])
    for r in sorted(d1["d1b_multiclass_categorization"], key=lambda x: -x["macro_f1"]):
        md.append(f"| `{r['model']}` | {r['n']} | {r['macro_f1']:.4f} | {r['balanced_acc']:.4f} | {r['accuracy']:.4f} | `{r['per_class_recall']}` | {r['time_s']:.2f} |")

    md.extend(["", "## D2. `BUT CGM`: 24 Hour 15 Minute `(HR, RMSSD)` Classification (5 Fold Participant Grouped CV)"])
    for label_col, rows in d2.items():
        md.extend([
            "",
            f"### Target: `{label_col}`",
            "",
            "| Model | n | Positive | AUROC | PR AUC | Balanced Acc | Time (s) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in sorted(rows, key=lambda x: -x["auroc"]):
            md.append(f"| `{r['model']}` | {r['n']} | {r['pos']} | {r['auroc']:.4f} | {r['pr_auc']:.4f} | {r['balanced_acc']:.4f} | {r['time_s']:.2f} |")

    md.extend([
        "",
        "## D3. Retrospective Interior Gap Imputation (3 Day and 7 Day Gaps)",
        "",
        "| Dataset | Gap | Windows | Forward Fill MAE | Linear Interp MAE | Timestral Fwd MAE (80% Cov) | Timestral Bidir MAE (80% Cov) |",
        "|---|---|---:|---:|---:|---|---|",
    ])
    for dname, gaps in d3.items():
        for gname, blk in gaps.items():
            m = blk["methods"]
            md.append(
                f"| `{dname}` | `{gname}` | {blk['n_windows']} | {m['ffill']['mae']:.3f} | {m['linear']['mae']:.3f} | {m['ts_forward']['mae']:.3f} ({m['ts_forward']['cov_80']:.3f}) | **{m['ts_bidirectional']['mae']:.3f}** ({m['ts_bidirectional']['cov_80']:.3f}) |"
            )

    report_path = REPO_ROOT / "reports" / "track_d_events_report.md"
    report_path.write_text("\n".join(md) + "\n")
    print(f"\nWrote {report_path}", flush=True)


if __name__ == "__main__":
    main()
