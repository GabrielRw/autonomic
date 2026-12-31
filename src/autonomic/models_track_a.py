"""Track A forecasting models: tabular Ridge/Huber, XGBoost, Timestral 5M, and hybrid stacking."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


def make_ridge_pipeline(alpha: float = 10.0) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def make_huber_pipeline(alpha: float = 10.0, epsilon: float = 1.35) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", HuberRegressor(alpha=alpha, epsilon=epsilon, max_iter=500)),
        ]
    )


def make_xgb_regressor(
    max_depth: int = 3,
    n_estimators: int = 120,
    learning_rate: float = 0.05,
    reg_lambda: float = 5.0,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    seed: int = 42,
) -> XGBRegressor:
    return XGBRegressor(
        max_depth=max_depth,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        reg_lambda=reg_lambda,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        objective="reg:absoluteerror",
        random_state=seed,
        n_jobs=1,
        verbosity=0,
    )


def fit_predict_tabular(
    X_all: pd.DataFrame,
    y_all: pd.Series,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    model_kind: str = "ridge",
    alpha: float = 10.0,
    log_transform: bool = False,
    residual_col: str | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Fit strictly on train_idx and predict on eval_idx (returns predictions in raw target units).

    `y_all` is always raw target units. If `log_transform=True`, target is log-transformed
    inside training and exponentiated after prediction. If `residual_col` is given, model
    predicts y - X[residual_col] (where X[residual_col] is already in the working space).
    """
    t0 = time.perf_counter()
    y_work = np.log(y_all.astype(float)) if log_transform else y_all.astype(float)

    tr_df = X_all.iloc[train_idx].copy()
    tr_y = y_work.iloc[train_idx].copy()
    ev_df = X_all.iloc[eval_idx].copy()

    # Keep only training rows where target (and residual baseline if used) is finite
    valid = tr_y.notna()
    if residual_col is not None:
        valid = valid & tr_df[residual_col].notna()
    tr_df = tr_df.loc[valid]
    tr_y = tr_y.loc[valid]

    if residual_col is not None:
        fit_y = (tr_y - tr_df[residual_col]).to_numpy(dtype=float)
        ev_base = ev_df[residual_col].to_numpy(dtype=float)
        # Fallback to zero residual on median if residual base missing
        tr_med = float(tr_y.median())
        ev_base = np.where(np.isfinite(ev_base), ev_base, tr_med)
    else:
        fit_y = tr_y.to_numpy(dtype=float)
        ev_base = None

    X_tr = tr_df.to_numpy(dtype=float)
    X_ev = ev_df.to_numpy(dtype=float)

    if model_kind == "ridge":
        model = make_ridge_pipeline(alpha=alpha)
    elif model_kind == "huber":
        model = make_huber_pipeline(alpha=alpha)
    elif model_kind == "xgb":
        model = make_xgb_regressor(seed=seed)
    else:
        raise ValueError(f"Unknown model_kind: {model_kind}")

    model.fit(X_tr, fit_y)
    pred_work = model.predict(X_ev)
    if ev_base is not None:
        pred_work = pred_work + ev_base
    pred = np.exp(pred_work) if log_transform else pred_work
    elapsed = time.perf_counter() - t0
    return pred, elapsed


def compute_conformal_interval_delta(
    y_true_cal: np.ndarray,
    lo_cal: np.ndarray,
    hi_cal: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """Split conformal symmetric adjustment for target coverage 1 - alpha (default 80%).

    Computes nonconformity score s_i = max(lo_i - y_i, y_i - hi_i).
    Adding delta widens [lo, hi] to [lo - delta, hi + delta] (or narrows if negative).
    """
    valid = np.isfinite(y_true_cal) & np.isfinite(lo_cal) & np.isfinite(hi_cal)
    if valid.sum() < 10:
        return 0.0
    yt, lo_v, hi_v = y_true_cal[valid], lo_cal[valid], hi_cal[valid]
    scores = np.maximum(lo_v - yt, yt - hi_v)
    n = len(scores)
    q_level = min(1.0, (1.0 - alpha) * (n + 1) / n)
    return float(np.quantile(scores, q_level))


def extract_quantile_indices(quantile_levels: Any, targets: tuple[float, ...] = (0.1, 0.5, 0.9)) -> dict[float, int]:
    levels = [float(x) for x in quantile_levels]
    idx_map = {}
    for q in targets:
        best_i = int(np.argmin([abs(lv - q) for lv in levels]))
        if abs(levels[best_i] - q) > 1e-3:
            raise ValueError(f"Quantile {q} not found in levels {levels}")
        idx_map[q] = best_i
    return idx_map
