"""Evaluation metrics, paired bootstrap uncertainty, and interval calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def signed_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean(y_pred - y_true): positive means over-predicting on average."""
    return float(np.mean(y_pred - y_true))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def interval_metrics(
    y_true: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> dict[str, float | None]:
    valid = np.isfinite(y_true) & np.isfinite(lo) & np.isfinite(hi)
    if valid.sum() == 0:
        return {"coverage": None, "mean_width": None, "n_intervals": 0}
    yt, lo_v, hi_v = y_true[valid], lo[valid], hi[valid]
    cov = float(np.mean((yt >= lo_v) & (yt <= hi_v)))
    width = float(np.mean(hi_v - lo_v))
    return {"coverage": cov, "mean_width": width, "n_intervals": int(valid.sum())}


def moving_block_bootstrap_diff(
    y_true: np.ndarray,
    pred_candidate: np.ndarray,
    pred_reference: np.ndarray,
    block_length: int = 7,
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired moving-block bootstrap for MAE(candidate) - MAE(reference).

    Negative diff means candidate has LOWER (better) MAE than reference.
    """
    err_c = np.abs(y_true - pred_candidate)
    err_r = np.abs(y_true - pred_reference)
    d = err_c - err_r
    n = len(d)
    if n == 0:
        return {"diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_better": float("nan")}

    rng = np.random.default_rng(seed)
    b = max(1, min(block_length, n))
    n_blocks = int(np.ceil(n / b))
    max_start = max(1, n - b + 1)

    boot_means = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + b) for s in starts])[:n]
        boot_means[i] = d[idx].mean()

    return {
        "diff": float(d.mean()),
        "ci_lo": float(np.percentile(boot_means, 2.5)),
        "ci_hi": float(np.percentile(boot_means, 97.5)),
        "p_better": float(np.mean(boot_means < 0.0)),
    }


def participant_bootstrap_diff(
    df_eval: pd.DataFrame,
    participant_col: str,
    y_col: str,
    cand_col: str,
    ref_col: str,
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Equal-weight per-participant MAE difference: cand minus ref.

    Resamples whole participants with replacement to respect repeated-night dependence.
    Negative diff means candidate is better.
    """
    g = df_eval[[participant_col, y_col]].copy()
    g["abs_c"] = df_eval[y_col].to_numpy(dtype=float) - df_eval[cand_col].to_numpy(dtype=float)
    g["abs_r"] = df_eval[y_col].to_numpy(dtype=float) - df_eval[ref_col].to_numpy(dtype=float)
    g["abs_c"] = np.abs(g["abs_c"])
    g["abs_r"] = np.abs(g["abs_r"])
    per_p = g.groupby(participant_col, sort=True)[["abs_c", "abs_r"]].mean()
    diff_p = (per_p["abs_c"] - per_p["abs_r"]).to_numpy(dtype=float)
    k = len(diff_p)
    if k == 0:
        return {
            "mae_cand": float("nan"),
            "mae_ref": float("nan"),
            "diff": float("nan"),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
            "p_better": float("nan"),
            "n_participants": 0,
        }

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, k, size=(n_resamples, k))
    boot_means = diff_p[boot_idx].mean(axis=1)
    return {
        "mae_cand": float(per_p["abs_c"].mean()),
        "mae_ref": float(per_p["abs_r"].mean()),
        "diff": float(diff_p.mean()),
        "ci_lo": float(np.percentile(boot_means, 2.5)),
        "ci_hi": float(np.percentile(boot_means, 97.5)),
        "p_better": float(np.mean(boot_means < 0.0)),
        "n_participants": int(k),
    }


def per_month_mae(dates: pd.DatetimeIndex, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    s = pd.DataFrame({"err": np.abs(y_true - y_pred), "month": dates.to_period("M").astype(str)})
    return {k: round(float(v), 3) for k, v in s.groupby("month")["err"].mean().items()}


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Mean quantile (pinball) loss at probability level q in (0, 1)."""
    if not (0.0 < q < 1.0):
        raise ValueError(f"q must be strictly between 0 and 1, got {q}")
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(yt) & np.isfinite(yp)
    if valid.sum() == 0:
        return float("nan")
    diff = yt[valid] - yp[valid]
    loss = np.maximum(q * diff, (q - 1.0) * diff)
    return float(np.mean(loss))


def crps_from_quantiles(
    y_true: np.ndarray,
    q_preds: np.ndarray,
    quantiles: tuple[float, ...] | list[float],
) -> np.ndarray:
    """Per row discrete CRPS approximation: mean(2 * pinball_loss(y, q_k, tau_k)) across quantiles.

    Expects `q_preds` shaped (n_samples, len(quantiles)). Lower is better.
    """
    yt = np.asarray(y_true, dtype=float)
    qp = np.asarray(q_preds, dtype=float)
    qs = np.asarray(quantiles, dtype=float)
    if qp.ndim != 2 or qp.shape[0] != len(yt) or qp.shape[1] != len(qs):
        raise ValueError(
            f"Expected q_preds shape ({len(yt)}, {len(qs)}), got {qp.shape}"
        )
    diff = yt[:, None] - qp
    pl = np.maximum(qs[None, :] * diff, (qs[None, :] - 1.0) * diff)
    return np.mean(2.0 * pl, axis=1)


def winkler_interval_score(
    y_true: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    alpha: float = 0.2,
) -> float:
    """Mean Winkler interval score for central (1 - alpha) prediction intervals.

    Lower is better; balances sharpness (width) with heavy penalties for miscoverage.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha}")
    yt = np.asarray(y_true, dtype=float)
    lo_a = np.asarray(lo, dtype=float)
    hi_a = np.asarray(hi, dtype=float)
    valid = np.isfinite(yt) & np.isfinite(lo_a) & np.isfinite(hi_a)
    if valid.sum() == 0:
        return float("nan")
    yv, lv, hv = yt[valid], lo_a[valid], hi_a[valid]
    width = hv - lv
    below = np.maximum(0.0, lv - yv)
    above = np.maximum(0.0, yv - hv)
    score = width + (2.0 / alpha) * (below + above)
    return float(np.mean(score))


def participant_bootstrap_loss_diff(
    df_eval: pd.DataFrame,
    participant_col: str,
    cand_loss_col: str,
    ref_loss_col: str,
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Equal weight per participant difference in any per row loss: candidate minus reference.

    Resamples whole participants with replacement. Negative diff means candidate is better.
    """
    g = pd.DataFrame(
        {
            participant_col: df_eval[participant_col].to_numpy(),
            "c": df_eval[cand_loss_col].to_numpy(dtype=float),
            "r": df_eval[ref_loss_col].to_numpy(dtype=float),
        }
    )
    per_p = g.groupby(participant_col, sort=True)[["c", "r"]].mean()
    diff_p = (per_p["c"] - per_p["r"]).to_numpy(dtype=float)
    valid = np.isfinite(diff_p)
    diff_p = diff_p[valid]
    k = len(diff_p)
    if k == 0:
        return {
            "loss_cand": float("nan"),
            "loss_ref": float("nan"),
            "diff": float("nan"),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
            "p_better": float("nan"),
            "win_pct": float("nan"),
            "n_participants": 0,
        }

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, k, size=(n_resamples, k))
    boot_means = diff_p[boot_idx].mean(axis=1)
    return {
        "loss_cand": float(per_p["c"].iloc[valid].mean()),
        "loss_ref": float(per_p["r"].iloc[valid].mean()),
        "diff": float(diff_p.mean()),
        "ci_lo": float(np.percentile(boot_means, 2.5)),
        "ci_hi": float(np.percentile(boot_means, 97.5)),
        "p_better": float(np.mean(boot_means < 0.0)),
        "win_pct": round(100.0 * float(np.mean(diff_p < 0.0)), 1),
        "n_participants": int(k),
    }
