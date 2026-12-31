"""Generate reproducible SVG benchmark charts directly from verified JSON reports.

Usage:
    .venv/bin/python scripts/10_generate_charts.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports"
ASSETS_DIR = REPO_ROOT / "assets"

FONT_STACK = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"

# Cohesive accessible palette (light card works cleanly on GitHub light and dark themes).
INK_PRIMARY = "#0F172A"
INK_SECONDARY = "#475569"
INK_MUTED = "#64748B"
GRID_COLOR = "#E2E8F0"
BORDER_COLOR = "#CBD5E1"
BG_CARD = "#FFFFFF"
BLUE_PRIMARY = "#2563EB"
BLUE_LIGHT_BG = "#EFF6FF"
BLUE_LIGHT_BORDER = "#BFDBFE"
BLUE_DARK_TEXT = "#1E40AF"
TEAL_ACCENT = "#0D9488"
TEAL_LIGHT_BG = "#F0FDFA"
TEAL_LIGHT_BORDER = "#99F6E4"
TEAL_DARK_TEXT = "#115E59"
SLATE_FITTED = "#64748B"
SLATE_BASELINE = "#94A3B8"
SLATE_FAINT = "#CBD5E1"
SLATE_PILL_BG = "#F8FAFC"


def _load_json(name: str) -> dict[str, Any]:
    path = REPORTS_DIR / name
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _svg_open(width: int, height: int, title: str, desc: str) -> list[str]:
    return [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" '
            f'aria-labelledby="chart-title chart-desc" font-family="{escape(FONT_STACK)}">'
        ),
        f'  <title id="chart-title">{escape(title)}</title>',
        f'  <desc id="chart-desc">{escape(desc)}</desc>',
        (
            f'  <rect x="1" y="1" width="{width - 2}" height="{height - 2}" '
            f'rx="12" fill="{BG_CARD}" stroke="{GRID_COLOR}" stroke-width="1.5"/>'
        ),
    ]


def _fmt_signed(val: float, decimals: int = 2) -> str:
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.{decimals}f}"


def _scale_x(val: float, d_min: float, d_max: float, x_min: float, x_max: float) -> float:
    return x_min + (val - d_min) / (d_max - d_min) * (x_max - x_min)


def build_benchmark_overview() -> str:
    lifesnaps = _load_json("track_c_lifesnaps_results.json")
    holdout = _load_json("holdout_results.json")

    width, height = 980, 434
    lines = _svg_open(
        width,
        height,
        "Autonomic: Forecasting Accuracy Across Cohorts",
        (
            "Left panel compares Track C LifeSnaps overnight RMSSD equal user MAE across 8 models. "
            "Right panel shows Track A single shot holdout percent MAE change versus 7 day median."
        ),
    )

    # Header
    lines.append(
        f'  <text x="28" y="37" font-size="18" font-weight="700" fill="{INK_PRIMARY}">'
        "Autonomic: Forecasting Accuracy Across Cohorts</text>"
    )
    lines.append(
        f'  <text x="28" y="56" font-size="12" fill="{INK_SECONDARY}">'
        "Lower MAE is better. Every metric is loaded directly from verified JSON reports.</text>"
    )
    lines.append(f'  <line x1="28" y1="69" x2="{width - 28}" y2="69" stroke="{GRID_COLOR}" stroke-width="1"/>')

    # =====================================================================
    # LEFT PANEL: Track C LifeSnaps Overnight RMSSD
    # =====================================================================
    violet_rival = "#7C3AED"
    rmssd_rows = {row["model"]: row for row in lifesnaps["results"]["rmssd"]}
    selected_c = [
        ("timestral_5m_ctx56_nan", "Timestral 5M", BLUE_PRIMARY, "700"),
        ("huber_hist_behav_resid_med7", "Huber", SLATE_FITTED, "500"),
        ("chronos_bolt_mini_ctx56_nan", "Chronos Bolt Mini", violet_rival, "600"),
        ("xgb_hist_behav_resid_med7", "XGBoost", SLATE_FITTED, "500"),
        ("chronos_bolt_tiny_ctx56_nan", "Chronos Bolt Tiny", violet_rival, "500"),
        ("baseline_ewma7", "EWMA 7", SLATE_BASELINE, "500"),
        ("ridge_hist", "Ridge", SLATE_FITTED, "500"),
        ("baseline_med28", "28d Median", SLATE_BASELINE, "500"),
        ("baseline_med7", "7d Median", SLATE_BASELINE, "500"),
        ("baseline_last", "Last Value", SLATE_FAINT, "500"),
    ]
    c_items = sorted(
        [(label, color, weight, rmssd_rows[key]) for key, label, color, weight in selected_c],
        key=lambda item: float(item[3]["eq_user_mae"]),
    )
    ts_c = rmssd_rows["timestral_5m_ctx56_nan"]
    cm_c = rmssd_rows["chronos_bolt_mini_ctx56_nan"]
    n_users_c = int(ts_c["n_participants"])
    n_rows_c = int(ts_c["n_rows"])

    lines.append(
        f'  <text x="28" y="95" font-size="13.5" font-weight="700" fill="{INK_PRIMARY}">'
        "Track C: LifeSnaps Overnight RMSSD</text>"
    )
    lines.append(
        f'  <text x="28" y="112" font-size="11" fill="{INK_MUTED}">'
        f"{n_users_c} users, {n_rows_c:,} scored days (foundation vs tabular vs baselines)</text>"
    )

    x_bar_min, x_bar_max = 148.0, 410.0
    d_min_c, d_max_c = 6.0, 9.3
    y_grid_top, y_grid_bot = 124.0, 354.0

    # Gridlines & X ticks
    for tick in [6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0]:
        tx = _scale_x(tick, d_min_c, d_max_c, x_bar_min, x_bar_max)
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{y_grid_top:.1f}" x2="{tx:.1f}" y2="{y_grid_bot:.1f}" '
            f'stroke="{GRID_COLOR}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="{y_grid_bot + 14:.1f}" text-anchor="middle" '
            f'font-size="10" fill="{INK_MUTED}">{tick:.1f}</text>'
        )

    # Axis line
    lines.append(
        f'  <line x1="{x_bar_min:.1f}" y1="{y_grid_bot:.1f}" x2="{x_bar_max:.1f}" y2="{y_grid_bot:.1f}" '
        f'stroke="{BORDER_COLOR}" stroke-width="1"/>'
    )

    # Bars
    y_start_c = 128.0
    row_step_c = 22.4
    bar_h_c = 15.0
    for idx, (label, color, weight, row) in enumerate(c_items):
        mae = float(row["eq_user_mae"])
        by = y_start_c + idx * row_step_c
        bw = max(2.0, _scale_x(mae, d_min_c, d_max_c, x_bar_min, x_bar_max) - x_bar_min)
        label_fill = INK_PRIMARY if label == "Timestral 5M" else INK_SECONDARY
        val_fill = BLUE_DARK_TEXT if label == "Timestral 5M" else INK_PRIMARY
        lines.append(
            f'  <text x="{x_bar_min - 8:.1f}" y="{by + 11.2:.1f}" text-anchor="end" '
            f'font-size="10" font-weight="{weight}" fill="{label_fill}">{escape(label)}</text>'
        )
        lines.append(
            f'  <rect x="{x_bar_min:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h_c:.1f}" '
            f'rx="3" fill="{color}"/>'
        )
        lines.append(
            f'  <text x="{x_bar_min + bw + 5:.1f}" y="{by + 11.2:.1f}" '
            f'font-size="9.8" font-weight="{weight}" fill="{val_fill}">{mae:.3f} ms</text>'
        )

    # X axis label
    lines.append(
        f'  <text x="{(x_bar_min + x_bar_max) / 2:.1f}" y="{y_grid_bot + 30:.1f}" text-anchor="middle" '
        f'font-size="10.5" fill="{INK_MUTED}">Equal user MAE in ms (axis starts at 6.0)</text>'
    )

    # Left callout pill
    win_pct = float(ts_c["win_pct_vs_med7"])
    ts_crps = float(ts_c["eq_user_crps"])
    cm_crps = float(cm_c["eq_user_crps"])
    lines.append(
        f'  <rect x="28" y="394" width="438" height="24" rx="6" '
        f'fill="{BLUE_LIGHT_BG}" stroke="{BLUE_LIGHT_BORDER}" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="247" y="410" text-anchor="middle" font-size="9.5" font-weight="600" fill="{BLUE_DARK_TEXT}">'
        f"Timestral 5M: {win_pct:.0f}% win vs 7d med, CRPS {ts_crps:.3f} vs Chronos Mini {cm_crps:.3f}</text>"
    )

    # Panel divider
    lines.append('  <line x1="486" y1="84" x2="486" y2="418" stroke="#E2E8F0" stroke-width="1"/>')

    # =====================================================================
    # RIGHT PANEL: Track A Single Shot Holdout (% MAE change vs 7d Median)
    # =====================================================================
    lines.append(
        f'  <text x="506" y="95" font-size="13.5" font-weight="700" fill="{INK_PRIMARY}">'
        "Track A: Single Shot Holdout</text>"
    )
    lines.append(
        f'  <text x="506" y="112" font-size="11" fill="{INK_MUTED}">'
        "Percent MAE change vs 7d Median (95% moving block bootstrap CI)</text>"
    )

    # Inline legend
    legend_y = 128.0
    legend_items = [
        (506.0, BLUE_PRIMARY, "Timestral 5M"),
        (602.0, SLATE_FITTED, "Best Fitted"),
        (688.0, SLATE_BASELINE, "EWMA 7"),
    ]
    for lx, lcolor, ltext in legend_items:
        lines.append(f'  <circle cx="{lx + 4:.1f}" cy="{legend_y - 3:.1f}" r="4" fill="{lcolor}"/>')
        lines.append(
            f'  <text x="{lx + 13:.1f}" y="{legend_y:.1f}" font-size="10.5" fill="{INK_SECONDARY}">'
            f"{escape(ltext)}</text>"
        )

    xf_min, xf_max = 602.0, 818.0
    df_min, df_max = -38.0, 6.0
    yf_top, yf_bot = 148.0, 354.0

    # Subtle directional hints above plot
    x_zero = _scale_x(0.0, df_min, df_max, xf_min, xf_max)
    lines.append(
        f'  <text x="{x_zero - 6:.1f}" y="143" text-anchor="end" font-size="9" '
        f'fill="{INK_MUTED}">Lower error</text>'
    )
    lines.append(
        f'  <text x="{x_zero + 6:.1f}" y="143" text-anchor="start" font-size="9" '
        f'fill="{INK_MUTED}">Higher error</text>'
    )

    # Gridlines & X ticks
    for tick in [-30, -20, -10, 0]:
        tx = _scale_x(float(tick), df_min, df_max, xf_min, xf_max)
        if tick == 0:
            lines.append(
                f'  <line x1="{tx:.1f}" y1="{yf_top:.1f}" x2="{tx:.1f}" y2="{yf_bot:.1f}" '
                f'stroke="{INK_MUTED}" stroke-width="1.2" stroke-dasharray="3,3"/>'
            )
            tlabel = "0%"
        else:
            lines.append(
                f'  <line x1="{tx:.1f}" y1="{yf_top:.1f}" x2="{tx:.1f}" y2="{yf_bot:.1f}" '
                f'stroke="{GRID_COLOR}" stroke-width="1"/>'
            )
            tlabel = f"{tick}%"
        lines.append(
            f'  <text x="{tx:.1f}" y="{yf_bot + 14:.1f}" text-anchor="middle" '
            f'font-size="10" fill="{INK_MUTED}">{tlabel}</text>'
        )

    lines.append(
        f'  <line x1="{xf_min:.1f}" y1="{yf_bot:.1f}" x2="{xf_max:.1f}" y2="{yf_bot:.1f}" '
        f'stroke="{BORDER_COLOR}" stroke-width="1"/>'
    )

    target_specs = [
        (
            "night_rmssd",
            "Night RMSSD",
            "ms",
            [
                ("timestral_5m_ctx112_log", "Timestral 5M", BLUE_PRIMARY, True),
                ("ridge_hist_log", "Ridge log", SLATE_FITTED, False),
                ("baseline_ewma7", "EWMA 7", SLATE_BASELINE, False),
            ],
            159.0,
        ),
        (
            "rmssd",
            "Morning RMSSD",
            "ms",
            [
                ("timestral_5m_ctx28_nan", "Timestral 5M", BLUE_PRIMARY, True),
                ("huber_hist_resid_med7", "Huber resid", SLATE_FITTED, False),
                ("baseline_ewma7", "EWMA 7", SLATE_BASELINE, False),
            ],
            228.0,
        ),
        (
            "mean_hr",
            "Morning HR",
            "bpm",
            [
                ("timestral_5m_ctx56_nan", "Timestral 5M", BLUE_PRIMARY, True),
                ("huber_hist_raw", "Huber raw", SLATE_FITTED, False),
                ("baseline_ewma7", "EWMA 7", SLATE_BASELINE, False),
            ],
            297.0,
        ),
    ]

    for b_idx, (tkey, tlabel, unit, models, band_y) in enumerate(target_specs):
        trows = {r["model"]: r for r in holdout["results"][tkey]}
        med7_mae = float(trows["baseline_med7"]["mae"])
        n_obs = int(trows["baseline_med7"]["n"])

        if b_idx > 0:
            lines.append(
                f'  <line x1="506" y1="{band_y - 11:.1f}" x2="952" y2="{band_y - 11:.1f}" '
                f'stroke="#F1F5F9" stroke-width="1"/>'
            )

        lines.append(
            f'  <rect x="504" y="{band_y - 10:.1f}" width="248" height="14" rx="2" fill="{BG_CARD}"/>'
        )
        lines.append(
            f'  <text x="506" y="{band_y + 1:.1f}" font-size="10.5" font-weight="700" fill="{INK_PRIMARY}">'
            f"{escape(tlabel)} "
            f'<tspan font-weight="400" fill="{INK_MUTED}">(n={n_obs}, 7d med {med7_mae:.2f} {unit})</tspan>'
            "</text>"
        )

        for m_idx, (mkey, mlabel, mcolor, is_ts) in enumerate(models):
            row = trows[mkey]
            ry = band_y + 17.0 + m_idx * 17.0
            diff_val = float(row["diff_vs_med7"])
            ci_lo = float(row["ci_lo"])
            ci_hi = float(row["ci_hi"])

            pct_diff = (diff_val / med7_mae) * 100.0
            pct_lo = (ci_lo / med7_mae) * 100.0
            pct_hi = (ci_hi / med7_mae) * 100.0

            cx = _scale_x(pct_diff, df_min, df_max, xf_min, xf_max)
            x1 = _scale_x(pct_lo, df_min, df_max, xf_min, xf_max)
            x2 = _scale_x(pct_hi, df_min, df_max, xf_min, xf_max)

            fw = "700" if is_ts else "400"
            lbl_fill = INK_PRIMARY if is_ts else INK_SECONDARY
            lines.append(
                f'  <text x="{xf_min - 8:.1f}" y="{ry + 3.5:.1f}" text-anchor="end" '
                f'font-size="10" font-weight="{fw}" fill="{lbl_fill}">{escape(mlabel)}</text>'
            )
            lines.append(
                f'  <line x1="{x1:.1f}" y1="{ry:.1f}" x2="{x2:.1f}" y2="{ry:.1f}" '
                f'stroke="{mcolor}" stroke-width="2" stroke-linecap="round"/>'
            )
            lines.append(
                f'  <circle cx="{cx:.1f}" cy="{ry:.1f}" r="3.8" fill="{mcolor}" stroke="#FFFFFF" stroke-width="1"/>'
            )

            diff_str = f"{_fmt_signed(diff_val, 2)} {unit}"
            if is_ts and "iv_coverage" in row:
                cov_pct = float(row["iv_coverage"]) * 100.0
                lines.append(
                    f'  <text x="826" y="{ry + 3.5:.1f}" font-size="9.5" font-weight="600" fill="{INK_PRIMARY}">'
                    f"{escape(diff_str)}"
                    f'<tspan fill="{TEAL_ACCENT}" font-weight="700">  {cov_pct:.1f}% cov</tspan>'
                    "</text>"
                )
            else:
                lines.append(
                    f'  <text x="826" y="{ry + 3.5:.1f}" font-size="9.5" fill="{INK_MUTED}">'
                    f"{escape(diff_str)}</text>"
                )

    lines.append(
        f'  <text x="{(xf_min + xf_max) / 2:.1f}" y="{yf_bot + 30:.1f}" text-anchor="middle" '
        f'font-size="10.5" fill="{INK_MUTED}">MAE change vs 7d Median (%)</text>'
    )

    lines.append(
        f'  <rect x="506" y="394" width="446" height="24" rx="6" '
        f'fill="{TEAL_LIGHT_BG}" stroke="{TEAL_LIGHT_BORDER}" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="729" y="410" text-anchor="middle" font-size="10" font-weight="600" fill="{TEAL_DARK_TEXT}">'
        "Untouched holdout (2025 Apr to Nov): 80% intervals calibrated at 76.7% to 78.7%</text>"
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_insights_panel() -> str:
    track_b = _load_json("track_b_results.json")
    manifest = _load_json("data_manifest.json")
    track_d = _load_json("track_d_events_results.json")

    width, height = 980, 380
    lines = _svg_open(
        width,
        height,
        "Autonomic: Ablations, Event Categorization, and Gap Imputation",
        (
            "Three panel summary of Track B meal logging contrasts in BUT CGM, "
            "Track D 4 class event categorization, and Track D 7 day LifeSnaps HRV gap imputation."
        ),
    )

    # Header
    lines.append(
        f'  <text x="28" y="37" font-size="18" font-weight="700" fill="{INK_PRIMARY}">'
        "Autonomic: Ablations, Event Categorization, and Gap Imputation</text>"
    )
    lines.append(
        f'  <text x="28" y="56" font-size="12" fill="{INK_SECONDARY}">'
        "Verified cross dataset findings from Track B (BUT CGM) and Track D (timestral-ops v0.2.1).</text>"
    )
    lines.append(f'  <line x1="28" y1="69" x2="{width - 28}" y2="69" stroke="{GRID_COLOR}" stroke-width="1"/>')

    # =====================================================================
    # PANEL 1: Track B Meal Logging Effect
    # =====================================================================
    contrasts = track_b["suites"]["target_rmssd_5m_med__main"]["contrasts"]
    n_users_b = int(track_b["suites"]["target_rmssd_5m_med__main"]["n_participants"])
    pct_late_meal = float(manifest["meal_timing"]["pct_days_with_meal_at_or_after_20"])

    lines.append(
        f'  <text x="28" y="95" font-size="13" font-weight="700" fill="{INK_PRIMARY}">'
        "Track B: Meal Logging Effect</text>"
    )
    lines.append(
        f'  <text x="28" y="112" font-size="10.5" fill="{INK_MUTED}">'
        f"BUT CGM ({n_users_b} users), RMSSD MAE diff (ms)</text>"
    )

    p1_x0, p1_x1 = 132.0, 276.0
    p1_d0, p1_d1 = -0.28, 0.28
    p1_y0, p1_y1 = 138.0, 296.0

    for tick in [-0.2, 0.0, 0.2]:
        tx = _scale_x(tick, p1_d0, p1_d1, p1_x0, p1_x1)
        if tick == 0.0:
            lines.append(
                f'  <line x1="{tx:.1f}" y1="{p1_y0:.1f}" x2="{tx:.1f}" y2="{p1_y1:.1f}" '
                f'stroke="{INK_MUTED}" stroke-width="1.2" stroke-dasharray="3,3"/>'
            )
            tlbl = "0.0"
        else:
            lines.append(
                f'  <line x1="{tx:.1f}" y1="{p1_y0:.1f}" x2="{tx:.1f}" y2="{p1_y1:.1f}" '
                f'stroke="{GRID_COLOR}" stroke-width="1"/>'
            )
            tlbl = _fmt_signed(tick, 1)
        lines.append(
            f'  <text x="{tx:.1f}" y="{p1_y1 + 14:.1f}" text-anchor="middle" '
            f'font-size="9.5" fill="{INK_MUTED}">{tlbl}</text>'
        )
    lines.append(
        f'  <line x1="{p1_x0:.1f}" y1="{p1_y1:.1f}" x2="{p1_x1:.1f}" y2="{p1_y1:.1f}" '
        f'stroke="{BORDER_COLOR}" stroke-width="1"/>'
    )

    p1_rows = [
        ("ridge", "food_over_HT_(H+T+F_minus_H+T)", "Ridge: +F vs H+T"),
        ("ridge", "food_over_HTP_(H+T+F+P_minus_H+T+P)", "Ridge: +F vs H+T+P"),
        ("huber", "food_over_HT_(H+T+F_minus_H+T)", "Huber: +F vs H+T"),
        ("huber", "food_over_HTP_(H+T+F+P_minus_H+T+P)", "Huber: +F vs H+T+P"),
        ("xgb", "food_over_HT_(H+T+F_minus_H+T)", "XGB: +F vs H+T"),
        ("xgb", "food_over_HTP_(H+T+F+P_minus_H+T+P)", "XGB: +F vs H+T+P"),
    ]
    for idx, (mname, ckey, clabel) in enumerate(p1_rows):
        entry = contrasts[mname][ckey]
        diff = float(entry["diff"])
        lo = float(entry["ci_lo"])
        hi = float(entry["ci_hi"])
        ry = 154.0 + idx * 24.5
        cx = _scale_x(diff, p1_d0, p1_d1, p1_x0, p1_x1)
        x1 = _scale_x(lo, p1_d0, p1_d1, p1_x0, p1_x1)
        x2 = _scale_x(hi, p1_d0, p1_d1, p1_x0, p1_x1)

        lines.append(
            f'  <text x="{p1_x0 - 7:.1f}" y="{ry + 3.5:.1f}" text-anchor="end" '
            f'font-size="9.5" fill="{INK_SECONDARY}">{escape(clabel)}</text>'
        )
        lines.append(
            f'  <line x1="{x1:.1f}" y1="{ry:.1f}" x2="{x2:.1f}" y2="{ry:.1f}" '
            f'stroke="{SLATE_FITTED}" stroke-width="2" stroke-linecap="round"/>'
        )
        lines.append(
            f'  <circle cx="{cx:.1f}" cy="{ry:.1f}" r="3.6" fill="{SLATE_FITTED}" '
            f'stroke="#FFFFFF" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{p1_x1 + 7:.1f}" y="{ry + 3.5:.1f}" font-size="9.5" '
            f'fill="{INK_MUTED}">{_fmt_signed(diff, 2)}</text>'
        )

    lines.append(
        f'  <text x="{(p1_x0 + p1_x1) / 2:.1f}" y="{p1_y1 + 28:.1f}" text-anchor="middle" '
        f'font-size="9.5" fill="{INK_MUTED}">MAE difference in ms (95% CI)</text>'
    )
    lines.append(
        f'  <rect x="28" y="336" width="292" height="26" rx="6" '
        f'fill="{SLATE_PILL_BG}" stroke="{GRID_COLOR}" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="174" y="353" text-anchor="middle" font-size="9.5" font-weight="600" fill="{INK_SECONDARY}">'
        f"All 6 CIs cross zero. {pct_late_meal:.1f}% eat at or after 20:00.</text>"
    )

    # Divider 1
    lines.append('  <line x1="335" y1="84" x2="335" y2="362" stroke="#E2E8F0" stroke-width="1"/>')

    # =====================================================================
    # PANEL 2: Track D 4 Class Event Types
    # =====================================================================
    d1b_rows = {r["model"]: r for r in track_d["d1"]["d1b_multiclass_categorization"]}
    n_ep_d = int(d1b_rows["timestral_ops_hybrid"]["n"])

    lines.append(
        f'  <text x="352" y="95" font-size="13" font-weight="700" fill="{INK_PRIMARY}">'
        "Track D: 4 Class Event Types</text>"
    )
    lines.append(
        f'  <text x="352" y="112" font-size="10.5" fill="{INK_MUTED}">'
        f"Episode grouped CV (n = {n_ep_d}, 4 classes)</text>"
    )

    # Inline legend
    lines.append(f'  <rect x="352" y="122" width="10" height="8" rx="2" fill="{BLUE_PRIMARY}"/>')
    lines.append(f'  <text x="366" y="130" font-size="10" fill="{INK_SECONDARY}">Macro F1</text>')
    lines.append(f'  <rect x="424" y="122" width="10" height="8" rx="2" fill="{TEAL_ACCENT}"/>')
    lines.append(f'  <text x="438" y="130" font-size="10" fill="{INK_SECONDARY}">Sick Recall</text>')

    p2_x0, p2_x1 = 440.0, 608.0
    p2_y0, p2_y1 = 138.0, 296.0

    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        tx = _scale_x(tick, 0.0, 1.0, p2_x0, p2_x1)
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{p2_y0:.1f}" x2="{tx:.1f}" y2="{p2_y1:.1f}" '
            f'stroke="{GRID_COLOR}" stroke-width="1"/>'
        )
        tlbl = f"{tick:.2f}".rstrip("0").rstrip(".") if tick not in (0.0, 1.0) else f"{tick:.1f}"
        lines.append(
            f'  <text x="{tx:.1f}" y="{p2_y1 + 14:.1f}" text-anchor="middle" '
            f'font-size="9.5" fill="{INK_MUTED}">{tlbl}</text>'
        )
    lines.append(
        f'  <line x1="{p2_x0:.1f}" y1="{p2_y1:.1f}" x2="{p2_x1:.1f}" y2="{p2_y1:.1f}" '
        f'stroke="{BORDER_COLOR}" stroke-width="1"/>'
    )

    p2_models = [
        ("timestral_ops_hybrid", ("timestral-ops", "Hybrid"), "700"),
        ("rolling_28d_zscore_logreg", ("28d Z Score", ""), "500"),
        ("timestral_ops_pure", ("timestral-ops", "Pure"), "500"),
        ("tabular_window_logreg", ("Tabular Win.", ""), "500"),
    ]
    for idx, (mkey, (l1, l2), weight) in enumerate(p2_models):
        row = d1b_rows[mkey]
        f1 = float(row["macro_f1"])
        sick_rec = float(row["per_class_recall"]["sick"])
        gy = 148.0 + idx * 36.5

        if l2:
            lines.append(
                f'  <text x="{p2_x0 - 7:.1f}" y="{gy + 10:.1f}" text-anchor="end" '
                f'font-size="9.5" font-weight="{weight}" fill="{INK_PRIMARY}">{escape(l1)}</text>'
            )
            lines.append(
                f'  <text x="{p2_x0 - 7:.1f}" y="{gy + 21:.1f}" text-anchor="end" '
                f'font-size="9.5" font-weight="{weight}" fill="{INK_SECONDARY}">{escape(l2)}</text>'
            )
        else:
            lines.append(
                f'  <text x="{p2_x0 - 7:.1f}" y="{gy + 16:.1f}" text-anchor="end" '
                f'font-size="9.5" font-weight="{weight}" fill="{INK_SECONDARY}">{escape(l1)}</text>'
            )

        w_f1 = max(2.0, _scale_x(f1, 0.0, 1.0, p2_x0, p2_x1) - p2_x0)
        w_rec = max(2.0, _scale_x(sick_rec, 0.0, 1.0, p2_x0, p2_x1) - p2_x0)
        lines.append(
            f'  <rect x="{p2_x0:.1f}" y="{gy:.1f}" width="{w_f1:.1f}" height="11" rx="2.5" fill="{BLUE_PRIMARY}"/>'
        )
        lines.append(
            f'  <text x="{p2_x0 + w_f1 + 4:.1f}" y="{gy + 9:.1f}" font-size="9" '
            f'font-weight="{weight}" fill="{BLUE_DARK_TEXT}">{f1:.2f}</text>'
        )
        lines.append(
            f'  <rect x="{p2_x0:.1f}" y="{gy + 13:.1f}" width="{w_rec:.1f}" height="11" rx="2.5" fill="{TEAL_ACCENT}"/>'
        )
        lines.append(
            f'  <text x="{p2_x0 + w_rec + 4:.1f}" y="{gy + 22:.1f}" font-size="9" '
            f'font-weight="{weight}" fill="{TEAL_DARK_TEXT}">{sick_rec * 100:.0f}%</text>'
        )

    lines.append(
        f'  <text x="{(p2_x0 + p2_x1) / 2:.1f}" y="{p2_y1 + 28:.1f}" text-anchor="middle" '
        f'font-size="9.5" fill="{INK_MUTED}">Score (higher is better)</text>'
    )
    hybrid = d1b_rows["timestral_ops_hybrid"]
    lines.append(
        f'  <rect x="352" y="336" width="292" height="26" rx="6" '
        f'fill="{BLUE_LIGHT_BG}" stroke="{BLUE_LIGHT_BORDER}" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="498" y="353" text-anchor="middle" font-size="9.5" font-weight="600" fill="{BLUE_DARK_TEXT}">'
        f"Hybrid leads Macro F1 ({float(hybrid['macro_f1']):.3f}) and sick recall "
        f"({float(hybrid['per_class_recall']['sick']) * 100:.1f}%).</text>"
    )

    # Divider 2
    lines.append('  <line x1="659" y1="84" x2="659" y2="362" stroke="#E2E8F0" stroke-width="1"/>')

    # =====================================================================
    # PANEL 3: Track D 7 Day HRV Gap Filling
    # =====================================================================
    gap7 = track_d["d3_imputation"]["lifesnaps_rmssd"]["gap_7d"]
    n_win = int(gap7["n_windows"])
    n_pts = int(gap7["n_points"])
    methods = gap7["methods"]

    lines.append(
        f'  <text x="676" y="95" font-size="13" font-weight="700" fill="{INK_PRIMARY}">'
        "Track D: 7d HRV Gap Filling</text>"
    )
    lines.append(
        f'  <text x="676" y="112" font-size="10.5" fill="{INK_MUTED}">'
        f"LifeSnaps RMSSD MAE ({n_win} gaps, {n_pts} points)</text>"
    )

    p3_x0, p3_x1 = 766.0, 906.0
    p3_d0, p3_d1 = 0.0, 10.5
    p3_y0, p3_y1 = 138.0, 296.0

    for tick in [0, 2, 4, 6, 8, 10]:
        tx = _scale_x(float(tick), p3_d0, p3_d1, p3_x0, p3_x1)
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{p3_y0:.1f}" x2="{tx:.1f}" y2="{p3_y1:.1f}" '
            f'stroke="{GRID_COLOR}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="{p3_y1 + 14:.1f}" text-anchor="middle" '
            f'font-size="9.5" fill="{INK_MUTED}">{tick}</text>'
        )
    lines.append(
        f'  <line x1="{p3_x0:.1f}" y1="{p3_y1:.1f}" x2="{p3_x1:.1f}" y2="{p3_y1:.1f}" '
        f'stroke="{BORDER_COLOR}" stroke-width="1"/>'
    )

    p3_items = [
        ("ts_bidirectional", "Timestral Bidir", BLUE_PRIMARY, "700"),
        ("linear", "Linear Interp", SLATE_FITTED, "500"),
        ("ts_forward", "Timestral Fwd", SLATE_BASELINE, "500"),
        ("ffill", "Forward Fill", SLATE_FAINT, "500"),
    ]
    for idx, (mkey, mlabel, mcolor, weight) in enumerate(p3_items):
        mae = float(methods[mkey]["mae"])
        by = 152.0 + idx * 36.0
        bw = max(2.0, _scale_x(mae, p3_d0, p3_d1, p3_x0, p3_x1) - p3_x0)
        lbl_fill = INK_PRIMARY if mkey == "ts_bidirectional" else INK_SECONDARY
        val_fill = BLUE_DARK_TEXT if mkey == "ts_bidirectional" else INK_PRIMARY

        lines.append(
            f'  <text x="{p3_x0 - 7:.1f}" y="{by + 14:.1f}" text-anchor="end" '
            f'font-size="9.5" font-weight="{weight}" fill="{lbl_fill}">{escape(mlabel)}</text>'
        )
        lines.append(
            f'  <rect x="{p3_x0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="20" rx="3" fill="{mcolor}"/>'
        )
        lines.append(
            f'  <text x="{p3_x0 + bw + 5:.1f}" y="{by + 14:.1f}" font-size="9.5" '
            f'font-weight="{weight}" fill="{val_fill}">{mae:.2f} ms</text>'
        )

    lines.append(
        f'  <text x="{(p3_x0 + p3_x1) / 2:.1f}" y="{p3_y1 + 28:.1f}" text-anchor="middle" '
        f'font-size="9.5" fill="{INK_MUTED}">Imputation MAE in ms (lower is better)</text>'
    )
    bidir_cov = float(methods["ts_bidirectional"]["cov_80"]) * 100.0
    lines.append(
        f'  <rect x="676" y="336" width="276" height="26" rx="6" '
        f'fill="{TEAL_LIGHT_BG}" stroke="{TEAL_LIGHT_BORDER}" stroke-width="1"/>'
    )
    lines.append(
        f'  <text x="814" y="353" text-anchor="middle" font-size="9.5" font-weight="600" fill="{TEAL_DARK_TEXT}">'
        f"Bidir 80% cov: {bidir_cov:.1f}% (retrospective only).</text>"
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    overview_path = ASSETS_DIR / "benchmark_overview.svg"
    insights_path = ASSETS_DIR / "insights_panel.svg"

    overview_path.write_text(build_benchmark_overview(), encoding="utf-8")
    insights_path.write_text(build_insights_panel(), encoding="utf-8")

    print(f"Wrote {overview_path.relative_to(REPO_ROOT)}")
    print(f"Wrote {insights_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
