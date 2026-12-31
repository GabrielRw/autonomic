"""Strict leakage tests: perturbing any post-cutoff value must not change forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vitalstral.data_polar import WORKOUT_COLS, build_track_a_features, compute_baselines
from vitalstral.features_track_b import FEATURE_GROUPS, build_track_b_features_table, get_block_cols


def test_track_a_no_future_leakage():
    idx = pd.date_range("2024-01-01", periods=60, freq="D")
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "night_rmssd": 50.0 + rng.normal(0, 5, size=60),
            "rmssd": 55.0 + rng.normal(0, 8, size=60),
            "mean_hr": 52.0 + rng.normal(0, 3, size=60),
            "artifact": np.zeros(60),
            "duration_s_cardio": rng.uniform(0, 3600, size=60),
            "duration_s_not_cardio": rng.uniform(0, 1800, size=60),
            "avg_hr_cardio": rng.uniform(120, 160, size=60),
            "avg_hr_not_cardio": rng.uniform(90, 130, size=60),
            "calories_cardio": rng.uniform(100, 600, size=60),
            "calories_not_cardio": rng.uniform(50, 300, size=60),
        },
        index=idx,
    )
    cutoff_pos = 40
    df_perturbed = df.copy()
    # Perturb target AND all workout/artifact values on date >= cutoff_pos
    for col in ["night_rmssd", "rmssd", "mean_hr", "artifact", *WORKOUT_COLS]:
        df_perturbed.iloc[cutoff_pos:, df_perturbed.columns.get_loc(col)] = 9999.0

    f_orig = build_track_a_features(df, "night_rmssd", include_training=True, training_lag=1)
    f_pert = build_track_a_features(df_perturbed, "night_rmssd", include_training=True, training_lag=1)
    b_orig = compute_baselines(df["night_rmssd"])
    b_pert = compute_baselines(df_perturbed["night_rmssd"])

    # Forecast row at cutoff_pos must be bit-identical
    pd.testing.assert_series_equal(f_orig.iloc[cutoff_pos], f_pert.iloc[cutoff_pos])
    pd.testing.assert_series_equal(b_orig.iloc[cutoff_pos], b_pert.iloc[cutoff_pos])


def test_track_b_no_post_cutoff_leakage(tmp_path):
    """Perturbing meals, activities, beats, and sleep target AFTER 20:00 leaves all features identical."""
    def write_synthetic_recording(root, post_multiplier: float = 1.0):
        rec = root / "501001"
        rec.mkdir(parents=True, exist_ok=True)
        # Sleep file (2 nights: wake 2105-06-02 and 2105-06-03)
        (rec / "501001_sleep.csv").write_text(
            "Date;Sleep_Start;Sleep_End;Duration_Minutes\n"
            "2105-06-02;22:30;06:30;480\n"
            "2105-06-03;23:00;07:00;480\n",
            encoding="utf-8-sig",
        )
        # Meals: one before 20:00 on 2105-06-02, one AFTER 20:00 on 2105-06-02
        (rec / "501001_meals.csv").write_text(
            "Time;Meal;Calories;Protein;Carbs;Sugar;Fats\n"
            "2105-06-02 12:30:00;lunch;600;30;60;10;20\n"
            f"2105-06-02 20:05:00;late_snack;{300 * post_multiplier};{10 * post_multiplier};{40 * post_multiplier};{20 * post_multiplier};{10 * post_multiplier}\n",
            encoding="utf-8-sig",
        )
        # Activities: one ended before 20:00, one started before 20:00 but ended AFTER 20:00
        (rec / "501001_activities.csv").write_text(
            "Activity Type;Date;Duration;Zone 1;Zone 2;Zone 3;Note\n"
            "Running;2105-06-02 17:00:00;00:45:00;30;15;0;basic\n"
            f"Cycling;2105-06-02 19:30:00;01:00:00;{int(60 * post_multiplier)};0;0;basic\n",
            encoding="utf-8-sig",
        )
        # Beats on 2105-06-02: clean 1000ms beats from 16:00 to 23:00
        start_ms = 16 * 3600 * 1000
        rows = ["HR;RR;QRS"]
        t = start_ms
        while t < 23 * 3600 * 1000:
            rr = 1000.0 if t < 20 * 3600 * 1000 else (500.0 if post_multiplier > 1 else 900.0)
            hr = 60000.0 / rr
            rows.append(f"{hr:.2f};{rr:.0f};{t}")
            t += int(rr)
        (rec / "501001_2105-06-02_HR.csv").write_text("\n".join(rows) + "\n", encoding="utf-8-sig")

    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    write_synthetic_recording(root_a, post_multiplier=1.0)
    write_synthetic_recording(root_b, post_multiplier=5.0)

    nights_a = pd.DataFrame(
        [
            {
                "rec_id": "501001",
                "participant_id": "501",
                "evening_date": pd.Timestamp("2105-06-01"),
                "wake_date": pd.Timestamp("2105-06-02"),
                "cutoff_ts": pd.Timestamp("2105-06-01 20:00:00"),
                "sleep_start": pd.Timestamp("2105-06-01 22:30:00"),
                "sleep_end": pd.Timestamp("2105-06-02 06:30:00"),
                "duration_span_min": 480.0,
                "target_rmssd_5m_med": 45.0,
                "target_hr_med": 52.0,
            },
            {
                "rec_id": "501001",
                "participant_id": "501",
                "evening_date": pd.Timestamp("2105-06-02"),
                "wake_date": pd.Timestamp("2105-06-03"),
                "cutoff_ts": pd.Timestamp("2105-06-02 20:00:00"),
                "sleep_start": pd.Timestamp("2105-06-02 23:00:00"),
                "sleep_end": pd.Timestamp("2105-06-03 07:00:00"),
                "duration_span_min": 480.0,
                "target_rmssd_5m_med": 48.0,
                "target_hr_med": 50.0,
            },
        ]
    )
    nights_b = nights_a.copy()
    # Perturb the TARGET of night 2 (which happens after cutoff on 2105-06-02)
    nights_b.loc[1, "target_rmssd_5m_med"] = 999.0
    nights_b.loc[1, "target_hr_med"] = 180.0

    fa, _ = build_track_b_features_table(nights_a, root_a)
    fb, _ = build_track_b_features_table(nights_b, root_b)

    cols = get_block_cols(("H", "T", "F", "P"))
    pd.testing.assert_series_equal(fa.loc[1, cols], fb.loc[1, cols])
