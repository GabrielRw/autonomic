"""Minimalist 5 second terminal morning check in for Garmin, Whoop, or demo data.

Usage:
    autonomic-checkin --demo
    autonomic-checkin --file path/to/physiological_cycles.csv
    autonomic-checkin --file path/to/garmin_hrv.json --journal path/to/journal_entries.csv
"""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import pandas as pd

from autonomic.adapters import detect_and_parse_upload
from autonomic.journal import JournalStore, compute_journal_associations, generate_demo_journal_bundle
from autonomic.pilot import PilotStore, forecast_recovery_evening
from autonomic.web import AutonomicAppState


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run a minimalist blind morning check in in your terminal.")
    parser.add_argument("--file", type=Path, help="Garmin or Whoop CSV/JSON physiology export.")
    parser.add_argument("--journal", type=Path, help="Optional Whoop journal_entries.csv export.")
    parser.add_argument("--demo", action="store_true", help="Use built in 90 day synthetic athlete demo.")
    parser.add_argument("--metric", default="night_rmssd", choices=("night_rmssd", "resting_hr"))
    parser.add_argument("--pilot-dir", default=".autonomic_pilot", help="Directory for local pilot and journal logs.")
    parser.add_argument(
        "--no-models",
        action="store_true",
        help="Use fast statistical fallback without loading weights.",
    )
    args = parser.parse_args(argv)

    if args.file is not None:
        parsed = detect_and_parse_upload(args.file.name, args.file.read_text(encoding="utf-8"))
        if parsed["kind"] != "physiology":
            raise SystemExit(f"Expected a physiology export in {args.file}, got {parsed['kind']}.")
        df = parsed["df"]
        demo_entries: list[dict[str, object]] = []
    else:
        df, demo_entries = generate_demo_journal_bundle(n_days=90, seed=42)

    state = AutonomicAppState(pilot_dir=Path(args.pilot_dir), enable_models=not args.no_models)
    jstore = JournalStore(Path(args.pilot_dir) / "journal.db")
    if args.journal is not None:
        jp = detect_and_parse_upload(args.journal.name, args.journal.read_text(encoding="utf-8"))
        if jp["kind"] == "journal":
            count = jstore.upsert_many(jp["entries"])
            print(f"Imported {count} journal entries into {jstore.db_path}")
    elif args.demo and not jstore.list_entries():
        jstore.upsert_many(demo_entries)

    target_date = pd.to_datetime(df["date"]).max().normalize() + timedelta(days=1)
    d_str = str(target_date.date())
    forecaster = state.get_forecaster()
    rec = forecast_recovery_evening(df, target_date=target_date, target_metric=args.metric, forecaster=forecaster)

    pstore = PilotStore(state.pilot_dir)
    try:
        pstore.record_forecast(rec)
    except ValueError:
        pass

    unit = "bpm" if args.metric == "resting_hr" else "ms"
    print(f"\n=== Autonomic Check In ({d_str}) ===")
    print(f"Engine: {rec.mode} | Cutoff: {rec.cutoff_ts[:16]}")
    print("Forecast is locked until you log how you feel.\n")

    raw_rating = input("Morning recovery (1 = drained, 5 = strong): ").strip()
    rating = int(raw_rating)
    if not (1 <= rating <= 5):
        raise SystemExit("Rating must be an integer between 1 and 5.")

    raw_tags = input("Optional tags (comma separated, e.g. alcohol,late_meal,sick): ").strip()
    raw_note = input("Optional short note: ").strip()

    pstore.record_morning_rating(d_str, rating, notes=raw_note)
    if raw_tags:
        for t in raw_tags.split(","):
            if t.strip():
                jstore.upsert_entry(d_str, t.strip(), value=1, notes=raw_note, source="cli")

    rev = pstore.get_revealable_forecast(d_str, args.metric)
    last_val = pd.to_numeric(df[args.metric], errors="coerce").dropna().iloc[-1]
    print("\n--- Revealed Forecast vs Latest ---")
    print(f"Predicted median ({args.metric}): {rev['p50']:.1f} {unit}")
    if rev["p10"] is not None and rev["p90"] is not None:
        print(f"Predicted 80% interval:           {rev['p10']:.1f} to {rev['p90']:.1f} {unit}")
    print(f"Latest observed reading:          {float(last_val):.1f} {unit}")
    print(f"Your morning rating:              {rating} / 5")

    all_entries = jstore.list_entries()
    if all_entries:
        assoc = compute_journal_associations(df, all_entries, forecaster=forecaster, min_samples=5, n_resamples=1000)
        print(f"\n--- Top Journal Associations ({assoc['engine']}) ---")
        for row in assoc["associations"][:5]:
            if row["rmssd_surprise_mean"] is None:
                continue
            print(
                f"  {row['tag']:15s} n={row['n_scored']:2d}  "
                f"surprise={row['rmssd_surprise_mean']:+.1f} ms [{row['ci_lo']:+.1f}, {row['ci_hi']:+.1f}]  "
                f"({row['verdict']})"
            )


if __name__ == "__main__":
    main()
