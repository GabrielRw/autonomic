"""Reproduce both appendix checks from Vitalstral-Recovery-Handoff.md."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

EXPECTED_POLAR_SHA256 = (
    "733d964c649f97b493aad43f40c4b8363052e366f929d99a4c926d1afdf300e9"
)


def verify_polar(polar_path: Path) -> dict:
    sha = hashlib.sha256(polar_path.read_bytes()).hexdigest()
    assert sha == EXPECTED_POLAR_SHA256, (
        f"polar.csv SHA256 mismatch: got {sha}, expected {EXPECTED_POLAR_SHA256}"
    )

    s = pd.read_csv(polar_path, parse_dates=["date"]).set_index("date").sort_index()
    assert s.index.is_unique and len(s.asfreq("D")) == len(s) == 1057

    results: dict[str, dict] = {}
    for name in ["night_rmssd", "rmssd", "mean_hr"]:
        y = s[name]
        h = y.shift(1)
        p = pd.DataFrame(
            {
                "last": h.ffill(),
                "med7": h.rolling(7, min_periods=4).median(),
                "med28": h.rolling(28, min_periods=14).median(),
            }
        )
        v = p.assign(y=y).iloc[634:845].dropna()
        errors = v.drop(columns="y").sub(v.y, axis=0).abs()
        mae = errors.mean().round(3).to_dict()
        print(name, len(v), mae)
        results[name] = {"n": int(len(v)), "mae": mae}

    split_dates = [str(d.date()) for d in s.index[[634, 844, 845]]]
    print("split dates [634, 844, 845]:", split_dates)
    return {
        "sha256": sha,
        "rows": int(len(s)),
        "start_date": str(s.index[0].date()),
        "end_date": str(s.index[-1].date()),
        "split_dates": {
            "dev_end": str(s.index[633].date()),
            "val_start": str(s.index[634].date()),
            "val_end": str(s.index[844].date()),
            "holdout_start": str(s.index[845].date()),
            "holdout_end": str(s.index[-1].date()),
        },
        "validation_baselines": results,
    }


def verify_but_103001(root: Path) -> dict:
    sums = {
        path: sha
        for sha, path in (
            line.split() for line in (root / "SHA256SUMS.txt").read_text().splitlines() if line.strip()
        )
    }
    files = sorted(
        x
        for x in sums
        if x.startswith("103001/")
        and x.endswith(("_HR.csv", "_sleep.csv", "_meals.csv", "_activities.csv"))
    )
    assert len(files) == 14, f"Expected 14 files for 103001, got {len(files)}"
    for f in files:
        fpath = root / f
        assert fpath.exists(), f"Missing {fpath}"
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_sha == sums[f], f"Hash mismatch for {f}: {actual_sha} != {sums[f]}"

    def read(f: str) -> pd.DataFrame:
        return pd.read_csv(root / f, sep=";", encoding="utf-8-sig")

    def beats(f: str) -> pd.DataFrame:
        d = read(f)
        d["ts"] = pd.Timestamp(f.split("_")[1]) + pd.to_timedelta(d.QRS, unit="ms")
        return d

    b = pd.concat([beats(f) for f in files if f.endswith("_HR.csv")]).sort_values("ts")
    sleep = read("103001/103001_sleep.csv")
    meals = read("103001/103001_meals.csv")
    meals["ts"] = pd.to_datetime(meals.Time)

    out = []
    for r in sleep.itertuples():
        end = pd.Timestamp(r.Date + " " + r.Sleep_End)
        start = pd.Timestamp(r.Date + " " + r.Sleep_Start)
        if start > end:
            start -= pd.Timedelta(days=1)
        assert (end - start).total_seconds() == 60 * r.Duration_Minutes
        cutoff = start.normalize() + pd.Timedelta(hours=20)
        if start <= cutoff:
            continue
        z = b[(b.ts >= start) & (b.ts < end)]
        m = meals[(meals.ts >= cutoff.normalize()) & (meals.ts < cutoff)]
        out.append((len(m), len(z), float(z.HR.median()) if len(z) else None))

    summary = {
        "verified_files": len(files),
        "nights": len(out),
        "meals_before_cutoff": sum(a for a, _, _ in out),
        "nights_with_beats": sum(n > 0 for _, n, _ in out),
    }
    print(
        "files, nights, meals before cutoff, nights with beats",
        summary["verified_files"],
        summary["nights"],
        summary["meals_before_cutoff"],
        summary["nights_with_beats"],
    )
    return summary


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    polar_res = verify_polar(repo_root / "data" / "raw" / "polar.csv")
    but_res = verify_but_103001(repo_root / "data" / "raw" / "but")

    out_path = repo_root / "reports" / "appendix_verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"polar": polar_res, "but_103001": but_res}, indent=2) + "\n"
    )
    print(f"Saved verification summary to {out_path}")


if __name__ == "__main__":
    main()
