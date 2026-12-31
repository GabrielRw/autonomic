"""Utility to download all lightweight CSV files from BUT CGM v1.0.0 in parallel.

Strictly excludes raw binary ECG and ACC waveform HDF5 files.
Verifies SHA256 against SHA256SUMS.txt and skips already verified files.
"""

from __future__ import annotations

import hashlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_URL = "https://physionet.org/files/but-cgm/1.0.0"

ALLOWED_SUFFIXES = (
    "_HR.csv",
    "_sleep.csv",
    "_meals.csv",
    "_activities.csv",
    "_daily_steps_summary.csv",
    "_daily_meal_summary.csv",
)

ALLOWED_ROOT_FILES = {
    "daily_questionnaire.csv",
    "daily_questionnaire_code.csv",
    "measurement_starts_and_ends.csv",
    "subject-info.csv",
    "subject-info_code.csv",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_one(root: Path, rel_path: str, expected_sha: str, retries: int = 3) -> tuple[str, str]:
    dest = root / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha256_file(dest) == expected_sha:
        return (rel_path, "skipped")

    url = f"{BASE_URL}/{rel_path}"
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Vitalstral-Research/0.1"})
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            actual = sha256_file(tmp)
            if actual != expected_sha:
                tmp.unlink(missing_ok=True)
                raise ValueError(f"SHA mismatch for {rel_path}: {actual} != {expected_sha}")
            tmp.replace(dest)
            return (rel_path, "downloaded")
        except Exception as e:
            last_err = e
            tmp.unlink(missing_ok=True)
    return (rel_path, f"error: {last_err}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    but_root = repo_root / "data" / "raw" / "but"
    sums_path = but_root / "SHA256SUMS.txt"
    entries: list[tuple[str, str]] = []
    for line in sums_path.read_text().splitlines():
        if not line.strip():
            continue
        sha, path = line.split()
        if path.endswith(ALLOWED_SUFFIXES) or path in ALLOWED_ROOT_FILES:
            entries.append((path, sha))

    print(f"Found {len(entries)} target lightweight CSV files in SHA256SUMS.txt")
    counts = {"downloaded": 0, "skipped": 0, "error": 0}
    errors: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(download_one, but_root, p, s): p for p, s in entries}
        done = 0
        for fut in as_completed(futures):
            rel, status = fut.result()
            done += 1
            if status in ("downloaded", "skipped"):
                counts[status] += 1
            else:
                counts["error"] += 1
                errors.append((rel, status))
            if done % 100 == 0 or done == len(entries):
                print(
                    f"Progress: {done}/{len(entries)} "
                    f"(downloaded={counts['downloaded']}, skipped={counts['skipped']}, error={counts['error']})",
                    flush=True,
                )

    if errors:
        print("Errors:")
        for rel, status in errors[:20]:
            print(f"  {rel}: {status}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
