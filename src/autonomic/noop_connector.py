"""Read only NOOP SQLite connector and Push Protocol v1.0 receiver.

Supports the two offline friendly data paths exposed by ryanbr/noop:
  1. Direct read only connection to macOS `whoop.sqlite` (WAL mode safe).
  2. Self hosted NOOP Push Protocol v1.0 receiver (`GET` capabilities and
     `POST` NDJSON `replace_window` batches with idempotency and atomic apply).
"""

from __future__ import annotations

import gzip
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from autonomic.adapters import _normalize_tag_slug

PROTOCOL_VERSION = "1.0"
SUPPORTED_PUSH_STREAMS = ("dailyMetric", "sleepSession", "workout", "journal")
MAX_DECODED_BYTES = 4 * 1024 * 1024
MAX_ENCODED_BYTES = MAX_DECODED_BYTES + 64 * 1024
MAX_RECORDS_PER_BATCH = 5000

_STREAM_KEYS: dict[str, tuple[str, ...]] = {
    "dailyMetric": ("day",),
    "sleepSession": ("startTs",),
    "workout": ("startTs", "sport"),
    "journal": ("day", "question"),
}

_STREAM_SELECTORS: dict[str, str] = {
    "dailyMetric": "day",
    "sleepSession": "startTs",
    "workout": "startTs",
    "journal": "day",
}

_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

CANONICAL_NOOP_COLS = [
    "date",
    "source",
    "rec_source",
    "night_rmssd",
    "resting_hr",
    "sleep_start",
    "sleep_end",
    "workout_dur_min",
    "sleep_duration",
    "sleep_efficiency",
    "steps",
    "daily_strain",
]


def default_noop_db_path() -> Path:
    """Return the default macOS location of NOOP's local SQLite store."""
    return Path.home() / "Library" / "Application Support" / "OpenWhoop" / "whoop.sqlite"


def _error_body(code: str) -> dict[str, Any]:
    return {"type": "error", "protocolVersion": PROTOCOL_VERSION, "code": code}


def _open_readonly_sqlite(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{db_path.expanduser().resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    cur = conn.execute(f"PRAGMA table_info({table_name})")
    return {str(row["name"]) for row in cur.fetchall()}


def _existing_tables(conn: sqlite3.Connection) -> set[str]:
    cur = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    return {str(row["name"]) for row in cur.fetchall()}


def _ts_to_hhmm(ts: Any) -> str | None:
    if ts is None:
        return None
    try:
        dt = datetime.fromtimestamp(int(ts), tz=timezone.utc)
        return dt.strftime("%H:%M")
    except (TypeError, ValueError, OSError):
        return None


def _ts_to_day(ts: Any) -> str | None:
    if ts is None:
        return None
    try:
        dt = datetime.fromtimestamp(int(ts), tz=timezone.utc)
        return dt.strftime("%Y-%m-%d")
    except (TypeError, ValueError, OSError):
        return None


def _device_priority(device_id: str) -> tuple[int, str]:
    """Prefer imported rows over derived `noop` rows when merging a calendar day."""
    is_noop_computed = 1 if device_id.lower().endswith("-noop") else 0
    return (is_noop_computed, device_id)


def detect_noop_sqlite(custom_path: Path | None = None) -> dict[str, Any]:
    """Inspect whether a local NOOP SQLite database is present and readable."""
    target = (custom_path or default_noop_db_path()).expanduser()
    out: dict[str, Any] = {
        "found": False,
        "path": str(target),
        "day_count": 0,
        "journal_count": 0,
        "devices": [],
        "latest_day": None,
        "error": None,
    }
    if not target.exists() or not target.is_file():
        return out
    try:
        with _open_readonly_sqlite(target) as conn:
            tables = _existing_tables(conn)
            devices: set[str] = set()
            if "dailyMetric" in tables:
                cols = _table_columns(conn, "dailyMetric")
                if "day" in cols:
                    row = conn.execute(
                        "SELECT COUNT(DISTINCT day) AS c, MAX(day) AS max_day FROM dailyMetric"
                    ).fetchone()
                    out["day_count"] = int(row["c"] or 0)
                    out["latest_day"] = str(row["max_day"]) if row["max_day"] is not None else None
                if "deviceId" in cols:
                    for r in conn.execute("SELECT DISTINCT deviceId FROM dailyMetric"):
                        if r["deviceId"]:
                            devices.add(str(r["deviceId"]))
            if "journal" in tables:
                jrow = conn.execute("SELECT COUNT(*) AS c FROM journal").fetchone()
                out["journal_count"] = int(jrow["c"] or 0)
            out["devices"] = sorted(devices)
            out["found"] = True
    except Exception as exc:
        out["error"] = str(exc)
    return out


def _assemble_canonical_from_records(
    daily_rows: list[dict[str, Any]],
    sleep_rows: list[dict[str, Any]],
    workout_rows: list[dict[str, Any]],
    journal_rows: list[dict[str, Any]],
    source_label: str,
    device_id: str | None = None,
) -> dict[str, Any]:
    """Merge NOOP daily, sleep, workout, and journal records into canonical Autonomic format."""
    if device_id:
        daily_rows = [r for r in daily_rows if str(r.get("deviceId", "")) == device_id]
        sleep_rows = [r for r in sleep_rows if str(r.get("deviceId", "")) == device_id]
        workout_rows = [r for r in workout_rows if str(r.get("deviceId", "")) == device_id]
        journal_rows = [r for r in journal_rows if str(r.get("deviceId", "")) == device_id]

    # Pick one authoritative row per calendar day, preferring non "-noop" imported rows.
    chosen_by_day: dict[str, dict[str, Any]] = {}
    for row in daily_rows:
        day = row.get("day")
        if not day:
            continue
        day_str = str(day)
        dev = str(row.get("deviceId", "noop"))
        if day_str not in chosen_by_day:
            chosen_by_day[day_str] = row
        else:
            prev_dev = str(chosen_by_day[day_str].get("deviceId", "noop"))
            if _device_priority(dev) < _device_priority(prev_dev):
                chosen_by_day[day_str] = row

    # Index longest sleep session ending on each calendar day.
    sleep_by_day: dict[str, tuple[int, str | None, str | None]] = {}
    for srow in sleep_rows:
        start_ts = srow.get("startTs")
        end_ts = srow.get("endTs")
        s_day_str = _ts_to_day(end_ts)
        if s_day_str is None or start_ts is None or end_ts is None:
            continue
        dur = int(end_ts) - int(start_ts)
        if s_day_str not in sleep_by_day or dur > sleep_by_day[s_day_str][0]:
            sleep_by_day[s_day_str] = (dur, _ts_to_hhmm(start_ts), _ts_to_hhmm(end_ts))

    # Sum workout duration in minutes per calendar day.
    workout_min_by_day: dict[str, float] = {}
    for wrow in workout_rows:
        w_day_str = _ts_to_day(wrow.get("startTs"))
        if w_day_str is None:
            continue
        dur_s = wrow.get("durationS")
        if dur_s is None:
            start_ts = wrow.get("startTs")
            end_ts = wrow.get("endTs")
            if start_ts is not None and end_ts is not None:
                dur_s = max(0, int(end_ts) - int(start_ts))
        if dur_s is None:
            continue
        try:
            workout_min_by_day[w_day_str] = workout_min_by_day.get(w_day_str, 0.0) + float(dur_s) / 60.0
        except (TypeError, ValueError):
            continue

    merged_rows: list[dict[str, Any]] = []
    for day_str in sorted(chosen_by_day.keys()):
        r = chosen_by_day[day_str]
        s_info = sleep_by_day.get(day_str)
        merged_rows.append(
            {
                "date": pd.Timestamp(day_str).normalize(),
                "source": source_label,
                "rec_source": str(r.get("deviceId", source_label)),
                "night_rmssd": r.get("avgHrv", np.nan),
                "resting_hr": r.get("restingHr", np.nan),
                "sleep_start": s_info[1] if s_info is not None else None,
                "sleep_end": s_info[2] if s_info is not None else None,
                "workout_dur_min": round(workout_min_by_day[day_str], 2) if day_str in workout_min_by_day else np.nan,
                "sleep_duration": r.get("totalSleepMin", np.nan),
                "sleep_efficiency": r.get("efficiency", np.nan),
                "steps": r.get("steps", np.nan),
                "daily_strain": r.get("strain", np.nan),
            }
        )

    if merged_rows:
        df = pd.DataFrame(merged_rows)
        for col in (
            "night_rmssd",
            "resting_hr",
            "workout_dur_min",
            "sleep_duration",
            "sleep_efficiency",
            "steps",
            "daily_strain",
        ):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df[CANONICAL_NOOP_COLS].sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(
            drop=True
        )
    else:
        df = pd.DataFrame(columns=CANONICAL_NOOP_COLS)

    journal_entries: list[dict[str, Any]] = []
    for jrow in journal_rows:
        day = jrow.get("day")
        question = jrow.get("question")
        if not day or not question:
            continue
        ans_raw = jrow.get("answeredYes", 0)
        val_int = 1 if bool(ans_raw) else 0
        notes = "" if jrow.get("notes") is None else str(jrow.get("notes")).strip()
        journal_entries.append(
            {
                "date": str(day),
                "tag": _normalize_tag_slug(str(question)),
                "value": val_int,
                "notes": notes,
                "source": source_label,
            }
        )

    devices = sorted({str(r.get("deviceId", "")) for r in daily_rows if r.get("deviceId")})
    return {
        "df": df,
        "journal_entries": journal_entries,
        "devices": devices,
        "source": source_label,
    }


def read_noop_sqlite(db_path: Path, device_id: str | None = None) -> dict[str, Any]:
    """Read NOOP's local SQLite store strictly read only into canonical DataFrame and journal entries."""
    target = Path(db_path).expanduser()
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"NOOP SQLite database not found at {target}")

    with _open_readonly_sqlite(target) as conn:
        tables = _existing_tables(conn)
        if "dailyMetric" not in tables:
            raise ValueError("Database does not contain a NOOP dailyMetric table.")

        def _fetch_table(table: str, desired: tuple[str, ...]) -> list[dict[str, Any]]:
            if table not in tables:
                return []
            avail = _table_columns(conn, table)
            picked = [c for c in desired if c in avail]
            if not picked:
                return []
            cur = conn.execute(f"SELECT {', '.join(picked)} FROM {table}")
            return [dict(row) for row in cur.fetchall()]

        daily_rows = _fetch_table(
            "dailyMetric",
            (
                "deviceId",
                "day",
                "avgHrv",
                "restingHr",
                "totalSleepMin",
                "efficiency",
                "steps",
                "strain",
            ),
        )
        sleep_rows = _fetch_table("sleepSession", ("deviceId", "startTs", "endTs"))
        workout_rows = _fetch_table("workout", ("deviceId", "startTs", "endTs", "durationS"))
        journal_rows = _fetch_table("journal", ("deviceId", "day", "question", "answeredYes", "notes"))

    return _assemble_canonical_from_records(
        daily_rows=daily_rows,
        sleep_rows=sleep_rows,
        workout_rows=workout_rows,
        journal_rows=journal_rows,
        source_label="noop_sqlite",
        device_id=device_id,
    )


def _is_canonical_uuid(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    try:
        parsed = uuid.UUID(val)
    except ValueError:
        return False
    return str(parsed) == val and val == val.lower()


def _parse_accept_versions(header: str | None) -> list[str]:
    if not header:
        return []
    return [part.strip() for part in header.split(",") if part.strip()]


def _extract_bearer(auth_header: str | None) -> str | None:
    if not auth_header:
        return None
    parts = auth_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1].strip()


def _canonical_key_tuple(stream: str, key: dict[str, Any]) -> tuple[Any, ...]:
    cols = _STREAM_KEYS[stream]
    return tuple(key[c] for c in cols)


def _validate_record_key(stream: str, key: Any) -> str | None:
    expected = _STREAM_KEYS[stream]
    if not isinstance(key, dict) or set(key.keys()) != set(expected):
        return "invalid_record_key"
    if stream == "dailyMetric":
        if not isinstance(key["day"], str) or not _DAY_RE.match(key["day"]):
            return "invalid_record_key"
    elif stream == "sleepSession":
        if not isinstance(key["startTs"], int) or isinstance(key["startTs"], bool):
            return "invalid_record_key"
    elif stream == "workout":
        if not isinstance(key["startTs"], int) or isinstance(key["startTs"], bool):
            return "invalid_record_key"
        if not isinstance(key["sport"], str) or not key["sport"]:
            return "invalid_record_key"
    elif stream == "journal":
        if not isinstance(key["day"], str) or not _DAY_RE.match(key["day"]):
            return "invalid_record_key"
        if not isinstance(key["question"], str) or not key["question"]:
            return "invalid_record_key"
    return None


def _bounded_gzip_decode(raw_body: bytes, max_decoded: int) -> tuple[bytes | None, int | None, str | None]:
    """Decode gzip bytes up to max_decoded without risking unbounded memory growth."""
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw_body), mode="rb") as gz:
            data = gz.read(max_decoded + 1)
    except (OSError, EOFError):
        return None, 400, "invalid_gzip"
    if len(data) > max_decoded:
        return None, 413, "payload_too_large"
    return data, None, None


class NoopPushReceiver:
    """SQLite backed NOOP Push Protocol v1.0 receiver supporting replace_window streams."""

    def __init__(self, db_path: Path, bearer_token: str | None = None) -> None:
        self.db_path = Path(db_path)
        self._explicit_token = bearer_token
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS receiver_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS push_acks (
                    source_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    batch_id TEXT NOT NULL,
                    entity_sha256 TEXT NOT NULL,
                    ack_json TEXT NOT NULL,
                    received_at_utc TEXT NOT NULL,
                    PRIMARY KEY (source_id, device_id, batch_id)
                );
                CREATE TABLE IF NOT EXISTS push_generations (
                    source_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    stream TEXT NOT NULL,
                    replacement_id TEXT NOT NULL,
                    selector TEXT NOT NULL,
                    start_inclusive TEXT NOT NULL,
                    end_exclusive TEXT NOT NULL,
                    parts INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    PRIMARY KEY (source_id, device_id, stream)
                );
                CREATE TABLE IF NOT EXISTS push_superseded_gens (
                    source_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    stream TEXT NOT NULL,
                    replacement_id TEXT NOT NULL,
                    PRIMARY KEY (source_id, device_id, stream, replacement_id)
                );
                CREATE TABLE IF NOT EXISTS push_staged_parts (
                    source_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    stream TEXT NOT NULL,
                    replacement_id TEXT NOT NULL,
                    part INTEGER NOT NULL,
                    batch_id TEXT NOT NULL,
                    records_json TEXT NOT NULL,
                    PRIMARY KEY (source_id, device_id, stream, replacement_id, part)
                );
                CREATE TABLE IF NOT EXISTS push_daily_metric (
                    source_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    day TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    PRIMARY KEY (source_id, device_id, day)
                );
                CREATE TABLE IF NOT EXISTS push_sleep_session (
                    source_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    start_ts INTEGER NOT NULL,
                    data_json TEXT NOT NULL,
                    PRIMARY KEY (source_id, device_id, start_ts)
                );
                CREATE TABLE IF NOT EXISTS push_workout (
                    source_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    start_ts INTEGER NOT NULL,
                    sport TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    PRIMARY KEY (source_id, device_id, start_ts, sport)
                );
                CREATE TABLE IF NOT EXISTS push_journal (
                    source_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    day TEXT NOT NULL,
                    question TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    PRIMARY KEY (source_id, device_id, day, question)
                );
                """
            )
            state_row = conn.execute(
                "SELECT value FROM receiver_meta WHERE key = 'receiver_state_id'"
            ).fetchone()
            if state_row is None:
                conn.execute(
                    "INSERT INTO receiver_meta(key, value) VALUES ('receiver_state_id', ?)",
                    (str(uuid.uuid4()),),
                )
            tok_row = conn.execute(
                "SELECT value FROM receiver_meta WHERE key = 'bearer_token'"
            ).fetchone()
            if tok_row is None:
                init_token = self._explicit_token or secrets.token_urlsafe(24)
                conn.execute(
                    "INSERT INTO receiver_meta(key, value) VALUES ('bearer_token', ?)",
                    (init_token,),
                )

    def _get_meta(self, key: str) -> str:
        self._ensure_schema()
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM receiver_meta WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row is not None else ""

    @property
    def receiver_state_id(self) -> str:
        return self._get_meta("receiver_state_id")

    @property
    def bearer_token(self) -> str:
        env_tok = os.environ.get("AUTONOMIC_NOOP_TOKEN", "").strip()
        if env_tok:
            return env_tok
        if self._explicit_token:
            return self._explicit_token
        return self._get_meta("bearer_token")

    def _is_authorized(self, auth_header: str | None) -> bool:
        provided = _extract_bearer(auth_header)
        expected = self.bearer_token
        if not provided or not expected:
            return False
        return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))

    def handle_capabilities(
        self,
        auth_header: str | None,
        accept_version_header: str | None,
    ) -> tuple[int, dict[str, Any]]:
        """Handle authenticated GET capability discovery under NOOP Push Protocol v1.0."""
        if not self._is_authorized(auth_header):
            return 401, _error_body("unauthorized")
        offered = _parse_accept_versions(accept_version_header)
        if PROTOCOL_VERSION not in offered:
            return 406, _error_body("unsupported_version")
        return 200, {
            "type": "capabilities",
            "protocolVersion": PROTOCOL_VERSION,
            "receiverStateId": self.receiver_state_id,
            "streams": list(SUPPORTED_PUSH_STREAMS),
        }

    def _apply_complete_window(
        self,
        conn: sqlite3.Connection,
        source_id: str,
        device_id: str,
        stream: str,
        start_inclusive: str,
        end_exclusive: str,
        all_records: list[dict[str, Any]],
    ) -> None:
        if stream == "dailyMetric":
            conn.execute(
                "DELETE FROM push_daily_metric WHERE source_id = ? AND device_id = ? AND day >= ? AND day < ?",
                (source_id, device_id, start_inclusive, end_exclusive),
            )
            conn.executemany(
                "INSERT OR REPLACE INTO push_daily_metric(source_id, device_id, day, data_json) VALUES (?, ?, ?, ?)",
                [
                    (source_id, device_id, str(rec["key"]["day"]), json.dumps(rec["data"]))
                    for rec in all_records
                ],
            )
        elif stream == "sleepSession":
            lo_ts, hi_ts = int(start_inclusive), int(end_exclusive)
            conn.execute(
                "DELETE FROM push_sleep_session WHERE source_id = ? AND device_id = ? "
                "AND start_ts >= ? AND start_ts < ?",
                (source_id, device_id, lo_ts, hi_ts),
            )
            conn.executemany(
                "INSERT OR REPLACE INTO push_sleep_session(source_id, device_id, start_ts, data_json) "
                "VALUES (?, ?, ?, ?)",
                [
                    (source_id, device_id, int(rec["key"]["startTs"]), json.dumps(rec["data"]))
                    for rec in all_records
                ],
            )
        elif stream == "workout":
            lo_ts, hi_ts = int(start_inclusive), int(end_exclusive)
            conn.execute(
                "DELETE FROM push_workout WHERE source_id = ? AND device_id = ? AND start_ts >= ? AND start_ts < ?",
                (source_id, device_id, lo_ts, hi_ts),
            )
            conn.executemany(
                "INSERT OR REPLACE INTO push_workout(source_id, device_id, start_ts, sport, data_json) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        source_id,
                        device_id,
                        int(rec["key"]["startTs"]),
                        str(rec["key"]["sport"]),
                        json.dumps(rec["data"]),
                    )
                    for rec in all_records
                ],
            )
        elif stream == "journal":
            conn.execute(
                "DELETE FROM push_journal WHERE source_id = ? AND device_id = ? AND day >= ? AND day < ?",
                (source_id, device_id, start_inclusive, end_exclusive),
            )
            conn.executemany(
                "INSERT OR REPLACE INTO push_journal(source_id, device_id, day, question, data_json) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        source_id,
                        device_id,
                        str(rec["key"]["day"]),
                        str(rec["key"]["question"]),
                        json.dumps(rec["data"]),
                    )
                    for rec in all_records
                ],
            )

    def handle_push_batch(
        self,
        auth_header: str | None,
        raw_body: bytes,
        content_encoding: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Validate and atomically ingest one NOOP Push Protocol v1.0 NDJSON batch."""
        if not self._is_authorized(auth_header):
            return 401, _error_body("unauthorized")
        if len(raw_body) > MAX_ENCODED_BYTES:
            return 413, _error_body("payload_too_large")

        enc = (content_encoding or "identity").strip().lower()
        if enc == "gzip":
            decoded_opt, err_status, err_code = _bounded_gzip_decode(raw_body, MAX_DECODED_BYTES)
            if err_status is not None or decoded_opt is None:
                return err_status or 400, _error_body(err_code or "invalid_gzip")
            decoded = decoded_opt
        elif enc in ("", "identity"):
            if len(raw_body) > MAX_DECODED_BYTES:
                return 413, _error_body("payload_too_large")
            decoded = raw_body
        else:
            return 400, _error_body("unsupported_encoding")

        entity_sha = hashlib.sha256(decoded).hexdigest()
        try:
            text = decoded.decode("utf-8")
        except UnicodeDecodeError:
            return 400, _error_body("invalid_utf8")
        if not text or not text.endswith("\n") or text.startswith("\ufeff"):
            return 400, _error_body("malformed_ndjson")

        lines = text[:-1].split("\n")
        if any(line == "" for line in lines):
            return 400, _error_body("malformed_ndjson")

        try:
            parsed = [json.loads(line) for line in lines]
        except json.JSONDecodeError:
            return 400, _error_body("malformed_ndjson")

        header = parsed[0]
        records = parsed[1:]
        if not isinstance(header, dict) or header.get("type") != "batch":
            return 400, _error_body("invalid_header")
        if header.get("protocolVersion") != PROTOCOL_VERSION:
            return 422, _error_body("unsupported_version")

        batch_id = header.get("batchId")
        source_id = header.get("sourceId")
        device_id = header.get("deviceId")
        stream = header.get("stream")
        delivery = header.get("delivery")
        record_count = header.get("recordCount")

        if not _is_canonical_uuid(batch_id) or not _is_canonical_uuid(source_id):
            return 400, _error_body("invalid_identifier")
        source_id_s = str(source_id)
        batch_id_s = str(batch_id)
        if not isinstance(device_id, str) or not device_id:
            return 400, _error_body("invalid_identifier")
        if stream not in SUPPORTED_PUSH_STREAMS:
            return 422, _error_body("registry_mismatch")
        if delivery != "replace_window":
            return 422, _error_body("unsupported_delivery")
        if header.get("startCursor") is not None or header.get("endCursor") is not None:
            return 400, _error_body("invalid_cursor")
        if not isinstance(record_count, int) or isinstance(record_count, bool):
            return 400, _error_body("invalid_record_count")
        if not (0 <= record_count <= MAX_RECORDS_PER_BATCH) or len(records) != record_count:
            return 400, _error_body("record_count_mismatch")

        win = header.get("window")
        if not isinstance(win, dict):
            return 400, _error_body("invalid_window")
        replacement_id = win.get("replacementId")
        selector = win.get("selector")
        start_inc = win.get("startInclusive")
        end_exc = win.get("endExclusive")
        part = win.get("part")
        parts = win.get("parts")

        if not _is_canonical_uuid(replacement_id):
            return 400, _error_body("invalid_window")
        if selector != _STREAM_SELECTORS[stream]:
            return 422, _error_body("invalid_selector")
        if not isinstance(part, int) or isinstance(part, bool) or not isinstance(parts, int) or isinstance(parts, bool):
            return 400, _error_body("invalid_window")
        if parts < 1 or part < 1 or part > parts:
            return 400, _error_body("invalid_window")

        if selector == "day":
            if not (isinstance(start_inc, str) and _DAY_RE.match(start_inc)):
                return 400, _error_body("invalid_window")
            if not (isinstance(end_exc, str) and _DAY_RE.match(end_exc)):
                return 400, _error_body("invalid_window")
            if start_inc >= end_exc:
                return 400, _error_body("invalid_window")
            start_s, end_s = start_inc, end_exc
        else:
            if not (isinstance(start_inc, int) and not isinstance(start_inc, bool)):
                return 400, _error_body("invalid_window")
            if not (isinstance(end_exc, int) and not isinstance(end_exc, bool)):
                return 400, _error_body("invalid_window")
            if start_inc >= end_exc:
                return 400, _error_body("invalid_window")
            start_s, end_s = str(start_inc), str(end_exc)

        seen_keys: set[tuple[Any, ...]] = set()
        for rec in records:
            if not isinstance(rec, dict) or rec.get("type") != "record":
                return 400, _error_body("invalid_record")
            key = rec.get("key")
            data = rec.get("data")
            k_err = _validate_record_key(stream, key)
            if k_err is not None or not isinstance(key, dict) or not isinstance(data, dict):
                return 422, _error_body(k_err or "invalid_record_data")
            kt = _canonical_key_tuple(stream, key)
            if kt in seen_keys:
                return 409, _error_body("duplicate_key")
            seen_keys.add(kt)

        ack = {
            "protocolVersion": PROTOCOL_VERSION,
            "batchId": batch_id_s,
            "stream": stream,
            "deviceId": device_id,
            "endCursor": None,
            "acceptedRows": record_count,
            "status": "accepted",
        }
        now_utc = datetime.now(timezone.utc).isoformat()
        rec_json = json.dumps(records)

        self._ensure_schema()
        with self._connect() as conn:
            # 1. Check batchId idempotency first.
            prev_ack = conn.execute(
                "SELECT entity_sha256, ack_json FROM push_acks WHERE source_id = ? AND device_id = ? AND batch_id = ?",
                (source_id_s, device_id, batch_id_s),
            ).fetchone()
            if prev_ack is not None:
                if str(prev_ack["entity_sha256"]) == entity_sha:
                    return 200, json.loads(str(prev_ack["ack_json"]))
                return 409, _error_body("batch_id_conflict")

            # 2. Check if this replacementId was already superseded.
            sup = conn.execute(
                "SELECT 1 FROM push_superseded_gens WHERE source_id = ? AND device_id = ? "
                "AND stream = ? AND replacement_id = ?",
                (source_id_s, device_id, stream, replacement_id),
            ).fetchone()
            if sup is not None:
                return 409, _error_body("superseded_generation")

            # 3. Validate or transition the active generation for (sourceId, deviceId, stream).
            gen_row = conn.execute(
                "SELECT replacement_id, selector, start_inclusive, end_exclusive, parts, status "
                "FROM push_generations WHERE source_id = ? AND device_id = ? AND stream = ?",
                (source_id_s, device_id, stream),
            ).fetchone()

            if gen_row is not None and str(gen_row["replacement_id"]) == replacement_id:
                if (
                    str(gen_row["selector"]) != selector
                    or str(gen_row["start_inclusive"]) != start_s
                    or str(gen_row["end_exclusive"]) != end_s
                    or int(gen_row["parts"]) != parts
                ):
                    return 409, _error_body("conflicting_window")
                dup_part = conn.execute(
                    "SELECT batch_id FROM push_staged_parts WHERE source_id = ? AND device_id = ? "
                    "AND stream = ? AND replacement_id = ? AND part = ?",
                    (source_id_s, device_id, stream, replacement_id, part),
                ).fetchone()
                if dup_part is not None or str(gen_row["status"]) == "completed":
                    return 409, _error_body("conflicting_part")
            else:
                if gen_row is not None:
                    old_rid = str(gen_row["replacement_id"])
                    conn.execute(
                        "INSERT OR IGNORE INTO push_superseded_gens(source_id, device_id, stream, replacement_id) "
                        "VALUES (?, ?, ?, ?)",
                        (source_id_s, device_id, stream, old_rid),
                    )
                    conn.execute(
                        "DELETE FROM push_staged_parts WHERE source_id = ? AND device_id = ? "
                        "AND stream = ? AND replacement_id = ?",
                        (source_id_s, device_id, stream, old_rid),
                    )
                conn.execute(
                    "INSERT OR REPLACE INTO push_generations("
                    "source_id, device_id, stream, replacement_id, selector, "
                    "start_inclusive, end_exclusive, parts, status"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'staging')",
                    (source_id_s, device_id, stream, replacement_id, selector, start_s, end_s, parts),
                )

            conn.execute(
                "INSERT INTO push_staged_parts("
                "source_id, device_id, stream, replacement_id, part, batch_id, records_json"
                ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                (source_id_s, device_id, stream, replacement_id, part, batch_id_s, rec_json),
            )

            staged_rows = conn.execute(
                "SELECT part, records_json FROM push_staged_parts WHERE source_id = ? AND device_id = ? "
                "AND stream = ? AND replacement_id = ? ORDER BY part ASC",
                (source_id_s, device_id, stream, replacement_id),
            ).fetchall()

            if len(staged_rows) == parts:
                all_records: list[dict[str, Any]] = []
                combined_keys: set[tuple[Any, ...]] = set()
                for srow in staged_rows:
                    part_recs = json.loads(str(srow["records_json"]))
                    for prec in part_recs:
                        kt = _canonical_key_tuple(stream, prec["key"])
                        if kt in combined_keys:
                            conn.rollback()
                            return 409, _error_body("duplicate_key")
                        combined_keys.add(kt)
                        all_records.append(prec)

                self._apply_complete_window(conn, source_id_s, device_id, stream, start_s, end_s, all_records)
                conn.execute(
                    "UPDATE push_generations SET status = 'completed' WHERE source_id = ? AND device_id = ? "
                    "AND stream = ?",
                    (source_id_s, device_id, stream),
                )
                conn.execute(
                    "DELETE FROM push_staged_parts WHERE source_id = ? AND device_id = ? "
                    "AND stream = ? AND replacement_id = ?",
                    (source_id_s, device_id, stream, replacement_id),
                )

            conn.execute(
                "INSERT INTO push_acks(source_id, device_id, batch_id, entity_sha256, ack_json, received_at_utc) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (source_id_s, device_id, batch_id_s, entity_sha, json.dumps(ack), now_utc),
            )

        return 200, ack

    def status(self) -> dict[str, Any]:
        """Return receiver health and row counts for Studio's Connect drawer."""
        self._ensure_schema()
        with self._connect() as conn:
            d_cnt = int(conn.execute("SELECT COUNT(DISTINCT day) FROM push_daily_metric").fetchone()[0] or 0)
            j_cnt = int(conn.execute("SELECT COUNT(*) FROM push_journal").fetchone()[0] or 0)
            b_cnt = int(conn.execute("SELECT COUNT(*) FROM push_acks").fetchone()[0] or 0)
            last_row = conn.execute("SELECT MAX(received_at_utc) FROM push_acks").fetchone()[0]
        return {
            "protocol_version": PROTOCOL_VERSION,
            "receiver_state_id": self.receiver_state_id,
            "bearer_token": self.bearer_token,
            "supported_streams": list(SUPPORTED_PUSH_STREAMS),
            "received_days": d_cnt,
            "received_journal": j_cnt,
            "received_batches": b_cnt,
            "last_received_utc": str(last_row) if last_row is not None else None,
        }

    def load_canonical_dataset(self, device_id: str | None = None) -> dict[str, Any]:
        """Read all accepted pushed records into canonical physiology DataFrame and journal entries."""
        self._ensure_schema()
        with self._connect() as conn:
            daily_rows: list[dict[str, Any]] = []
            for row in conn.execute("SELECT device_id, day, data_json FROM push_daily_metric"):
                item = json.loads(str(row["data_json"]))
                item["deviceId"] = str(row["device_id"])
                item["day"] = str(row["day"])
                daily_rows.append(item)

            sleep_rows: list[dict[str, Any]] = []
            for row in conn.execute("SELECT device_id, start_ts, data_json FROM push_sleep_session"):
                item = json.loads(str(row["data_json"]))
                item["deviceId"] = str(row["device_id"])
                item["startTs"] = int(row["start_ts"])
                sleep_rows.append(item)

            workout_rows: list[dict[str, Any]] = []
            for row in conn.execute("SELECT device_id, start_ts, sport, data_json FROM push_workout"):
                item = json.loads(str(row["data_json"]))
                item["deviceId"] = str(row["device_id"])
                item["startTs"] = int(row["start_ts"])
                item["sport"] = str(row["sport"])
                workout_rows.append(item)

            journal_rows: list[dict[str, Any]] = []
            for row in conn.execute("SELECT device_id, day, question, data_json FROM push_journal"):
                item = json.loads(str(row["data_json"]))
                item["deviceId"] = str(row["device_id"])
                item["day"] = str(row["day"])
                item["question"] = str(row["question"])
                journal_rows.append(item)

        return _assemble_canonical_from_records(
            daily_rows=daily_rows,
            sleep_rows=sleep_rows,
            workout_rows=workout_rows,
            journal_rows=journal_rows,
            source_label="noop_push_v1",
            device_id=device_id,
        )

    def purge_all(self) -> None:
        """Delete local pushed database files cleanly."""
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{self.db_path}{suffix}")
            if p.exists():
                p.unlink()
