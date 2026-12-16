"""SQLite-backed storage for opaque candidate records."""

from __future__ import annotations

import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from pydantic import ValidationError

from .models import CandidateRecord

_CANDIDATE_ID_PREFIX = "c_"
_CANDIDATE_ID_ENTROPY_BYTES = 16
_SQLITE_BUSY_TIMEOUT_MS = 5000

_CANDIDATE_NOT_FOUND_MESSAGE = (
    "candidate_not_found: Unknown candidate_id; it may have expired or come from "
    "another cache. Call cregit_discover again."
)
_CANDIDATE_EXPIRED_MESSAGE = "candidate_expired: Candidate expired; call cregit_discover again."

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS candidates (
    candidate_id TEXT PRIMARY KEY,
    record_json TEXT NOT NULL,
    expires_at TEXT NOT NULL
)
"""

_UPSERT_SQL = """
INSERT INTO candidates (candidate_id, record_json, expires_at)
VALUES (?, ?, ?)
ON CONFLICT(candidate_id) DO UPDATE SET
    record_json = excluded.record_json,
    expires_at = excluded.expires_at
"""

_SELECT_SQL = "SELECT expires_at, record_json FROM candidates WHERE candidate_id = ?"
_DELETE_EXPIRED_SQL = "DELETE FROM candidates WHERE expires_at <= ?"


class CacheError(Exception):
    """Base error for candidate cache failures that are safe to report."""


class CandidateNotFound(CacheError):
    """Raised when a candidate ID is not present in this cache."""


class CandidateExpired(CacheError):
    """Raised when a candidate record exists but its TTL has elapsed."""


def new_candidate_id() -> str:
    """Return an opaque, cryptographically random candidate identifier."""

    return f"{_CANDIDATE_ID_PREFIX}{secrets.token_urlsafe(_CANDIDATE_ID_ENTROPY_BYTES)}"


def _as_utc(value: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC, treating naive values as UTC."""

    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _resolve_now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    return _as_utc(now)


def _expiry_text(value: datetime) -> str:
    """Serialize an expiry using a fixed-width UTC representation for comparisons."""

    return _as_utc(value).isoformat(timespec="microseconds")


class CandidateStore:
    """Persist candidate records in SQLite with WAL mode and fresh connections."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn: sqlite3.Connection | None = None
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                self.db_path,
                timeout=_SQLITE_BUSY_TIMEOUT_MS / 1000,
                isolation_level=None,
            )
            conn.execute(f"PRAGMA busy_timeout = {_SQLITE_BUSY_TIMEOUT_MS}")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute(_SCHEMA_SQL)
            yield conn
        except CacheError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise CacheError("Candidate cache operation failed") from exc
        finally:
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass

    def put(self, record: CandidateRecord) -> None:
        """Insert a candidate record, replacing any existing row with the same ID."""

        if not isinstance(record, CandidateRecord):
            raise TypeError("record must be a CandidateRecord")
        expires_at = _as_utc(record.expires_at)
        stored = record.model_copy(update={"expires_at": expires_at})
        payload = stored.model_dump_json()
        with self._connection() as conn:
            conn.execute(
                _UPSERT_SQL,
                (stored.candidate_id, payload, _expiry_text(expires_at)),
            )

    def get(self, candidate_id: str, *, now: datetime | None = None) -> CandidateRecord:
        """Return a live candidate record or raise a typed domain error."""

        current = _resolve_now(now)
        with self._connection() as conn:
            row = conn.execute(_SELECT_SQL, (candidate_id,)).fetchone()
        if row is None:
            raise CandidateNotFound(_CANDIDATE_NOT_FOUND_MESSAGE)

        expires_at_text, record_json = row
        try:
            expires_at = _as_utc(datetime.fromisoformat(expires_at_text))
        except (TypeError, ValueError) as exc:
            raise CacheError("Candidate cache contains an invalid record") from exc
        if expires_at <= current:
            raise CandidateExpired(_CANDIDATE_EXPIRED_MESSAGE)
        try:
            record = CandidateRecord.model_validate_json(record_json)
        except (ValidationError, TypeError, ValueError) as exc:
            raise CacheError("Candidate cache contains an invalid record") from exc
        return record.model_copy(update={"expires_at": _as_utc(record.expires_at)})

    def prune_expired(self, now: datetime | None = None) -> int:
        """Delete records expired at or before ``now`` and return the deleted count."""

        current = _resolve_now(now)
        with self._connection() as conn:
            cursor = conn.execute(_DELETE_EXPIRED_SQL, (_expiry_text(current),))
            return int(cursor.rowcount)


__all__ = [
    "CacheError",
    "CandidateExpired",
    "CandidateNotFound",
    "CandidateStore",
    "new_candidate_id",
]
