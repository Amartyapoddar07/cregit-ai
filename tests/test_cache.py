import re
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from cregit_ai.cache import (
    CacheError,
    CandidateExpired,
    CandidateNotFound,
    CandidateStore,
    new_candidate_id,
)
from cregit_ai.models import (
    ActivityEvidence,
    Candidate,
    CandidateRecord,
    Constraints,
    LicenseEvidence,
)

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


def make_record(
    candidate_id: str = "c_abc123",
    *,
    expires_at: datetime = NOW + timedelta(hours=1),
    description: str = "A focused library",
) -> CandidateRecord:
    candidate = Candidate(
        candidate_id=candidate_id,
        repo="example/project",
        description=description,
        stars=42,
        license=LicenseEvidence(spdx="MIT", source="github"),
        activity=ActivityEvidence(last_push="2026-12-15", archived=False),
        warnings=[],
    )
    return CandidateRecord(
        candidate_id=candidate_id,
        repo_id=7,
        repo="example/project",
        commit_sha="a" * 40,
        ecosystem="python",
        constraints=Constraints(license_allow=["MIT"]),
        candidate=candidate,
        expires_at=expires_at,
    )


def test_record_roundtrip_and_expiry(tmp_path):
    store = CandidateStore(tmp_path / "state.db")
    record = make_record("c_abc123", expires_at=NOW + timedelta(hours=1))
    store.put(record)
    assert store.get("c_abc123", now=NOW) == record
    with pytest.raises(CandidateExpired):
        store.get("c_abc123", now=NOW + timedelta(hours=2))
    with pytest.raises(CandidateNotFound):
        store.get("c_missing", now=NOW)


def test_ids_are_opaque_and_unique():
    ids = {new_candidate_id() for _ in range(100)}
    assert len(ids) == 100
    assert all(i.startswith("c_") for i in ids)
    assert all(re.fullmatch(r"c_[A-Za-z0-9_-]+", i) for i in ids)
    assert all(len(i) >= 20 for i in ids)


def test_store_creates_parent_directories_and_is_shared_across_instances(tmp_path):
    db_path = tmp_path / "nested" / "cache" / "state.db"
    assert not db_path.parent.exists()
    first = CandidateStore(db_path)
    record = make_record("c_shared")
    first.put(record)
    assert db_path.exists()

    second = CandidateStore(db_path)
    assert second.get("c_shared", now=NOW) == record


def test_put_replaces_existing_record_by_candidate_id(tmp_path):
    db_path = tmp_path / "state.db"
    store = CandidateStore(db_path)
    store.put(make_record("c_same", description="first"))
    replacement = make_record("c_same", description="second", expires_at=NOW + timedelta(hours=5))
    store.put(replacement)

    assert store.get("c_same", now=NOW) == replacement
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 1


def test_get_without_now_uses_current_utc_time(tmp_path):
    store = CandidateStore(tmp_path / "state.db")
    store.put(make_record("c_future", expires_at=datetime.now(timezone.utc) + timedelta(hours=1)))
    store.put(make_record("c_past", expires_at=datetime.now(timezone.utc) - timedelta(hours=1)))

    assert store.get("c_future").candidate_id == "c_future"
    with pytest.raises(CandidateExpired):
        store.get("c_past")


def test_expiry_boundary_is_inclusive_and_offsets_are_normalized(tmp_path):
    store = CandidateStore(tmp_path / "state.db")
    plus_two = timezone(timedelta(hours=2))
    record = make_record("c_offset", expires_at=datetime(2026, 12, 16, 14, 0, tzinfo=plus_two))
    store.put(record)

    loaded = store.get("c_offset", now=NOW - timedelta(seconds=1))
    assert loaded.expires_at == NOW
    assert loaded.expires_at.tzinfo is timezone.utc
    with pytest.raises(CandidateExpired):
        store.get("c_offset", now=NOW)
    with pytest.raises(CandidateExpired):
        store.get("c_offset", now=NOW + timedelta(seconds=1))


def test_naive_datetimes_are_treated_as_utc(tmp_path):
    store = CandidateStore(tmp_path / "state.db")
    naive_expiry = (NOW + timedelta(hours=1)).replace(tzinfo=None)
    store.put(make_record("c_naive_record", expires_at=naive_expiry))

    loaded = store.get("c_naive_record", now=NOW.replace(tzinfo=None))
    assert loaded.expires_at == NOW + timedelta(hours=1)
    assert loaded.expires_at.tzinfo is timezone.utc
    with pytest.raises(CandidateExpired):
        store.get("c_naive_record", now=(NOW + timedelta(hours=1)).replace(tzinfo=None))
    assert store.prune_expired(now=(NOW + timedelta(hours=1)).replace(tzinfo=None)) == 1


def test_prune_expired_deletes_only_expired_records(tmp_path):
    store = CandidateStore(tmp_path / "state.db")
    store.put(make_record("c_live", expires_at=NOW + timedelta(hours=1)))
    store.put(make_record("c_boundary", expires_at=NOW))
    store.put(make_record("c_old", expires_at=NOW - timedelta(days=1)))

    with pytest.raises(CandidateExpired):
        store.get("c_old", now=NOW)

    assert store.prune_expired(now=NOW) == 2
    assert store.get("c_live", now=NOW).candidate_id == "c_live"
    with pytest.raises(CandidateNotFound):
        store.get("c_old", now=NOW)
    with pytest.raises(CandidateNotFound):
        store.get("c_boundary", now=NOW)
    assert store.prune_expired(now=NOW) == 0


def test_domain_errors_share_base_class():
    assert issubclass(CandidateNotFound, CacheError)
    assert issubclass(CandidateExpired, CacheError)
    assert issubclass(CacheError, Exception)


def test_sqlite_errors_are_wrapped_without_leaking_details(tmp_path):
    db_path = tmp_path / "state.db"
    db_path.write_bytes(b"this is not a sqlite database")
    store = CandidateStore(db_path)

    with pytest.raises(CacheError) as excinfo:
        store.put(make_record("c_broken"))
    message = str(excinfo.value).lower()
    assert "not a database" not in message
    assert "sqlite" not in message


def test_store_uses_wal_mode_and_readers_are_not_blocked(tmp_path):
    db_path = tmp_path / "state.db"
    store = CandidateStore(db_path)
    store.put(make_record("c_wal"))

    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"

    # WAL readers proceed while another connection holds a write transaction.
    with sqlite3.connect(db_path) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        assert CandidateStore(db_path).get("c_wal", now=NOW).candidate_id == "c_wal"
        blocker.rollback()
