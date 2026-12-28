"""Persistence, admission, integrity, eviction, and concurrency of reusable evidence."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest
from framequery.evidence_cache import EvidenceCache


def test_observations_survive_restart_and_get_does_not_promote(tmp_path):
    path = tmp_path / "cache" / "evidence.sqlite"
    first = EvidenceCache(path)
    first.put("a", b"rgb")
    assert first.stats["ghosts"] == 1
    assert first.stats["retained_bytes"] == 0
    assert first.get("a") is None and first.get("a") is None
    first.close()
    second = EvidenceCache(path)
    second.put("a", b"rgb")
    assert second.stats["admissions"] == 1
    assert second.stats["ghosts"] == 0
    assert second.stats["retained_bytes"] == 3
    second.close()
    third = EvidenceCache(path)
    assert third.get("a") == b"rgb"
    assert third.stats["hits"] == 1 and third.stats["admissions"] == 0
    third.close()
    third.close()


def test_replacement_eviction_and_shrink(tmp_path):
    path = tmp_path / "frames"
    cache = EvidenceCache(path, max_bytes=6, promote_after=1)
    cache.put("a", b"one")
    cache.put("b", b"two")
    assert cache.get("a") == b"one"
    cache.put("c", b"red")
    assert cache.get("b") is None
    assert cache.get("a") == b"one"
    cache.put("a", b"four")
    assert cache.get("c") is None
    assert cache.stats["admissions"] == 3
    assert cache.stats["evictions"] == 2
    assert cache.stats["retained_bytes"] == 4
    cache.put("b", b"toolarge")
    assert cache.get("b") is None
    assert cache.get("a") == b"four"
    cache.close()
    smaller = EvidenceCache(path, max_bytes=2)
    assert smaller.stats["retained_bytes"] == 0
    assert smaller.get("a") is None
    smaller.close()


def test_ghost_and_empty_payload_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(EvidenceCache, "_GHOST_LIMIT", 3)
    monkeypatch.setattr(EvidenceCache, "_ENTRY_LIMIT", 2)
    cache = EvidenceCache(tmp_path / "db")
    for k in "abcde":
        cache.put(k, b"hello")
    assert cache.stats["ghosts"] == 3
    cache.put("a", b"x")
    assert cache.get("a") is None
    for k in "xyz":
        cache.put(k, b"")
        cache.put(k, b"")
        assert cache.get(k) == b""
    assert cache.stats["entries"] == 2
    assert cache.get("x") is None
    assert cache.stats["retained_bytes"] == 0
    cache.close()


def test_damage_fails_closed_and_allows_recovery(tmp_path):
    path = tmp_path / "db"
    cache = EvidenceCache(path, promote_after=1)
    cache.put("a", b"abc")
    db = sqlite3.connect(path)
    with db:
        db.execute("UPDATE evidence SET payload=?", (b"other",))
    assert cache.get("a") is None
    assert cache.stats["entries"] == cache.stats["retained_bytes"] == 0
    cache.put("a", b"abc")
    assert cache.get("a") == b"abc"
    db.close()
    cache.close()


def test_failed_publication_rolls_back(tmp_path):
    path = tmp_path / "db"
    cache = EvidenceCache(path, promote_after=1)
    cache.put("a", b"before")
    db = sqlite3.connect(path)
    db.execute("""CREATE TRIGGER reject BEFORE INSERT ON evidence
        BEGIN SELECT RAISE(ABORT, 'rejected'); END""")
    db.close()
    with pytest.raises(sqlite3.IntegrityError):
        cache.put("a", b"after")
    assert cache.stats["admissions"] == 1
    assert cache.get("a") == b"before"
    cache.close()


def test_concurrent_observations_are_atomic_across_handles(tmp_path):
    handles = [
        EvidenceCache(tmp_path / "db", max_bytes=4, promote_after=8) for _ in range(3)
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: handles[i % 3].put("a", b"data"), range(8)))
        assert all(h.get("a") == b"data" for h in handles)
        assert sum(h.stats["admissions"] for h in handles) == 1
        list(pool.map(lambda i: handles[i % 3].put(str(i % 2), b"test"), range(16)))
    assert sum(h.stats["evictions"] for h in handles) == 2
    for h in handles:
        assert h.stats["retained_bytes"] == 4
        h.close()


def test_disabled_and_invalid_args(tmp_path):
    path = tmp_path / "db"
    for kw in (
        {"max_bytes": -1},
        {"max_bytes": False},
        {"promote_after": 0},
        {"promote_after": True},
    ):
        with pytest.raises(ValueError):
            EvidenceCache(path, **kw)
    cache = EvidenceCache(path, max_bytes=0, promote_after=1)
    cache.put("zero", b"")
    assert cache.get("zero") is None
    assert cache.stats["admissions"] == 0
    with pytest.raises(TypeError):
        cache.get(1)
    with pytest.raises(TypeError):
        cache.put("a", bytearray())
    cache.close()


def test_batch_duplicates_order_lru_and_commit_count(tmp_path):
    cache = EvidenceCache(tmp_path / "db", max_bytes=4)
    traces = []
    cache._db.set_trace_callback(traces.append)
    cache.put_many([("a", b"01"), ("b", b"23"), ("a", b"45"), ("b", b"67")])
    assert cache.get_many(["a", "missing", "b", "a"]) == [b"45", None, b"67", b"45"]
    assert traces.count("BEGIN IMMEDIATE") == traces.count("COMMIT") == 2
    assert cache.stats["hits"] == 3 and cache.stats["misses"] == 1
    assert cache.stats["admissions"] == 2
    cache.put_many([("c", b"89"), ("c", b"89")])
    assert cache.get_many(["a", "b", "c"]) == [b"45", None, b"89"]
    assert cache.stats["retained_bytes"] == 4
    assert cache.get_many([]) == []
    cache.put_many([])
    cache.close()


def test_batch_failure_is_atomic_including_metrics(tmp_path):
    path = tmp_path / "db"
    cache = EvidenceCache(path, promote_after=1)
    cache.put("a", b"original")
    original = cache.stats
    db = sqlite3.connect(path)
    db.execute("""CREATE TRIGGER reject BEFORE INSERT ON evidence
        WHEN NEW.payload=X'ff' BEGIN SELECT RAISE(ABORT, 'reject'); END""")
    db.close()
    with pytest.raises(sqlite3.IntegrityError):
        cache.put_many([("a", b"replacement"), ("b", b"new"), ("c", b"\xff")])
    with pytest.raises(TypeError):
        cache.put_many([("a", b"replacement"), ("b", None)])
    assert cache.stats == original
    assert cache.get_many(["a", "b", "c"]) == [b"original", None, None]
    cache.close()


def test_batch_evicts_oldest_prefix_and_detects_corruption(tmp_path):
    path = tmp_path / "db"
    cache = EvidenceCache(path, max_bytes=40, promote_after=1)
    cache.put_many([(str(i), b".") for i in range(1024)])
    assert cache.stats["evictions"] == 984
    samples = cache.get_many([str(i) for i in range(1024)])
    assert samples == [None] * 984 + [b"."] * 40
    cache.put_many([("a", b"x" * 39), ("b", b"")])
    assert cache.stats["entries"] == 3
    db = sqlite3.connect(path)
    with db:
        db.execute("UPDATE evidence SET payload=? WHERE length(payload)=39", (b"bad",))
    db.close()
    assert cache.get_many(["a", "b", "a", "1023"]) == [None, b"", None, b"."]
    assert cache.stats["retained_bytes"] == 1
    cache.close()
