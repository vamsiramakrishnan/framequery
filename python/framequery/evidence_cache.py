"""Local, transactional admission and LRU eviction for immutable evidence bytes."""

import hashlib
import sqlite3
from pathlib import Path
from threading import Lock


def _key(key: str) -> bytes:
    if not isinstance(key, str):
        raise TypeError("Expected a string cache key")
    return hashlib.sha256(key.encode()).digest()


def _digest(key: bytes, payload: bytes) -> bytes:
    h = hashlib.sha256(key)
    h.update(payload)
    return h.digest()


class EvidenceCache:
    """Share an SQLite file across workers using the same cache policy.

    A put counts one observation. Until admission only a key hash, count and
    recency are retained. The byte limit covers payloads, excluding SQLite
    overhead and free pages. The entry limits bound metadata independently.
    Use a trusted directory and keys binding source, pipeline and access scope.
    Open one handle per process. Activity counters are local to each handle.
    """

    _GHOST_LIMIT = 4096
    _ENTRY_LIMIT = 65536
    _NEXT = "SELECT coalesce(max(touched),0)+1 FROM slots"

    def __init__(self, path, *, max_bytes=256 << 20, promote_after=2):
        if type(max_bytes) is not int or not 0 <= max_bytes < 2**63:
            raise ValueError("max_bytes must be a nonnegative 64-bit integer")
        if type(promote_after) is not int or not 1 <= promote_after < 2**63:
            raise ValueError("promote_after must be a positive 64-bit integer")
        self._limit, self._threshold = max_bytes, promote_after
        self._lock = Lock()
        self._hits = self._misses = self._evictions = self._admissions = 0
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        try:
            self._db.execute("PRAGMA foreign_keys=ON")
            with self._db as db:
                db.execute("BEGIN IMMEDIATE")
                # Keep metadata narrow. An LRU hit must not rewrite the RGB payload.
                db.execute("""
                    CREATE TABLE IF NOT EXISTS slots(
                        key BLOB PRIMARY KEY, visits INTEGER NOT NULL,
                        touched INTEGER NOT NULL, size INTEGER
                    ) WITHOUT ROWID""")
                db.execute("""
                    CREATE TABLE IF NOT EXISTS evidence(
                        key BLOB PRIMARY KEY REFERENCES slots ON DELETE CASCADE,
                        digest BLOB NOT NULL, payload BLOB NOT NULL
                    ) WITHOUT ROWID""")
                db.execute("CREATE INDEX IF NOT EXISTS evidence_lru ON slots(touched)")
                self._evictions = self._trim()
        except BaseException:
            self._db.close()
            raise

    def _sizes(self):
        return self._db.execute("""
            SELECT coalesce(sum(size),0), count(size), count(*)-count(size)
            FROM slots""").fetchone()

    def _trim(self):
        size, entries, ghosts = self._sizes()
        if ghosts > self._GHOST_LIMIT:
            self._db.execute(
                """DELETE FROM slots WHERE key IN (
                SELECT key FROM slots WHERE size IS NULL ORDER BY touched LIMIT ?
            )""",
                (ghosts - self._GHOST_LIMIT,),
            )
        limit = self._ENTRY_LIMIT if self._limit else 0
        if size <= self._limit and entries <= limit:
            return 0
        # Walk the LRU index once, even if one batch displaces many small rows.
        victims = []
        oldest = self._db.execute(
            "SELECT key,size FROM slots WHERE size IS NOT NULL ORDER BY touched"
        )
        for key, n in oldest:
            victims.append((key,))
            size -= n
            if size <= self._limit and entries - len(victims) <= limit:
                break
        oldest.close()
        self._db.executemany("DELETE FROM slots WHERE key=?", victims)
        return len(victims)

    def get(self, key: str) -> bytes | None:
        return self.get_many([key])[0]

    def get_many(self, keys: list[str]) -> list[bytes | None]:
        """Check each distinct payload once and preserve request order and repeats."""
        ids = [_key(key) for key in keys]
        if not ids:
            return []
        last = {key: i for i, key in enumerate(ids)}
        found = {}
        with self._lock:
            with self._db as db:
                db.execute("BEGIN IMMEDIATE")
                start = db.execute(self._NEXT).fetchone()[0]
                for identity in last:
                    row = db.execute(
                        "SELECT payload,digest FROM evidence WHERE key=?", (identity,)
                    ).fetchone()
                    if row is None:
                        continue
                    value, digest = row
                    if isinstance(value, bytes) and _digest(identity, value) == digest:
                        found[identity] = value
                    else:
                        db.execute("DELETE FROM slots WHERE key=?", (identity,))
                db.executemany(
                    "UPDATE slots SET touched=? WHERE key=?",
                    ((start + last[key], key) for key in found),
                )
            rows = [found.get(key) for key in ids]
            misses = rows.count(None)
            self._misses += misses
            self._hits += len(ids) - misses
            return rows

    def put(self, key: str, payload: bytes) -> None:
        self.put_many([(key, payload)])

    def put_many(self, items: list[tuple[str, bytes]]) -> None:
        """Observe in order and enforce the LRU and ghost limits at batch commit."""
        pairs = [(_key(key), value) for key, value in items]
        if not pairs:
            return
        if any(not isinstance(payload, bytes) for _, payload in pairs):
            raise TypeError("Expected immutable bytes")
        admitted = 0
        with self._lock:
            with self._db as db:
                db.execute("BEGIN IMMEDIATE")
                start = db.execute(self._NEXT).fetchone()[0]
                for touched, (identity, payload) in enumerate(pairs, start):
                    if not self._limit or len(payload) > self._limit:
                        db.execute("DELETE FROM slots WHERE key=?", (identity,))
                        continue
                    row = db.execute(
                        "SELECT visits,size IS NOT NULL FROM slots WHERE key=?",
                        (identity,),
                    ).fetchone()
                    visits, resident = row or (0, False)
                    visits = min(visits + 1, self._threshold)
                    admit = resident or visits >= self._threshold
                    db.execute(
                        "INSERT OR REPLACE INTO slots VALUES (?,?,?,?)",
                        (identity, visits, touched, len(payload) if admit else None),
                    )
                    if admit:
                        db.execute(
                            "INSERT INTO evidence VALUES (?,?,?)",
                            (identity, _digest(identity, payload), payload),
                        )
                        admitted += int(not resident)
                evicted = self._trim()
            self._evictions += evicted
            self._admissions += admitted

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            size, entries, ghosts = self._sizes()
            return {
                "retained_bytes": size,
                "entries": entries,
                "ghosts": ghosts,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "admissions": self._admissions,
            }

    def close(self) -> None:
        with self._lock:
            self._db.close()
