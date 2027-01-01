"""Append-only segment catalog. One transactional manifest, immutable Parquet shards."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterable
from concurrent.futures import Executor
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from heapq import merge
from itertools import groupby, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import local
from uuid import uuid4

from .catalog import _text
from .errors import RequestError

_DAY = 86_400_000_000
_LOCAL = local()
_SCHEMA = """
    CREATE TABLE IF NOT EXISTS sources (source_id TEXT PRIMARY KEY) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS shards (
        site TEXT, lo INTEGER, hi INTEGER, path TEXT PRIMARY KEY, bytes INTEGER
    ) WITHOUT ROWID;
    CREATE INDEX IF NOT EXISTS by_time ON shards(site, hi, lo);
"""


def _interval(start, end):
    if (
        type(start) is not int
        or type(end) is not int
        or not -(2**63) <= start < end < 2**63
    ):
        raise RequestError(
            "Expected a nonempty half-open interval in integer microseconds"
        )


@dataclass(frozen=True, slots=True)
class Segment:
    """One immutable source version. The first frame maps to start_us on the global clock."""

    source_id: str
    uri: str
    generation: str
    site: str
    camera: str
    start_us: int
    end_us: int
    size_bytes: int = 0

    def __post_init__(self):
        for field in ("source_id", "uri", "generation", "site", "camera"):
            _text(getattr(self, field), field)
        _interval(self.start_us, self.end_us)
        if type(self.size_bytes) is not int or not 0 <= self.size_bytes < 2**63:
            raise ValueError("size_bytes must be a nonnegative signed 64-bit integer")


def _partition(row):
    return row.site, row.start_us // _DAY


def _write(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table(
        {name: [getattr(r, name) for r in rows] for name in Segment.__slots__}
    )
    with path.open("xb") as f:
        pq.write_table(table, f, compression="zstd", row_group_size=8192)
        f.flush()
        os.fsync(f.fileno())
        return f.tell()


class Corpus:
    """One catalog for trusted publishers on a shared local filesystem.

    The manifest selects only overlapping shards. Parquet row groups are
    sorted by camera then time for a second level of pruning. Media bytes
    are never read by the catalog. Verify the generation when fetching.
    """

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._manifest = self.root / "corpus-v1.sqlite"
        with closing(sqlite3.connect(self._manifest, timeout=60)) as db:
            db.executescript(_SCHEMA)

    def publish(self, segments: Iterable[Segment]) -> int:
        """Publish all supplied rows atomically. Source IDs must be globally unique."""
        source = iter(segments)
        count = 0
        folder = uuid4().hex
        with (
            TemporaryDirectory(dir=self.root) as staging,
            closing(sqlite3.connect(self._manifest, timeout=60)) as db,
            db,
        ):
            db.execute("BEGIN IMMEDIATE")
            while batch := list(islice(source, 65_536)):
                if not all(isinstance(r, Segment) for r in batch):
                    raise TypeError("publish expects Segment rows")
                try:
                    db.executemany(
                        "INSERT INTO sources VALUES (?)",
                        ((r.source_id,) for r in batch),
                    )
                except sqlite3.IntegrityError as exc:
                    raise ValueError("Duplicate source_id") from exc
                batch.sort(key=lambda r: (*_partition(r), r.camera, r.start_us))
                for (site, day), group in groupby(batch, _partition):
                    rows = list(group)
                    name = f"{day}-{count}.parquet"
                    size = _write(Path(staging) / name, rows)
                    db.execute(
                        "INSERT INTO shards VALUES (?, ?, ?, ?, ?)",
                        (
                            site,
                            min(r.start_us for r in rows),
                            max(r.end_us for r in rows),
                            f"{folder}/{name}",
                            size,
                        ),
                    )
                    count += len(rows)
            if count:
                # Readers use only committed paths. A crash before commit can
                # leave an unreferenced folder, never a partially visible batch.
                os.rename(staging, self.root / folder)
                if os.name == "posix":
                    for path in (self.root / folder, self.root):
                        fd = os.open(path, os.O_RDONLY)
                        try:
                            os.fsync(fd)
                        finally:
                            os.close(fd)
        return count

    def shards(self, site: str, start_us: int, end_us: int) -> list[Path]:
        """Return candidate immutable files for local or distributed scanning."""
        _text(site, "site")
        _interval(start_us, end_us)
        with closing(sqlite3.connect(self._manifest, timeout=60)) as db:
            files = db.execute(
                "SELECT path, bytes FROM shards WHERE site=? AND hi>? AND lo<? ORDER BY path",
                (site, start_us, end_us),
            ).fetchall()
        paths = []
        for name, size in files:
            path = self.root / name
            if path.stat().st_size != size:
                raise ValueError("Corpus shard size mismatch")
            paths.append(path)
        return paths

    def find(
        self,
        site: str,
        start_us: int,
        end_us: int,
        cameras: list[str] | None = None,
        *,
        executor: Executor | None = None,
        max_results: int | None = None,
    ) -> list[Segment]:
        """Find exact overlaps with [start_us, end_us), including straddling clips.

        Optional executor workers must see the same absolute Parquet paths.
        A result count above max_results raises instead of returning a prefix.
        """
        if max_results is not None and (
            type(max_results) is not int or not 0 < max_results < 2**63 - 1
        ):
            raise ValueError("Expected a positive max_results")
        paths = self.shards(site, start_us, end_us)
        if isinstance(cameras, (str, bytes)):
            raise TypeError("Expected a collection of camera names")
        names = None if cameras is None else [_text(c, "camera") for c in cameras]
        if not paths or names == []:
            return []
        scan = partial(_scan, site, start_us, end_us, names, max_results)
        if executor is None:
            return scan(paths)
        pieces = []
        count = 0
        for rows in executor.map(scan, ([p] for p in paths)):
            count += len(rows)
            if max_results is not None and count > max_results:
                raise RequestError(
                    "Too many recordings. Narrow the investigation interval"
                )
            if rows:
                pieces.append(rows)
        return list(merge(*pieces, key=lambda r: (r.start_us, r.camera, r.source_id)))


def _connection():
    import duckdb

    if not hasattr(_LOCAL, "db"):
        _LOCAL.db = duckdb.connect(config={"threads": 1})
    return _LOCAL.db


def _scan(site, start_us, end_us, names, max_results, paths):
    """Only an immutable file list and filters cross the worker boundary."""
    sql = """SELECT source_id, uri, generation, site, camera, start_us, end_us, size_bytes
             FROM read_parquet(?, hive_partitioning=false)
             WHERE site=? AND start_us<? AND end_us>?"""
    args = [[str(p) for p in paths], site, end_us, start_us]
    if names:
        sql += " AND camera IN (" + ",".join("?" for _ in names) + ")"
        args.extend(names)
    sql += " ORDER BY start_us, camera, source_id"
    if max_results is not None:
        sql += " LIMIT ?"
        args.append(max_results + 1)
    rows = _connection().execute(sql, args).fetchall()
    if max_results is not None and len(rows) > max_results:
        raise RequestError("Too many recordings. Narrow the investigation interval")
    return [Segment(*r) for r in rows]


def _events(path, sources, start_us, end_us, kind, limit):
    """Join trusted event facts to permitted immutable segments before applying the cap."""
    if not sources:
        return []
    rows = (
        _connection()
        .execute(
            """
        WITH permitted AS (
            SELECT unnest(?::VARCHAR[]) AS source_id, unnest(?::VARCHAR[]) AS generation,
                   unnest(?::BIGINT[]) AS lo, unnest(?::BIGINT[]) AS hi
        )
        SELECT p.source_id, p.generation, e.time_us, e.kind
        FROM read_parquet(?, hive_partitioning=false) e
        JOIN permitted p ON e.source_id::VARCHAR=p.source_id
                        AND e.generation::VARCHAR=p.generation
        WHERE e.time_us>=? AND e.time_us<? AND e.time_us>=p.lo AND e.time_us<p.hi
          AND e.kind=?
        ORDER BY e.time_us, p.source_id LIMIT ?
        """,
            [
                [s.source_id for s in sources],
                [s.generation for s in sources],
                [s.start_us for s in sources],
                [s.end_us for s in sources],
                str(path),
                start_us,
                end_us,
                _text(kind, "kind"),
                limit + 1,
            ],
        )
        .fetchall()
    )
    if len(rows) > limit:
        raise RequestError(f"More than {limit} events. Narrow the event interval")
    if any(type(t) is not int or tag != kind for _, _, t, tag in rows):
        raise ValueError("Expected integer event times and string kinds")
    return [
        {"source_id": key, "generation": gen, "time_us": t, "kind": tag}
        for key, gen, t, tag in rows
    ]
