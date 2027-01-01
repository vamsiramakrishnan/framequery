"""Exact cosine retrieval and conservative associations over recorded observations."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import struct
from collections import defaultdict
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from .catalog import _box, _frame, _number, _text
from .errors import RequestError


@dataclass(frozen=True)
class Observation:
    """One image region. time_us must use a common clock across sources."""

    frame: int
    time_us: int
    label: str
    bbox: tuple[float, float, float, float]
    embedding: Sequence[float]


_SCHEMA = """
CREATE TABLE IF NOT EXISTS track_sources(
    model TEXT, source_id TEXT, digest TEXT, width INTEGER,
    PRIMARY KEY(model,source_id));
CREATE TABLE IF NOT EXISTS track_rows(
    model TEXT, source_id TEXT, camera TEXT, track_id TEXT,
    frame INTEGER, time_us INTEGER, label TEXT, bbox TEXT, vector BLOB,
    PRIMARY KEY(model,track_id,frame));
CREATE INDEX IF NOT EXISTS track_sources_by_time ON track_rows(model,source_id,time_us);
CREATE INDEX IF NOT EXISTS track_labels_by_time ON track_rows(model,label,time_us);
"""


def _vector(values):
    v = [_number(x, "embedding coordinate") for x in values]
    scale = max(map(abs, v), default=0)
    if not scale:
        raise RequestError("Expected a finite nonzero embedding")
    # Scaling first also handles subnormal coordinates and norms above DBL_MAX.
    v = [x / scale for x in v]
    length = math.hypot(*v)
    return struct.pack(f"<{len(v)}d", *(x / length for x in v))


def _cosine(a, b):
    xs = struct.iter_unpack("<d", a)
    ys = struct.iter_unpack("<d", b)
    score = math.fsum(x * y for (x,), (y,) in zip(xs, ys, strict=True))
    return max(-1.0, min(1.0, score))


def _iou(a, b):
    x = min(a[2], b[2]) - max(a[0], b[0])
    y = min(a[3], b[3]) - max(a[1], b[1])
    intersection = max(0, x) * max(0, y)
    area = sum((v[2] - v[0]) * (v[3] - v[1]) for v in (a, b))
    return intersection / (area - intersection)


def _link(rows, max_gap_us, min_iou):
    """Assign only mutual, unique best matches. Each track has at most one row per frame."""
    active = {}
    previous = -1
    serial = 0
    for _, group in groupby(rows, key=lambda row: row[0]):
        current = list(group)
        t = current[0][1]
        if t <= previous or any(row[1] != t for row in current):
            raise ValueError("Expected one strictly increasing timestamp per frame")
        previous = t
        active = {key: row for key, row in active.items() if t - row[1] <= max_gap_us}
        # Only consider prior tracks of the same label in this source.
        forward, reverse = defaultdict(list), defaultdict(list)
        for i, row in enumerate(current):
            for key, old in active.items():
                if row[2] == old[2] and (score := _iou(row[3], old[3])) >= min_iou:
                    forward[i].append((score, key))
                    reverse[key].append((score, i))

        def unique(pairs):
            pairs.sort(reverse=True)
            if pairs and (len(pairs) == 1 or pairs[0][0] > pairs[1][0]):
                return pairs[0][1]
            return None

        for i, row in enumerate(current):
            key = unique(forward[i])
            if key is None or unique(reverse[key]) != i:
                key = serial
                serial += 1
            active[key] = row
            yield key, row


def _window(start_us, end_us):
    start = _frame(start_us) if start_us is not None else 0
    end = _frame(end_us) if end_us is not None else None
    if end is not None and end <= start:
        raise ValueError("Empty time range")
    return start, end


def _scope(source_ids):
    if source_ids is None:
        return ()
    if isinstance(source_ids, str):
        raise TypeError("source_ids must be a collection of IDs")
    return (json.dumps([_text(s, "source_id") for s in source_ids]),)


def _hit(row):
    data = dict(row)
    data["bbox"] = json.loads(data["bbox"])
    return data


def _check_width(db, model, size, scope=()):
    # Within a scope, hidden sources must not affect the outcome.
    entry = db.execute(
        "SELECT width FROM track_sources WHERE model=? AND width IS NOT NULL"
        + (" AND source_id IN (SELECT value FROM json_each(?))" if scope else "")
        + " LIMIT 1",
        (model, *scope),
    ).fetchone()
    if entry and size is not None and size != entry[0]:
        raise RequestError("Inconsistent embedding dimensions for model")


class TrackIndex:
    """Local per-model SQLite index. IDs must refer to immutable source versions."""

    def __init__(self, path, *, model: str):
        self.model = _text(model, "model")
        self.path = Path(path)
        if str(path) == ":memory:":
            raise ValueError("Use a persistent file")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript(_SCHEMA)

    def _db(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.create_function("cosine", 2, _cosine)
        return closing(db)

    def publish(
        self, source_id, camera, observations, *, max_gap_us=250_000, min_iou=0.5
    ):
        """Publish a complete source atomically. Identical replays are idempotent."""
        _text(source_id, "source_id")
        _text(camera, "camera")
        max_gap_us = _frame(max_gap_us)
        min_iou = _number(min_iou, "min_iou")
        if not 0 < min_iou <= 1:
            raise ValueError("Expected min_iou in (0, 1]")
        rows = sorted(
            (
                _frame(r.frame),
                _frame(r.time_us),
                _text(r.label, "label"),
                _box(r.bbox),
                _vector(r.embedding),
            )
            for r in observations
        )
        size = len(rows[0][-1]) if rows else None
        h = hashlib.sha256(
            json.dumps([self.model, source_id, camera, max_gap_us, min_iou]).encode()
        )
        for frame, time_us, label, bbox, vector in rows:
            if len(vector) != size:
                raise ValueError("Inconsistent embedding dimensions")
            h.update(json.dumps([frame, time_us, label, bbox]).encode())
            h.update(vector)
        digest = h.hexdigest()
        with self._db() as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT digest FROM track_sources WHERE model=? AND source_id=?",
                (self.model, source_id),
            ).fetchone()
            if existing:
                if existing[0] != digest:
                    raise ValueError(
                        "Source revision already published with different data or settings"
                    )
                return
            _check_width(db, self.model, size)
            db.execute(
                "INSERT INTO track_sources VALUES (?,?,?,?)",
                (self.model, source_id, digest, size),
            )
            db.executemany(
                "INSERT INTO track_rows VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    (
                        self.model,
                        source_id,
                        camera,
                        f"{digest}.{key}",
                        frame,
                        t,
                        label,
                        json.dumps(bbox),
                        vector,
                    )
                    for key, (frame, t, label, bbox, vector) in _link(
                        rows, max_gap_us, min_iou
                    )
                ),
            )

    def observations(self, track_id, *, source_ids=None, start_us=None, end_us=None):
        """Read a track in display order, limiting to permitted sources and times."""
        start, end = _window(start_us, end_us)
        scope = _scope(source_ids)
        with self._db() as db:
            return [
                _hit(r)
                for r in db.execute(
                    """
                SELECT track_id,source_id,camera,frame,time_us,label,bbox
                FROM track_rows WHERE model=?1 AND track_id=?2
                AND time_us>=?3 AND (?4 IS NULL OR time_us<?4)
                """
                    + (
                        " AND source_id IN (SELECT value FROM json_each(?5))"
                        if scope
                        else ""
                    )
                    + " ORDER BY frame",
                    (self.model, track_id, start, end, *scope),
                )
            ]

    def search(
        self,
        embedding,
        *,
        k=5,
        label=None,
        source_ids=None,
        start_us=None,
        end_us=None,
        verify=None,
    ):
        """Best observation per track by cosine, applying verify before truncation."""
        v = _vector(embedding)
        if not _frame(k):
            raise ValueError("k must be positive")
        start, end = _window(start_us, end_us)
        hits, seen = [], set()
        scope = _scope(source_ids)
        with self._db() as db:
            _check_width(db, self.model, len(v), scope)
            rows = db.execute(
                """
                SELECT track_id, source_id, camera, frame, time_us, label, bbox, cosine(vector,?1) AS score
                FROM track_rows WHERE model=?2 AND time_us>=?3 AND (?4 IS NULL OR time_us<?4)
                AND (?5 IS NULL OR label=?5)
                """
                + (
                    " AND source_id IN (SELECT value FROM json_each(?6))"
                    if scope
                    else ""
                )
                + " ORDER BY score DESC, source_id, frame, track_id",
                (v, self.model, start, end, label, *scope),
            )
            for row in rows:
                if row["track_id"] in seen:
                    continue
                if verify is not None and not verify(_hit(row)):
                    continue
                hits.append(_hit(row))
                seen.add(row["track_id"])
                if len(hits) == k:
                    break
        return hits

    def links(
        self,
        track_id,
        *,
        max_gap_us,
        min_score,
        margin=0.05,
        source_ids=None,
        start_us=None,
        end_us=None,
    ):
        """Cross-camera candidate pairs. Never merge identities across sources."""
        start, end = _window(start_us, end_us)
        gap = _frame(max_gap_us)
        threshold = _number(min_score, "min_score")
        margin = _number(margin, "margin")
        if not -1 <= threshold <= 1 or not 0 <= margin <= 2:
            raise RequestError("Invalid cosine threshold or ambiguity margin")
        best = defaultdict(dict)
        scope = _scope(source_ids)
        with self._db() as db:
            rows = db.execute(
                """
                SELECT b.track_id,b.source_id,b.camera,b.frame,b.time_us,b.label,b.bbox,
                       a.frame AS anchor_frame,a.time_us AS anchor_time_us,
                       cosine(a.vector,b.vector) AS score
                FROM track_rows AS a JOIN track_rows AS b
                  ON a.model=b.model AND a.label=b.label AND a.camera!=b.camera
                  AND b.time_us BETWEEN a.time_us-?1 AND a.time_us+?1
                WHERE a.model=?2 AND a.track_id=?3
                AND a.time_us>=?4 AND b.time_us>=?4
                AND (?5 IS NULL OR (a.time_us<?5 AND b.time_us<?5))
                """
                + (
                    """ AND a.source_id IN (SELECT value FROM json_each(?6))
                        AND b.source_id IN (SELECT value FROM json_each(?6))"""
                    if scope
                    else ""
                )
                + " ORDER BY score DESC, b.track_id,a.frame,b.frame",
                (gap, self.model, track_id, start, end, *scope),
            )
            for row in rows:
                best[row["camera"]].setdefault(row["track_id"], row)
        result = []
        for camera in sorted(best):
            rows = list(best[camera].values())
            top = rows[0]["score"]
            ambiguous = len(rows) > 1 and top - rows[1]["score"] <= margin
            for row in rows:
                if row["score"] < threshold or top - row["score"] > margin:
                    break
                result.append(
                    {**_hit(row), "status": "ambiguous" if ambiguous else "candidate"}
                )
        return result
