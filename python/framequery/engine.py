"""Physical execution and cache choice for local, frame-local detector queries."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

from ._native import resolve
from .catalog import _box, _confidence, _text
from .execution import decode_batch, open_decoder
from .index import IndexCache, file_token

FIELDS = ("frame", "timestamp", "label", "bbox", "confidence")


@dataclass(frozen=True)
class Plan:
    strategy: str
    frames: int | None
    eligible: int | None
    index: str
    batches: int


class Session:
    """A local cache namespace and a frame-local model. Identity is required only for result caching."""

    def __init__(
        self,
        cache,
        *,
        detector: Callable | None = None,
        identity: dict | None = None,
        device="cpu",
        batch_size=12,
        tile=(20, 18),
        capacity=2,
    ):
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("Positive integer batch_size required")
        self.cache = Path(cache)
        self.indexes = IndexCache(cache, tile, capacity)
        self.device = device
        self.batch_size = batch_size
        self.detector = detector
        self._identity = identity

    def scan(self, path):
        return Query(self, Path(path).resolve(strict=True))

    def optimize(self, path, **options):
        """Open a windowed investigation with an independent per-video cache."""
        from .optimizer import Optimizer

        if str(self.device) != "cpu":
            raise ValueError("Window optimization requires a CPU session")
        return Optimizer(path, batch_size=self.batch_size, **options)

    def _key(self, path):
        from .catalog import pipeline_fingerprint

        if not self._identity:
            raise ValueError(
                "Explicit model, version and pipeline metadata required for snapshots"
            )
        identity = pipeline_fingerprint(**self._identity)
        runtime = pipeline_fingerprint(
            model="framequery",
            version="1",
            pipeline={
                "identity": identity,
                "batch_size": self.batch_size,
                "device": str(self.device),
            },
        )
        return {
            "source_sha256": self.indexes.digest(path).hex(),
            "pipeline_sha256": runtime,
        }

    def snapshot(self, path, *, build=False):
        """Open an immutable full-video snapshot. With build=True, generate it on a miss."""
        from .catalog import Catalog

        path = Path(path).resolve(strict=True)
        token = file_token(path)
        catalog = Catalog(self.cache / "detections")
        key = self._key(path)
        try:
            result = catalog.open(**key)
        except FileNotFoundError:
            if not build:
                raise
            rows = self.scan(path).collect(use_catalog=False)
            if file_token(path) != token:
                raise RuntimeError("Video changed during materialization")
            result = catalog.write(rows, **key)
        if file_token(path) != token:
            result.close()
            raise RuntimeError("Video changed during snapshot lookup")
        return result


@dataclass(frozen=True)
class Query:
    session: Session
    path: Path
    time: tuple | None = None
    rect: tuple | None = None
    change: tuple | None = None
    label: str | None = None
    confidence: float = 0.0
    fields: tuple = FIELDS

    def between(self, start, end):
        if not (math.isfinite(start) and math.isfinite(end) and start < end):
            raise ValueError("Invalid interval")
        return replace(self, time=(float(start), float(end)))

    def region(self, x0, y0, x1, y1):
        rect = (x0, y0, x1, y1)
        if not all(type(k) is int for k in rect) or not (0 <= x0 < x1 and 0 <= y0 < y1):
            raise ValueError("Expected nonempty integer rectangle")
        return replace(self, rect=rect)

    def changed(self, mean):
        v = Fraction(str(mean))
        if v < 0 or v > 255 or v.denominator > 1_000_000:
            raise ValueError("Use [0,255] with at most six decimals")
        return replace(self, change=(v.numerator, v.denominator))

    def detect(self, label=None, *, confidence=0.0):
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise ValueError("Invalid label")
        confidence = _confidence(confidence)
        return replace(self, label=label, confidence=confidence)

    def select(self, *fields):
        if not fields or not set(fields) <= set(FIELDS):
            raise ValueError("Unknown field")
        return replace(self, fields=tuple(fields))

    def _snapshot(self, enabled):
        if enabled and self.session._identity is not None:
            try:
                return self.session.snapshot(self.path)
            except FileNotFoundError:
                pass
        return None

    def _ids(self):
        index, status = self.session.indexes.open(self.path)
        ids = index.select(time=self.time, region=self.rect, change=self.change)
        return index, ids, status

    def frame_indices(self):
        """Frames surviving pre-inference conditions. Class and box filters run after detection."""
        return self._ids()[1]

    def _plan(self, use_catalog):
        snapshot = self._snapshot(use_catalog)
        idx = None
        status = "unused"
        mode, ids = resolve(
            snapshot is not None, None, self.time, self.rect, self.change
        )
        if mode == "need_index":
            idx, status = self.session.indexes.open(self.path)
            mode, ids = resolve(
                snapshot is not None, idx, self.time, self.rect, self.change
            )
        return mode, snapshot, idx, ids, status

    def explain(self, *, use_catalog=True):
        """Resolve the physical plan. This may build a missing change index."""
        strategy, snap, idx, ids, status = self._plan(use_catalog)
        if snap is not None:
            snap.close()
        if idx is None and strategy == "snapshot":
            return Plan(strategy, None, None, status, 0)
        n = (
            len(idx)
            if idx is not None
            else len(open_decoder(self.path, device=self.session.device))
        )
        count = len(ids) if ids is not None else n
        return Plan(
            strategy,
            n,
            count,
            status,
            0 if snap is not None else math.ceil(count / self.session.batch_size),
        )

    def _stream(self, idx, ids):
        s = self.session
        if ids is not None and not ids:
            return
        decoder = open_decoder(self.path, device=s.device)
        if idx is not None and len(decoder) != len(idx):
            raise RuntimeError("Frame count changed")
        if ids is None:
            ids = range(len(decoder))
        timestamps = idx.timestamps if idx is not None else None
        for start in range(0, len(ids), s.batch_size):
            group = list(ids[start : start + s.batch_size])
            fb = decode_batch(decoder, group, device=s.device)
            if timestamps is not None and any(
                abs(timestamps[i] - t) > 1e-7
                for i, t in zip(group, fb.pts_seconds.tolist(), strict=True)
            ):
                raise RuntimeError("Inconsistent presentation timestamps")
            yield group, fb

    def batches(self):
        """Yield bounded (frame numbers, TorchCodec FrameBatch) pairs, before model filters."""
        token = file_token(self.path)
        idx, ids, _ = (
            self._ids()
            if self.change is not None or self.time is not None
            else (None, None, None)
        )
        yield from self._stream(idx, ids)
        if file_token(self.path) != token:
            raise RuntimeError("Video changed during read")

    def _matches(self, item):
        if self.label is not None and item["label"] != self.label:
            return False
        if item["confidence"] < self.confidence:
            return False
        if self.rect is None:
            return True
        x, y, r, b = self.rect
        x0, y0, x1, y1 = item["bbox"]
        return 2 * x <= x0 + x1 < 2 * r and 2 * y <= y0 + y1 < 2 * b

    def collect(self, *, use_catalog=True):
        token = file_token(self.path)
        mode, snap, idx, ids, _ = self._plan(use_catalog)
        rows = []
        if snap is not None:
            with snap:
                table = snap.query(
                    time_range=self.time,
                    region=self.rect,
                    label=self.label,
                    min_confidence=self.confidence,
                )
                if ids is not None:
                    import pyarrow as pa
                    import pyarrow.compute as pc

                    table = table.filter(
                        pc.is_in(
                            table["frame"], value_set=pa.array(ids, type=pa.int64())
                        )
                    )
                rows = table.to_pylist()
        elif mode != "empty":
            import torch

            if self.session.detector is None:
                raise ValueError("Pass a frame-local detector or use batches()")
            with torch.inference_mode():
                for group, batch in self._stream(idx, ids):
                    results = self.session.detector(batch.data)
                    for i, ts, objects in zip(
                        group, batch.pts_seconds.tolist(), results, strict=True
                    ):
                        for obj in objects:
                            checked = {
                                "label": _text(obj["label"], "label"),
                                "confidence": _confidence(obj["confidence"]),
                                "bbox": _box(obj["bbox"]),
                            }
                            if self._matches(checked):
                                rows.append(dict(frame=i, timestamp=ts, **checked))
        if file_token(self.path) != token:
            raise RuntimeError("Video changed during query")
        return [{k: row[k] for k in self.fields} for row in rows]
