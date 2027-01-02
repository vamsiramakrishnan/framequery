"""Immutable, source- and pipeline-specific Arrow snapshots of model detections."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Iterable, Mapping
from numbers import Integral, Real
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .errors import RequestError

_FIELDS = ("frame", "timestamp", "label", "bbox", "confidence")
_HEX = re.compile(r"[a-f0-9]{64}")
_VERSION = "framequery.detections.v1"


class CorruptSnapshotError(ValueError):
    """The key exists but cannot be trusted as a complete snapshot."""


def _arrow():
    try:
        import pyarrow as pa
    except ImportError as exc:
        raise ImportError("Install framequery[sql] for detection snapshots") from exc
    return pa


def _text(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def pipeline_fingerprint(
    *, model: str, version: str, pipeline: Mapping[str, Any]
) -> str:
    """Hash an explicit model version and a JSON object describing every output-affecting choice."""
    if not isinstance(pipeline, Mapping) or not pipeline:
        raise ValueError("pipeline must be a nonempty JSON object")

    def normalize(obj):
        if isinstance(obj, Mapping):
            if not all(isinstance(k, str) for k in obj):
                raise TypeError("pipeline keys must be strings")
            return {k: normalize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [normalize(v) for v in obj]
        return obj

    payload = {
        "model": _text(model, "model"),
        "version": _text(version, "version"),
        "pipeline": normalize(pipeline),
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _digest(value: str) -> str:
    if not isinstance(value, str) or not _HEX.fullmatch(value.lower()):
        raise ValueError("Expected 64 hexadecimal SHA-256 digits")
    return value.lower()


def _schema(source: str, pipeline: str):
    pa = _arrow()
    types = [
        pa.int64(),
        pa.float64(),
        pa.string(),
        pa.list_(pa.field("item", pa.float64(), nullable=False), 4),
        pa.float64(),
    ]
    return pa.schema(
        [pa.field(k, t, nullable=False) for k, t in zip(_FIELDS, types, strict=True)],
        metadata={
            "format": _VERSION,
            "source_sha256": source,
            "pipeline_sha256": pipeline,
        },
    )


def _number(value, field):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise RequestError(f"{field} must be a finite number")
    return float(value)


def _frame(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not 0 <= value < 2**63
    ):
        raise RequestError("Expected a nonnegative signed 64-bit integer")
    return int(value)


def _confidence(value):
    value = _number(value, "confidence")
    if not 0 <= value <= 1:
        raise ValueError("confidence must be between 0 and 1")
    return value


def _box(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("Expected [left, top, right, bottom]")
    left, top, right, bottom = (_number(x, "coordinate") for x in value)
    if left >= right or top >= bottom:
        raise ValueError("Expected a positive-area rectangle")
    return [left, top, right, bottom]


def _records(rows):
    stamps = {}
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping) or row.keys() != set(_FIELDS):
            raise ValueError(f"Row {i} requires exactly {_FIELDS}")
        frame = _frame(row["frame"])
        timestamp = _number(row["timestamp"], "timestamp")
        if stamps.setdefault(frame, timestamp) != timestamp:
            raise ValueError(f"Conflicting timestamps for frame {frame}")
        yield {
            "frame": frame,
            "timestamp": timestamp,
            "label": _text(row["label"], "label"),
            "bbox": _box(row["bbox"]),
            "confidence": _confidence(row["confidence"]),
        }


def query_table(
    table,
    *,
    frame_range=None,
    time_range=None,
    label=None,
    region=None,
    min_confidence=None,
):
    """Return an ordered Arrow subset. Ranges and box-center bounds are half-open."""
    pa = _arrow()
    import pyarrow.compute as pc

    # Explicit scalar types avoid per-bound inference on small repeated queries.
    bits = []

    def between(column, lo, hi):
        bits.append(pc.greater_equal(column, pa.scalar(lo, type=column.type)))
        bits.append(pc.less(column, pa.scalar(hi, type=column.type)))

    for name, bounds, parse in (
        ("frame", frame_range, _frame),
        ("timestamp", time_range, lambda x: _number(x, "time")),
    ):
        if bounds is not None:
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
                raise ValueError(f"Expected two {name} bounds")
            lo, hi = map(parse, bounds)
            if hi < lo:
                raise ValueError(f"Reversed {name} range")
            between(table[name], lo, hi)
    if label is not None:
        bits.append(
            pc.equal(table["label"], pa.scalar(_text(label, "label"), type=pa.string()))
        )
    if min_confidence is not None:
        bits.append(
            pc.greater_equal(
                table["confidence"],
                pa.scalar(_confidence(min_confidence), type=pa.float64()),
            )
        )
    if region is not None:
        box = _box(region)
        half = pa.scalar(0.5, type=pa.float64())
        for i in (0, 1):
            left = pc.list_element(table["bbox"], pa.scalar(i, type=pa.int64()))
            right = pc.list_element(table["bbox"], pa.scalar(i + 2, type=pa.int64()))
            center = pc.add(pc.multiply(left, half), pc.multiply(right, half))
            between(center, box[i], box[i + 2])
    if not bits:
        return table
    mask = bits[0]
    for other in bits[1:]:
        mask = pc.and_(mask, other)
    return table.filter(mask)


class Snapshot:
    """One loaded Arrow table with a lazily created, single-threaded DuckDB session."""

    def __init__(self, path: Path, table):
        self.path = path
        self._table = table
        self._db = None

    @property
    def table(self):
        return self._table

    def query(self, **filters):
        return query_table(self.table, **filters)

    def sql(self, statement: str, params=None):
        """Run one trusted SELECT on detections. Use ORDER BY for SQL ordering."""
        try:
            import duckdb
        except ImportError as exc:
            raise ImportError(
                "Install framequery[sql] to query snapshots with SQL"
            ) from exc
        if self._db is None:
            db = duckdb.connect(
                config={"threads": 1, "enable_external_access": "false"}
            )
            db.register("detections", self.table)
            self._db = db
        parsed = self._db.extract_statements(statement)
        if len(parsed) != 1 or parsed[0].type.name != "SELECT":
            raise ValueError("Expected one SELECT statement")
        rel = self._db.sql(statement, params=params)
        if hasattr(rel, "to_arrow_table"):
            return rel.to_arrow_table()
        out = rel.arrow()
        return out.read_all() if hasattr(out, "read_all") else out

    def close(self):
        """Release the optional SQL session. The Arrow table remains available."""
        if self._db is not None:
            self._db.close()
            self._db = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _sync_dir(directory):
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class Catalog:
    """A local immutable store. The caller supplies complete snapshots, including empty ones."""

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)

    def open(self, *, source_sha256: str, pipeline_sha256: str) -> Snapshot:
        """Missing entries raise FileNotFoundError. Damaged entries raise CorruptSnapshotError."""
        source, pipeline = _digest(source_sha256), _digest(pipeline_sha256)
        dest = self.root / f"v1-{source}-{pipeline}"
        if not dest.exists() and not dest.is_symlink():
            raise FileNotFoundError(dest)
        pa = _arrow()
        try:
            if dest.is_symlink() or not dest.is_dir():
                raise ValueError("Expected a snapshot directory")
            (path,) = dest.iterdir()
            if path.is_symlink() or not path.is_file() or path.suffix != ".arrow":
                raise ValueError("Expected one regular Arrow IPC file")
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != path.stem:
                raise ValueError("IPC checksum mismatch")
            table = pa.ipc.open_file(pa.BufferReader(data)).read_all()
            if not table.schema.equals(_schema(source, pipeline), check_metadata=True):
                raise ValueError("Mismatched source, pipeline or schema")
            table.validate(full=True)
            for batch in table.to_batches(max_chunksize=8192):
                if any(c.null_count for c in batch.columns):
                    raise ValueError("Null detection field")
            # Validate semantics on open, including consistency across record batches.
            for _ in _records(
                row
                for b in table.to_batches(max_chunksize=8192)
                for row in b.to_pylist()
            ):
                pass
        except (
            ValueError,
            TypeError,
            OverflowError,
            pa.ArrowException,
            OSError,
        ) as exc:
            raise CorruptSnapshotError(f"Invalid snapshot {dest.name}: {exc}") from exc
        return Snapshot(path, table)

    def write(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        source_sha256: str,
        pipeline_sha256: str,
    ) -> Snapshot:
        """Publish atomically and reuse an identical winner. Never overwrite conflicting rows."""
        source, pipeline = _digest(source_sha256), _digest(pipeline_sha256)
        dest = self.root / f"v1-{source}-{pipeline}"
        pa = _arrow()
        table = pa.Table.from_pylist(
            list(_records(rows)), schema=_schema(source, pipeline)
        )
        self.root.mkdir(parents=True, exist_ok=True)
        if not dest.exists() and not dest.is_symlink():
            with TemporaryDirectory(dir=self.root, prefix=".building-") as tmp:
                folder = Path(tmp)
                path = folder / "data"
                with path.open("wb") as stream:
                    with pa.ipc.new_file(stream, table.schema) as out:
                        out.write_table(table)
                    stream.flush()
                    os.fsync(stream.fileno())
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                path.rename(folder / f"{digest}.arrow")
                _sync_dir(folder)
                try:
                    folder.rename(dest)
                except OSError:
                    # A concurrent writer may already have published a complete directory.
                    if not dest.exists():
                        raise
                _sync_dir(self.root)
        snapshot = self.open(source_sha256=source, pipeline_sha256=pipeline)
        if not snapshot.table.equals(table, check_metadata=True):
            raise FileExistsError(f"Different detections already stored at {dest}")
        return snapshot
