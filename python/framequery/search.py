"""Persist small exact bounds during ingestion, then decode only unresolved pairs."""

from __future__ import annotations

import hashlib
import operator
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from threading import Lock

from ._native import PyramidBounds
from .adaptive import AdaptiveReader
from .clips import _HEADER, _identity
from .index import file_token


def _check(source, token):
    if file_token(source) != token:
        raise RuntimeError("Video changed, reopen the index")


def _record(path, key, source, token, region, threads, horizon, consume):
    reader = AdaptiveReader(source, region=region, threads=threads, cache_bytes=0)
    h, w, _ = reader.frame_shape
    stride = h * w * 3
    if stride > (2**32 - 1) // 255:
        raise ValueError("Projection too large for exact u32 distance")
    step = max(1, min(48, (16 << 20) // stride))
    tiles, band, digests = bytearray(), bytearray(), bytearray()
    history = b""
    for start in range(0, len(reader), step):
        batch = reader.get_frames_at(range(start, min(start + step, len(reader))))
        rgb = batch.data.numpy()
        for frame in rgb:
            digests.extend(hashlib.sha256(frame).digest())
        packed = rgb.tobytes()
        tiles.extend(PyramidBounds.encode(packed, w, h))
        if horizon:
            window = history + packed
            band.extend(
                PyramidBounds.band(window, stride, horizon, len(history) // stride)
            )
            history = window[-horizon * stride :]
            del window
        # Downstream transforms may mutate the batch. Index the original pixels first.
        if consume is not None:
            consume(start, batch)
        del batch, rgb, packed

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        checksum = hashlib.sha256()
        for part in (_HEADER.pack(key, len(reader), h, w), tiles, band, digests):
            f.write(part)
            checksum.update(part)
        f.write(checksum.digest())
        f.flush()
        os.fsync(f.fileno())
        _check(source, token)
        try:
            os.link(f.name, path)
        except FileExistsError:
            # A concurrent or earlier writer must agree with this exact pass.
            return checksum.digest()
    return None


class SearchIndex:
    """Search an immutable local video without keeping its decoded timeline.

    The sidecar stores sums, exact distances to up to 64 previous frames and
    per-frame checksums. It contains no RGB images. Queries are serialized.
    """

    @classmethod
    def open(cls, source, cache, *, region=None, horizon=16, threads=2, build=False):
        """Open a checked sidecar. A miss with build=True runs one full decode."""
        return cls._open(source, cache, region, horizon, threads, build, None)

    @classmethod
    def ingest(cls, source, cache, consume, *, region=None, horizon=16, threads=2):
        """Run a complete pass, delivering each projected FrameBatch to consume(start, batch).

        The consumer always runs, even on a cache hit. If it raises, no new
        sidecar is published. The consumer owns its external side effects.
        """
        if not callable(consume):
            raise TypeError("consume must be callable")
        return cls._open(source, cache, region, horizon, threads, True, consume)

    @classmethod
    def _open(cls, source, cache, region, horizon, threads, build, consume):
        import numpy as np

        if type(horizon) is not int or not 0 <= horizon <= 64:
            raise ValueError("horizon must be an integer from 0 to 64")
        if type(threads) is not int or threads < 1:
            raise ValueError("threads must be a positive integer")
        source = Path(source).resolve(strict=True)
        token = file_token(source)
        key, _, region = _identity(source, region, threads, ["fq-bounds-1", horizon])
        path = Path(cache) / (key.hex() + ".fqbounds")
        competing = None
        if consume is not None or (build and not path.exists()):
            competing = _record(
                path, key, source, token, region, threads, horizon, consume
            )

        with path.open("rb") as f:
            header = f.read(_HEADER.size)
            if len(header) != _HEADER.size:
                raise ValueError("Truncated search index")
            identity, n, h, w = _HEADER.unpack(header)
            tiles = n * ((w + 7) // 8) * ((h + 7) // 8) * 2
            total = len(header) + tiles + n * (4 * horizon + 32) + 32
            if identity != key or not tiles or os.fstat(f.fileno()).st_size != total:
                raise ValueError("Invalid search index")
            encoded = f.read(tiles)
            band = f.read(n * 4 * horizon)
            hashes = f.read(n * 32)
            checksum = hashlib.sha256(header)
            for part in (encoded, band, hashes):
                checksum.update(part)
            if checksum.digest() != f.read(32):
                raise ValueError("Search index checksum mismatch")
            if competing is not None and checksum.digest() != competing:
                raise ValueError("Stored search index differs from the current ingest")
        _check(source, token)
        obj = cls()
        obj.path = path
        obj._bounds = PyramidBounds(encoded, w, h)
        obj._band = np.frombuffer(band, dtype="<u4").reshape(n, horizon)
        obj._hashes = hashes
        obj._source, obj._token = source, token
        obj._region, obj._threads = region, threads
        obj._reader = None
        obj._lock = Lock()
        # Bound both the projected RGB batches and the worst case number of
        # candidate pairs held at a time, down to a single query for long files.
        obj._step = max(1, min(128, (32 << 20) // (h * w * 3)))
        obj._group = max(1, min(obj._step, 1_000_000 // n))
        obj._decoded = obj._checked = obj._resolved = obj._queries = 0
        return obj

    def __len__(self):
        return len(self._band)

    @property
    def index_bytes(self):
        """Resident auxiliary array bytes, excluding decoder state and temporary batches."""
        return self._bounds.index_bytes + self._band.nbytes + len(self._hashes)

    @property
    def stats(self):
        """Cumulative verification work. Counts requested rows, excluding codec dependencies."""
        with self._lock:
            return {
                "queries": self._queries,
                "resolved_without_decode": self._resolved,
                "decoded_frames": self._decoded,
                "verified_pairs": self._checked,
            }

    def _read(self, ids):
        if not ids:
            return {}
        if self._reader is None:
            reader = AdaptiveReader(
                self._source, region=self._region, threads=self._threads, cache_bytes=0
            )
            if len(reader) != len(self):
                raise ValueError("Verification timeline changed")
            self._reader = reader
        rows = self._reader.get_frames_at(ids).data.numpy()
        self._decoded += len(ids)
        result = {}
        for i, row in zip(ids, rows, strict=True):
            if hashlib.sha256(row).digest() != self._hashes[32 * i : 32 * (i + 1)]:
                raise ValueError(f"Verification pixels differ from ingest at frame {i}")
            result[i] = row.tobytes()
        return result

    def nearest(self, query, k=1, radius=0):
        """Return the top k (RGB SAD, frame ID) pairs outside the inclusive radius."""
        return self.nearest_many([query], k, radius)[0]

    def nearest_many(self, queries, k=1, radius=0):
        """Share frame reads within bounded groups, preserving input order and repeats."""
        k, radius = operator.index(k), operator.index(radius)
        if k < 1 or radius < 0:
            raise ValueError("Expected positive k and nonnegative radius")
        ids = [operator.index(i) for i in queries]
        if any(i < 0 or i >= len(self) for i in ids):
            raise IndexError("Query outside video")
        unique = sorted(set(ids))
        results = {}
        with self._lock:
            _check(self._source, self._token)
            for start in range(0, len(unique), self._group):
                results.update(
                    self._search(
                        unique[start : start + self._group],
                        min(k, len(self)),
                        min(radius, len(self)),
                    )
                )
            _check(self._source, self._token)
            self._queries += len(unique)
        return [list(results[q]) for q in ids]

    def _search(self, ids, k, radius):
        hits = {}
        pending = {}
        horizon = self._band.shape[1]

        def cutoff(q):
            return hits[q][-1] if len(hits[q]) == k else (2**32 - 1, len(self))

        for q in ids:
            near = range(max(0, q - horizon), min(len(self), q + horizon + 1))
            hits[q] = sorted(
                (int(self._band[max(q, i), abs(q - i) - 1]), i)
                for i in near
                if abs(q - i) > radius
            )[:k]
            distant = self._bounds.candidates(q, max(radius, horizon), *cutoff(q))
            if distant:
                pending[q] = distant
            else:
                self._resolved += 1

        # Only queries with surviving competitors need pixels. Read each unique
        # target once per round in presentation order, shared across the group.
        examples = self._read(list(pending))
        # When there are too few local scores, seed a cutoff with the k
        # lowest bounds. Keep up to one batch of seeds for the second round.
        seed = any(len(hits[q]) < k for q in pending)
        for first in [True, False] if seed else [False]:
            requests = defaultdict(list)
            for q, candidates in pending.items():
                if first:
                    if len(hits[q]) == k:
                        continue
                    pending[q] = candidates[k:]
                    candidates = candidates[:k]
                for bound, i in candidates:
                    if (bound, i) >= cutoff(q):
                        break
                    requests[i].append((q, bound))
            targets = sorted(requests)
            for start in range(0, len(targets), self._step):
                by_query = defaultdict(list)
                missing = []
                for i in targets[start : start + self._step]:
                    needed = False
                    for q, bound in requests[i]:
                        if (bound, i) < cutoff(q):
                            by_query[q].append(i)
                            needed = True
                    if needed and i not in examples:
                        missing.append(i)
                pixels = self._read(missing)
                if first and start == 0:
                    examples.update(pixels)
                for q, group in by_query.items():
                    packed = b"".join(
                        examples[i] if i in examples else pixels[i] for i in group
                    )
                    d = PyramidBounds.distances(examples[q], packed)
                    hits[q].extend(zip(d, group, strict=True))
                    hits[q] = sorted(hits[q])[:k]
                    self._checked += len(group)
        return hits
