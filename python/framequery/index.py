"""Persistent exact change index. A decode is required only on cache misses."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from threading import RLock

from ._native import Index, IndexBuilder, fingerprint


def file_token(path: Path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def build_index(path, *, tile=(20, 18)):
    return _build_index(path, tile=tile)


def _build_index(path, *, tile, source=None):
    """Build from planar, 8-bit, display-order luma. Refuse unsupported formats."""
    import av

    path = Path(path)
    before = file_token(path)
    digest = source if source is not None else bytes(fingerprint(path))
    builder = None
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1:
            raise ValueError("One video stream is required")
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None or frame.rotation:
                raise ValueError("Timestamps and unrotated frames are required")
            if frame.format.name not in {
                "yuv420p",
                "yuv422p",
                "yuv444p",
                "gray",
                "yuvj420p",
                "yuvj422p",
                "yuvj444p",
            }:
                raise ValueError(f"Unsupported luma format {frame.format.name}")
            if builder is None:
                size = (frame.width, frame.height)
                builder = IndexBuilder(digest, size, tile)
            if size != (frame.width, frame.height):
                raise ValueError("Frame geometry changed")
            plane = frame.planes[0]
            builder.push(
                float(frame.pts * frame.time_base),
                frame.key_frame,
                bytes(plane),
                plane.line_size,
            )
    if builder is None:
        raise ValueError("No video frames")
    if file_token(path) != before:
        raise RuntimeError("Video changed while indexing")
    return builder.finish()


class IndexCache:
    """One in-memory LRU over immutable sidecars. Keys bind content and tile geometry."""

    def __init__(self, root, tile=(20, 18), capacity=2):
        if capacity < 1:
            raise ValueError("Need at least one cache entry")
        self.root = Path(root)
        self.tile = tuple(tile)
        if len(self.tile) != 2 or not all(
            type(i) is int and 0 < i < 2**32 for i in self.tile
        ):
            raise ValueError("Invalid tile dimensions")
        self._capacity = capacity
        self._lock = RLock()
        self._local = OrderedDict()
        self._digests = OrderedDict()

    def _put(self, cache, key, value):
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > self._capacity:
            cache.popitem(last=False)

    def digest(self, path):
        path = Path(path).resolve(strict=True)
        key = (path, file_token(path))
        with self._lock:
            if key not in self._digests:
                value = bytes(fingerprint(path))
                if key[1] != file_token(path):
                    raise RuntimeError("Video changed while hashing")
                self._put(self._digests, key, value)
            self._digests.move_to_end(key)
            return self._digests[key]

    def path_for(self, digest):
        x, y = self.tile
        return self.root / "luma-v1" / f"{digest.hex()}-{x}x{y}.fqi"

    def open(self, path):
        path = Path(path).resolve(strict=True)
        token = file_token(path)
        digest = self.digest(path)
        target = self.path_for(digest)
        with self._lock:
            if target in self._local:
                self._local.move_to_end(target)
                index = self._local[target]
                status = "memory"
            else:
                try:
                    index = Index.load(target, digest)
                    if index.tile != self.tile:
                        raise ValueError("Incorrect tile geometry")
                    status = "disk"
                except FileNotFoundError:
                    index = _build_index(path, tile=self.tile, source=digest)
                    if token != file_token(path):
                        raise RuntimeError("Video changed while indexing")
                    index.save(target)
                    status = "built"
                self._put(self._local, target, index)
        if file_token(path) != token:
            raise RuntimeError("Video changed while opening index")
        return index, status
