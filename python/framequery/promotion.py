"""Opt-in local promotion for immutable recordings with repeated investigations."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import OrderedDict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from .adaptive import AdaptiveReader
from .catalog import _digest
from .clips import _HEADER
from .corpus import Segment
from .index import IndexCache, file_token
from .search import SearchIndex

_HEX = re.compile("[a-f0-9]{64}")


class HotIndexPool:
    """One owner per trusted root. Calls serialize, including synchronous builds.

    The limit covers managed SearchIndex files on disk. Opened indexes retain
    their arrays until callers release them. Unpromoted counters are in memory.
    """

    def __init__(
        self, root, *, region=None, horizon=16, promote_after=3, max_bytes=256 << 20
    ):
        if type(horizon) is not int or not 0 <= horizon <= 64:
            raise ValueError("Expected horizon in [0, 64]")
        if type(promote_after) is not int or promote_after < 1:
            raise ValueError("Expected positive promote_after")
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("Expected nonnegative max_bytes")
        if region is not None:
            region = tuple(region)
            if (
                len(region) != 4
                or any(type(x) is not int for x in region)
                or not (0 <= region[0] < region[2] and 0 <= region[1] < region[3])
            ):
                raise ValueError("Invalid region")
        self._region, self._horizon = region, horizon
        self._threshold, self._limit = promote_after, max_bytes
        self._lock = Lock()
        self._seen = OrderedDict()
        self._root = Path(root).resolve() / "framequery-hot-v1"
        if self._root.is_symlink():
            raise ValueError("Managed directory cannot be a symlink")
        self._root.mkdir(parents=True, exist_ok=True)
        self._digests = IndexCache(self._root)
        self._files = OrderedDict()
        self._bytes = 0
        entries = []
        for folder in self._root.iterdir():
            if (
                folder.is_symlink()
                or not _HEX.fullmatch(folder.name)
                or not folder.is_dir()
            ):
                continue
            for path in folder.glob("*.fqbounds"):
                if (
                    _HEX.fullmatch(path.stem)
                    and not path.is_symlink()
                    and path.is_file()
                ):
                    entries.append((path.stat().st_mtime_ns, path))
        for _, path in sorted(entries):
            self._remember(path)
        self._reserve(0)

    def _remember(self, path):
        size = path.stat().st_size
        self._bytes -= self._files.pop(path, 0)
        self._files[path] = size
        self._bytes += size

    def _reserve(self, size):
        while self._bytes + size > self._limit:
            oldest = next(iter(self._files))
            if oldest.parent.is_symlink():
                raise ValueError("Managed directory changed")
            oldest.unlink(missing_ok=True)
            self._bytes -= self._files.pop(oldest)
            if oldest.parent.exists() and not any(oldest.parent.iterdir()):
                oldest.parent.rmdir()

    def _folder(self, segment):
        if "://" in segment.uri or not self._limit:
            return None
        key = [
            segment.source_id,
            _digest(segment.generation),
            self._region,
            self._horizon,
        ]
        folder = self._root / hashlib.sha256(json.dumps(key).encode()).hexdigest()
        if folder.is_symlink():
            raise ValueError("Managed directory cannot be a symlink")
        return folder

    def _verify(self, segment):
        source = Path(segment.uri).resolve(strict=True)
        token = file_token(source)
        if self._digests.digest(source).hex() != segment.generation.lower():
            raise ValueError("Local content differs from catalog generation")
        return source, token

    def _existing(self, segment, folder):
        if not folder.exists():
            return None
        source, token = self._verify(segment)
        try:
            index = SearchIndex.open(
                source, folder, region=self._region, horizon=self._horizon
            )
        except FileNotFoundError:
            return None
        if (
            index.path not in self._files
            or index.path.is_symlink()
            or file_token(source) != token
        ):
            raise ValueError("Managed index or source changed")
        os.utime(index.path, None)
        self._files.move_to_end(index.path)
        return index

    def open(self, segment: Segment) -> SearchIndex | None:
        """Load an existing checked index. Does not increment the admission count."""
        with self._lock:
            folder = self._folder(segment)
            return self._existing(segment, folder) if folder else None

    def observe(self, segment: Segment) -> bool:
        """Call once per investigation. True means an exact local index is available."""
        with self._lock:
            folder = self._folder(segment)
            if folder is None:
                return False
            if self._existing(segment, folder) is not None:
                return True
            count = self._seen.pop(folder, 0) + 1
            if count < self._threshold:
                self._seen[folder] = count
                if len(self._seen) > 4096:
                    self._seen.popitem(last=False)
                return False

            source, token = self._verify(segment)
            probe = AdaptiveReader(source, region=self._region, cache_bytes=0)
            height, width, _ = probe.frame_shape
            # Bounds v1 stores u16 tile sums, u32 local distances and a digest per row.
            row = ((height + 7) // 8) * ((width + 7) // 8) * 2 + self._horizon * 4 + 32
            size = _HEADER.size + row * len(probe) + 32
            del probe
            if size > self._limit:
                return False
            self._reserve(size)
            with TemporaryDirectory(dir=self._root) as tmp:
                index = SearchIndex.open(
                    source, tmp, region=self._region, horizon=self._horizon, build=True
                )
                if file_token(source) != token or index.path.stat().st_size != size:
                    raise ValueError("Source or index layout changed during promotion")
                folder.mkdir(exist_ok=True)
                dest = folder / index.path.name
                os.link(index.path, dest)
                self._remember(dest)
            return True
