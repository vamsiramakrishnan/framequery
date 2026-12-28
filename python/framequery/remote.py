"""Seekable, generation-pinned range access to public Google Cloud Storage objects."""

from __future__ import annotations

import io
import math
import operator
import re
import threading
from collections import OrderedDict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

__all__ = ["GCSReader", "RangeError"]


class RangeError(OSError):
    """A transfer failed or the response could not be bound to the pinned object."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _gcs_url(source: str) -> str:
    if not isinstance(source, str):
        raise TypeError("expected a gs:// or public GCS HTTPS string")
    if source != source.strip() or re.search(r"[\x00-\x1f\x7f?#]", source):
        raise ValueError("unexpected control character, query or fragment in GCS URI")
    uri = urlsplit(source)
    if uri.scheme == "gs":
        bucket = uri.netloc
        key = quote(uri.path[1:], safe="/")
    elif uri.scheme == "https" and uri.netloc == "storage.googleapis.com":
        bucket, _, raw = uri.path[1:].partition("/")
        if re.search(r"%(?![0-9a-fA-F]{2})", raw):
            raise ValueError("invalid percent escape")
        key = quote(raw, safe="/%")
    else:
        raise ValueError(
            "expected gs://bucket/key or https://storage.googleapis.com/bucket/key"
        )
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]", bucket) or not key:
        raise ValueError("a GCS bucket and object name are required")
    return f"https://storage.googleapis.com/{bucket}/{key}"


def _header(headers, key: str, default: str | None = None) -> str:
    values = headers.get_all(key, [])
    if not values and default is not None:
        return default
    if len(values) != 1:
        raise RangeError(f"missing or ambiguous {key}")
    return values[0]


def _positive(value: int, label: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


class GCSReader(io.RawIOBase):
    """A seekable read-only cursor for an anonymous, nonempty GCS object.

    The first response fixes the generation, ETag and length. With a known
    generation, initial_ranges can be fetched alongside the first block. For subsequent
    misses, fetch the requested blocks or 1 + read_ahead blocks, whichever is larger,
    when possible. Each transfer is capped at the cache capacity. The caller
    owns the returned bytes, so use bounded reads to limit caller memory.
    Give each concurrent decoder its own cursor.
    """

    def __init__(
        self,
        source: str,
        *,
        block_size: int = 256 * 1024,
        cache_bytes: int = 8 * 1024**2,
        read_ahead: int = 2,
        timeout: float = 20.0,
        generation: str | int | None = None,
        initial_ranges: Iterable[tuple[int, int]] = (),
        workers: int = 4,
    ):
        super().__init__()
        self._lock = threading.RLock()
        self._counter_lock = threading.Lock()
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._cached = self._hits = self._requests = self._bytes = self._pos = 0
        self._url = _gcs_url(source)
        self._block = _positive(block_size, "block_size")
        self._capacity = (
            _positive(cache_bytes, "cache_bytes", self._block) // self._block
        )
        self._ahead = _positive(read_ahead, "read_ahead", 0)
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (float, int))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a finite positive number")
        self._timeout = timeout
        if generation is not None and not re.fullmatch(
            r"[1-9][0-9]{0,19}", str(generation)
        ):
            raise ValueError("generation must be a positive decimal integer")
        self._generation = str(generation) if generation is not None else ""
        self._size = 0
        self._etag = ""
        self.prefetch(initial_ranges, workers=workers)

    @property
    def generation(self) -> str:
        return self._generation

    @property
    def size(self) -> int:
        return self._size

    @property
    def etag(self) -> str:
        return self._etag

    @property
    def stats(self) -> dict[str, int]:
        """Snapshot of request attempts, payload bytes, resident bytes and block hits."""
        with self._lock:
            return {
                "requests": self._requests,
                "bytes_fetched": self._bytes,
                "cache_bytes": self._cached,
                "cache_hits": self._hits,
            }

    def _validate(self, response, start: int, end: int) -> tuple[int, str, str, int]:
        if response.status != 206:
            raise RangeError(f"expected HTTP 206, got {response.status}")
        h = response.headers
        if (
            "Transfer-Encoding" in h
            or _header(h, "Content-Encoding", "identity").lower() != "identity"
        ):
            raise RangeError("expected fixed-length, unencoded bytes")
        match = re.fullmatch(
            r"bytes ([0-9]{1,20})-([0-9]{1,20})/([0-9]{1,20})",
            _header(h, "Content-Range"),
        )
        if not match:
            raise RangeError("invalid Content-Range")
        first, last, size = map(int, match.groups())
        if (
            first != start
            or last != min(end, size - 1)
            or last < first
            or size > 2**63 - 1
        ):
            raise RangeError("range does not match request")
        length = last - first + 1
        if _header(h, "Content-Length") != str(length) or _header(
            h, "x-goog-stored-content-length", str(size)
        ) != str(size):
            raise RangeError("response length mismatch")
        gen, tag = _header(h, "x-goog-generation"), _header(h, "ETag")
        if not re.fullmatch(r"[1-9][0-9]{0,19}", gen) or not re.fullmatch(
            r'"[!#-~]+"', tag
        ):
            raise RangeError("missing or invalid object identity")
        if self._generation and gen != self._generation:
            raise RangeError("object generation changed")
        if self._size and (self._size != size or self._etag != tag):
            raise RangeError("object metadata changed")
        return size, gen, tag, length

    def _fetch(self, start: int, end: int) -> bytes:
        url = self._url
        if self._generation:
            url += "?generation=" + self._generation
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        if self._etag:
            headers["If-Match"] = self._etag
        with self._counter_lock:
            self._requests += 1
        try:
            with build_opener(_NoRedirect()).open(
                Request(url, headers=headers), timeout=self._timeout
            ) as response:
                # Parallel initial reads must agree on all metadata even if their
                # bodies arrive out of order. No bytes are published until validated.
                with self._counter_lock:
                    size, gen, tag, length = self._validate(response, start, end)
                    if not self._size:
                        self._size, self._generation, self._etag = size, gen, tag
                body = bytearray()
                while len(body) < length:
                    chunk = response.read(length - len(body))
                    with self._counter_lock:
                        self._bytes += len(chunk)
                    if not chunk or len(chunk) > length - len(body):
                        raise RangeError("truncated or oversized range body")
                    body.extend(chunk)
                if response.read(1):
                    with self._counter_lock:
                        self._bytes += 1
                    raise RangeError("oversized range body")
        except RangeError:
            raise
        except HTTPError as exc:
            exc.close()
            raise RangeError(f"GCS returned HTTP {exc.code}") from exc
        except (OSError, HTTPException) as exc:
            raise RangeError("GCS range transfer failed") from exc
        return bytes(body)

    def _put(self, key: int, data: bytes) -> None:
        if len(self._cache) == self._capacity:
            self._cached -= len(self._cache.popitem(last=False)[1])
        self._cache[key] = data
        self._cached += len(data)

    def _get(self, key: int, stop: int) -> bytes:
        if key in self._cache:
            self._hits += 1
        else:
            block = self._block
            needed = (stop - 1) // block - key + 1
            count = min(self._capacity, max(needed, 1 + self._ahead))
            for offset in range(1, count):
                if (key + offset) * block >= self._size or key + offset in self._cache:
                    count = offset
                    break
            data = self._fetch(key * block, min((key + count) * block, self._size) - 1)
            for i in range(count):
                self._put(key + i, data[i * block : (i + 1) * block])
        self._cache.move_to_end(key)
        return self._cache[key]

    def prefetch(self, ranges: Iterable[tuple[int, int]], *, workers: int = 4) -> None:
        """Cache (offset, length) windows, coalescing blocks without moving the cursor.

        The complete aligned set must fit. No new blocks are published on error.
        """
        if _positive(workers, "workers") > 8:
            raise ValueError("workers cannot exceed 8")
        with self._lock:
            self._checkClosed()
            block = self._block
            size = self._size
            wanted: set[int] = set() if size else {0}
            required = 0
            for offset, length in ranges:
                _positive(offset, "offset", 0)
                _positive(length, "length")
                if not size and not self._generation:
                    raise ValueError("initial_ranges require a pinned generation")
                required = max(required, offset + length)
                if size and required > size:
                    raise ValueError("prefetch past end of object")
                first, last = offset // block, (offset + length - 1) // block
                if last - first + 1 > self._capacity:
                    raise ValueError("prefetch exceeds cache capacity")
                wanted.update(range(first, last + 1))
                if len(wanted) > self._capacity:
                    raise ValueError("prefetch exceeds cache capacity")
            spans: list[tuple[int, int]] = []
            for key in sorted(wanted - self._cache.keys()):
                if spans and spans[-1][1] == key:
                    spans[-1] = (spans[-1][0], key + 1)
                else:
                    spans.append((key, key + 1))

            def load(span: tuple[int, int]) -> bytes:
                first, stop = span
                end = min(stop * block, size) if size else stop * block
                return self._fetch(first * block, end - 1)

            if len(spans) > 1 and workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    data = list(pool.map(load, spans))
            else:
                data = [load(span) for span in spans]
            if required > self._size:
                raise ValueError("prefetch past end of object")
            for key in sorted(wanted.intersection(self._cache)):
                self._cache.move_to_end(key)
            for (first, stop), payload in zip(spans, data, strict=True):
                for key in range(first, stop):
                    start = (key - first) * block
                    self._put(key, payload[start : start + block])

    def readable(self) -> bool:
        self._checkClosed()
        return True

    def seekable(self) -> bool:
        self._checkClosed()
        return True

    def tell(self) -> int:
        with self._lock:
            self._checkClosed()
            return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        with self._lock:
            self._checkClosed()
            mode = operator.index(whence)
            if mode not in (io.SEEK_SET, io.SEEK_CUR, io.SEEK_END):
                raise ValueError("invalid whence")
            target = (0, self._pos, self._size)[mode] + operator.index(offset)
            if target < 0:
                raise ValueError("negative seek position")
            self._pos = target
            return target

    def read(self, size: int | None = -1) -> bytes:
        with self._lock:
            self._checkClosed()
            size = -1 if size is None else operator.index(size)
            pos = self._pos
            stop = self._size if size < 0 else min(self._size, pos + size)
            chunks = []
            while pos < stop:
                key, offset = divmod(pos, self._block)
                part = self._get(key, stop)[offset : offset + stop - pos]
                chunks.append(part)
                pos += len(part)
            self._pos = pos
            return b"".join(chunks)

    def readinto(self, b) -> int:
        view = memoryview(b).cast("B")
        if view.readonly:
            raise TypeError("readinto requires a writable buffer")
        data = self.read(len(view))
        view[: len(data)] = data
        return len(data)

    def close(self) -> None:
        with self._lock:
            self._cache.clear()
            self._cached = 0
            super().close()
