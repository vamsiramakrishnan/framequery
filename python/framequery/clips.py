"""Exact fixed-crop frame stores for random access to immutable local video."""

import hashlib
import json
import operator
import os
import struct
import tempfile
from pathlib import Path

from ._native import fingerprint

_HEADER = struct.Struct("<32sQII")  # pipeline/source key, count, height, width


def _identity(source, region, threads, version):
    """Bind an immutable projection to its source and CPU decoder configuration."""
    import torch
    import torchcodec
    from torchcodec._core import get_ffmpeg_library_versions

    if region is not None:
        region = tuple(map(operator.index, region))
        if len(region) != 4:
            raise ValueError("Expected four coordinates")
    if operator.index(threads) < 1:
        raise ValueError("Expected at least one thread")
    digest = fingerprint(source)
    pipeline = [
        version,
        region,
        str(torch.__version__),
        torchcodec.__version__,
        get_ffmpeg_library_versions(),
        int(threads),
    ]
    key = hashlib.sha256(
        digest + json.dumps(pipeline, sort_keys=True).encode()
    ).digest()
    return key, digest, region


def _build(source, dest, key, region, threads, digest):
    import numpy as np
    from torchcodec.decoders import VideoDecoder

    decoder = VideoDecoder(
        source,
        dimension_order="NHWC",
        device="cpu",
        seek_mode="exact",
        num_ffmpeg_threads=threads,
    )
    n = len(decoder)
    if decoder.metadata.num_frames_from_header not in (None, 0, n):
        raise ValueError("Container and decoded frame counts disagree")
    w, h = decoder.metadata.width, decoder.metadata.height
    x, y, r, b = region if region is not None else (0, 0, w, h)
    if not n or not (0 <= x < r <= w and 0 <= y < b <= h):
        raise ValueError("Empty source or region outside frame")
    times = np.empty((2, n), dtype="<f8")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent) as f:
        checksum = hashlib.sha256()

        def put(data):
            checksum.update(data)
            f.write(data)

        put(_HEADER.pack(key, n, b - y, r - x))
        step = max(1, min(48, (48 << 20) // (w * h * 3)))
        for i in range(0, n, step):
            end = min(i + step, n)
            batch = decoder.get_frames_in_range(i, end)
            rgb = batch.data.numpy()
            if rgb.shape != (end - i, h, w, 3) or rgb.dtype != np.uint8:
                raise ValueError("Incomplete batch or changed frame format")
            put(np.ascontiguousarray(rgb[:, y:b, x:r]))
            times[0, i:end] = batch.pts_seconds.numpy()
            times[1, i:end] = batch.duration_seconds.numpy()
        put(times)
        f.write(checksum.digest())
        f.flush()
        os.fsync(f.fileno())
        if fingerprint(source) != digest:
            raise ValueError("Source changed during decode")
        try:
            os.link(f.name, dest)
        except FileExistsError:
            pass  # another complete writer won, verify its file below


class ClipStore:
    """Resident CPU RGB bytes plus exact presentation times, keyed by source and pipeline."""

    @classmethod
    def open(cls, source, cache, *, region=None, build=False, threads=2):
        """Open an immutable store, optionally materializing all frames on a miss.

        Region is (left, top, right, bottom) in decoded pixels, half-open.
        Memory and disk are proportional to frame count times projected area.
        """
        import numpy as np

        source = Path(source)
        key, digest, region = _identity(source, region, threads, "fq-rgb-1")
        dest = Path(cache) / (key.hex() + ".fqrgb")
        if build and not dest.exists():
            _build(source, dest, key, region, threads, digest)
        with dest.open("rb") as f:
            header = f.read(_HEADER.size)
            if len(header) != _HEADER.size:
                raise ValueError("Truncated clip store")
            identity, n, h, w = _HEADER.unpack(header)
            size = n * h * w * 3
            if (
                identity != key
                or not size
                or os.fstat(f.fileno()).st_size != len(header) + size + 16 * n + 32
            ):
                raise ValueError("Invalid clip store")
            pixels = f.read(size)
            clock = f.read(16 * n)
            checksum = hashlib.sha256(header)
            checksum.update(pixels)
            checksum.update(clock)
            if checksum.digest() != f.read(32):
                raise ValueError("Clip store checksum mismatch")
        obj = cls()
        obj.path = dest
        obj._pixels = pixels
        obj._rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(n, h, w, 3)
        obj._times = np.frombuffer(clock, dtype="<f8").reshape(2, n)
        return obj

    def __len__(self):
        return len(self._rgb)

    def get_frames_at(self, ids):
        """Gather independent NHWC uint8 rows in request order, including duplicates."""
        import numpy as np
        import torch
        from torchcodec import FrameBatch

        ix = [operator.index(i) for i in ids]
        if ix and (min(ix) < 0 or max(ix) >= len(self)):
            raise IndexError("Frame outside clip store")
        indices = np.asarray(ix, dtype=np.intp)
        return FrameBatch(
            torch.from_numpy(self._rgb[indices]),
            torch.from_numpy(self._times[0, indices].astype(np.float64, copy=False)),
            torch.from_numpy(self._times[1, indices].astype(np.float64, copy=False)),
        )

    def appearance_index(self):
        """Build a lossless nearest-frame search index over the same RGB bytes."""
        from ._native import AppearanceIndex

        return AppearanceIndex(self._pixels, self._rgb.strides[0])

    def pyramid_index(self):
        """Build exact spatial and temporal search bounds over immutable cached RGB."""
        from ._native import PyramidIndex

        return PyramidIndex(self._pixels, self._rgb.shape[2], self._rgb.shape[1])
