"""Online, bounded frame access with decoder affinity and short stride speculation."""

import math
from pathlib import Path
from threading import Lock

from ._native import OnlinePlanner
from .execution import decode_batch, open_decoder
from .index import file_token


class VideoReader:
    """Shared reader for one immutable local video. Calls are serialized per reader."""

    def __init__(
        self, path, *, session, readers=4, cache_bytes=32 << 20, prefetch=True
    ):
        if type(readers) is not int or not 1 <= readers <= 256:
            raise ValueError("readers must be in [1,256]")
        if type(cache_bytes) is not int or cache_bytes < 0:
            raise ValueError("cache_bytes must be a nonnegative integer")
        if type(prefetch) is not bool:
            raise TypeError("prefetch must be boolean")
        self._path = Path(path).resolve(strict=True)
        self._token = file_token(self._path)
        idx, self.index_status = session.indexes.open(self._path)
        self._times = idx.timestamps
        self._width, self._height = idx.size
        self._bytes = 3 * self._width * self._height
        slots = min(4096, len(idx), cache_bytes // self._bytes)
        self._device = session.device
        self._config = readers, slots, sorted({0, *idx.keyframes}), len(idx), prefetch
        self._lock = Lock()
        self.hits = self.decoded = 0
        self._reset()
        self._check()

    def _check(self):
        if file_token(self._path) != self._token:
            raise RuntimeError("Video changed; reopen the reader")

    def _reset(self):
        self._decoders = {}
        self._cache = {}
        self._plan = OnlinePlanner(*self._config)

    @property
    def retained_bytes(self):
        """Retained RGB payload only. Decoder allocations and caller outputs are separate."""
        return len(self._cache) * self._bytes

    def __len__(self):
        return len(self._times)

    def __getitem__(self, i):
        return self.get_frame_at(i).data

    def get_frame_at(self, i):
        from torchcodec import Frame

        if type(i) is not int or not 0 <= i < len(self):
            raise IndexError("frame out of range")
        with self._lock:
            self._check()
            # Routing advances internal state before decoding. Invalidate all slots
            # and lanes if a read, validation, or allocation fails.
            success = False
            try:
                lane, ids, slots, target = self._plan.route(i)
                if lane is None:
                    frame = self._cache[slots[0]]
                    self.hits += 1
                else:
                    if lane not in self._decoders:
                        dec = open_decoder(self._path, device=self._device)
                        if len(dec) != len(self):
                            raise RuntimeError("Decoder and index frame counts differ")
                        self._decoders[lane] = dec
                    batch = decode_batch(self._decoders[lane], ids, device=self._device)
                    self.decoded += len(ids)
                    for j, key in enumerate(ids):
                        data = batch.data[j]
                        ts = float(batch.pts_seconds[j])
                        if (
                            not math.isclose(
                                ts, self._times[key], rel_tol=0, abs_tol=1e-7
                            )
                            or data.nbytes != self._bytes
                            or data.shape != (3, self._height, self._width)
                        ):
                            raise RuntimeError("Decoder data disagrees with the index")
                        item = Frame(data, ts, batch.duration_seconds[j])
                        if slots:
                            self._cache[slots[j]] = Frame(
                                data.clone(), ts, item.duration_seconds
                            )
                        if j == target:
                            frame = item
                self._check()
                result = Frame(
                    frame.data.clone(), frame.pts_seconds, frame.duration_seconds
                )
                success = True
                return result
            finally:
                if not success:
                    self._reset()
