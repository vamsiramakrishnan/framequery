"""Demand-driven materialization for exact, bounded CPU video reads."""

import operator
from collections import OrderedDict
from pathlib import Path
from threading import Lock

from .index import file_token


def _long_gops(decoder):
    """Optional hint from TorchCodec's existing exact-seek map. Never scan again."""
    try:
        count = len(decoder._get_key_frame_indices())
    except (AttributeError, TypeError, ValueError, RuntimeError, OSError):
        return False
    return count > 0 and len(decoder) > 4 * count


class AdaptiveReader:
    """Persistent CPU decoder with a byte-bounded LRU of projected frames.

    Cold reads decode only requested IDs and use vacant slots. A group becomes
    hot after separate calls miss in it. A hot group can evict older rows and
    fills its remaining holes only from vacant capacity. Hits never trigger
    speculation. By default prefetch requires a known mean GOP longer than
    four frames. Set prefetch=True or False to override the keyframe heuristic.
    Groups are aligned display-index intervals, independent of keyframes.
    The source must remain immutable for this reader.

    The budget includes stored RGB bytes and two float64 times per frame.
    Python metadata, transient decode batches and caller outputs are separate.
    """

    def __init__(
        self,
        path,
        *,
        region=None,
        cache_bytes=32 << 20,
        group_size=16,
        promote_after=2,
        threads=2,
        prefetch="auto",
    ):
        if type(prefetch) is not bool and prefetch != "auto":
            raise ValueError("prefetch must be 'auto', True or False")
        if type(cache_bytes) is not int or cache_bytes < 0:
            raise ValueError("cache_bytes must be a nonnegative integer")
        for x in (group_size, promote_after, threads):
            if type(x) is not int or x <= 0:
                raise ValueError(
                    "group_size, promote_after and threads must be positive integers"
                )
        self._path = Path(path).resolve(strict=True)
        self._token = file_token(self._path)
        self._lock = Lock()
        self._threads = threads
        self._decoder = self._open()
        self._n = len(self._decoder)
        meta = self._decoder.metadata
        if meta.num_frames_from_header not in (None, 0, self._n):
            raise ValueError("Container and decoded frame counts disagree")
        w, h = meta.width, meta.height
        l, t, r, b = (
            (0, 0, w, h) if region is None else tuple(map(operator.index, region))
        )
        if not self._n or not (0 <= l < r <= w and 0 <= t < b <= h):
            raise ValueError("Empty source or region outside frame")
        self._crop = (slice(t, b), slice(l, r))
        self._shape = h, w, 3
        self._out = b - t, r - l, 3
        self._step = max(1, min(64, (48 << 20) // (h * w * 3)))
        self._frame_bytes = (r - l) * (b - t) * 3 + 16
        self._capacity = cache_bytes // self._frame_bytes
        self._prefetch = bool(self._capacity) and (
            _long_gops(self._decoder) if prefetch == "auto" else prefetch
        )
        self._size = group_size
        self._threshold = promote_after
        self._rows = OrderedDict()
        self._history = OrderedDict()
        self._counts = dict.fromkeys(
            (
                "hits",
                "misses",
                "decoded_frames",
                "prefetched_frames",
                "promotions",
                "evictions",
            ),
            0,
        )

    def _open(self):
        from torchcodec.decoders import VideoDecoder

        decoder = VideoDecoder(
            self._path,
            dimension_order="NHWC",
            device="cpu",
            seek_mode="exact",
            num_ffmpeg_threads=self._threads,
        )
        self._check()
        return decoder

    def _check(self):
        if file_token(self._path) != self._token:
            raise RuntimeError("Video changed, reopen the reader")

    def __len__(self):
        return self._n

    @property
    def frame_shape(self):
        """Height, width and channel count after cropping."""
        return self._out

    @property
    def stats(self):
        """Count hits and misses once per distinct requested ID in each call."""
        with self._lock:
            return {
                **self._counts,
                "prefetch_enabled": self._prefetch,
                "retained_bytes": len(self._rows) * self._frame_bytes,
            }

    def _plan(self, missing):
        # Reserve every demanded row first. Speculation may never evict.
        vacant = self._capacity - len(self._rows) - len(missing)
        hot = set()
        decode = set(missing)
        if self._capacity:
            for group in dict.fromkeys(i // self._size for i in missing):
                count = self._history.pop(group, 0) + 1
                if count < self._threshold:
                    self._history[group] = count
                    # A long sparse traversal should not leave unbounded metadata.
                    if len(self._history) > 4096:
                        self._history.popitem(last=False)
                    continue
                hot.add(group)
                start = group * self._size
                stop = min(start + self._size, self._n)
                if self._prefetch and vacant > 0 and stop - start <= self._capacity:
                    extra = [
                        i
                        for i in range(start, stop)
                        if i not in self._rows and i not in decode
                    ]
                    if len(extra) <= vacant:
                        vacant -= len(extra)
                        decode.update(extra)
        return sorted(decode), hot

    def get_frames_at(self, ids):
        """Return independent NHWC uint8 RGB and float64 timing in request order."""
        import numpy as np
        import torch
        from torchcodec import FrameBatch

        positions = {}
        n = 0
        for value in ids:
            i = operator.index(value)
            if isinstance(value, bool) or not 0 <= i < self._n:
                raise IndexError("Frame outside video")
            positions.setdefault(i, []).append(n)
            n += 1

        rgb = np.empty((n, *self._out), dtype=np.uint8)
        times = np.empty((2, n), dtype=np.float64)
        with self._lock:
            self._check()
            missing = []
            for i, dest in positions.items():
                if i not in self._rows:
                    missing.append(i)
                    continue
                self._rows.move_to_end(i)
                frame, pts, dur = self._rows[i]
                for j in dest:
                    rgb[j], times[0, j], times[1, j] = frame, pts, dur

            decode, hot = self._plan(missing)
            try:
                evicted = self._fill(decode, hot, positions, rgb, times)
                self._check()
            except Exception:
                # A failed decoder may have advanced and published partial groups.
                self._rows.clear()
                self._history.clear()
                self._decoder = None
                raise
            self._counts["hits"] += len(positions) - len(missing)
            self._counts["misses"] += len(missing)
            self._counts["decoded_frames"] += len(decode)
            self._counts["prefetched_frames"] += len(decode) - len(missing)
            self._counts["promotions"] += len(hot)
            self._counts["evictions"] += evicted
        return FrameBatch(
            torch.from_numpy(rgb),
            torch.from_numpy(times[0]),
            torch.from_numpy(times[1]),
        )

    def _fill(self, decode, hot, positions, rgb, times):
        import numpy as np

        evicted = 0
        for offset in range(0, len(decode), self._step):
            ids = decode[offset : offset + self._step]
            if self._decoder is None:
                self._decoder = self._open()
            if ids[-1] - ids[0] + 1 == len(ids):
                batch = self._decoder.get_frames_in_range(ids[0], ids[-1] + 1)
            else:
                batch = self._decoder.get_frames_at(ids)
            pixels = batch.data.numpy()
            if pixels.shape != (len(ids), *self._shape) or pixels.dtype != np.uint8:
                raise ValueError("Incomplete batch or changed frame format")
            y, x = self._crop
            for i, frame, pts, dur in zip(
                ids,
                pixels[:, y, x],
                batch.pts_seconds.numpy(),
                batch.duration_seconds.numpy(),
                strict=True,
            ):
                for j in positions.get(i, ()):
                    rgb[j], times[0, j], times[1, j] = frame, pts, dur
                if len(self._rows) >= self._capacity:
                    if i // self._size not in hot:
                        continue
                    self._rows.popitem(last=False)
                    evicted += 1
                # Never retain views pinning the caller's output or a full decode batch.
                self._rows[i] = (frame.copy(), pts, dur)
        return evicted
