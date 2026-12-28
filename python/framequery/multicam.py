"""Compile synchronized telemetry requests into one sorted union per video."""

from __future__ import annotations

import itertools
from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from math import isfinite
from typing import TYPE_CHECKING, Any

from ._native import plan_batches
from .execution import _integer

if TYPE_CHECKING:
    from torchcodec import FrameBatch

Stream = tuple[str, str]


@dataclass(frozen=True, slots=True)
class CameraWindow:
    """Sample the listed cameras at explicit episode-clock times, in seconds."""

    episode: str
    cameras: Sequence[str]
    times: Sequence[float]


def _nearest(clock, t, tolerance, key):
    j = bisect_left(clock, t)
    if j and (j == len(clock) or t - clock[j - 1] <= clock[j] - t):
        j -= 1
    if abs(clock[j] - t) > tolerance:
        raise ValueError(f"No frame within {tolerance}s of {t}s in {key}")
    return j


class MultiCameraPlan:
    """Bounded decoder batches with stable output order and no implicit time clipping.

    Both mappings use (episode, camera) keys. Timelines must contain true
    display-order PTS in seconds. With calibrated offsets, the common episode
    time equals the video's PTS plus its offset. Ties choose the earlier frame.
    Reader objects must expose get_frames_at(ids) and return a FrameBatch.
    """

    def __init__(
        self,
        timelines: Mapping[Stream, Sequence[float]],
        windows: Sequence[CameraWindow],
        *,
        tolerance: float,
        batch_size: int = 64,
        offsets: Mapping[Stream, float] | None = None,
    ):
        limit = _integer(batch_size)
        if limit <= 0 or not isfinite(tolerance) or tolerance < 0:
            raise ValueError(
                "Expected positive batch_size and finite nonnegative tolerance"
            )
        offsets = {} if offsets is None else offsets
        if any(k not in timelines or not isfinite(v) for k, v in offsets.items()):
            raise ValueError("Expected finite offsets for known cameras")
        requests = {}
        self._cameras = []
        self._streams = {}
        self.unique_frames = self.requested_frames = 0
        for i, w in enumerate(windows):
            views = tuple(w.cameras)
            times = tuple(map(float, w.times))
            if (
                not w.episode
                or not views
                or isinstance(w.cameras, str)
                or not all(views)
                or len(set(views)) != len(views)
                or not times
                or not all(map(isfinite, times))
            ):
                raise ValueError(
                    "Expected an episode, distinct cameras and finite sample times"
                )
            self._cameras.append(views)
            for camera in views:
                requests.setdefault((w.episode, camera), []).append((i, times))

        for key, spans in requests.items():
            clock = tuple(map(float, timelines[key]))
            if (
                not clock
                or not all(map(isfinite, clock))
                or any(a >= b for a, b in itertools.pairwise(clock))
            ):
                raise ValueError(f"Expected strictly increasing finite PTS in {key}")
            offset = offsets.get(key, 0.0)
            # Flatten destination slots before Rust routing. This keeps the
            # routing table linear even with many tiny windows and small batches.
            ids = []
            slices = []
            for i, times in spans:
                start = len(ids)
                ids.extend(_nearest(clock, t - offset, tolerance, key) for t in times)
                slices.append((i, slice(start, len(ids))))
            batches = []
            for unique, (routes,) in plan_batches([ids], limit):
                positions, src = zip(*sorted(routes), strict=True)
                batches.append((unique, [clock[j] for j in unique], positions, src))
                self.unique_frames += len(unique)
            self.requested_frames += len(ids)
            self._streams[key] = (len(clock), len(ids), slices, batches)

    def read(
        self, readers: Mapping[Stream, Any], *, transform=None
    ) -> list[dict[str, FrameBatch]]:
        """Read each unique row once. An optional transform(key, data) is frame-local."""
        return self._assemble(self._decode(readers, transform))

    def materialize(
        self, readers: Mapping[Stream, Any], *, transform=None
    ) -> Callable[[], list[dict[str, FrameBatch]]]:
        """Decode the projected union once. The returned callable replays independent rows.

        Reader batches and transform outputs must be stable tensors (no reused
        scratch buffer). Release the callable to free the retained payload.
        """
        return partial(self._assemble, tuple(self._decode(readers, transform)))

    def _decode(self, readers, transform):
        import torch

        for key, (n, *_) in self._streams.items():
            reader = readers[key]
            if hasattr(reader, "__len__") and len(reader) != n:
                raise ValueError(f"Timeline length mismatch for {key}")
        for key, (_, _, _, batches) in self._streams.items():
            for ids, expected, _, _ in batches:
                fb = readers[key].get_frames_at(list(ids))
                if (
                    fb.data.ndim != 4
                    or len(fb) != len(ids)
                    or fb.duration_seconds.shape != (len(ids),)
                    or fb.pts_seconds.tolist() != expected
                ):
                    raise ValueError(f"Unexpected frame count or PTS drift for {key}")
                data = fb.data if transform is None else transform(key, fb.data)
                if (
                    not isinstance(data, torch.Tensor)
                    or data.ndim != 4
                    or len(data) != len(ids)
                ):
                    raise ValueError("Transform must return one image per frame")
                yield data, fb.pts_seconds, fb.duration_seconds
                del data, fb

    def _assemble(self, batches_in_order):
        import torch
        from torchcodec import FrameBatch

        rows = iter(batches_in_order)
        results = [dict.fromkeys(views) for views in self._cameras]
        for key, (_, count, slices, batches) in self._streams.items():
            output = None
            for _, _, slots, source in batches:
                fields = next(rows)
                gather = torch.tensor(source, dtype=torch.long, device="cpu")
                if len(batches) == 1:
                    output = tuple(
                        x.index_select(0, gather.to(x.device)) for x in fields
                    )
                else:
                    if output is None:
                        output = tuple(
                            x.new_empty((count, *x.shape[1:])) for x in fields
                        )
                    for dest, x in zip(output, fields, strict=True):
                        if (
                            dest.shape[1:] != x.shape[1:]
                            or dest.dtype != x.dtype
                            or dest.device != x.device
                        ):
                            raise ValueError(f"Inconsistent frame format for {key}")
                        dest[list(slots)] = x.index_select(0, gather.to(x.device))
                del fields
            for i, span in slices:
                results[i][key[1]] = FrameBatch(*(x[span] for x in output))
        return results
