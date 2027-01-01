"""Scope media reads to trusted catalog entries before invoking a decoder or model."""

from __future__ import annotations

import base64
import hashlib
import json
import math
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from threading import RLock

from ._native import fingerprint, plan_batches
from .catalog import pipeline_fingerprint
from .corpus import _events
from .errors import FrameIndexError, RequestError
from .index import file_token
from .remote import GCSReader


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _json(value):
    return json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def _view(images, crop, max_side):
    """Validate picture options. None means native pixels."""
    if crop is None and max_side is None:
        return None
    if not images:
        raise RequestError("crop and max_side only apply when images are requested")
    if crop is not None:
        crop = list(crop)
        if (
            len(crop) != 4
            or any(type(x) is not int for x in crop)
            or not (0 <= crop[0] < crop[2] and 0 <= crop[1] < crop[3])
        ):
            raise RequestError(
                "crop must be four integers [left, top, right, bottom] in source "
                "pixels with left < right and top < bottom"
            )
    if max_side is not None and (type(max_side) is not int or max_side < 1):
        raise RequestError("max_side must be a positive integer")
    return [crop, max_side]


def _render(image, view):
    """Crop in source pixels, then shrink so the longest side fits. Never enlarge."""
    import torch

    height, width = image.shape[1:]
    crop, max_side = view
    x0, y0, x1, y1 = crop or (0, 0, width, height)
    if x1 > width or y1 > height:
        raise RequestError(
            f"crop {crop} extends past the {width}x{height} frame "
            "(coordinates are left, top, right, bottom)"
        )
    image = image[:, y0:y1, x0:x1]
    longest = max(image.shape[1:])
    if max_side is not None and longest > max_side:
        size = [max(1, round(n * max_side / longest)) for n in image.shape[1:]]
        image = (
            torch.nn.functional.interpolate(
                image[None].float(),
                size,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )[0]
            .round()
            .clamp(0, 255)
            .to(torch.uint8)
        )
    return image, {
        "width": image.shape[2],
        "height": image.shape[1],
        "crop": [x0, y0, x1, y1],
    }


class Investigator:
    """Frame evidence for one trusted site and an explicit camera allowlist.

    The operator supplies a corpus, credentials and optional frame-local model.
    The caller can select catalog IDs and times, never arbitrary URIs or paths.
    Use one instance per trust domain. Calls sharing a decoder are serialized.
    """

    def __init__(
        self,
        corpus,
        *,
        site,
        cameras,
        detector=None,
        cache=None,
        tracks=None,
        event_log=None,
        hot_indexes=None,
        credentials=None,
        packet_maps=None,
        batch_size=8,
        max_frames=512,
        max_readers=8,
        max_sources=256,
        executor=None,
    ):
        import torch
        import torchcodec
        from torchcodec._core import get_ffmpeg_library_versions

        if not site or isinstance(cameras, str):
            raise ValueError("Provide a site and a camera list")
        self.cameras = tuple(dict.fromkeys(cameras))
        if not self.cameras or not all(isinstance(x, str) and x for x in self.cameras):
            raise ValueError("An explicit nonempty camera list is required")
        if any(
            type(v) is not int or v < 1
            for v in (batch_size, max_frames, max_readers, max_sources)
        ):
            raise ValueError("Limits must be positive integers")
        self.corpus, self.site, self.tracks = corpus, site, tracks
        self.hot_indexes = hot_indexes
        self.event_log = Path(event_log).resolve(strict=True) if event_log else None
        self._detector, self._cache = detector, cache
        self._credentials, self._maps = credentials, dict(packet_maps or {})
        self._batch, self._max_frames, self._max_readers = (
            batch_size,
            max_frames,
            max_readers,
        )
        self._executor, self._max_sources = executor, max_sources
        self._readers = OrderedDict()
        # File tokens whose digest the owner of this instance already checked.
        self._verified = {}
        self._lock = RLock()
        self._counts = {"decoded": 0, "inferred": 0, "reused": 0, "opened": 0}
        self._model = (
            None
            if detector is None
            else pipeline_fingerprint(**detector.identity(batch_size=batch_size))
        )
        self._format = _digest(
            _json(
                [
                    "fq-evidence-1",
                    str(torch.__version__),
                    torchcodec.__version__,
                    get_ffmpeg_library_versions(),
                    batch_size,
                ]
            )
        )

    @property
    def stats(self):
        with self._lock:
            return self._counts.copy()

    @property
    def active(self):
        """Number of open decoders."""
        with self._lock:
            return len(self._readers)

    def extent(self, source_id):
        """Frame count and seconds of a recording whose decoder is open."""
        with self._lock:
            for s, (decoder, _, _, origin) in self._readers.items():
                if s.source_id == source_id:
                    return len(decoder), decoder.metadata.end_stream_seconds - origin
        raise ValueError("Recording is not open")

    def _scope(self, start_us, end_us):
        rows = self.corpus.find(
            self.site,
            start_us,
            end_us,
            list(self.cameras),
            executor=self._executor,
            max_results=self._max_sources,
        )
        if len(rows) > self._max_sources:
            raise RequestError("Too many recordings. Narrow the investigation interval")
        return {row.source_id: row for row in rows}

    def segments(self, start_us, end_us):
        """Discover overlapping recordings without exposing storage paths."""
        return [
            {
                "source_id": s.source_id,
                "camera": s.camera,
                "generation": s.generation,
                "start_us": s.start_us,
                "end_us": s.end_us,
            }
            for s in self._scope(start_us, end_us).values()
        ]

    def _drop(self, s):
        _, stream, _, _ = self._readers.pop(s)
        if stream is not None:
            stream.close()

    def events(self, start_us, end_us, kind):
        """Look up indexed telemetry events on permitted recordings without opening video."""
        if self.event_log is None:
            raise RequestError("No event log configured")
        return _events(
            self.event_log,
            self._scope(start_us, end_us).values(),
            start_us,
            end_us,
            kind,
            self._max_frames,
        )

    def close(self):
        with self._lock:
            for s in list(self._readers):
                self._drop(s)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _reader(self, s, ids, token):
        from torchcodec.decoders import VideoDecoder

        if s in self._readers:
            if self._readers[s][2] != token:
                self._drop(s)
                raise RuntimeError("Video changed during investigation")
            self._readers.move_to_end(s)
            return self._readers[s]
        mapping = self._maps.get(s.source_id)
        stream = None
        if token is None:
            if mapping is None:
                stream = GCSReader(
                    s.uri, generation=s.generation, credentials=self._credentials
                )
            else:
                if mapping.uri != s.uri or mapping.generation != s.generation:
                    raise ValueError("Frame map is for a different object version")
                stream = mapping.reader(ids, credentials=self._credentials)
        elif (
            self._verified.get(s) != token
            and bytes(fingerprint(Path(s.uri))).hex() != s.generation
        ):
            raise ValueError("Local content differs from catalog generation")
        try:
            decoder = VideoDecoder(
                stream if stream is not None else Path(s.uri),
                dimension_order="NCHW",
                device="cpu",
                num_ffmpeg_threads=2,
                seek_mode="exact",
                custom_frame_mappings=mapping.mapping
                if stream is not None and mapping
                else None,
            )
            origin = decoder.metadata.begin_stream_seconds
            if origin is None or not math.isfinite(origin):
                raise ValueError("Missing video time origin")
            if token is not None and file_token(Path(s.uri)) != token:
                raise RuntimeError("Video changed during open")
        except Exception:
            if stream is not None:
                stream.close()
            raise
        if len(self._readers) >= self._max_readers:
            self._drop(next(iter(self._readers)))
        self._readers[s] = (decoder, stream, token, origin)
        self._counts["opened"] += 1
        return self._readers[s]

    def _budget(self, count, images):
        limit = min(self._max_frames, 8) if images else self._max_frames
        if count > limit:
            kind = "images" if images else "frames"
            raise RequestError(
                f"Requested {count} {kind}. One call returns at most {limit}"
            )

    def inspect(
        self,
        start_us,
        end_us,
        frames,
        *,
        detect=False,
        images=False,
        crop=None,
        max_side=None,
    ):
        """Read zero-based IDs per source. Keep duplicates and return exact PTS and RGB receipts.

        Pictures hold native pixels unless crop or max_side is set. rgb_sha256
        always describes the complete source frame.
        """
        if detect and self._detector is None:
            raise RequestError("No detector configured")
        view = _view(images, crop, max_side)
        if not frames or any(not ids for ids in frames.values()):
            raise RequestError("Request at least one frame for each recording")
        self._budget(sum(map(len, frames.values())), images)
        sources = self._scope(start_us, end_us)
        if unknown := sorted(frames.keys() - sources.keys()):
            # Same text for a forbidden and a nonexistent source.
            raise RequestError(
                f"No recording named {unknown[0]!r} in this scope and interval. "
                "List recordings for valid names"
            )
        if any(
            type(i) is not int or not 0 <= i < 2**63
            for ids in frames.values()
            for i in ids
        ):
            raise RequestError("Frame numbers must be nonnegative integers")
        with self._lock:
            return {
                key: self._inspect(
                    sources[key], ids, start_us, end_us, detect, images, view
                )
                for key, ids in frames.items()
            }

    def at_times(
        self,
        times_us,
        *,
        cameras=None,
        detect=False,
        images=False,
        crop=None,
        max_side=None,
    ):
        """Gather all overlapping views for each global timestamp, including explicit gaps."""
        times = list(times_us)
        names = self.cameras if cameras is None else tuple(dict.fromkeys(cameras))
        if not times or any(type(t) is not int for t in times):
            raise RequestError("Expected one or more times in integer microseconds")
        if not names or not set(names) <= set(self.cameras):
            raise RequestError(f"Permitted cameras: {', '.join(self.cameras)}")
        if detect and self._detector is None:
            raise RequestError("No detector configured")
        view = _view(images, crop, max_side)
        self._budget(len(times) * len(names), images)
        sources = self._scope(min(times), max(times) + 1)
        results = [{camera: [] for camera in names} for _ in times]
        routes = {}
        count = 0
        for key, s in sources.items():
            if s.camera not in names:
                continue
            positions = [j for j, t in enumerate(times) if s.start_us <= t < s.end_us]
            count += len(positions)
            self._budget(count, images)
            if positions:
                routes[key] = positions
        with self._lock:
            for key, positions in routes.items():
                s = sources[key]
                offsets = [times[j] - s.start_us for j in positions]
                views = self._inspect(
                    s, offsets, s.start_us, s.end_us, detect, images, view, by_time=True
                )
                for j, row in zip(positions, views, strict=True):
                    results[j][s.camera].append(row)
        return results

    def _inspect(
        self, s, ids, start_us, end_us, detect, images, view, *, by_time=False
    ):
        from torchvision.io import encode_png

        remote = s.uri.startswith("gs://")
        token = None if remote else file_token(Path(s.uri))
        # Include the complete immutable source and projection identity, including
        # local file identity. A changed file cannot reuse an earlier receipt.
        key = _digest(
            _json(
                [
                    self._format,
                    s.source_id,
                    s.site,
                    s.camera,
                    s.uri,
                    s.generation,
                    s.start_us,
                    s.end_us,
                    token,
                    self._model if detect else None,
                    images,
                    by_time,
                    # Native pictures keep the identity of earlier receipts.
                    *([view] if view else []),
                ]
            )
        )
        rows = {}
        missing = []
        unique = sorted(set(ids))
        stored = (
            self._cache.get_many([f"{key}/{i}" for i in unique])
            if self._cache is not None
            else [None] * len(unique)
        )
        for i, data in zip(unique, stored, strict=True):
            if data is None:
                missing.append(i)
            else:
                rows[i] = json.loads(data)
                self._counts["reused"] += 1
        if missing:
            decoder, _, _, origin = self._reader(s, [] if by_time else missing, token)
            if not by_time and missing[-1] >= len(decoder):
                raise FrameIndexError(
                    f"Frame {missing[-1]} is out of range. {s.source_id} has "
                    f"{len(decoder)} frames, numbered 0 to {len(decoder) - 1}"
                )
            end = decoder.metadata.end_stream_seconds
            if by_time and end is not None and origin + missing[-1] / 1e6 >= end:
                # The decoder is healthy. Do not let it fail and be reopened.
                raise RequestError("No presentation interval covers requested time")
            for batch, _ in plan_batches([missing], self._batch):
                try:
                    if by_time:
                        fb = decoder.get_frames_played_at(
                            [origin + i / 1e6 for i in batch]
                        )
                    elif batch[-1] - batch[0] + 1 == len(batch):
                        fb = decoder.get_frames_in_range(batch[0], batch[-1] + 1)
                    else:
                        fb = decoder.get_frames_at(batch)
                except RuntimeError:
                    # A failed decoder can return a later frame on the next call.
                    self._drop(s)
                    raise
                self._counts["decoded"] += len(batch)
                for i, image, pts, duration in zip(
                    batch,
                    fb.data,
                    fb.pts_seconds.tolist(),
                    fb.duration_seconds.tolist(),
                    strict=True,
                ):
                    rgb = image.permute(1, 2, 0).contiguous().numpy()
                    row = {
                        "source_id": s.source_id,
                        "generation": s.generation,
                        "camera": s.camera,
                        "site": s.site,
                        "frame": None if by_time else i,
                        "pts": pts,
                        "duration": duration,
                        "time_us": s.start_us + round((pts - origin) * 1e6),
                        "rgb_sha256": _digest(rgb),
                        "height": rgb.shape[0],
                        "width": rgb.shape[1],
                    }
                    if (
                        not max(start_us, s.start_us)
                        <= row["time_us"]
                        < min(end_us, s.end_us)
                    ):
                        raise RequestError(
                            "Frame outside the requested investigation interval"
                        )
                    if by_time:
                        row["requested_us"] = s.start_us + i
                        if (
                            not row["time_us"]
                            <= row["requested_us"]
                            < s.start_us + math.ceil((pts + duration - origin) * 1e6)
                        ):
                            raise RequestError(
                                "No presentation interval covers requested time"
                            )
                    if images:
                        if view:
                            image, row["image"] = _render(image, view)
                        row["png_base64"] = base64.b64encode(
                            encode_png(image.contiguous(), compression_level=1).numpy()
                        ).decode("ascii")
                    rows[i] = row
                if detect:
                    for i, pred in zip(batch, self._detector(fb.data), strict=True):
                        rows[i].update(model=self._model, detections=pred)
                    self._counts["inferred"] += len(batch)
        if not remote and file_token(Path(s.uri)) != token:
            raise RuntimeError("Video changed during investigation")
        if any(
            not max(start_us, s.start_us) <= r["time_us"] < min(end_us, s.end_us)
            for r in rows.values()
        ):
            raise RequestError("Frame outside the requested investigation interval")
        if self._cache is not None:
            self._cache.put_many([(f"{key}/{i}", _json(rows[i])) for i in missing])
        if self.hot_indexes is not None:
            self.hot_indexes.observe(s)
        return [deepcopy(rows[i]) for i in ids]

    def nearest(self, start_us, end_us, source_id, query, *, k=1, radius=0):
        """Exact RGB matches across a previously promoted recording."""
        if (
            self.hot_indexes is None
            or type(k) is not int
            or not 1 <= k <= self._max_frames
        ):
            raise RequestError("No search pool or invalid result limit")
        s = self._scope(start_us, end_us).get(source_id)
        if s is None or start_us > s.start_us or end_us < s.end_us:
            raise RequestError("Search requires a complete permitted recording")
        index = self.hot_indexes.open(s)
        if index is None:
            raise RequestError("Recording has no available index")
        return [
            {
                "source_id": source_id,
                "generation": s.generation,
                "frame": i,
                "sad": distance,
            }
            for distance, i in index.nearest(query, k=k, radius=radius)
        ]

    def search_tracks(
        self, start_us, end_us, embedding, *, k=5, label=None, verify=None
    ):
        """Rank scoped observations, optionally checking each candidate before selecting k."""
        if self.tracks is None or not 1 <= k <= self._max_frames:
            raise RequestError("Missing track index or invalid result limit")
        return self.tracks.search(
            embedding,
            k=k,
            label=label,
            start_us=start_us,
            end_us=end_us,
            source_ids=list(self._scope(start_us, end_us)),
            verify=verify,
        )

    def related_views(self, start_us, end_us, track_id, *, max_gap_us, min_score):
        """Return scoped cross-camera candidates, including ambiguous links."""
        if self.tracks is None:
            raise RequestError("No track index configured")
        hits = self.tracks.links(
            track_id,
            start_us=start_us,
            end_us=end_us,
            max_gap_us=max_gap_us,
            min_score=min_score,
            source_ids=list(self._scope(start_us, end_us)),
        )
        if len(hits) > self._max_frames:
            raise RequestError("Narrow the association interval")
        return hits
