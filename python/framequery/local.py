"""Open ordinary video files without a catalog. Times are seconds from the first frame."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from threading import RLock

from ._native import fingerprint
from .corpus import Segment
from .errors import RequestError
from .index import file_token
from .investigate import Investigator

_TEXT = frozenset(b"\t\n\r" + bytes(range(0x20, 0x7F)))


def _container(head):
    """Recognize supported files by content.

    FFmpeg also accepts playlists, which can name other files and addresses, so
    only binary containers pass. An MP4 box starts with a 32-bit size. Refuse one
    made only of text, such as "<!--", which can open an XML manifest.
    """
    return (
        (
            head[4:8] in {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"}
            and not _TEXT.issuperset(head[:4])
        )
        or head[:4] == b"\x1aE\xdf\xa3"
        or (head[:4] == b"RIFF" and head[8:12] == b"AVI ")
        or head[:6] in {b"GIF87a", b"GIF89a"}
    )


def _scan(path):
    """Read presentation times from packets, without decoding.

    Stored frame durations are unreliable in variable-rate recordings. A frame
    stays on screen until the next timestamp.
    """
    import av

    with av.open(str(path)) as container:
        stream = container.streams.best("video")
        if stream is None:
            raise RequestError(f"{path} has no video stream")
        avi = container.format.name == "avi"
        if avi and stream.codec_context.has_b_frames:
            raise RequestError(
                f"{path} is an AVI with reordered frames and no reliable times. "
                "Re-encode it to MP4 with ffmpeg, not -c copy, which keeps the "
                "wrong times"
            )
        base = stream.time_base
        # The final packet of a demux is an empty flush marker.
        # AVI stores decode times only. Without reordering they are the display
        # times, whereas presentation times derived for H.264 can be a frame late.
        packets = [
            (packet.dts if avi else packet.pts, packet.is_keyframe)
            for packet in container.demux(stream)
            if not packet.is_discard and (packet.size or packet.pts is not None)
        ]
        stamps = [pts for pts, _ in packets]
        if missing := stamps.count(None):
            raise RequestError(
                f"{path} has {missing} packets with no timestamp. "
                "Re-encode it with ffmpeg"
            )
        packets.sort()
        stamps.sort()
        if not stamps:
            raise RequestError(f"{path} has no video frames")
        return (
            [round((pts - stamps[0]) * base * 1_000_000) for pts in stamps],
            stream.codec_context.name,
            bool(container.streams.audio),
            [i for i, (_, key) in enumerate(packets) if key],
        )


@contextmanager
def _decoding(path):
    """Report decoder failures on a file the caller already named."""
    try:
        yield
    except RuntimeError as exc:
        reason = str(exc).strip().split("\n")[0][:200]
        raise RequestError(f"Cannot decode {path}: {reason}") from exc


def _same_time(a, b):
    """Allow for rounding of floating-point seconds to microseconds."""
    return abs(a - b) <= 2


class _Single:
    """The part of Corpus that Investigator needs, for one segment."""

    def __init__(self, segment):
        self._segment = segment

    def find(self, *_, **__):
        return [self._segment]


@dataclass
class _Video:
    info: dict
    token: tuple
    times_us: list
    keys: list
    end_us: int
    agent: Investigator
    text: object = None  # What text search has read so far.

    def close(self):
        """Release decoders. They open again when needed."""
        self.agent.close()
        if self.text is not None:
            self.text.close()

    def span(self, start_s, end_s):
        """Check a time range in seconds and return it in microseconds."""
        limit = self.end_us
        start = 0 if start_s is None else start_s
        end = limit / 1e6 if end_s is None else end_s
        if not (
            type(start) in (int, float)
            and type(end) in (int, float)
            and 0 <= start < limit / 1e6
            and start < end
        ):
            raise RequestError(
                "start_s must be at least 0, before end_s and below the "
                f"duration, {limit / 1e6} s"
            )
        start = round(start * 1e6)
        return start, max(start + 1, round(min(end, limit / 1e6) * 1e6))


class LocalVideos:
    """Look at video files under allowed folders, by time or display index.

    Relative paths start at the first folder. Each version of a file is hashed
    once, and every reply cites that hash. Calls are serialized.
    """

    def __init__(self, roots=(".",), *, max_open=8):
        if isinstance(roots, (str, Path)):
            roots = [roots]
        self._roots = [Path(r).resolve(strict=True) for r in roots]
        if not self._roots or not all(r.is_dir() for r in self._roots):
            raise ValueError("Provide at least one folder")
        if type(max_open) is not int or max_open < 1:
            raise ValueError("max_open must be a positive integer")
        self._max_open = max_open
        self._videos = OrderedDict()
        self._lock = RLock()

    @property
    def decoders(self):
        """Number of files with an open decoder."""
        with self._lock:
            return sum(v.agent.active for v in self._videos.values())

    def _resolve(self, path):
        try:
            full = (self._roots[0] / path).resolve()
        except (OSError, RuntimeError, ValueError, TypeError):
            raise RequestError("Expected the path of a video file") from None
        if not any(full.is_relative_to(r) for r in self._roots):
            folders = ", ".join(map(str, self._roots))
            raise RequestError(
                f"{path} is outside the allowed folders ({folders}). "
                "Restart the server with --root FOLDER to allow another one"
            )
        try:
            exists = full.exists()
        except OSError as exc:
            raise RequestError(f"Cannot open {path}: {exc.strerror}") from None
        if not exists:
            raise RequestError(f"No such file: {full}")
        if not full.is_file():
            raise RequestError(f"{full} is not a file")
        return full

    def _load(self, path):
        import av

        token = file_token(path)
        with path.open("rb") as f:
            if not _container(f.read(16)):
                raise RequestError(
                    f"{path} is not a supported video. "
                    "Use MP4, MOV, WebM, MKV, AVI or GIF, or convert it with ffmpeg"
                )
        try:
            times, codec, audio, keys = _scan(path)
        except av.error.FFmpegError as exc:
            raise RequestError(f"Cannot read {path}: {exc.strerror}") from None
        key, digest = str(path), bytes(fingerprint(path)).hex()
        # The true end is known only after the decoder opens.
        segment = Segment(key, key, digest, "local", key, 0, 2**62)
        agent = Investigator(_Single(segment), site="local", cameras=[key])
        # Reopening a decoder need not hash an unchanged file again.
        agent._verified[segment] = token
        try:
            with _decoding(path):
                first = agent.inspect(0, 2**62, {key: [0]})[key][0]
                count, seconds = agent.extent(key)
            if count != len(times):
                raise RequestError(
                    f"Cannot index {path}: {len(times)} packets, {count} frames"
                )
            if not _same_time(first["time_us"], 0):
                raise RequestError(
                    f"Cannot index {path}: the first picture is not at the start. "
                    "Re-encode it with ffmpeg"
                )
            if file_token(path) != token:
                raise RequestError(f"{path} is still being written. Try again")
        except BaseException:
            agent.close()
            raise
        end = max(round(seconds * 1e6), times[-1] + 1)
        gaps = [b - a for a, b in pairwise(times)]
        info = {
            "path": key,
            "sha256": digest,
            "duration_s": end / 1e6,
            "frames": count,
            "fps": round(len(gaps) * 1e6 / times[-1], 3) if times[-1] else None,
            "variable_frame_rate": bool(gaps) and max(gaps) > 1.5 * min(gaps),
            "width": first["width"],
            "height": first["height"],
            "codec": codec,
            "audio": audio,
        }
        return _Video(info, token, times, keys, end, agent)

    def _get(self, path, *, refresh):
        full = self._resolve(path)
        video = self._videos.get(full)
        if video is not None and file_token(full) != video.token:
            self._videos.pop(full).close()
            video = None
            if not refresh:
                raise RequestError(
                    f"{full} changed since it was opened, so earlier times and frame "
                    "numbers may not apply. Call again to read the new version"
                )
        if video is None:
            video = self._videos[full] = self._load(full)
        self._videos.move_to_end(full)
        # Keep timestamps for every file, and decoders only for recent ones.
        for old in list(self._videos.values())[: -self._max_open]:
            old.close()
        return video

    def open(self, path):
        """Describe a file, rereading it if it changed."""
        with self._lock:
            return dict(self._get(path, refresh=True).info)

    def look(self, path, *, times_s=None, frames=None, crop=None, max_side=None):
        """Return up to eight pictures as rows with PNG bytes in base64.

        Give times in seconds or zero-based frame numbers. A time selects the
        frame on screen at that moment. Opening the file first is optional.
        """
        times_s = None if times_s is None else list(times_s)
        frames = None if frames is None else list(frames)
        if bool(times_s) == bool(frames):
            raise RequestError("Provide either times_s or frames, with at least one")
        with self._lock:
            video = self._get(path, refresh=False)
            key, end = video.info["path"], video.end_us
            if times_s:
                if not all(
                    type(t) in (int, float)
                    and 0 <= t <= end / 1e6
                    and round(t * 1e6) < end
                    for t in times_s
                ):
                    raise RequestError(
                        f"times_s must be at least 0 and below the duration, {end / 1e6} s"
                    )
                ids = [
                    bisect_right(video.times_us, round(t * 1e6)) - 1 for t in times_s
                ]
            else:
                ids, count = frames, len(video.times_us)
                if not all(type(i) is int and 0 <= i < count for i in ids):
                    raise RequestError(
                        f"{key} has {count} frames, numbered 0 to {count - 1}"
                    )
            for i in ids:
                near = video.times_us[max(0, i - 1) : i + 2]
                if near.count(video.times_us[i]) > 1:
                    raise RequestError(
                        f"Frame {i} and a neighbor share one timestamp, so the decoder "
                        "cannot tell them apart. Choose another frame"
                    )
            with _decoding(key):
                rows = video.agent.inspect(
                    0, end, {key: ids}, images=True, crop=crop, max_side=max_side
                )[key]
            for row in rows:
                if not _same_time(row["time_us"], video.times_us[row["frame"]]):
                    video.agent.close()
                    raise RequestError(
                        f"Cannot decode {key}: frame {row['frame']} came back with "
                        "another frame's time. The file may be damaged"
                    )
        output = []
        for n, row in enumerate(rows):
            item = {"frame": row["frame"], "time_s": video.times_us[row["frame"]] / 1e6}
            if times_s:
                item["requested_s"] = times_s[n]
            for field in ("width", "height", "rgb_sha256", "image", "png_base64"):
                if field in row:
                    item[field] = row[field]
            output.append(item)
        return {"path": key, "sha256": video.info["sha256"], "frames": output}

    def overview(self, path, *, start_s=None, end_s=None, tiles=12):
        """Summarize a file or a time range: changes, still stretches and a contact sheet.

        The range includes the picture shown at end_s. Each call reads a limited
        number of frames, and examined says whether that was all of them. A long
        range may use key frames only, or end early at stopped_at_s.
        """
        from . import overview

        if type(tiles) is not int or not 1 <= tiles <= overview.MAX_TILES:
            raise RequestError(f"tiles must be from 1 to {overview.MAX_TILES}")
        with self._lock:
            video = self._get(path, refresh=False)
            info = video.info
            start, end = video.span(start_s, end_s)
            full = Path(info["path"])
            body = overview.summarize(
                full,
                video.times_us,
                video.keys,
                (info["width"], info["height"]),
                start,
                end,
                tiles,
            )
            if file_token(full) != video.token:
                raise RequestError(f"{full} changed while it was read. Call again")
            return {**info, **body}

    def find_text(self, path, text, *, start_s=None, end_s=None):
        """Find when and where text is on screen, by reading the pictures.

        Each call reads for a limited time and keeps the result while the file is
        unchanged. If complete is false, unread lists what is left, and the same
        call continues. Needs the text extra.
        """
        from . import text as reading

        if type(text) is not str or not reading.normalize(text) or len(text) > 200:
            raise RequestError("text must have 1 to 200 characters, not only spaces")
        with self._lock:
            video = self._get(path, refresh=False)
            info = video.info
            start, end = video.span(start_s, end_s)
            full = Path(info["path"])
            if video.text is None:
                size = info["width"], info["height"]
                video.text = reading.TextIndex(full, video.times_us, video.end_us, size)
            body = video.text.search(text, start, end)
            if file_token(full) != video.token:
                raise RequestError(f"{full} changed while it was read. Call again")
            return {
                "path": info["path"],
                "sha256": info["sha256"],
                "range_s": [start / 1e6, end / 1e6],
                **body,
            }

    def close(self):
        with self._lock:
            while self._videos:
                self._videos.popitem()[1].close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
