"""Summarize a video in one pass: what changed, when it was still, and a contact sheet.

Frames are compared as small color thumbnails. That hides noise and compression,
and also changes smaller than about 0.4% of the picture, such as typed characters.
"""

from __future__ import annotations

import base64
import os
from itertools import pairwise

import numpy as np

from .errors import RequestError

# Pixels decoded by one call. About 2,400 frames at 1080p, or 15 seconds of work.
SCAN_PIXELS = 5_000_000_000
# Thumbnails held in memory, about 80 MB.
MAX_FRAMES = 12_000
MAX_KEYS = 240
# Fewer key frames than this cannot stand in for a long video.
MIN_KEYS = 8
MAX_TILES = 20
MAX_CHANGES = 20
# Largest contact sheet, in pixels.
SHEET = (1536, 1152)

_THUMB = 64
_LEVELS = (12, 24)  # Color difference, of 255, for a changed cell: clean to noisy.
_AREA = 0.004  # Share of changed cells that counts as a change.
_DISTINCT = 0.01  # Share of changed cells that earns another tile.
_WINDOW = 8  # Neighbors on each side that describe the surrounding motion,
_NEAR_US = 500_000  # when this close. Steps further apart are separate events.
_MERGE_US = 250_000
_STILL_US = 500_000
_BUCKETS = 20
_LABEL, _PAD = 22, 3


def choose(first, stop, pixels, keys):
    """Pick display indices within a fixed amount of decoding.

    Returns the indices and whether they are consecutive. Long ranges use key
    frames, which decode alone. Without enough of them, take a complete prefix.
    """
    limit = max(2, min(MAX_FRAMES, SCAN_PIXELS // pixels))
    if stop - first <= limit:
        return list(range(first, stop)), True
    inside = [k for k in keys if first < k < stop - 1]
    if len(inside) < MIN_KEYS:
        return list(range(first, first + limit)), True
    if len(inside) > MAX_KEYS:
        picks = np.linspace(0, len(inside) - 1, MAX_KEYS).round().astype(int)
        inside = [inside[i] for i in picks]
    return [first, *inside, stop - 1], False


class Reader:
    """Decode frames at one small size, checking each against the packet index."""

    def __init__(self, path, times_us):
        self._path, self._times = path, times_us

    def read(self, ids, size, *, consecutive=False, batch=64):
        """Yield NHWC uint8 batches for increasing ids. size is (width, height)."""
        from torchcodec.decoders import VideoDecoder
        from torchcodec.transforms import Resize

        try:
            decoder = VideoDecoder(
                self._path,
                dimension_order="NHWC",
                num_ffmpeg_threads=min(4, os.cpu_count() or 1),
                seek_mode="exact",
                transforms=[Resize((size[1], size[0]))],
            )
        except RuntimeError as exc:
            raise RequestError(f"Cannot decode {self._path}") from exc
        origin = decoder.metadata.begin_stream_seconds
        for at in range(0, len(ids), batch):
            part = ids[at : at + batch]
            try:
                if consecutive:
                    frames = decoder.get_frames_in_range(part[0], part[-1] + 1)
                else:
                    frames = decoder.get_frames_at(part)
            except RuntimeError as exc:
                raise self._damaged(part) from exc
            for i, pts in zip(part, frames.pts_seconds.tolist(), strict=True):
                if abs(round((pts - origin) * 1e6) - self._times[i]) > 2:
                    raise self._damaged(part)
            yield frames.data.numpy()

    def _damaged(self, part):
        a, b = (self._times[i] / 1e6 for i in (part[0], part[-1]))
        return RequestError(
            f"Cannot decode {self._path} between {a} s and {b} s. The file may be "
            "damaged there. Use start_s and end_s to avoid that part"
        )


def _threshold(thumbs):
    """Raise the color threshold for noisy footage, within limits.

    In static noise, 99% of differences stay within three times the median.
    """
    low, high = _LEVELS
    if len(thumbs) < 2:
        return low
    at = np.unique(np.linspace(0, len(thumbs) - 2, 64).astype(int))
    typical = np.median(np.abs(thumbs[at].astype(np.int16) - thumbs[at + 1]).max(-1))
    return min(high, max(low, 4 * float(typical)))


def _difference(a, b, levels):
    """Share of changed cells and mean color difference, over the last two axes."""
    d = np.abs(a.astype(np.int16) - b)
    return (d.max(-1) >= levels).mean(-1), d.mean((-1, -2))


def _events(area, strength, stamps, consecutive):
    """Find changes that stand out from the motion around them.

    Entry i compares frame i with the one before it. Entry 0 is unused.
    """
    peaks = []
    for i in np.flatnonzero(area[1:] >= _AREA) + 1:
        around = [
            strength[j]
            for j in range(max(1, i - _WINDOW), min(len(area), i + _WINDOW + 1))
            if j != i and not (consecutive and abs(stamps[j] - stamps[i]) > _NEAR_US)
        ]
        usual = float(np.median(around)) if around else 0.0
        if strength[i] >= 3 * usual + 0.05:
            peaks.append(int(i))
    events = []
    for i in peaks:
        if events and consecutive and stamps[i] - stamps[events[-1][1]] <= _MERGE_US:
            events[-1][1] = i
        else:
            events.append([i, i])
    return [(a, b, float(area[a : b + 1].max())) for a, b in events]


def _still(thumbs, stamps, end, levels):
    """Stretches that keep matching their own first frame."""
    runs, anchor = [], 0
    for i in range(1, len(thumbs) + 1):
        if (
            i < len(thumbs)
            and _difference(thumbs[i], thumbs[anchor], levels)[0] < _AREA
        ):
            continue
        stop = stamps[i] if i < len(thumbs) else end
        if stop - stamps[anchor] >= _STILL_US:
            runs.append((stamps[anchor], stop))
        anchor = i
    return runs


def _activity(thumbs, stamps, start, step, levels):
    """Largest change in each slice of time from the picture shown as it began.

    Comparing neighboring frames instead would miss slow motion.
    """
    output = []
    for n in range(_BUCKETS):
        a, b = np.searchsorted(stamps, [start + n * step, start + (n + 1) * step])
        a = max(1, int(a))
        share = _difference(thumbs[a:b], thumbs[a - 1], levels)[0] if a < b else [0]
        output.append(round(float(np.max(share)), 3))
    return output


def _distinct(thumbs, count, levels):
    """Pick frames that look least like those already picked, starting with the first.

    Returns sorted positions and whether another distinct look was left out.
    """
    picks = [0]
    area = np.full(len(thumbs), np.inf)
    score = np.full(len(thumbs), np.inf)
    while True:
        latest = thumbs[picks[-1]]
        for at in range(0, len(thumbs), 512):
            part = slice(at, at + 512)
            a, s = _difference(thumbs[part], latest, levels)
            area[part] = np.minimum(area[part], a)
            score[part] = np.minimum(score[part], a + s / 255)
        rest = np.where(area >= _DISTINCT, score, -1)
        # Of nearly equal candidates, take the earliest.
        best = int((rest >= 0.95 * rest.max()).argmax())
        if rest[best] < 0:
            return sorted(picks), False
        if len(picks) == count:
            return sorted(picks), True
        picks.append(best)


def layout(count, width, height):
    """Columns and tile size that show the pictures largest. Never enlarge them."""
    best = None
    for columns in range(1, count + 1):
        rows = -(-count // columns)
        scale = min(
            (SHEET[0] / columns - 2 * _PAD) / width,
            (SHEET[1] / rows - 2 * _PAD - _LABEL) / height,
            1,
        )
        if best is None or scale > best[0]:
            best = scale, columns
    scale, columns = best
    return columns, (max(1, int(width * scale)), max(1, int(height * scale)))


def _draw(pictures, labels, columns):
    """Compose labeled tiles in reading order and return the sheet as PNG bytes."""
    import io

    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(16)
    height, width = pictures[0].shape[:2]
    cell = (
        max(width, *(int(font.getlength(t)) + 1 for t in labels)) + 2 * _PAD,
        height + _LABEL + 2 * _PAD,
    )
    rows = -(-len(pictures) // columns)
    sheet = Image.new("RGB", (cell[0] * columns, cell[1] * rows), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for n, (picture, label) in enumerate(zip(pictures, labels, strict=True)):
        x, y = (n % columns) * cell[0] + _PAD, (n // columns) * cell[1] + _PAD
        draw.text((x, y), label, font=font, fill="white")
        sheet.paste(Image.fromarray(picture), (x, y + _LABEL))
    data = io.BytesIO()
    sheet.save(data, "PNG", compress_level=1)
    return sheet.size, data.getvalue()


def summarize(path, times_us, keys, size, start, end, tiles):
    """Describe [start, end) in microseconds. size is the source width and height."""
    first = int(np.searchsorted(times_us, start, side="right")) - 1
    stop = int(np.searchsorted(times_us, end, side="left"))
    width, height = size
    ids, consecutive = choose(first, stop, width * height, keys)
    partial = consecutive and ids[-1] < stop - 1
    covered = times_us[ids[-1] + 1] if partial else end
    # The first frame may have appeared before the range starts.
    stamps = [max(start, times_us[i]) for i in ids]

    reader = Reader(path, times_us)
    scale = _THUMB / max(size)
    small = tuple(max(1, round(n * scale)) for n in size)
    thumbs = np.concatenate(
        [
            part.reshape(len(part), -1, 3)
            for part in reader.read(ids, small, consecutive=consecutive)
        ]
    )
    levels = _threshold(thumbs)
    area, strength = np.zeros(len(ids)), np.zeros(len(ids))
    for at in range(1, len(ids), 512):
        part = slice(at, at + 512)
        area[part], strength[part] = _difference(
            thumbs[part], thumbs[at - 1 : at - 1 + len(thumbs[part])], levels
        )

    events = _events(area, strength, stamps, consecutive)
    kept = sorted(sorted(events, key=lambda e: -e[2])[:MAX_CHANGES])
    changes = []
    for a, b, share in kept:
        row = {"time_s": stamps[a] / 1e6, "frame": ids[a], "area": round(share, 3)}
        if b > a:
            row["until_s"] = stamps[b] / 1e6
        if not consecutive:
            row["after_s"] = stamps[a - 1] / 1e6
        changes.append(row)

    step = (covered - start) / _BUCKETS
    activity = _activity(thumbs, stamps, start, step, levels)

    examined = {
        "frames": len(ids),
        "of": stop - first,
        "every_frame": len(ids) == stop - first,
    }
    if not consecutive:
        examined["largest_gap_s"] = max(b - a for a, b in pairwise(stamps)) / 1e6
    body = {"range_s": [start / 1e6, end / 1e6], "examined": examined}
    if partial:
        # Repeat the last frame next time, so a change after it is not lost.
        body["stopped_at_s"] = times_us[ids[-1]] / 1e6
    body["changes"] = changes
    body["changes_omitted"] = len(events) - len(kept)
    if consecutive:
        runs = _still(thumbs, stamps, covered, levels)
        longest = sorted(sorted(runs, key=lambda r: r[0] - r[1])[:MAX_CHANGES])
        body["still"] = [[a / 1e6, b / 1e6] for a, b in longest]
    body["activity"] = {"step_s": round(step / 1e6, 6), "change": activity}

    picks, more = _distinct(thumbs, tiles, levels)
    chosen = [ids[i] for i in picks]
    columns, tile = layout(len(chosen), width, height)
    pictures = [p for part in reader.read(chosen, tile) for p in part]
    labels = [f"{n}   {times_us[i] / 1e6:.3f} s" for n, i in enumerate(chosen, 1)]
    (sheet_width, sheet_height), png = _draw(pictures, labels, columns)
    body["tiles"] = [
        {"tile": n, "frame": i, "time_s": times_us[i] / 1e6}
        for n, i in enumerate(chosen, 1)
    ]
    body["more_distinct"] = more
    body["sheet"] = {
        "width": sheet_width,
        "height": sheet_height,
        "columns": columns,
        "png_base64": base64.b64encode(png).decode("ascii"),
    }
    return body
