"""Summarize a video in one pass: what changed, when it was still, and a contact sheet.

Frames are compared as small color thumbnails. That hides noise and compression,
and also most changes smaller than about 0.4% of the picture, such as typed letters.
"""

from __future__ import annotations

import base64
import os
from itertools import pairwise

import numpy as np

from .errors import RequestError

# Pixels decoded by one call. About 2,400 frames at 1080p, or 15 seconds of work.
SCAN_PIXELS = 5_000_000_000
# Thumbnails held in memory: 80 MB for widescreen video, 150 MB for square.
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
_NEAR_US = 500_000  # Time on each side that describes the surrounding motion.
_HOLD_US = 250_000  # A frame shown longer than this is a pause, not slow motion.
_MERGE_US = 250_000
_STILL_US = 500_000
_MOVE_US = 3_000_000  # A longer movement is listed apart from the changes.
# A frame is a repeat if its mean color difference, of 255, is below the first
# number, or below the second as a share of the larger steps nearby.
_REPEAT = 0.05, 0.3
# A step is not part of a fade if it is this many times larger than the usual step
# of the movement, or this share of all its steps together.
_ABRUPT = 5, 0.25
_BUCKETS = 20
_LABEL, _PAD = 22, 3


def choose(first, stop, pixels, keys):
    """Pick display indices within a fixed amount of decoding.

    Returns the indices and whether they are consecutive. Long ranges use key
    frames, which decode alone. Without enough of them, take a complete first part.
    Decoding up to the first index costs extra when it is not a key frame.
    """
    limit = max(2, min(MAX_FRAMES, SCAN_PIXELS // pixels))
    if stop - first <= limit:
        return list(range(first, stop)), True
    inside = [k for k in keys if first < k < stop - 1]
    # Reading the last frame decodes everything after the last key frame.
    tail = stop - 1 - inside[-1] if inside else stop - first
    most = min(MAX_KEYS, limit - tail - 2)
    if min(len(inside), most) < MIN_KEYS:
        return list(range(first, first + limit)), True
    if len(inside) > most:
        picks = np.linspace(0, len(inside) - 1, most).round().astype(int)
        inside = [inside[i] for i in picks]
    return [first, *inside, stop - 1], False


class Reader:
    """Decode frames at one small size, checking each against the packet index."""

    def __init__(self, path, times_us):
        self._path, self._times = path, times_us
        self._decoder = self._size = None

    def read(self, ids, size, *, consecutive=False, batch=64):
        """Yield NHWC uint8 batches for increasing ids. size is (width, height)."""
        decoder = self._open(size)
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

    def _open(self, size):
        """Keep one decoder, because opening a long file reads all of its index."""
        if self._size == size:
            return self._decoder
        from torchcodec.decoders import VideoDecoder
        from torchcodec.transforms import Resize

        self._decoder = self._size = None
        try:
            self._decoder = VideoDecoder(
                self._path,
                dimension_order="NHWC",
                num_ffmpeg_threads=min(4, os.cpu_count() or 1),
                seek_mode="exact",
                transforms=[Resize((size[1], size[0]))],
            )
        except RuntimeError as exc:
            raise RequestError(f"Cannot decode {self._path}") from exc
        self._size = size
        return self._decoder

    def _damaged(self, part):
        # A decoder can return wrong frames after an error.
        self._decoder = self._size = None
        a, b = (self._times[i] / 1e6 for i in (part[0], part[-1]))
        return RequestError(
            f"Cannot decode {self._path} between {a} s and {b} s. The file may be "
            "damaged there. Use start_s and end_s to avoid that part"
        )


def _threshold(a, b):
    """Raise the color threshold for noisy footage, within limits.

    a and b are pairs of neighboring frames. In static noise, 99% of differences
    stay within three times the median.
    """
    low, high = _LEVELS
    if not len(a):
        return low
    typical = np.median(np.abs(a.astype(np.int16) - b).max(-1))
    return min(high, max(low, 4 * float(typical)))


def _difference(a, b, levels):
    """Share of changed cells and mean color difference, over the last two axes."""
    d = np.abs(a.astype(np.int16) - b)
    return (d.max(-1) >= levels).mean(-1), d.mean((-1, -2))


def _largest(thumbs, a, b, reference, levels):
    """Largest changed share from one picture to any of thumbs[a:b]."""
    return max(
        float(_difference(thumbs[at : min(b, at + 512)], reference, levels)[0].max())
        for at in range(a, b, 512)
    )


def _events(area, strength, times):
    """Find steps that stand out from the motion around them.

    Entry i compares frame i with the one before it. Entry 0 is unused. times has
    one entry more, for the end of the last frame. Returns index ranges with the
    largest share and strength of a step in each.
    """
    times = np.array(times)
    gaps = np.diff(times)
    interval = gaps[gaps > 0].min()
    # Recorders repeat frames of slower video. Judge motion by the distinct ones.
    # Compression makes repeats differ a little, so compare them with larger steps.
    least, portion = _REPEAT
    lows = np.searchsorted(times, times[:-1] - _NEAR_US)
    highs = np.searchsorted(times[:-1], times[:-1] + _NEAR_US, side="right")
    frames = [0]
    for i in range(1, len(strength)):
        nearby = np.sort(strength[max(1, lows[i]) : highs[i]])
        if strength[i] > max(least, portion * nearby[int(0.9 * (len(nearby) - 1))]):
            frames.append(i)
    frames = np.array(frames)
    distinct = np.array([*times[frames], times[-1]])
    gaps = np.diff(distinct)
    # A frame shown for long is a pause, unless the video is simply that slow.
    pauses = gaps > max(_HOLD_US, 1.5 * interval)
    paused = np.array([0, *np.cumsum(np.where(pauses, gaps, 0))])
    near = max(_NEAR_US, 2 * interval)
    events = []
    for k in range(1, len(frames)):
        i, t = int(frames[k]), distinct[k]
        if area[i] < _AREA:
            continue
        a, b = max(distinct[0], t - near), min(distinct[-1], t + near)
        quiet = np.interp(b, distinct, paused) - np.interp(a, distinct, paused)
        low = max(1, np.searchsorted(distinct, a))
        high = np.searchsorted(distinct[:-1], b, side="right")
        around = strength[np.concatenate([frames[low:k], frames[k + 1 : high]])]
        usual = np.median(around) if len(around) and quiet < (b - a) / 2 else 0
        if strength[i] < 3 * usual + 0.05:
            continue
        if events and t - times[events[-1][1]] <= _MERGE_US:
            events[-1][1] = i
        else:
            events.append([i, i])
    return [
        (a, b, float(area[a : b + 1].max()), float(strength[a : b + 1].max()))
        for a, b in events
    ]


def _breaks(thumbs, area, levels):
    """Find frames that stop matching the picture since the break before.

    Returns indices starting with 0, and the changed share at each.
    """
    found, shares = [0], [0.0]
    for i in range(1, len(thumbs)):
        share = float(_difference(thumbs[i], thumbs[found[-1]], levels)[0])
        if max(share, area[i]) >= _AREA:
            found.append(i)
            shares.append(max(share, float(area[i])))
    return found, shares


def _drifts(thumbs, levels):
    """Whether the picture keeps changing slowly, rather than being held.

    Averages hide noise and the faint ends of a fade next to a held picture.
    """
    third = len(thumbs) // 3
    if not third:
        return False
    ends = []
    for a in (0, len(thumbs) - third):
        picks = np.linspace(a, a + third - 1, min(third, 64)).astype(int)
        ends.append(thumbs[picks].mean(0))
    difference = np.abs(ends[1] - ends[0]).max(-1)
    return (difference >= levels / 3).mean() >= _AREA


def _partition(thumbs, area, times, levels):
    """Split the frames into still stretches and movements between them.

    Returns both as index pairs, movements with their largest changed share. An
    instant change is a movement that starts and ends at one frame.
    """
    found, shares = _breaks(thumbs, area, levels)
    ends = [*found[1:], len(thumbs)]
    interval = min(b - a for a, b in pairwise(times) if b > a)
    # One slow frame is not a stretch.
    need = max(_STILL_US, min(3 * interval, 2_000_000))
    still, moves = [], []
    for k, (a, b) in enumerate(zip(found, ends, strict=True)):
        if k:
            if moves and not (still and still[-1][0] >= moves[-1][1]):
                moves[-1][1] = a
            else:
                moves.append([a, a, found[k - 1], shares[k]])
        length = times[b] - times[a]
        drifting = (
            0 < k < len(found) - 1
            and max(area[a], area[b]) < _AREA
            and _drifts(thumbs[a:b], levels)
        )
        if len(found) == 1 or (length >= need and not drifting):
            still.append((a, b))
    return still, [
        (a, b, max(share, _largest(thumbs, a, b + 1, thumbs[n], levels)))
        for a, b, n, share in moves
    ]


def _combine(events, moves, times, strength):
    """Merge steps that stand out with the movements that contain them.

    Returns changes and longer movements. Each movement is in one of them, unless
    steps that stand out explain all of it.
    """
    changes, moving = [], []
    for a, b, share in moves:
        inside = [e for e in events if a <= e[1] and e[0] <= b]
        short = times[b] - times[a] <= _MOVE_US
        if short:
            # A slide or fade is one change, not its larger steps.
            steps = strength[a : b + 1]
            usual = np.median(steps[steps > _REPEAT[0]]) if inside else 0
            least = min(_ABRUPT[0] * usual, _ABRUPT[1] * steps.sum())
            inside = [e for e in inside if e[3] >= least]
        changes += [e[:3] for e in inside]
        # Steps are measured from other pictures, so one can be larger.
        share = max([share, *(e[2] for e in inside)])
        if not (inside and inside[0][0] <= a and b <= inside[-1][1]):
            (changes if short else moving).append((a, b, share))
    return sorted(changes), moving


def _activity(thumbs, stamps, edges, levels, consecutive):
    """Largest change in each slice of time from the picture shown as it began.

    Comparing neighboring frames instead would miss slow motion. A slice is None
    if no frame in it was read.
    """
    cuts = np.searchsorted(stamps, edges)
    cuts[-1] = len(stamps)
    output = []
    for low, high in pairwise(cuts.tolist()):
        a = max(1, low)
        if a < high:
            output.append(round(_largest(thumbs, a, high, thumbs[a - 1], levels), 3))
        else:
            output.append(0.0 if consecutive or low < high else None)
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


def _font():
    from PIL import ImageFont

    return ImageFont.load_default(16)


def layout(count, width, height, label):
    """Columns and tile size that show the pictures largest. Never enlarge them.

    label is the width of the longest label, which a column must also fit.
    """
    best = None
    for columns in range(1, count + 1):
        rows = -(-count // columns)
        scale = min(
            (SHEET[0] / columns - 2 * _PAD) / width,
            (SHEET[1] / rows - 2 * _PAD - _LABEL) / height,
            1,
        )
        fits = columns * (label + 2 * _PAD) <= SHEET[0]
        if best is None or (fits and scale > best[0]):
            best = scale, columns
    scale, columns = best
    return columns, (max(1, int(width * scale)), max(1, int(height * scale)))


def _draw(pictures, labels, label, columns):
    """Compose labeled tiles in reading order and return the sheet as PNG bytes."""
    import io

    from PIL import Image, ImageDraw

    font = _font()
    height, width = pictures[0].shape[:2]
    cell = max(width, label) + 2 * _PAD, height + _LABEL + 2 * _PAD
    rows = -(-len(pictures) // columns)
    sheet = Image.new("RGB", (cell[0] * columns, cell[1] * rows), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for n, (picture, text) in enumerate(zip(pictures, labels, strict=True)):
        x, y = (n % columns) * cell[0] + _PAD, (n // columns) * cell[1] + _PAD
        draw.text((x, y), text, font=font, fill="white")
        sheet.paste(Image.fromarray(picture), (x, y + _LABEL))
    data = io.BytesIO()
    sheet.save(data, "PNG", compress_level=1)
    return sheet.size, data.getvalue()


def summarize(path, times_us, keys, size, start, end, tiles):
    """Describe start to end in microseconds, including the picture shown at the end.

    size is the source width and height.
    """
    first = int(np.searchsorted(times_us, start, side="right")) - 1
    stop = int(np.searchsorted(times_us, end, side="right"))
    width, height = size
    ids, consecutive = choose(first, stop, width * height, keys)
    partial = consecutive and ids[-1] < stop - 1
    covered = times_us[ids[-1] + 1] if partial else end
    # The first frame may have appeared before the range starts.
    stamps = [max(start, times_us[i]) for i in ids]

    def number(i):
        """The frame number, unless a neighbor shares its timestamp."""
        return i if times_us[max(0, i - 1) : i + 2].count(times_us[i]) == 1 else None

    reader = Reader(path, times_us)
    scale = _THUMB / max(size)
    small = tuple(max(1, round(n * scale)) for n in size)

    def thumbnails(ids, consecutive):
        parts = reader.read(ids, small, consecutive=consecutive)
        return np.concatenate([part.reshape(len(part), -1, 3) for part in parts])

    thumbs = thumbnails(ids, consecutive)
    if consecutive:
        at = np.arange(len(ids) - 1)[:: max(1, len(ids) // 64)]
        levels = _threshold(thumbs[at], thumbs[at + 1])
    else:
        # Key frames differ by more than noise, so read some of their neighbors.
        at = np.linspace(1, len(ids) - 2, 8).astype(int)
        near = thumbnails([i for k in at for i in (ids[k], ids[k] + 1)], False)
        levels = _threshold(near[::2], near[1::2])
    area, strength = np.zeros(len(ids)), np.zeros(len(ids))
    for at in range(1, len(ids), 512):
        part = slice(at, at + 512)
        area[part], strength[part] = _difference(
            thumbs[part], thumbs[at - 1 : at - 1 + len(thumbs[part])], levels
        )

    if consecutive:
        times = [*stamps, covered]
        runs, moves = _partition(thumbs, area, times, levels)
        events, moving = _combine(
            _events(area, strength, times), moves, times, strength
        )
    else:
        # Nothing between these frames was read, so list every difference.
        events = [
            (i, i, float(area[i])) for i in range(1, len(ids)) if area[i] >= _AREA
        ]
    kept = sorted(sorted(events, key=lambda e: -e[2])[:MAX_CHANGES])
    changes = []
    for a, b, share in kept:
        row = {
            "time_s": stamps[a] / 1e6,
            "frame": number(ids[a]),
            "area": round(share, 3),
        }
        if b > a:
            row["until_s"] = stamps[b] / 1e6
        if not consecutive:
            row["after_s"] = stamps[a - 1] / 1e6
        changes.append(row)

    step = (covered - start) / _BUCKETS
    edges = [start + n * step for n in range(_BUCKETS + 1)]
    activity = _activity(thumbs, stamps, edges, levels, consecutive)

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
        for name, spans in (("moving", moving), ("still", runs)):
            longest = sorted(spans, key=lambda r: times[r[0]] - times[r[1]])
            body[name] = [
                [times[r[0]] / 1e6, times[r[1]] / 1e6]
                for r in sorted(longest[:MAX_CHANGES])
            ]
            body[f"{name}_omitted"] = max(0, len(spans) - MAX_CHANGES)
    body["activity"] = {"step_s": round(step / 1e6, 6), "change": activity}

    picks, more = _distinct(thumbs, tiles, levels)
    chosen = [ids[i] for i in picks]
    labels = [f"{n}   {times_us[i] / 1e6:.3f} s" for n, i in enumerate(chosen, 1)]
    label = max(int(_font().getlength(text)) + 1 for text in labels)
    columns, tile = layout(len(chosen), width, height, label)
    pictures = [p for part in reader.read(chosen, tile) for p in part]
    (sheet_width, sheet_height), png = _draw(pictures, labels, label, columns)
    body["tiles"] = [
        {"tile": n, "frame": number(i), "time_s": times_us[i] / 1e6}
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
