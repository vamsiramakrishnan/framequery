"""Find text shown in a video, reading each part of the picture once.

Recognition is slow, so a quick scan first finds when each part of the picture
changes. Only new parts are read, those shown longest first. Readings are kept, so
the next search continues, and every search says what it has not read.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter, OrderedDict
from dataclasses import dataclass, field, replace
from itertools import pairwise
from time import monotonic

import numpy as np

from .errors import RequestError
from .overview import Reader

# One search stops reading after about this long. The next one continues.
BUDGET_S = 25.0
STEP_US = 250_000  # Text shown for less than this can be missed.
CHUNK_US = 120_000_000  # Scanned at once. Less for large or fast video.
MAX_MATCHES = 20
MAX_UNREAD = 10
MAX_ALSO = 10
REFINE_S = 6.0  # Time to work out exact times for the matches.

_CACHE = 200 << 20  # Bytes of pictures to keep while working out times.

_BLOCK = 16
_CHANGE = 32  # Color difference, of 255, of a changed pixel or the edge of a letter.
_BRIEF = 12  # Blocks of a small area. If shown for one sample, it is not read.
_REST = 8  # Samples to wait for such an area to rest.
_SAME = 6  # Fewer differing pixels than this show the same words.
_REACH = 40  # Most samples to check for the start or end of one line.
_BATCH = 4
_SCROLL_US = 2_000_000  # Longest time between two readings of scrolling text.
_MARKS = str.maketrans("‘’“”–—−", "''\"\"---")

_ALIKE = str.maketrans("i1|!0", "llllo")

_engine = None
_engine_lock = threading.Lock()


def _recognizer():
    """Load the recognizer once. It runs locally, with the models in its package."""
    global _engine
    with _engine_lock:
        if _engine is None:
            try:
                from rapidocr import RapidOCR
            except ImportError as exc:
                raise RequestError(
                    "Text search needs more packages. Install them with "
                    "pip install 'framequery[text]'"
                ) from exc
            _engine = RapidOCR(
                params={
                    "Global.use_cls": False,
                    "Global.log_level": "critical",
                    "Global.max_side_len": 16384,
                    "Det.limit_type": "max",
                    "Det.limit_side_len": 16384,
                    "Rec.rec_batch_num": 1,
                }
            )
        return _engine


def recognize(picture, scale=1.0, wanted=None):
    """Read an RGB picture. Returns (text, (x0, y0, x1, y1)) for each line.

    Finding lines is quick and reading them is slow, so wanted can turn down a
    line by its box. Lines turned down have the text None.
    """
    import cv2

    engine = _recognizer()
    picture = cv2.cvtColor(picture, cv2.COLOR_RGB2BGR)
    if scale != 1:
        picture = cv2.resize(
            picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )
    found = engine(picture, use_det=True, use_cls=False, use_rec=False)
    if found.boxes is None:
        return []
    lines = []
    for corners in _join(np.asarray(found.boxes, np.float32), picture):
        (x0, y0), (x1, y1) = corners.min((0, 1)), corners.max((0, 1))
        box = tuple(float(v) / scale for v in (x0, y0, x1, y1))
        if wanted and not wanted(box):
            lines.append((None, box))
            continue
        if len(corners) == 1:
            part = _straighten(picture, corners[0])
        else:
            part = picture[int(max(0, y0)) : int(y1) + 1, int(max(0, x0)) : int(x1) + 1]
        read = engine(part, use_det=False, use_cls=False, use_rec=True)
        if read.txts and read.scores[0] >= 0.5 and read.txts[0].strip():
            lines.append((read.txts[0], box))
    return lines


def recognize_line(picture, scale=1.0):
    """Read a picture of one line, without looking for lines."""
    import cv2

    picture = cv2.cvtColor(np.ascontiguousarray(picture), cv2.COLOR_RGB2BGR)
    if scale != 1:
        picture = cv2.resize(
            picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )
    read = _recognizer()(picture, use_det=False, use_cls=False, use_rec=True)
    return read.txts[0] if read.txts else ""


def _straighten(picture, corners):
    """Cut out one line that may be tilted, from its four corners."""
    import cv2

    width = max(1, round(float(np.linalg.norm(corners[1] - corners[0]))))
    height = max(1, round(float(np.linalg.norm(corners[3] - corners[0]))))
    flat = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    part = cv2.warpPerspective(
        picture,
        cv2.getPerspectiveTransform(corners, flat),
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return np.ascontiguousarray(np.rot90(part)) if height >= 1.5 * width else part


def _join(boxes, picture):
    """Group boxes that follow each other on one level line, such as words.

    Wide gaps separate columns, unless something is drawn there. That can be a word
    that the detector missed, so read the parts and the whole.
    """
    rows = []
    for corners in sorted(boxes, key=lambda b: b[:, 0].min()):
        (x0, y0), (_, y1) = corners.min(0), corners.max(0)
        level = abs(corners[1][1] - corners[0][1]) < 0.3 * (y1 - y0)
        for row in rows:
            _, top = row[-1].min(0)
            right, bottom = row[-1].max(0)
            height = min(bottom - top, y1 - y0)
            shared = min(bottom, y1) - max(top, y0)
            if level and shared > 0.6 * height and -height < x0 - right < 2.5 * height:
                row.append(corners)
                break
        else:
            rows.append([corners])
    output = []
    for row in rows:
        parts, missed = [[row[0]]], False
        for a, b in pairwise(row):
            left, right = a[:, 0].max(), b[:, 0].min()
            top, bottom = (
                max(a[:, 1].min(), b[:, 1].min()),
                min(a[:, 1].max(), b[:, 1].max()),
            )
            if right - left < 0.7 * (bottom - top):
                parts[-1].append(b)
                continue
            parts.append([b])
            gap = picture[int(max(0, top)) : int(bottom), int(left) + 1 : int(right)]
            missed |= gap.size > 0 and int(np.ptp(gap, axis=(0, 1)).max()) > _CHANGE
        output += parts + ([row] if missed else [])
    return [np.stack(row) for row in output]


def normalize(text):
    """Ignore case, spacing and typographic variants."""
    text = unicodedata.normalize("NFKC", text).casefold().translate(_MARKS)
    return re.sub(r"\s+", "", text)


def contains(text, query):
    """Find query in text, both normalized. Returns (level, first, last) or None.

    Level 0 is an exact match and level 1 a similar one, from first to last. Similar
    allows characters that look alike, such as l and I, and one wrong character in
    eight. Under six characters, only those that look alike may differ.
    """
    at = text.find(query)
    if at >= 0:
        return 0, at, at + len(query)
    text, query = text.translate(_ALIKE), query.translate(_ALIKE)
    at = text.find(query)
    if at >= 0:
        return 1, at, at + len(query)
    errors = (len(query) + 7) // 8 if len(query) >= 6 else 0
    if not errors:
        return None
    # Each bit says that a prefix of the query ends here, with up to n errors.
    masks = {}
    for n, c in enumerate(query):
        masks[c] = masks.get(c, 0) | 1 << n
    done = 1 << (len(query) - 1)
    states = [(1 << n) - 1 for n in range(errors + 1)]
    for at, c in enumerate(text, 1):
        mask, before = masks.get(c, 0), 0
        for n in range(errors + 1):
            old = states[n]
            states[n] = (old << 1 | 1) & mask
            if n:
                states[n] |= before | (before | states[n - 1]) << 1 | 1
            before = old
        if states[errors] & done:
            return 1, max(0, at - len(query)), at
    return None


@dataclass
class _Row:
    """One line of text, at one place, shown from sample first to sample last."""

    text: str
    key: str
    box: tuple
    seen: int
    first: int
    last: int
    part: tuple = None  # Where the matching words are, about.
    whole: tuple = None  # First and last sample of the whole line, if set apart.


@dataclass
class _Found:
    """A match, with its times in microseconds and the readings it came from."""

    first: int
    last: int
    moved: bool
    readings: list
    path: dict  # Where a scrolling line is, by time.


@dataclass
class _Chunk:
    """A part of the video: samples by blocks of 16 pixels."""

    ids: list  # Display index of each sample.
    stamps: list  # When each sample appears, and the end of the last one.
    changed: np.ndarray
    letters: np.ndarray  # Blocks with edges. Flat ones cannot hold text.
    lost: np.ndarray  # Samples that cannot be decoded.
    unread: np.ndarray = None
    reads: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    shifts: list = field(default_factory=list)  # Scrolls: samples, and dx and dy.

    def __post_init__(self):
        import cv2

        self._expand()
        self.unread = self.letters.copy()
        # While someone types, each letter is a new state of a few blocks. Wait
        # for the line to rest, but read at least one state in every _REST.
        stamps = np.array(self.stamps)
        short = stamps[self.dies] - stamps[self.born] < 1.5 * STEP_US
        brief = self.letters & short
        brief[-1] = False
        far = np.int16(len(self.ids) + _REST)
        index = np.arange(len(self.ids), dtype=np.int16)[:, None, None]
        rests = np.where(self.letters & ~short, index, far)
        rests = np.minimum.accumulate(rests[::-1], axis=0)[::-1]
        seen = np.full(brief.shape[1:], -_REST, np.int16)
        for k in np.flatnonzero(brief.any((1, 2))):
            count, labels = cv2.connectedComponents(brief[k].astype(np.uint8))
            sizes = np.bincount(labels.ravel(), minlength=count)
            wait = (rests[k] - k < _REST) | (k - seen < _REST)
            due = np.bincount(labels[~wait], minlength=count) > 0
            skip = brief[k] & ((sizes <= _BRIEF) & ~due)[labels]
            self.unread[k] &= ~skip
            seen[brief[k] & ~skip] = k

    def _expand(self):
        """Work out from and until which sample each block stays the same."""
        n = len(self.ids)
        index = np.arange(n, dtype=np.int16)[:, None, None]
        zero, end = np.int16(0), np.int16(n)
        self.born = np.maximum.accumulate(np.where(self.changed, index, zero), axis=0)
        after = np.full_like(self.born, end)
        after[:-1] = np.where(self.changed[1:], index[1:], end)
        self.dies = np.minimum.accumulate(after[::-1], axis=0)[::-1]

    def pack(self):
        """Keep one bit per block, so that hours of video fit in memory."""
        self._shape = self.changed.shape
        for name in ("changed", "letters", "unread"):
            setattr(self, name, np.packbits(getattr(self, name)))
        self.born = self.dies = None

    def unpack(self):
        count = int(np.prod(self._shape))
        for name in ("changed", "letters", "unread"):
            bits = np.unpackbits(getattr(self, name), count=count)
            setattr(self, name, bits.astype(bool).reshape(self._shape))
        self._expand()

    def within(self, start, end):
        """The samples shown at any time from start to end."""
        low = int(np.searchsorted(self.stamps, start, side="right")) - 1
        high = int(np.searchsorted(self.stamps[:-1], end, side="right"))
        if self.stamps[high - 1] < end:
            # Text on the next sample may have appeared before end.
            high = min(high + 1, len(self.ids))
        return max(0, low), high

    def shown(self, box, k):
        """First and last sample on which a line stays as it is at sample k."""
        cover = _cover(box)
        solid = self.letters[k][cover]
        solid = solid if solid.any() else np.ones_like(solid)
        first = int(self.born[k][cover][solid].max())
        return first, int(self.dies[k][cover][solid].min()) - 1

    def pick(self, low, high, count):
        """Choose samples to read, with their value: long-lived new text per work."""
        unread, reads = self.unread[low:high].copy(), list(self.reads)
        born, dies = self.born[low:high], self.dies[low:high]
        picks = []
        while len(picks) < count:
            new = unread.sum((1, 2))
            if not new.any():
                break
            shown = np.where(unread, dies - born, 0).sum((1, 2))
            # Of equal ones, take the sample furthest from those already read.
            index = np.arange(low, high)
            gap = np.min([abs(index - r) for r in reads], axis=0) if reads else index
            score = (shown + new * gap / max(1, gap.max())) / (new + 200)
            best = int(score.argmax())
            picks.append((low + best, float(score[best])))
            reads.append(low + best)
            unread &= ~((born == born[best]) & unread[best])
        return picks


class TextIndex:
    """Everything read so far from one video file."""

    def __init__(self, path, times_us, end_us, size):
        self._path, self._ids = path, times_us
        self._reader = Reader(path, times_us)
        self._times = np.array(times_us)
        self._end, self._size = end_us, size
        self._scale = 1.5 if min(size) < 720 else 1.0
        rate = size[0] * size[1] * len(times_us) / end_us * 1e6
        share = min(1, 1920 * 1080 * 30 / rate)
        self._step = max(10_000_000, round(CHUNK_US * share))
        self._chunks = {}
        self._live = None
        self._recent = OrderedDict()

    def close(self):
        """Release the decoder and keep what was read."""
        self._reader = Reader(self._path, self._ids)

    def _chunk(self, n):
        """Unpack one chunk at a time."""
        chunk = self._chunks[n]
        if chunk is not self._live:
            if self._live is not None:
                self._live.pack()
            self._live = None
            if chunk.born is None:
                chunk.unpack()
            self._live = chunk
        return chunk

    def search(self, query, start, end):
        """Find query between start and end, in microseconds, reading what it can."""
        _recognizer()
        key = normalize(query)
        began = monotonic()
        # The end of the video belongs to its last frame.
        final = min(end, self._end - 1)
        wanted = range(start // self._step, final // self._step + 1)
        ready = {}  # What to read next in each chunk.
        while not ready or monotonic() - began < BUDGET_S:
            unscanned = [n for n in wanted if n not in self._chunks]
            if unscanned and (not ready or monotonic() - began < BUDGET_S * 0.4):
                self._add(unscanned[0])
                ready[unscanned[0]] = None
                continue
            for n in wanted:
                if n in self._chunks and ready.get(n) is None:
                    chunk = self._chunk(n)
                    ready[n] = chunk.pick(*chunk.within(start, end), _BATCH)
            best = max(ready, key=lambda n: ready[n][0][1] if ready[n] else -1)
            if ready[best]:
                picks = [k for k, _ in ready[best]]
                self._read(self._chunk(best), picks, began + BUDGET_S)
                ready[best] = None
            elif unscanned:
                # Everything scanned is read, so there is time for more.
                self._add(unscanned[0])
                ready[unscanned[0]] = None
            else:
                break
        self._key = key
        body = self._report(key, start, end, wanted, monotonic() + REFINE_S)
        self._recent.clear()
        return body

    def _add(self, n):
        chunk = self._scan(n)
        if self._live is not None:
            self._live.pack()
        self._live = self._chunks[n] = chunk

    def _scan(self, n):
        """Find which blocks change, and which could hold text, at each sample."""
        import cv2

        start, stop = n * self._step, min((n + 1) * self._step, self._end)
        grid = np.arange(start, stop, STEP_US)
        ids = np.searchsorted(self._times, grid, side="right") - 1
        final = int(np.searchsorted(self._times, stop)) - 1
        ids = np.unique([*ids, final]).tolist()
        width, height = self._size
        shape = -(-height // _BLOCK), -(-width // _BLOCK)
        edge = (0, -height % _BLOCK, 0, -width % _BLOCK, cv2.BORDER_REPLICATE)

        def blocks(difference, count):
            """Blocks with at least count pixels over the limit in any color."""
            planes = cv2.split(difference)
            over = cv2.max(cv2.max(planes[0], planes[1]), planes[2]) > _CHANGE
            means = cv2.resize(
                over.astype(np.uint8) * 255, shape[::-1], interpolation=cv2.INTER_AREA
            )
            return means >= count

        changed = np.ones((len(ids), *shape), bool)
        letters = np.zeros_like(changed)
        kernel = np.ones((3, 3), np.uint8)
        lost = np.zeros(len(ids), bool)
        known = None
        for at in range(0, len(ids), 8):
            for k, picture in enumerate(self._pictures(ids[at : at + 8]), at):
                if picture is None:
                    # Keep all blocks marked as changed, here and at the next sample.
                    lost[k], known = True, None
                    continue
                picture = cv2.copyMakeBorder(picture, *edge)
                if known is None:
                    known = picture.copy()
                else:
                    # Compare with each block as it last changed, so that slow
                    # changes add up.
                    changed[k] = blocks(cv2.absdiff(picture, known), 6)
                    letters[k] = letters[k - 1]
                    size = picture.shape[1::-1]
                    mask = changed[k].astype(np.uint8)
                    mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
                    cv2.copyTo(picture, mask, known)
                if changed[k].any():
                    edges = cv2.morphologyEx(picture, cv2.MORPH_GRADIENT, kernel)
                    letters[k] = np.where(changed[k], blocks(edges, 4), letters[k])
        stamps = [max(start, t) for t in self._times[ids].tolist()]
        return _Chunk(ids, [*stamps, stop], changed, letters, lost)

    def _pictures(self, ids):
        """Decode frames by increasing index, with None for damaged ones."""
        try:
            return list(next(self._reader.read(ids, self._size, batch=len(ids))))
        except RequestError:
            if len(ids) == 1:
                return [None]
        return [picture for i in ids for picture in self._pictures([i])]

    def _picture(self, i):
        """Decode one frame and keep the latest ones."""
        if i not in self._recent:
            self._recent[i] = self._pictures([i])[0]
        self._recent.move_to_end(i)
        size = self._size[0] * self._size[1] * 3
        while len(self._recent) > max(2, _CACHE // size):
            self._recent.popitem(last=False)
        return self._recent[i]

    def _read(self, chunk, picks, deadline):
        for k in sorted(picks):
            picture = self._pictures([chunk.ids[k]])[0]
            if picture is None:
                chunk.lost[k], chunk.unread[k] = True, False
                continue
            self._read_picture(chunk, k, picture)
            if monotonic() > deadline:
                break
        reads = sorted(chunk.reads)
        for a, b in pairwise(reads):
            if chunk.stamps[b] - chunk.stamps[a] <= _SCROLL_US:
                self._follow(chunk, a, b)

    def _follow(self, chunk, a, b):
        """Skip the samples between two readings if the lines scrolled steadily.

        Then each sample shows only lines from the two readings.
        """
        import cv2

        for x, y, near in _moves(chunk, a, b):
            if (a, b, x, y) in chunk.shifts:
                continue
            chunk.shifts.append((a, b, x, y))
            area = chunk.changed[a + 1 : b + 1].any(0).astype(np.uint8)
            joined = cv2.dilate(area, np.ones((3, 5), np.uint8))
            _, labels = cv2.connectedComponents(joined)
            touched = {n for _, new in near for n in np.unique(labels[_cover(new)])}
            part = np.isin(labels, list(touched - {0}))
            steps = [k for k in range(a + 1, b) if (chunk.unread[k] & part).any()]
            # Find the longest shared line in each picture in between.
            old, _ = max(near, key=lambda pair: _size(pair[0]))
            ends = self._pictures([chunk.ids[a], chunk.ids[b]]) if steps else [None]
            if any(picture is None for picture in ends):
                continue
            x0, y0, x1, y1 = self._box(old, 0)
            line = ends[0][y0:y1, x0:x1]
            end = np.array(_find(ends[1], line)[3]) - (x0, y0)
            if abs(end - (x, y)).max() > 8:
                continue
            at = np.zeros(2, int)
            for k in steps:
                picture = self._pictures([chunk.ids[k]])[0]
                if picture is None:
                    break
                _, score, _, place = _find(picture, line)
                moved = np.array(place) - (x0, y0)
                low, high = np.minimum(at, end) - 4, np.maximum(at, end) + 4
                if score < 0.7 or (moved < low).any() or (moved > high).any():
                    break
                at = moved
                # Other areas, such as a status line, may have changed in place.
                views = [(ends[0], moved), (ends[1], moved - end)]
                views += [(picture, (0, 0)) for picture in ends]
                chunk.unread[k] &= ~(part & _explained(picture, views, part.shape))

    def _read_picture(self, chunk, k, picture):
        need, letters = chunk.unread[k].copy(), chunk.letters[k]
        whole = (0, 0, *need.shape)
        regions = _regions(need, letters)
        if sum((d - b) * (c - a) for a, b, c, d in regions) > 0.5 * need.size:
            regions = [whole]
        pieces = []
        while regions:
            region = regions.pop()
            top, left, bottom, right = (n * _BLOCK for n in region)
            part = np.ascontiguousarray(picture[top:bottom, left:right])

            def place(box, left=left, top=top):
                x0, y0, x1, y1 = box
                return x0 + left, y0 + top, x1 + left, y1 + top

            def new(box, place=place):
                return need[_cover(place(box))].any()

            for text, box in recognize(part, self._scale, new):
                cut = (box[1] <= 2 and top > 0) or (
                    box[3] >= part.shape[0] - 2 and bottom < picture.shape[0]
                )
                if cut and new(box):
                    # New text is taller than the margin, so read everything.
                    regions, pieces = [whole], []
                    break
                if text:
                    pieces.append((text, place(box)))
        for text, box in pieces:
            first, last = chunk.shown(box, k)
            chunk.rows.append(_Row(text, normalize(text), box, k, first, last))
        chunk.unread &= ~((chunk.born == chunk.born[k]) & need)
        chunk.reads.append(k)

    def _report(self, key, start, end, wanted, deadline):
        """Collect matches and what is still unread."""
        found = []
        answers = {}
        unread = []
        for n in wanted:
            if n not in self._chunks:
                a = max(start, n * self._step)
                b = min(end, (n + 1) * self._step, self._end)
                if unread and unread[-1].keys() == {"start_s", "end_s"}:
                    unread[-1]["end_s"] = b / 1e6
                else:
                    unread.append({"start_s": a / 1e6, "end_s": b / 1e6})
                continue
            chunk = self._chunk(n)
            low, high = chunk.within(start, end)
            unread += self._gaps(chunk, low, high, start, end)
            lost = np.flatnonzero(chunk.lost[low:high]) + low
            for part in np.split(lost, np.flatnonzero(np.diff(lost) > 1) + 1):
                if len(part):
                    a = max(start, chunk.stamps[part[0]])
                    b = min(end, chunk.stamps[part[-1] + 1])
                    # The sample after the range only helps to find changes.
                    if a < b:
                        gap = {"start_s": a / 1e6, "end_s": b / 1e6, "damaged": True}
                        unread.append(gap)
            for row in chunk.rows:
                if row.key not in answers:
                    answers[row.key] = contains(row.key, key)
                if answers[row.key] is None:
                    continue
                # The rest of the line may change, such as a clock.
                level, a, b = answers[row.key]
                part = _part(row, a, b)
                first, last = chunk.shown(part, row.seen)
                if last >= low - _REACH and first < high + _REACH:
                    whole = row.first, row.last
                    row = replace(row, first=first, last=last, part=part, whole=whole)
                    found.append((chunk, row, level))
        exact, similar = ([f for f in found if f[2] == n] for n in (0, 1))
        shown, omitted = self._matches(exact, start, end, deadline)
        others = [m for m in _merge(similar) if _overlaps(m, start, end)]
        if not shown:
            shown, omitted = self._matches(similar, start, end, deadline)
            others = []
        body = {"matches": shown, "matches_omitted": omitted, "similar": len(others)}
        body["complete"] = not unread
        whole = [u for u in unread if "box" not in u]
        parts = [u for u in unread if "box" in u]
        parts.sort(key=lambda u: -_size(u["box"]) * (u["end_s"] - u["start_s"]))
        shown = (whole + parts)[:MAX_UNREAD]
        body["unread"] = sorted(shown, key=lambda u: u["start_s"])
        body["unread_omitted"] = len(unread) - len(shown)
        return body

    def _matches(self, found, start, end, deadline):
        """Describe the matches in a range, in order, and count those left out."""
        matches = self._bridge(_merge(found), deadline)
        inside = [m for m in matches if _overlaps(m, start, end)]
        kept = inside[:MAX_MATCHES]
        # One read nearby may also be on screen in the range.
        kept += [m for m in matches if not _overlaps(m, start, end)]
        shown = [self._match(m, start, end, deadline) for m in kept]
        shown = _unite(sorted((m for m in shown if m), key=lambda m: m.first))
        shown = [self._describe(m, start, end) for m in shown[:MAX_MATCHES]]
        return shown, max(0, len(inside) - MAX_MATCHES)

    def _bridge(self, matches, deadline):
        """Join matches of a line that only looked sharper or softer in between."""
        output = []
        for match in matches:
            chunk, row, _ = match[0]
            for other in reversed(output):
                earlier, last, _ = other[1]
                if (
                    earlier is chunk
                    and last.key == row.key
                    and _cover(last.box)[0] == _cover(row.box)[0]
                    and monotonic() < deadline
                    and self._held(chunk, last, row)
                ):
                    other[1] = match[1]
                    other[2] |= match[2]
                    other[3] += match[3]
                    break
            else:
                output.append(match)
        return output

    def _held(self, chunk, last, row):
        """Whether one line stayed on screen between two readings of it."""
        steps = range(last.last + 1, row.first)
        if len(steps) > _REACH:
            return False
        masks = []
        for k in steps:
            if self._alike(last, chunk, chunk.ids[k]):
                masks = []
                continue
            known = self._crop(chunk.ids[last.seen], last.part)
            crop = self._crop(chunk.ids[k], last.part)
            if known is None or crop is None:
                return False
            # A pointer moves on, and other text stays.
            masks = [*masks[-2:], _differs(known, crop)]
            if len(masks) == 3 and np.all(masks, axis=0).sum() >= _SAME:
                return False
        return True

    def _crop(self, i, box):
        """A part of one frame, or None if it is damaged."""
        picture = self._picture(i)
        if picture is None:
            return None
        x0, y0, x1, y1 = self._box(box, 0)
        return picture[y0:y1, x0:x1].astype(np.int16)

    def _alike(self, row, chunk, i):
        """Whether frame i shows the matching words of a line, at the same place."""
        known = self._crop(chunk.ids[row.seen], row.part)
        crop = self._crop(i, row.part)
        if known is None or crop is None:
            return False
        different = _differs(known, crop).sum()
        if different < _SAME:
            return True
        blank = np.broadcast_to(np.median(known, (0, 1)), known.shape)
        if different > 0.6 * _differs(known, blank).sum():
            return False
        # A letter changed, or only something beside the words.
        return self._reads(row, self._picture(i), self._box(row.box, 2))

    def _reads(self, row, picture, box):
        """Read one known place, and compare it with a line."""
        x0, y0, x1, y1 = box
        key = normalize(recognize_line(picture[y0:y1, x0:x1], self._scale))
        return key == row.key or (self._key in row.key and self._key in key)

    def _gaps(self, chunk, low, high, start, end):
        """Boxes and times of text-like areas that were not read."""
        import cv2

        unread = chunk.unread[low:high]
        area = unread.any(0).astype(np.uint8)
        if not area.any():
            return []
        count, labels = cv2.connectedComponents(cv2.dilate(area, np.ones((3, 5))))
        gaps = []
        for label in range(1, count):
            part = unread & (labels == label)
            rows, columns = np.nonzero(part.any(0))
            samples = np.flatnonzero(part.any((1, 2))) + low
            box = columns.min(), rows.min(), columns.max() + 1, rows.max() + 1
            first = chunk.stamps[samples[0]]
            if first >= end:
                # It may have appeared since the sample before.
                first = chunk.stamps[max(0, samples[0] - 1)]
            gaps.append(
                {
                    "start_s": max(start, first) / 1e6,
                    "end_s": min(end, chunk.stamps[samples[-1] + 1]) / 1e6,
                    "box": self._box([float(v * _BLOCK) for v in box], 0),
                }
            )
        return gaps

    def _box(self, box, margin):
        """Whole pixels inside the picture, as look takes them in crop."""
        width, height = self._size
        x0, y0, x1, y1 = box
        return [
            max(0, int(x0) - margin),
            max(0, int(y0) - margin),
            min(width, int(np.ceil(x1)) + margin),
            min(height, int(np.ceil(y1)) + margin),
        ]

    def _match(self, match, start, end, deadline):
        (chunk, row, _), (later, final, _), moved, readings = match
        first, last = chunk.stamps[row.first], later.stamps[final.last + 1]
        path = {}
        if row.first and first > start and monotonic() < deadline:
            first = self._edge(chunk, row, -1, start, deadline)
            if first > start and _scrolled(chunk, row.first):
                known = self._trace(chunk, row, -1, start, deadline, path)
                if known < row.first:
                    first = min(first, chunk.stamps[known])
        late = final.last + 2 < len(later.stamps) and later.stamps[final.last] < end
        if late and monotonic() < deadline:
            last = self._edge(later, final, 1, end, deadline)
            if last < end and _scrolled(later, final.last + 1):
                known = self._trace(later, final, 1, end, deadline, path)
                if known > final.last:
                    last = max(last, later.stamps[known + 1])
        if last <= start or first > end:
            return None
        return _Found(first, last, moved, readings, path)

    def _describe(self, found, start, end):
        first, last, readings = found.first, found.last, found.readings

        def distance(reading):
            at = reading[0].stamps[reading[1].seen]
            return max(start - at, at - end, 0)

        # Give the text and place as read nearest to the range.
        chunk, row, similar = min(readings, key=distance)
        body = {
            "text": row.text[:200],
            "start_s": max(start, first) / 1e6,
            "end_s": min(end, last) / 1e6,
            "seen_s": chunk.stamps[row.seen] / 1e6,
            "box": self._box(row.box, 4),
            "exact": not similar,
        }
        if found.moved:
            body["moved"] = True
        # The words may stay while the rest of the line, or the whole line, changes.
        others = {}
        for c, r, _ in sorted(readings, key=lambda f: f[0].stamps[f[1].seen]):
            a, b = c.stamps[r.whole[0]], c.stamps[r.whole[1] + 1]
            if r.key != row.key and a < end and b > start:
                seen = c.stamps[r.seen] / 1e6
                others.setdefault(r.key, {"text": r.text[:200], "seen_s": seen})
        if others:
            body["also"] = list(others.values())[:MAX_ALSO]
            body["also_omitted"] = max(0, len(others) - MAX_ALSO)
        return body

    def _trace(self, chunk, row, step, limit, deadline, path):
        """Follow a line that scrolls. Returns the last sample that shows it.

        path receives its place in the samples in between.
        """
        known = row.first if step < 0 else row.last
        picture = self._picture(chunk.ids[row.seen])
        if picture is None:
            return known
        x0, y0, x1, y1 = self._box(row.box, 0)
        line = picture[y0:y1, x0:x1]
        while 0 <= known + step < len(chunk.ids) and monotonic() < deadline:
            if (chunk.stamps[known] - limit) * step >= 0:
                break
            picture = self._picture(chunk.ids[known + step])
            if picture is None:
                break
            # Lines scroll up or down far more often than sideways, so look there first.
            strip = picture[:, x0:x1]
            _, score, _, (x, y) = _find(strip, line)
            x += x0
            if score < 0.7:
                _, score, _, (x, y) = _find(picture, line)
            # Lines of a log look alike, so read it.
            if score < 0.7 or not self._reads(
                row, picture, self._box((x, y, x + x1 - x0, y + y1 - y0), 2)
            ):
                break
            known += step
            path[chunk.stamps[known]] = x, y
        return known

    def _edge(self, chunk, row, step, limit, deadline):
        """Find the frame where the text appears (step -1) or disappears (step 1).

        Noise and a neighboring cursor can end a state early, so look further while
        the words stay the same.
        """
        at = row.first if step < 0 else row.last
        for _ in range(_REACH):
            beyond = at + step
            if not 0 <= beyond < len(chunk.ids):
                return chunk.stamps[0 if step < 0 else -1]
            if monotonic() > deadline or not self._alike(row, chunk, chunk.ids[beyond]):
                break
            at = beyond
            if (chunk.stamps[at] - limit) * step >= 0:
                return limit
        # Halve the frames between the last sample alike and the first that is not.
        good, bad = chunk.ids[at], chunk.ids[at + step]
        while abs(bad - good) > 1 and monotonic() < deadline:
            middle = (good + bad) // 2
            if self._alike(row, chunk, middle):
                good = middle
            else:
                bad = middle
        return int(self._times[good if step < 0 else bad])


def _find(picture, line):
    import cv2

    return cv2.minMaxLoc(cv2.matchTemplate(picture, line, cv2.TM_CCOEFF_NORMED))


def _explained(picture, views, shape):
    """Blocks of a picture that look like the same block of a moved view.

    views are (picture, (dx, dy)). Blocks are compared in quarters, because the edge
    of a scrolling area can run through one.
    """
    import cv2

    height, width = picture.shape[:2]
    cells = shape[0] * 2, shape[1] * 2
    size = cells[1] * _BLOCK // 2, cells[0] * _BLOCK // 2
    smooth = cv2.blur(picture, (4, 4))
    near = np.ones((17, 17), np.uint8)
    contrast = cv2.subtract(cv2.dilate(picture, near), cv2.erode(picture, near))
    limit = np.maximum(12, contrast.max(-1) // 4)
    explained = np.zeros(cells, bool)
    for view, (dx, dy) in views:
        move = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
        other = cv2.warpAffine(cv2.blur(view, (4, 4)), move, (width, height))
        known = np.full((height, width), 255, np.uint8)
        known = cv2.warpAffine(known, move, (width, height))
        wrong = (cv2.absdiff(smooth, other).max(-1) > limit) | (known < 255)
        padded = np.zeros(size[::-1], np.uint8)
        padded[:height, :width] = wrong
        counts = padded.reshape(cells[0], _BLOCK // 2, cells[1], _BLOCK // 2)
        explained |= counts.sum((1, 3)) < 3
    return explained.reshape(shape[0], 2, shape[1], 2).all((1, 3))


def _differs(known, other):
    """Mark pixels where a letter seems to differ.

    Averaging small areas removes noise, and a stroke still stands out from it.
    """
    import cv2

    contrast = max(_CHANGE, int((known.max((0, 1)) - known.min((0, 1))).max()))
    smooth = cv2.blur((known - other).astype(np.float32), (4, 4))
    return np.abs(smooth).max(-1) > contrast / 4


def _overlaps(match, start, end):
    """Whether a match may be on screen in a range, to the nearest sample."""
    (chunk, row, _), (later, final, _), *_ = match
    begins = chunk.stamps[max(0, row.first - 1)]
    return begins <= end and later.stamps[final.last + 1] >= start


def _scrolled(chunk, k):
    """Whether the picture scrolled just before or at sample k."""
    return any(a < k <= b for a, b, _, _ in chunk.shifts)


def _size(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _part(row, first, last):
    """Estimate where some characters are on a line, by their position in its key."""
    ends = [0]
    for c in row.text:
        ends.append(ends[-1] + len(normalize(c)))
    first, last = max(0, bisect_right(ends, first) - 1), bisect_left(ends, last)
    x0, y0, x1, y1 = row.box
    share = (x1 - x0) / max(1, len(row.text))
    return x0 + first * share, y0, min(x1, x0 + last * share), y1


def _cover(box):
    """Blocks under the middle of a line, leaving out lines that touch it."""
    x0, y0, x1, y1 = box
    margin = (y1 - y0) * 0.2
    top, bottom = int((y0 + margin) // _BLOCK), int((y1 - margin) // _BLOCK) + 1
    return (
        slice(max(0, top), max(1, bottom)),
        slice(max(0, int(x0 // _BLOCK)), max(1, int(x1 // _BLOCK) + 1)),
    )


def _regions(need, letters):
    """Boxes of blocks around new text, widened to whole lines."""
    import cv2

    height, width = need.shape
    joined = cv2.dilate(need.astype(np.uint8), np.ones((3, 5), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    boxes = []
    for x, y, w, h, _ in stats[1:].tolist():
        columns = letters[y : y + h].any(0)
        left, right = x, x + w
        # Flat blocks end a line. Large letters have wider gaps.
        gap = max(3, h)
        while columns[max(0, left - gap) : left].any():
            left = max(0, left - gap)
        while columns[right : right + gap].any():
            right = min(width, right + gap)
        box = [max(0, y - 2), max(0, left - 1), y + h + 2, right + 1]
        boxes.append([box[0], box[1], min(height, box[2]), min(width, box[3])])
    merged = True
    while merged:
        merged = False
        for a, b in ((a, b) for n, a in enumerate(boxes) for b in boxes[n + 1 :]):
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                boxes.remove(a)
                boxes.remove(b)
                boxes.append([*map(min, a[:2], b[:2]), *map(max, a[2:], b[2:])])
                merged = True
                break
    return boxes


def _moves(chunk, a, b):
    """Groups of lines that two readings share, moved by one distance.

    Each has the distance, and the boxes of its lines before and after.
    """

    def lines(k):
        shown = [r for r in chunk.rows if r.first <= k <= r.last and len(r.key) >= 6]
        counts = Counter(r.key for r in shown)
        return {r.key: r.box for r in shown if counts[r.key] == 1}

    before, after = lines(a), lines(b)
    pairs = [(before[key], after[key]) for key in before if key in after]
    steps = [(new[0] - old[0], new[1] - old[1]) for old, new in pairs]
    groups = Counter((round(x / 4), round(y / 4)) for x, y in steps)
    moves = []
    for (x, y), _ in groups.most_common(2):
        x, y = 4 * x, 4 * y
        near = [
            pair
            for pair, (dx, dy) in zip(pairs, steps, strict=True)
            if abs(dx - x) <= 6 and abs(dy - y) <= 6
        ]
        if len(near) >= 3 and max(abs(x), abs(y)) >= 8:
            moves.append((x, y, near))
    return moves


def _unite(matches):
    """Join matches that turned out to be one line, now that their times are known."""
    output = []
    for match in matches:
        for other in output:
            if match.first <= other.last and (
                _meets(other, match) or _meets(match, other)
            ):
                other.last = max(other.last, match.last)
                other.moved |= match.moved or bool(match.path)
                other.readings += match.readings
                other.path |= match.path
                break
        else:
            output.append(match)
    return output


def _meets(match, other):
    """Whether a line passes through a place where the other was read."""
    for chunk, row, _ in other.readings:
        at, (x0, y0, _, y1) = chunk.stamps[row.seen], row.box
        if not match.first <= at < match.last:
            continue
        places = [match.path[at]] if at in match.path else []
        if not match.path and not match.moved:
            places = [r.box[:2] for _, r, _ in match.readings]
        height = (y1 - y0) / 2
        if any(abs(x - x0) < 2 * height and abs(y - y0) < height for x, y in places):
            return True
    return False


def _merge(found):
    """Join readings of one line that follow each other in time.

    Returns the first and the last reading, whether the line moved, and all readings.
    """
    found = sorted(found, key=lambda f: f[0].stamps[f[1].first])
    matches = []
    for item in found:
        chunk, row, _ = item
        for match in matches:
            earlier, last, _ = match[1]
            ends = earlier.stamps[last.last + 1]
            x, y = row.box[0] - last.box[0], row.box[1] - last.box[1]
            height = row.box[3] - row.box[1]
            level = abs(y) < height / 2
            touching = row.box[0] < last.box[2] and last.box[0] < row.box[2]
            if level and touching and chunk.stamps[row.first] <= ends:
                break
            if earlier is chunk and any(
                a <= last.last + 1
                and row.first <= b
                and last.first <= b
                and abs(x - dx) < height
                and abs(y - dy) < height / 2
                for a, b, dx, dy in chunk.shifts
            ):
                match[2] = True
                break
        else:
            matches.append([item, item, False, [item]])
            continue
        match[3].append(item)
        if chunk.stamps[row.last + 1] >= earlier.stamps[last.last + 1]:
            match[1] = item
    return matches
