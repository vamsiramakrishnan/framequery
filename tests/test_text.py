"""Search recordings for text whose place and time are known in advance."""

import asyncio
import json
import os
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest
from framequery import LocalVideos, RequestError, overview, text
from PIL import Image, ImageDraw, ImageFont

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")

ERROR = "TypeError: Cannot read properties of undefined"
SIZE = 640, 360


def page(*lines, size=SIZE, back="white", ink="black", points=18):
    """Draw lines given as (x, y, text)."""
    picture = Image.new("RGB", size, back)
    draw = ImageDraw.Draw(picture)
    for x, y, line in lines:
        draw.text((x, y), line, ink, ImageFont.load_default(points))
    return picture


def film(path, *scenes, rate=10):
    """Record (picture, frames) pairs, one after another."""
    size = scenes[0][0].size
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo"]
    command += ["-pix_fmt", "rgb24", "-s", "x".join(map(str, size)), "-r", str(rate)]
    command += ["-i", "-", "-pix_fmt", "yuv420p", "-crf", "12", str(path)]
    command.remove("-nostdin")
    data = b"".join(picture.tobytes() * count for picture, count in scenes)
    subprocess.run(command, input=data, check=True, timeout=60)
    return path


HOME = [(20, 20, "Shopping cart"), (20, 60, "Three items in your order")]


def shop(path):
    """An error from 1.3 s to 3.1 s."""
    failed = page(*HOME, (120, 200, ERROR))
    return film(path, (page(*HOME), 13), (failed, 18), (page(*HOME), 12))


@pytest.fixture
def videos(tmp_path):
    with LocalVideos([tmp_path]) as v:
        yield v


@pytest.fixture
def readings(monkeypatch):
    """Count the pictures that were read."""
    calls, real = [], text.recognize

    def recognize(*args):
        calls.append(args[0].shape)
        return real(*args)

    monkeypatch.setattr(text, "recognize", recognize)
    return calls


def only(body):
    assert len(body["matches"]) == 1, body["matches"]
    return body["matches"][0]


def finish(videos, *args, **options):
    """Repeat a search until everything is read."""
    for _ in range(100):
        body = videos.find_text(*args, **options)
        if body["complete"]:
            return body
    raise AssertionError(body["unread"])


def distance(pattern, line):
    """Fewest edits that turn pattern into some part of line."""
    row = [0] * (len(line) + 1)
    for n, a in enumerate(pattern, 1):
        before, row[0] = row[0], n
        for m, b in enumerate(line, 1):
            cost = min(before + (a != b), row[m] + 1, row[m - 1] + 1)
            before, row[m] = row[m], cost
    return min(row)


def test_similar_text_allows_one_error_in_eight():
    pick = random.Random(4)
    similar = 0
    for _ in range(3000):
        query = "".join(pick.choices("abc", k=pick.randint(1, 20)))
        line = "".join(pick.choices("abc", k=pick.randint(0, 30)))
        if pick.random() < 0.5:
            line += query[: pick.randint(0, 20)] + query[pick.randint(0, 20) :]
        errors = distance(query, line)
        allowed = 0 if len(query) < 6 else -(-len(query) // 8)
        found = text.contains(line, query)
        if errors > allowed:
            assert found is None, (query, line)
            continue
        level, first, last = found
        assert level == min(errors, 1), (query, line)
        assert distance(query, line[:last]) <= allowed
        assert first == max(0, last - len(query))
        similar += level
    assert similar > 100


def test_case_spaces_and_quotes_do_not_matter():
    assert text.normalize("Can’t  Read\u00a0“x” –") == text.normalize('can\'t read"x"-')


def test_lookalike_characters_are_similar():
    assert text.contains("ltem", "item") == (1, 0, 4)
    assert text.contains("port:8o8o", "8080") is not None
    assert text.contains("hello", "10")[0] == 1
    assert text.contains("item", "atom") is None


def test_finds_when_and_where_an_error_is_shown(tmp_path, videos):
    shop(tmp_path / "a.mp4")
    body = videos.find_text("a.mp4", "cannot read PROPERTIES")
    match = only(body)
    assert text.normalize(match["text"]) == text.normalize(ERROR)
    assert (match["start_s"], match["end_s"], match["exact"]) == (1.3, 3.1, True)
    assert 1.3 <= match["seen_s"] < 3.1
    x0, y0, x1, y1 = match["box"]
    assert 100 < x0 <= 120 and 185 < y0 <= 204 and 216 < y1 < 235
    assert 120 + ImageFont.load_default(18).getlength(ERROR) - 2 <= x1 < 560
    assert body["complete"] and body["unread"] == [] and body["range_s"] == [0, 4.3]
    row = videos.look("a.mp4", times_s=[match["seen_s"]], crop=match["box"])
    assert row["frames"][0]["image"]["width"] == x1 - x0


def test_absent_text_is_only_absent_when_everything_was_read(
    tmp_path, videos, monkeypatch
):
    shop(tmp_path / "a.mp4")
    monkeypatch.setattr(text, "BUDGET_S", 0)
    first = videos.find_text("a.mp4", "permission denied")
    assert first["matches"] == [] and not first["complete"]
    assert min(u["start_s"] for u in first["unread"]) == 0
    assert max(u["end_s"] for u in first["unread"]) == 4.3
    body = finish(videos, "a.mp4", "permission denied")
    assert body["matches"] == [] and body["unread"] == []
    assert only(videos.find_text("a.mp4", ERROR))["start_s"] == 1.3


def test_later_searches_read_nothing_again(tmp_path, videos, readings):
    shop(tmp_path / "a.mp4")
    videos.find_text("a.mp4", ERROR)
    count = len(readings)
    assert 1 < count <= 4
    assert only(videos.find_text("a.mp4", "shopping cart"))["end_s"] == 4.3
    assert len(readings) == count
    shop(tmp_path / "b.mp4").replace(tmp_path / "a.mp4")
    with pytest.raises(RequestError, match="changed since it was opened"):
        videos.find_text("a.mp4", ERROR)
    assert only(videos.find_text("a.mp4", ERROR))["start_s"] == 1.3
    assert len(readings) > count


def test_a_range_limits_times_and_reading(tmp_path, videos, readings):
    shop(tmp_path / "a.mp4")
    early = videos.find_text("a.mp4", ERROR, end_s=1.0)
    assert early["matches"] == [] and early["complete"]
    # The range includes the picture at its end.
    match = only(videos.find_text("a.mp4", ERROR, start_s=2, end_s=2.5))
    assert (match["start_s"], match["end_s"]) == (2, 2.5)
    count = len(readings)
    assert only(videos.find_text("a.mp4", ERROR, start_s=3.05))["end_s"] == 3.1
    assert len(readings) == count


@pytest.mark.parametrize(
    ("start", "end", "shown"),
    [
        (1.0, 1.35, (1.3, 1.35)),
        (1.0, 1.28, None),
        (3.15, 4, None),
        (3.05, 4, (3.05, 3.1)),
    ],
)
def test_ranges_may_end_between_samples(tmp_path, videos, start, end, shown):
    shop(tmp_path / "a.mp4")
    body = videos.find_text("a.mp4", ERROR, start_s=start, end_s=end)
    assert body["complete"]
    assert [(m["start_s"], m["end_s"]) for m in body["matches"]] == [shown] * bool(
        shown
    )


def test_time_follows_the_matching_part_of_a_line(tmp_path, videos):
    def editor(n):
        return page((20, 320, "todoitem.py"), (160, 320, f"Line {n * 7 % 90}, All"))

    film(tmp_path / "a.mp4", (page(*HOME), 10), *((editor(n), 2) for n in range(20)))
    match = only(videos.find_text("a.mp4", "todoitem.py"))
    assert (match["start_s"], match["end_s"]) == (1.0, 5.0)


def test_time_starts_when_the_words_were_typed(tmp_path, videos):
    line = "class TodoItem has a title and a done flag"
    typed = [(page((20, 100, line[:n])), 2) for n in range(len(line))]
    film(tmp_path / "a.mp4", *typed, (page((20, 100, line)), 15))
    match = only(videos.find_text("a.mp4", "class TodoItem"))
    assert match["start_s"] == pytest.approx(2.8, abs=0.4)
    assert match["end_s"] == 9.9


def test_text_on_the_last_frame_counts(tmp_path, videos):
    film(tmp_path / "a.mp4", (page(*HOME), 20), (page((40, 90, ERROR)), 1))
    match = only(videos.find_text("a.mp4", ERROR))
    assert (match["start_s"], match["end_s"]) == (2.0, 2.1)


def test_scrolling_output_is_found_in_few_readings(tmp_path, videos, readings):
    def console(top):
        names = ((n, f"[{n:03}] compiled module part_{n * 37}.ts") for n in range(80))
        rows = [(8, n * 22 - top + 4, line) for n, line in names]
        return page(*(r for r in rows if -22 < r[1] < 360), back="black", ink="white")

    film(tmp_path / "a.mp4", *((console(n * 6), 1) for n in range(200)), rate=25)
    body = finish(videos, "a.mp4", "part_1443.ts")  # Line 39, 862 pixels down.
    match = only(body)
    assert match["exact"] and match["moved"]
    assert match["start_s"] == pytest.approx((862 - 344) / 150, abs=0.3)
    assert match["end_s"] == pytest.approx(866 / 150, abs=0.3)
    # A short range gives the place from the nearest reading.
    for at in (3.8, 4.7, 5.6):
        match = only(
            videos.find_text("a.mp4", "part_1443.ts", start_s=at, end_s=at + 0.01)
        )
        assert abs(match["seen_s"] - at) < 1
        top = 862 - 150 * match["seen_s"]
        assert match["box"][1] - 2 < top < match["box"][3]
    for n in (0, 20, 50, 60):
        assert videos.find_text("a.mp4", f"part_{n * 37}.ts")["matches"][0]["exact"]
    pages = [shape for shape in readings if shape[0] > 100]  # Not checks of one line.
    assert len(pages) < 16


def test_scrolling_down_and_back_hides_nothing(tmp_path, videos):
    words = ["alpha", "bravo", "delta", "gamma", "kilo", "lima", "omega", "sierra"]
    rows = [f"{words[n % 8]} {words[n * 3 % 7]} {n * 7919 % 1000}" for n in range(40)]

    def console(top):
        places = [(8, n * 40 - top + 10, row) for n, row in enumerate(rows)]
        return page(*(r for r in places if -30 < r[1] < 360))

    down = [n * 20 for n in range(9)]
    scenes = [(console(0), 20), *((console(y), 2) for y in [*down, *down[::-1]])]
    film(tmp_path / "a.mp4", *scenes, (console(40), 20))
    body = finish(videos, "a.mp4", rows[12])  # Only on screen around 3.8 s.
    assert abs(only(body)["seen_s"] - 3.8) < 0.3


def test_a_status_line_under_scrolling_output_is_read(tmp_path, videos):
    """It is overwritten, while the lines above it scroll."""
    failed = [
        "billing",
        "search",
        "quota",
        "login",
        "upload",
        "report",
        "export",
        "mail",
    ]

    def console(n):
        log = [
            (8, 14 + 22 * i, f"[{n + i:03}] built part {(n + i) * 37}")
            for i in range(14)
        ]
        return page(*log, (8, 330, f"Error: {failed[n]} service stopped"))

    film(tmp_path / "a.mp4", *((console(n), 8) for n in range(8)))
    finish(videos, "a.mp4", "nothing")
    for n, name in enumerate(failed):
        match = only(videos.find_text("a.mp4", f"{name} service"))
        assert match["start_s"] == pytest.approx(0.8 * n, abs=0.11)
        assert match["end_s"] == pytest.approx(0.8 * (n + 1), abs=0.11)


@pytest.mark.parametrize(
    ("shown", "other"),
    [
        ("Status code: 200", "Status code: 500"),
        ("Retry attempt 1 of 5 failed", "Retry attempt 2 of 5 failed"),
        ("Error in line 118 of main.py", "Error in line 178 of main.py"),
    ],
)
def test_a_changed_digit_ends_a_match(tmp_path, videos, shown, other):
    a, b = page((20, 100, shown)), page((20, 100, other))
    film(tmp_path / "a.mp4", (a, 20), (b, 20), (a, 20))
    matches = videos.find_text("a.mp4", shown)["matches"]
    assert [(m["start_s"], m["end_s"]) for m in matches] == [(0, 2), (4, 6)]


@pytest.mark.parametrize(
    ("words", "points", "label", "ink"),
    [
        (["Port 8081 open", "Port 8087 open"], 11, "black", "black"),
        (["Error in line 118", "Error in line 119"], 11, "black", "black"),
        (["Status code 200", "Status code 500"], 15, "black", "#a0a0a0"),
        (["Build number 1183", "Build number 1188"], 15, "black", "#a0a0a0"),
    ],
)
def test_small_and_pale_changes_end_a_match(
    tmp_path, videos, words, points, label, ink
):
    """The label is darker than the value that changes."""

    def shown(line):
        picture = page(*HOME, size=(1280, 720))
        draw, font = ImageDraw.Draw(picture), ImageFont.load_default(points)
        start, value = line[: line.index(" ") + 1], line[line.index(" ") + 1 :]
        draw.text((40, 150), start, label, font)
        draw.text((40 + draw.textlength(start, font), 150), value, ink, font)
        return picture

    a, b = map(shown, words)
    film(tmp_path / "a.mp4", (a, 20), (b, 20), (a, 20))
    for word, times in zip(words, ([(0, 2), (4, 6)], [(2, 4)]), strict=True):
        matches = videos.find_text("a.mp4", word)["matches"]
        assert [(m["start_s"], m["end_s"]) for m in matches] == times
        assert all(m["exact"] for m in matches)


def field(value, ink, *lines):
    """A pale value inside a dark border."""
    picture = page(*lines, points=14)
    draw = ImageDraw.Draw(picture)
    draw.rectangle((6, 8, 250, 32), outline="black", width=2)
    draw.text((14, 12), f"Filter {value}", ink, ImageFont.load_default(13))
    return picture


FRUIT = [
    "apple",
    "walnut",
    "cashew",
    "lemon",
    "carrot",
    "grape",
    "garlic",
    "mango",
    "celery",
    "banana",
]


def test_a_border_does_not_hide_changes(tmp_path, videos):
    film(tmp_path / "a.mp4", *((field(word, "#8c959f"), 15) for word in FRUIT[:4]))
    for n, word in enumerate(FRUIT[:4]):
        match = only(videos.find_text("a.mp4", f"filter {word}"))
        assert (match["start_s"], match["end_s"]) == (1.5 * n, 1.5 * n + 1.5)


@pytest.mark.parametrize("ink", ["#57606a", "#8c959f", "black"])
def test_a_bordered_field_above_scrolling_output_is_read(tmp_path, videos, ink):
    def shown(n):
        lines = (
            f"[{n + i:03}] compiled module {(n + i) * 7919 % 1000}" for i in range(14)
        )
        rows = [(8, 44 + 22 * i, line) for i, line in enumerate(lines)]
        return field(FRUIT[n], ink, *rows)

    film(tmp_path / "a.mp4", *((shown(n), 7) for n in range(10)))
    finish(videos, "a.mp4", "nothing")
    for n, word in enumerate(FRUIT):
        match = only(videos.find_text("a.mp4", f"filter {word}"))
        assert match["exact"]
        assert match["start_s"] == pytest.approx(0.7 * n, abs=0.11)
        assert match["end_s"] == pytest.approx(0.7 * (n + 1), abs=0.11)


@pytest.mark.parametrize(("words", "gap", "speed"), [("{}", 70, 9), ("{} menu", 70, 3)])
def test_far_apart_scrolling_lines_are_followed(tmp_path, videos, words, gap, speed):
    """No three lines are on screen together for long, and none of them rests."""

    def shown(t):
        places = ((n, 360 + n * gap - t * speed) for n in range(len(FRUIT)))
        rows = ((60, y, words.format(FRUIT[n])) for n, y in places if -30 < y < 360)
        return page(*rows)

    film(tmp_path / "a.mp4", *((shown(t), 1) for t in range(1060 // speed)), rate=25)
    finish(videos, "a.mp4", "nothing")
    for n, word in enumerate(FRUIT):
        match = only(videos.find_text("a.mp4", words.format(word)))
        # It can be read while all of it is inside the picture.
        start, end = (n * gap + 22) / speed / 25, (n * gap + 364) / speed / 25
        assert match["start_s"] == pytest.approx(start, abs=0.3)
        assert match["end_s"] == pytest.approx(end, abs=0.3)


def test_matches_end_when_their_log_line_leaves(tmp_path, videos):
    words = ["alpha", "bravo", "delta", "gamma", "kilo", "lima", "omega", "sierra"]

    def log(top):
        lines = (f"[{n:03}] built {words[n % 8]}" for n in range(top, top + 15))
        return page(*((8, 8 + 22 * i, line) for i, line in enumerate(lines)))

    film(tmp_path / "a.mp4", *((log(n), 5) for n in range(24)))
    finish(videos, "a.mp4", "nothing")
    matches = videos.find_text("a.mp4", "built", start_s=5, end_s=8)["matches"]
    assert len(matches) == 20
    for match in matches:
        line = int(match["text"][1:4])
        first = max(5, (line - 14) * 0.5)
        assert match["start_s"] == pytest.approx(first, abs=0.26)
        assert match["end_s"] == pytest.approx(min(8, (line + 1) * 0.5), abs=0.26)
        assert "also" not in match
    everything = videos.find_text("a.mp4", "built")
    assert len(everything["matches"]) == 20
    assert everything["matches_omitted"] == 38 - 20  # Lines, not readings.


def test_alternating_states_are_apart(tmp_path, videos):
    states = [page((20, 100, f"State: {word}")) for word in ("online", "offline")]
    film(tmp_path / "a.mp4", *((states[n % 2], 6) for n in range(8)))
    matches = videos.find_text("a.mp4", "state: online")["matches"]
    times = [(m["start_s"], m["end_s"]) for m in matches]
    assert times == [(0, 0.6), (1.2, 1.8), (2.4, 3.0), (3.6, 4.2)]


def test_slow_seeking_does_not_stretch_a_call(tmp_path, videos, monkeypatch):
    """In a file with one key frame, each step back takes many seconds."""

    def log(n):
        lines = (f"[{n + i:03}] built part {(n + i) * 37}" for i in range(14))
        return page(*((8, 8 + 22 * i, line) for i, line in enumerate(lines)))

    film(tmp_path / "a.mp4", *((log(n), 3) for n in range(60)))
    real, now, at = overview.Reader.read, [0.0], [0]

    def read(self, ids, *args, **options):
        if ids[0] < at[0]:
            now[0] += 14
        at[0] = ids[-1]
        now[0] += 0.01
        return real(self, ids, *args, **options)

    monkeypatch.setattr(overview.Reader, "read", read)
    monkeypatch.setattr(text, "monotonic", lambda: now[0])
    for _ in range(60):
        began = now[0]
        body = videos.find_text("a.mp4", "part 1480")
        assert now[0] - began < 60
        if body["complete"]:
            break
    assert body["complete"] and only(body)["exact"]


def test_other_lines_at_the_same_place_are_listed(tmp_path, videos):
    names = ["Error: cannot open alpha.txt", "Error: no space left on disk"]
    film(tmp_path / "a.mp4", *((page((20, 100, name)), 20) for name in names))
    match = only(videos.find_text("a.mp4", "error"))
    assert (match["text"], match["start_s"], match["end_s"]) == (names[0], 0, 4)
    (other,) = match["also"]
    assert other["text"] == names[1] and 2 <= other["seen_s"] < 4
    match = only(videos.find_text("a.mp4", "error", end_s=1))
    assert "also" not in match
    many = [
        (page((20, 100, f"Batch job {n * 7919 % 1000} finished")), 5) for n in range(15)
    ]
    film(tmp_path / "b.mp4", *many)
    match = only(videos.find_text("b.mp4", "batch job"))
    assert len(match["also"]) == 10 and match["also_omitted"] == 4


def test_a_spinner_beside_text_does_not_cut_its_times(tmp_path, videos):
    def busy(n):
        picture = page((60, 100, "Uploading report"))
        angle = n * 47
        ImageDraw.Draw(picture).arc((34, 102, 52, 120), angle, angle + 250, "black", 3)
        return picture

    film(tmp_path / "a.mp4", (page(*HOME), 13), *((busy(n), 1) for n in range(22)))
    match = only(videos.find_text("a.mp4", "uploading report"))
    assert (match["start_s"], match["end_s"]) == (1.3, 3.5)
    assert "moved" not in match


def toasts(*lines):
    return page(
        (20, 20, "Inbox"), *[(380, 60 + 40 * n, t) for n, t in enumerate(lines)]
    )


def test_notices_that_move_up_stay_apart(tmp_path, videos):
    a, b, c = (f"Upload failed: {name}" for name in ("alpha", "bravo", "delta"))
    shown = [[a], [a, b], [a, b, c], [b, c], [c]]
    film(tmp_path / "a.mp4", *[(toasts(*lines), 15) for lines in shown])
    matches = finish(videos, "a.mp4", "upload failed")["matches"]
    times = [(m["text"][-5:], m["start_s"], m["end_s"]) for m in matches]
    assert times == [("alpha", 0, 4.5), ("bravo", 1.5, 6), ("delta", 3, 7.5)]
    assert not any("also" in m for m in matches)


def test_a_notice_that_takes_the_place_of_another_is_apart(tmp_path, videos):
    a, b = "Upload failed: a.txt", "Upload failed: b.txt"
    scenes = [(toasts(a), 15), (toasts(a, b), 15), (toasts(b), 15)]
    film(tmp_path / "a.mp4", *scenes)
    matches = finish(videos, "a.mp4", "upload failed")["matches"]
    assert [(m["start_s"], m["end_s"]) for m in matches] == [(0, 3), (1.5, 4.5)]


def arrow(picture, x, y):
    """A pointer with its tip at x, y."""
    shape = [(0, 0), (0, 17), (4, 13), (7, 19), (10, 18), (7, 12), (12, 12)]
    picture = picture.copy()
    points = [(x + a, y + b) for a, b in shape]
    ImageDraw.Draw(picture).polygon(points, "black", outline="white")
    return picture


def test_a_change_under_a_pointer_ends_a_match(tmp_path, videos):
    one, two = (page(*HOME[:1], (40, 150, f"Payment {n} due")) for n in (8081, 8087))
    scenes = [(one, 20), (arrow(one, 146, 155), 20), (arrow(two, 146, 155), 10)]
    film(tmp_path / "a.mp4", *scenes, (two, 20))
    match = only(finish(videos, "a.mp4", "payment 8081 due"))
    # The pointer covers the digit from 2 s, and it changes at 4 s.
    assert match["start_s"] == 0 and 2 <= match["end_s"] <= 5
    match = only(finish(videos, "a.mp4", "payment 8087 due"))
    assert 2 <= match["start_s"] <= 5 and match["end_s"] == 7


def test_a_pointer_that_stops_on_words_does_not_split_a_match(tmp_path, videos):
    shown = page(*HOME[:1], (40, 150, "Payment was declined"))
    stops = [(arrow(shown, x, y), 4) for x, y in ((45, 152), (110, 156), (160, 150))]
    film(tmp_path / "a.mp4", (shown, 15), *stops, (shown, 15))
    match = only(finish(videos, "a.mp4", "payment was declined"))
    assert (match["start_s"], match["end_s"]) == (0, 4.2)


def reading(chunk, line, box, first, last, **options):
    """A match of one reading, and its times in samples."""
    row = text._Row(line, text.normalize(line), box, first, first, last)
    row = text.replace(row, part=box, whole=(first, last), **options)
    return [(chunk, row, 0), (chunk, row, 0), False, [(chunk, row, 0)], {}]


def blank(samples):
    """A chunk with nothing on it."""
    blocks = np.zeros((samples, 4, 40), bool)
    lost = np.zeros(samples, bool)
    stamps = [n * text.STEP_US for n in range(samples + 1)]
    return text._Chunk(list(range(samples)), stamps, blocks, blocks.copy(), lost)


def test_overlapping_readings_of_a_still_line_are_one_match():
    chunk, box = blank(80), (25, 2, 191, 19)
    early, late = (reading(chunk, "File Edit", box, *s) for s in ((3, 12), (56, 79)))
    # A clock beside the line is sometimes read with it.
    early[3] += reading(chunk, "File Edit 10:31", (25, 2, 290, 19), 10, 12)[3]
    early, late = (text._summary(m) for m in (early, late))
    # Each was followed on its own, up to where the line looked different.
    early.last, late.first = chunk.stamps[53], chunk.stamps[14]
    (match,) = text._unite([early, late])
    assert (match.first, match.last) == (chunk.stamps[3], chunk.stamps[80])
    assert len(match.readings) == 3 and not match.moved


def test_equal_lines_that_moved_are_not_one_still_line():
    chunk, box = blank(80), (25, 2, 191, 19)
    early = text._summary(reading(chunk, "File Edit", box, 3, 12))
    late = text._summary(reading(chunk, "File Edit", box, 30, 40))
    early.last, early.moved = chunk.stamps[35], True
    early.path = {stamp: (25, 90) for stamp in chunk.stamps[13:35]}
    assert len(text._unite([early, late])) == 2


def test_lines_take_a_place_only_when_one_moves_there():
    chunk, upper, lower = blank(80), (20, 40, 180, 58), (20, 80, 180, 98)

    def row(line, box, first, last):
        return reading(chunk, line, box, first, last)[0][1]

    old, new = row("alpha left", upper, 0, 9), row("bravo left", upper, 10, 19)
    rows = [old, row("bravo left", lower, 4, 9), new, row("delta left", upper, 20, 29)]
    jumps = text._jumps(rows)
    taken = [text._replaced(r, jumps) for r in rows]
    assert taken == [(False, True), (False, True), (True, False), (False, False)]


def test_readings_of_a_scrolling_line_join_up_to_two_seconds_apart():
    for gap, count in ((7, 1), (12, 2)):
        chunk = blank(80)
        chunk.shifts = [(0, 30, 0, -44, (0, 0, 640, 360))]
        found = reading(chunk, "built target", (8, 90, 120, 106), 3, 4)[3]
        later = reading(chunk, "built target", (8, 46, 120, 62), 4 + gap, 20)[3]
        assert len(text._merge(found + later)) == count, gap


def test_readings_of_different_widths_are_not_movement(tmp_path, videos, monkeypatch):
    """A clock can be read with the name beside it, and the name alone."""
    shop(tmp_path / "a.mp4")
    finish(videos, "a.mp4", "order")
    index = next(iter(videos._videos.values())).text
    chunk = blank(80)
    (match, *_) = [reading(chunk, "10:31 Matthew", (409, 1, 630, 18), 20, 30)]
    later = reading(chunk, "Matthew", (537, 1, 630, 17), 31, 40)
    match[1], match[3] = later[1], match[3] + later[3]

    def trace(chunk, row, step, limit, deadline, path):
        known = row.first - 1 if step < 0 else row.last + 1
        path[chunk.stamps[known]] = int(row.box[0]), 1
        return known

    monkeypatch.setattr(index, "_trace", trace)
    monkeypatch.setattr(index, "_edge", lambda c, row, step, *_: c.stamps[row.first])
    found = index._match(match, 0, chunk.stamps[-1], text.monotonic() + 9)
    assert not found.moved


def test_a_line_read_with_a_wider_box_has_not_moved():
    chunk = blank(80)
    found = reading(chunk, "Matthew", (409, 1, 630, 17), 20, 30)[3]
    found += reading(chunk, "Matthew", (537, 1, 630, 17), 31, 40)[3]
    (match,) = text._merge(found)
    assert not match[2]


def test_many_scrolling_matches_are_joined_quickly():
    """Two and a half minutes of a log, where every line has the word."""
    chunk, found = blank(600), []
    chunk.shifts = [(n, n + 4, 0, -44, (0, 0, 640, 360)) for n in range(0, 592, 4)]
    for first in range(0, 592, 4):
        for line in range(14):
            box = (8, 8 + 22 * line, 300, 24 + 22 * line)
            words = f"[{first // 2 + line}] built target"
            found += reading(chunk, words, box, first, first + 3, alone=(True, True))[3]
    began = time.process_time()
    matches = text._merge(found)
    assert time.process_time() - began < 4
    assert len(matches) == len({row.key for _, row, _ in found})


@pytest.mark.parametrize("dx", [2, 5])
def test_lines_that_move_diagonally_are_followed(tmp_path, videos, dx):
    words = "Payment was declined"
    moving = [(page((14 + dx * n, 39 + 2 * n, words)), 1) for n in range(75)]
    film(tmp_path / "a.mp4", *moving, rate=25)
    match = only(finish(videos, "a.mp4", words))
    assert (match["start_s"], match["end_s"], match["moved"]) == (0, 3, True)


def test_lines_that_move_sideways_are_marked(tmp_path, videos):
    words = "Payment was declined"
    moving = [(page((4 * n, 150, words)), 1) for n in range(100)]
    film(tmp_path / "a.mp4", *moving, rate=25)
    match = only(finish(videos, "a.mp4", words))
    assert (match["start_s"], match["end_s"], match["moved"]) == (0, 4, True)


def test_a_line_that_moves_and_stops_is_marked(tmp_path, videos):
    words = "Payment was declined"
    places = [300 - 4 * min(n, 50) for n in range(125)]
    film(tmp_path / "a.mp4", *[(page((40, y, words)), 1) for y in places], rate=25)
    match = only(finish(videos, "a.mp4", words))
    assert (match["start_s"], match["end_s"], match["moved"]) == (0, 5, True)


def test_one_of_two_equal_lines_can_leave(tmp_path, videos):
    words = "Payment was declined"
    both = page((40, 60, words), (40, 250, words))
    film(tmp_path / "a.mp4", (both, 15), (page((40, 250, words)), 15))
    matches = finish(videos, "a.mp4", words)["matches"]
    times = {m["box"][1] > 200: (m["start_s"], m["end_s"]) for m in matches}
    assert times == {False: (0, 1.5), True: (0, 3)} and len(matches) == 2


@pytest.mark.parametrize("x", [140, 160, 340])
@pytest.mark.parametrize("instead", [(), ((40, 80, "Waiting now"),)])
def test_equal_words_side_by_side_have_their_own_times(tmp_path, videos, x, instead):
    left, right = (40, 80, "Failed"), (x, 80, "Failed")
    film(tmp_path / "a.mp4", (page(left, right), 20), (page(*instead, right), 30))
    matches = finish(videos, "a.mp4", "failed")["matches"]
    times = {m["box"][0] > 100: (m["start_s"], m["end_s"]) for m in matches}
    assert times == {False: (0, 2), True: (0, 5)} and len(matches) == 2


@pytest.mark.parametrize(
    "query,lines",
    [
        (
            "to the server",
            ("a.txt to the server", "quarterly-report-final.pdf to the server"),
        ),
        (
            "firefox",
            [
                f"{t} - Firefox"
                for t in ("Inbox", "How to record a screen on Linux", "Cart")
            ]
            * 2,
        ),
    ],
)
def test_words_stay_when_the_start_of_their_line_changes(
    tmp_path, videos, query, lines
):
    film(tmp_path / "a.mp4", *[(page((20, 60, line)), 20) for line in lines])
    match = only(finish(videos, "a.mp4", query))
    assert (match["start_s"], match["end_s"]) == (0, 2 * len(lines))


@pytest.mark.parametrize(
    "words,count",
    [
        (("alpha", "bravo", "ok", "ok", "delta"), 5),
        # Identical lines that move together can count as one.
        (("refused", "331 failed", "881 ok", "ok", "ok", "306 failed"), 5),
    ],
)
def test_lines_of_a_list_that_moves_up_have_their_own_times(
    tmp_path, videos, words, count
):
    def shown(n):
        lines = [f"Payment {word}" for word in words[n:]]
        return page(*[(40, 60 + 40 * k, line) for k, line in enumerate(lines)])

    film(tmp_path / "a.mp4", *[(shown(n), 10) for n in range(len(words))])
    matches = finish(videos, "a.mp4", "payment")["matches"]
    times = {m["text"]: (m["start_s"], m["end_s"]) for m in matches}
    for n, word in enumerate(words):
        if word != "ok":
            assert times[f"Payment {word}"] == (0, n + 1)
    assert len(matches) >= count


def test_a_counter_that_is_pushed_down_is_not_split_at_each_number(tmp_path, videos):
    def screen(n):
        lines = [f"Installed package {k * 371 % 997}" for k in range((n + 1) // 4)]
        lines.append(f"Downloading torch {n // 2 * 6 + 10}%")
        return page(*[(20, 40 + 24 * k, s) for k, s in enumerate(lines)], points=14)

    film(tmp_path / "a.mp4", *[(screen(n), 5) for n in range(40)])
    matches = finish(videos, "a.mp4", "downloading torch")["matches"]
    assert matches[0]["start_s"] == 0 and matches[-1]["end_s"] == 20
    assert len(matches) <= 2


def test_repeated_lines_are_searched_quickly(tmp_path, videos, monkeypatch):
    """Two minutes in which each of 30 lines changes every half second."""
    lines = "GET /health 200 OK worker", "POST /metrics 204 No Content worker"
    places = [8 + 11 * k for k in range(30)]

    def shown(n):
        return [(8, y, lines[(n + k) % 2]) for k, y in enumerate(places)]

    screens = [page(*shown(n), points=9) for n in range(2)]
    film(tmp_path / "a.mp4", *[(screens[n % 2], 1) for n in range(240)], rate=2)
    monkeypatch.setattr(text, "BUDGET_S", 0)
    videos.find_text("a.mp4", "worker")
    chunk = next(iter(videos._videos.values())).text._chunk(0)
    chunk.unread[:] = False
    chunk.rows = [
        reading(chunk, line, (x, y, 180, y + 10), n, n)[0][1]
        for n in range(len(chunk.ids))
        for x, y, line in shown(n)
    ]
    began = time.monotonic()
    body = videos.find_text("a.mp4", "worker")
    spent = time.monotonic() - began
    assert body["complete"] and body["matches_omitted"] > 1000
    assert spent < text.REFINE_S + 4, spent


def test_pale_text_inside_a_dark_border_ends_when_it_changes(tmp_path, videos):
    def field(words):
        picture = page((14, 43, words), ink="#c0c0c0", points=12)
        ImageDraw.Draw(picture).rectangle((6, 40, 250, 62), outline="black", width=2)
        return picture

    scenes = [(field(f"Filter {n}"), 15) for n in ("apple", "cherry", "apple")]
    film(tmp_path / "a.mp4", *scenes)
    matches = finish(videos, "a.mp4", "filter apple")["matches"]
    assert [(m["start_s"], m["end_s"]) for m in matches] == [(0, 1.5), (3, 4.5)]


def test_a_title_with_a_clock_above_scrolling_output_is_one_match(tmp_path, videos):
    def screen(n):
        lines = [f"[{k:03}] built module {k * 7919 % 1000}" for k in range(n, n + 14)]
        rows = [(8, 34 + 22 * k, line) for k, line in enumerate(lines)]
        return page((8, 4, f"todo.py - editor 12:00:{n:02}"), *rows, points=14)

    film(tmp_path / "a.mp4", *[(screen(n), 10) for n in range(8)])
    match = only(finish(videos, "a.mp4", "todo.py"))
    assert (match["start_s"], match["end_s"]) == (0, 8)
    assert "moved" not in match


def test_large_letters_that_are_added_are_read_whole(tmp_path, videos):
    words = ("Total", "Total 31", "Total 31 ok")
    shown = [page((40, 300, w), size=(1920, 1080), points=220) for w in words]
    film(tmp_path / "a.mp4", *[(picture, 12) for picture in shown])
    match = only(finish(videos, "a.mp4", "total 31 ok"))
    assert (match["start_s"], match["end_s"]) == (2.4, 3.6)


def test_a_counter_lists_its_states(tmp_path, videos):
    states = [f"Uploading file {3 * n + 1}%" for n in range(30)]
    film(tmp_path / "a.mp4", *[(page(*HOME[:1], (20, 100, s)), 2) for s in states])
    match = only(finish(videos, "a.mp4", "uploading file"))
    assert (match["start_s"], match["end_s"]) == (0, 6)
    assert {other["text"] for other in match["also"]} <= set(states)
    # Some states are shown between two comparisons, and not all are read right.
    assert len(match["also"]) == 10 and match["also_omitted"] >= 8


def test_text_that_fades_in_slowly_is_read(tmp_path, videos):
    shades = [page((20, 100, ERROR), ink=(255 - 2 * n,) * 3) for n in range(100)]
    film(tmp_path / "a.mp4", *((picture, 1) for picture in shades))
    assert only(videos.find_text("a.mp4", ERROR))["end_s"] == 10


def test_words_larger_than_a_changed_part(tmp_path, videos):
    for name, points, words in (
        ("a.mp4", 200, ["OUIT", "QUIT", "QUIT NOW"]),
        ("b.mp4", 220, ["Now", "Now is", "Now is good"]),
    ):
        large = {"size": (1920, 400), "points": points}
        film(tmp_path / name, *((page((40, 60, w), **large), 15) for w in words))
        assert only(videos.find_text(name, words[1]))["start_s"] == 1.5
        assert only(videos.find_text(name, words[2]))["start_s"] == 3


def test_typing_is_read_when_it_rests(tmp_path, videos, readings):
    line = "framequery search --all"
    typed = [(page((20, 100, line[:n])), 2) for n in range(len(line))]
    film(tmp_path / "a.mp4", *typed, (page((20, 100, line)), 15))
    match = only(videos.find_text("a.mp4", line))
    assert (match["start_s"], match["end_s"]) == (4.6, 6.1)
    assert len(readings) < 8


def test_one_long_frame_is_not_brief(tmp_path, videos):
    """Screen recorders can store a single frame for seconds without a change."""
    names = ["Ready", "Saved", "Ready"]
    scenes = [
        (page((20, 20, name)), n) for name, n in zip(names, (4, 1, 6), strict=True)
    ]
    film(tmp_path / "a.mp4", *scenes, rate=1)
    match = only(videos.find_text("a.mp4", "saved"))
    assert (match["start_s"], match["end_s"]) == (4, 5)


def test_a_pointer_does_not_split_a_match(tmp_path, videos):
    plain = page(*HOME, (40, 150, ERROR))

    def pointed(x):
        picture = plain.copy()
        ImageDraw.Draw(picture).polygon([(x, 150), (x, 172), (x + 14, 165)], "black")
        return picture

    passing = [(pointed(x), 3) for x in range(0, 600, 40)]
    film(tmp_path / "a.mp4", (plain, 20), *passing, (plain, 20))
    match = only(finish(videos, "a.mp4", ERROR))
    assert (match["start_s"], match["end_s"]) == (0, 8.5)


def test_flickering_text_is_read_and_joined(tmp_path, videos, readings):
    """Strong compression makes still text look different in each picture."""
    plain = np.array(page((20, 20, "Menus")))
    noise = np.random.default_rng(3)
    scenes = []
    for _ in range(120):
        picture = plain.copy()
        dots = noise.random((28, 60)) < 0.06
        picture[18:46, 16:76][dots] = 205
        scenes.append((Image.fromarray(picture), 1))
    film(tmp_path / "a.mp4", *scenes)
    body = videos.find_text("a.mp4", "menus")
    match = only(body)
    assert body["complete"] and (match["start_s"], match["end_s"]) == (0, 12)
    match = only(videos.find_text("a.mp4", "menus", start_s=6.1, end_s=6.2))
    assert (match["start_s"], match["end_s"]) == (6.1, 6.2)
    assert len(readings) <= 10


def test_short_ranges_agree_with_long_ones(tmp_path, videos, monkeypatch):
    """A better reading just outside a range must not hide the line inside it."""
    later = page(HOME[1], (20, 21, HOME[0][2]))
    film(tmp_path / "a.mp4", (page(*HOME), 20), (later, 20))
    real = text.recognize

    def unsure(*args):
        return [(t and t.replace("cart", "cant"), box) for t, box in real(*args)]

    monkeypatch.setattr(text, "recognize", unsure)
    assert not only(videos.find_text("a.mp4", "shopping cart", end_s=1.5))["exact"]
    monkeypatch.setattr(text, "recognize", real)
    videos.find_text("a.mp4", "shopping cart")
    match = only(videos.find_text("a.mp4", "shopping cart", start_s=1, end_s=1.2))
    assert (match["start_s"], match["end_s"]) == (1, 1.2)


def test_the_same_words_in_two_places_match_twice(tmp_path, videos):
    both = page((20, 40, "Build failed"), (360, 280, "Build failed"))
    gone = page((20, 40, "All good now"))
    film(tmp_path / "a.mp4", (both, 10), (gone, 10), (both, 10))
    matches = videos.find_text("a.mp4", "build failed")["matches"]
    assert [(m["start_s"], m["end_s"]) for m in matches] == [(0, 1)] * 2 + [(2, 3)] * 2
    assert {m["box"][0] > 300 for m in matches} == {False, True}


def test_close_spellings_are_marked(tmp_path, videos):
    shop(tmp_path / "a.mp4")
    match = only(videos.find_text("a.mp4", "Cannot reed properties"))
    assert not match["exact"] and match["start_s"] == 1.3
    body = videos.find_text("a.mp4", "cart")
    assert only(body)["text"] == "Shopping cart" and body["similar"] == 0
    assert videos.find_text("a.mp4", "carp")["matches"] == []


def test_long_recordings_join_across_parts(tmp_path, videos, monkeypatch, readings):
    monkeypatch.setattr(text, "CHUNK_US", 10_000_000)
    failed = page(*HOME, (120, 200, ERROR))
    film(tmp_path / "a.mp4", (page(*HOME), 40), (failed, 90), rate=4)
    match = only(videos.find_text("a.mp4", ERROR))
    assert (match["start_s"], match["end_s"]) == (10.0, 32.5)
    match = only(videos.find_text("a.mp4", "three items"))
    assert (match["start_s"], match["end_s"]) == (0, 32.5)
    assert len(readings) <= 8


def test_wide_gaps_join_only_around_missed_words():
    """The detector can miss a word. Columns have nothing between them."""

    def box(x0, x1, y0=100, y1=120):
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)

    picture = np.full((200, 300, 3), 255, np.uint8)
    boxes = [box(120, 200), box(0, 90, 126, 146), box(54, 90), box(0, 50)]

    def joined():
        rows = text._join(boxes, picture)
        return sorted((int(r[..., 0].min()), int(r[..., 0].max())) for r in rows)

    assert joined() == [(0, 90), (0, 90), (120, 200)]
    picture[105:115, 100:110] = 0
    assert joined() == [(0, 90), (0, 90), (0, 200), (120, 200)]


def test_small_text_in_large_pictures(tmp_path, videos):
    size = 2560, 1440
    lines = [(1900, 1300, ERROR), (40, 30, "File Edit View")]
    film(tmp_path / "a.mp4", (page(*lines, size=size, points=15), 5))
    match = only(videos.find_text("a.mp4", ERROR))
    assert match["exact"] and 1880 < match["box"][0] <= 1900


def test_damaged_parts_are_reported_and_the_rest_is_read(tmp_path, videos):
    path = tmp_path / "a.mp4"
    noise = np.random.default_rng(1)
    strip = [Image.fromarray(noise.integers(0, 256, (80, 640, 3), np.uint8))]
    scenes = []
    for n in range(60):
        picture = page(*HOME, *([(40, 130, ERROR)] if n < 20 or n >= 50 else []))
        picture.paste(strip[0].rotate(180 * (n % 2)), (0, 280))
        scenes.append((picture, 1))
    film(path, *scenes)
    data = bytearray(path.read_bytes())
    # Keep the index and wipe the middle of the pictures.
    at = data.index(b"mdat")
    end = data.index(b"moov")
    data[at + (end - at) * 2 // 5 : at + (end - at) * 3 // 5] = bytes(
        (end - at) * 3 // 5 - (end - at) * 2 // 5
    )
    path.write_bytes(data)
    body = finish_damaged(videos)
    assert not body["complete"]
    lost = [u for u in body["unread"] if u.get("damaged")]
    assert lost and body["unread"] == lost
    assert body["matches"][0]["start_s"] == 0


def test_ranges_end_before_damage(tmp_path, videos, monkeypatch):
    shop(tmp_path / "a.mp4")
    real = overview.Reader.read

    def read(self, ids, *args, **options):
        if any(i >= 35 for i in ids):
            raise RequestError("damaged")
        return real(self, ids, *args, **options)

    monkeypatch.setattr(overview.Reader, "read", read)
    body = videos.find_text("a.mp4", ERROR, end_s=3.4)
    assert body["complete"] and body["unread"] == []
    body = videos.find_text("a.mp4", ERROR)
    assert body["unread"] == [{"start_s": 3.5, "end_s": 4.3, "damaged": True}]


@pytest.mark.parametrize("end", [1.05, 1.2, 1.3, 1.45])
def test_unread_times_are_in_order(tmp_path, videos, monkeypatch, end):
    shop(tmp_path / "a.mp4")
    monkeypatch.setattr(text, "BUDGET_S", 0)
    for _ in range(9):
        body = videos.find_text("a.mp4", ERROR, start_s=0.5, end_s=end)
        for gap in body["unread"]:
            assert 0.5 <= gap["start_s"] < gap["end_s"] <= end
        if body["complete"]:
            return
    raise AssertionError(body["unread"])


def test_old_files_release_their_decoders(tmp_path):
    shop(tmp_path / "a.mp4")
    shutil.copy(tmp_path / "a.mp4", tmp_path / "b.mp4")
    with LocalVideos([tmp_path], max_open=1) as videos:
        videos.find_text("a.mp4", ERROR)
        first = next(iter(videos._videos.values()))
        assert first.text._reader._decoder is not None
        videos.find_text("b.mp4", ERROR)
        assert first.text._reader._decoder is None
        assert only(videos.find_text("a.mp4", ERROR))["start_s"] == 1.3


def test_a_decoder_is_not_reused_after_an_error(tmp_path):
    path = shop(tmp_path / "a.mp4")
    times = [n * 100_000 for n in range(43)]
    times[20] += 5_000  # The decoder will disagree.
    reader = overview.Reader(path, times)
    next(reader.read([3], SIZE))
    used = reader._decoder
    with pytest.raises(RequestError, match="Cannot decode"):
        next(reader.read([20], SIZE))
    next(reader.read([3], SIZE))
    assert reader._decoder is not used


def finish_damaged(videos):
    for _ in range(5):
        body = videos.find_text("a.mp4", ERROR)
    return body


def test_a_truncated_file_is_read_up_to_its_end(tmp_path, videos):
    path = tmp_path / "a.mp4"
    busy = np.random.default_rng(1).integers(0, 256, (80, 640, 3), np.uint8)
    scenes = []
    for n in range(60):
        picture = page(*HOME, (40, 130, ERROR))
        picture.paste(Image.fromarray(np.roll(busy, 7 * n, 1)), (0, 280))
        scenes.append((picture, 1))
    film(tmp_path / "b.mp4", *scenes)
    copy = ["ffmpeg", "-v", "error", "-i", str(tmp_path / "b.mp4"), "-c", "copy"]
    subprocess.run([*copy, "-movflags", "+faststart", str(path)], check=True)
    os.truncate(path, path.stat().st_size * 2 // 3)
    info = videos.open("a.mp4")
    body = videos.find_text("a.mp4", ERROR)
    assert body["matches"][0]["start_s"] == 0
    assert info["duration_s"] / 2 < body["matches"][0]["end_s"] < info["duration_s"]
    gap = body["unread"][-1]
    assert gap["damaged"] and gap["end_s"] == info["duration_s"]


def test_missing_packages_are_named(tmp_path, videos, monkeypatch):
    shop(tmp_path / "a.mp4")
    monkeypatch.setattr(text, "_engine", None)
    monkeypatch.setitem(sys.modules, "rapidocr", None)
    with pytest.raises(RequestError, match=r"pip install 'framequery\[text\]'"):
        videos.find_text("a.mp4", ERROR)


@pytest.mark.parametrize("query", ["", "  \n", "x" * 201, 7, None])
def test_bad_queries(tmp_path, videos, query):
    shop(tmp_path / "a.mp4")
    with pytest.raises(RequestError, match="1 to 200 characters"):
        videos.find_text("a.mp4", query)


@pytest.mark.parametrize(
    "options", [{"start_s": -1}, {"start_s": 2, "end_s": 1}, {"start_s": 99}]
)
def test_bad_ranges(tmp_path, videos, options):
    shop(tmp_path / "a.mp4")
    with pytest.raises(RequestError, match="start_s must be"):
        videos.find_text("a.mp4", ERROR, **options)


def test_agent_finds_text_and_looks_at_it(tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    shop(tmp_path / "bug.mp4")
    command = StdioServerParameters(
        command=sys.executable,
        args=["-m", "framequery.agent"],
        cwd=tmp_path,
        env=dict(os.environ),
    )

    async def exercise():
        async with (
            stdio_client(command) as (read, write),
            ClientSession(read, write) as client,
        ):
            await client.initialize()
            found = await client.call_tool(
                "find_text", {"path": "bug.mp4", "text": "cannot read properties"}
            )
            assert not found.isError, found.content[0].text
            body = json.loads(found.content[0].text)
            match = only(body)
            assert (match["start_s"], body["complete"]) == (1.3, True)
            seen = await client.call_tool(
                "look",
                {
                    "path": "bug.mp4",
                    "times_s": [match["seen_s"]],
                    "crop": match["box"],
                },
            )
            assert [c.type for c in seen.content] == ["text", "text", "image"]
            bad = await client.call_tool("find_text", {"path": "bug.mp4", "text": " "})
            assert bad.isError and "1 to 200 characters" in bad.content[0].text

    asyncio.run(asyncio.wait_for(exercise(), 90))
