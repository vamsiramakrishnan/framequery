"""Search recordings for text whose place and time are known in advance."""

import asyncio
import json
import os
import random
import shutil
import subprocess
import sys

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
