"""Overviews of recordings whose changes are known in advance."""

import asyncio
import base64
import io
import json
import os
import shutil
import sys
from itertools import pairwise

import numpy as np
import pytest
from framequery import LocalVideos, RequestError, overview
from PIL import Image
from test_local import X264, bars, clip, ffmpeg

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")

PAGE, DIALOG, NEXT, FLASH = (32, 64, 96), (254, 226, 226), (20, 120, 40), (255,) * 3


def box(color, when, area="x=0:y=0:w=iw:h=ih"):
    value = "0x" + bytes(color).hex()
    return f"drawbox={area}:color={value}:t=fill:enable='{when}'"


def app(path, *args, scale=1):
    """A page, a dialog at 3 s, a new page at 5 s and a one-frame flash at 7 s."""
    source = f"color=0x{bytes(PAGE).hex()}:size=640x360:rate=10:duration=9"
    dialog = box(DIALOG, "between(n,30,49)", "x=380:y=200:w=200:h=120")
    steps = [dialog, box(NEXT, "gte(n,50)"), box(FLASH, "eq(n,70)")]
    if scale != 1:
        steps.append(f"scale=iw*{scale}:-2")
    ffmpeg("-f", "lavfi", "-i", source, "-vf", ",".join(steps), *args, path)
    return path


@pytest.fixture
def videos(tmp_path):
    with LocalVideos([tmp_path]) as v:
        yield v


def sheet(body):
    data = base64.b64decode(body["sheet"]["png_base64"], validate=True)
    picture = Image.open(io.BytesIO(data)).convert("RGB")
    assert picture.size == (body["sheet"]["width"], body["sheet"]["height"])
    return picture


def cells(body):
    """Split the sheet into its tiles, in reading order."""
    picture, columns = sheet(body), body["sheet"]["columns"]
    count = len(body["tiles"])
    rows = -(-count // columns)
    w, h = picture.width / columns, picture.height / rows
    return [
        picture.crop(
            tuple(
                round(v)
                for v in (
                    (n % columns) * w,
                    (n // columns) * h,
                    (n % columns + 1) * w,
                    (n // columns + 1) * h,
                )
            )
        )
        for n in range(count)
    ]


def near(pixel, color):
    return max(abs(a - b) for a, b in zip(pixel, color, strict=True)) < 12


@pytest.mark.parametrize("options", [[*X264, 0], [*X264, 2], None])
def test_known_changes_are_exact(tmp_path, videos, options):
    path = (
        app(tmp_path / "a.mp4", *options)
        if options
        else app(tmp_path / "a.webm", "-b:v", "2M")
    )
    body = videos.overview(path)
    assert body["sha256"] == videos.open(path)["sha256"]
    assert body["duration_s"] == pytest.approx(9)
    assert body["examined"] == {"frames": 90, "of": 90, "every_frame": True}
    changes = body["changes"]
    assert [c["time_s"] for c in changes] == [3, 5, 7]
    assert [c["frame"] for c in changes] == [30, 50, 70]
    assert changes[0]["area"] == pytest.approx(200 * 120 / (640 * 360), abs=0.03)
    assert changes[1]["area"] > 0.95 and changes[2]["area"] > 0.95
    assert changes[2]["until_s"] == 7.1
    assert body["changes_omitted"] == 0
    assert body["still"] == [[0, 3], [3, 5], [5, 7], [7.1, 9]]
    activity = body["activity"]
    lit = [n for n, v in enumerate(activity["change"]) if v > 0.05]
    assert lit == [int(t / activity["step_s"]) for t in (3, 5, 7)]

    # One tile per distinct look, in time order. The flash gets its own.
    looks = [range(30), range(30, 50), [*range(50, 70), *range(71, 90)], [70]]
    frames = [t["frame"] for t in body["tiles"]]
    assert len(frames) == 4 and frames == sorted(frames)
    assert all(sum(f in look for f in frames) == 1 for look in looks)
    assert body["more_distinct"] is False
    # Each tile comes from when its look first appeared.
    assert max(f - look for f, look in zip(frames, (0, 30, 50, 70), strict=True)) <= 2
    for tile, cell in zip(body["tiles"], cells(body), strict=True):
        color = next(
            c
            for c, look in zip((PAGE, PAGE, NEXT, FLASH), looks, strict=True)
            if tile["frame"] in look
        )
        assert near(cell.getpixel((cell.width // 4, cell.height // 2)), color)
        assert tile["time_s"] == tile["frame"] / 10


def test_tiles_show_the_frames_they_name(tmp_path, videos):
    path = bars(tmp_path / "a.mp4", *X264, 2, "-g", 5)
    body = videos.overview(path, tiles=12)
    assert [t["frame"] for t in body["tiles"]] == list(range(12))
    for n, cell in enumerate(cells(body)):
        # Labels are above the picture, so read the lower part.
        pixels = np.asarray(cell.convert("L"))[-cell.height // 4 :]
        bright = np.flatnonzero(pixels.mean(0) > 128)
        assert int(bright.mean() / cell.width * 12) == n


def test_tile_limit_is_reported(tmp_path, videos):
    path = bars(tmp_path / "a.mp4", *X264, 0)
    body = videos.overview(path, tiles=4)
    assert len(body["tiles"]) == 4 and body["more_distinct"] is True
    assert len(videos.overview(path, tiles=1)["tiles"]) == 1


def test_cut_stands_out_from_motion(tmp_path, videos):
    parts = [
        "testsrc2=size=320x180:rate=20:duration=3",
        "mandelbrot=size=320x180:rate=20",
    ]
    path = tmp_path / "a.mp4"
    ffmpeg(
        *("-f", "lavfi", "-i", parts[0], "-f", "lavfi", "-t", 3, "-i", parts[1]),
        *("-filter_complex", "[0][1]concat=n=2", *X264, 2, path),
    )
    changes = videos.overview(path)["changes"]
    assert max(changes, key=lambda c: c["area"])["time_s"] == 3
    assert len(changes) <= 3


def test_camera_noise_is_still(tmp_path, videos):
    path = tmp_path / "a.mp4"
    ffmpeg(
        *("-f", "lavfi", "-i", "color=gray:size=640x360:rate=10:duration=4"),
        *("-vf", "noise=alls=20:allf=t", "-c:v", "libx264", "-crf", 18, path),
    )
    body = videos.overview(path)
    assert body["changes"] == [] and len(body["tiles"]) == 1
    assert body["still"] == [[0, 4]] and body["more_distinct"] is False


def test_slow_motion_is_neither_still_nor_inactive(tmp_path, videos):
    """Neighboring frames look alike here, but the picture keeps changing."""
    path = tmp_path / "a.mp4"
    ffmpeg(
        *("-f", "lavfi", "-i", "color=0x404040:size=640x360:rate=50:duration=6"),
        *("-f", "lavfi", "-i", "color=0x606060:size=120x200:rate=50:duration=6"),
        *("-filter_complex", "[0][1]overlay=x='40+30*t':y=80", *X264, 0, path),
    )
    body = videos.overview(path)
    assert body["still"] == [] and body["changes"] == []
    assert min(body["activity"]["change"]) > 0


def test_still_screen_lasts_until_the_next_frame(tmp_path, videos):
    app(tmp_path / "full.mkv", "-c:v", "ffv1")
    path = tmp_path / "screen.webm"
    keep = "select='eq(n,0)+eq(n,30)+eq(n,50)+eq(n,89)'"
    ffmpeg("-i", tmp_path / "full.mkv", "-vf", keep, "-fps_mode", "vfr", path)
    body = videos.overview(path)
    assert [c["time_s"] for c in body["changes"]] == [3, 5]
    assert [s[:2] for s in body["still"]][:2] == [[0, 3], [3, 5]]
    assert body["still"][2][0] == 5 and body["still"][2][1] == body["duration_s"]


def test_range_limits_everything(tmp_path, videos):
    path = app(tmp_path / "a.mp4", *X264, 2)
    body = videos.overview(path, start_s=4.05, end_s=6)
    assert body["range_s"] == [4.05, 6]
    # Frame 40 is on screen at the start.
    assert body["examined"] == {"frames": 21, "of": 21, "every_frame": True}
    assert [c["time_s"] for c in body["changes"]] == [5]
    assert body["still"] == [[4.05, 5], [5, 6]]
    assert all(40 <= t["frame"] <= 60 for t in body["tiles"])
    for args in (
        {"start_s": -1},
        {"start_s": 9},
        {"start_s": 5, "end_s": 5},
        {"end_s": 0},
        {"start_s": float("nan")},
        {"end_s": 1e308, "start_s": 1e308},
        {"start_s": True},
    ):
        with pytest.raises(RequestError, match="9.0"):
            videos.overview(path, **args)
    # An end past the video means the end of the video.
    assert videos.overview(path, start_s=8, end_s=99)["range_s"] == [8, 9]
    for tiles in (0, 21, True, 2.5):
        with pytest.raises(RequestError, match="1 to 20"):
            videos.overview(path, tiles=tiles)


def test_long_video_samples_key_frames_and_says_so(tmp_path, videos, monkeypatch):
    monkeypatch.setattr(overview, "SCAN_PIXELS", 640 * 360 * 30)
    fixed = ["-g", 8, "-sc_threshold", 0]
    path = app(tmp_path / "a.mp4", *X264, 2, *fixed)
    body = videos.overview(path)
    examined = body["examined"]
    assert examined["every_frame"] is False
    assert (examined["frames"], examined["of"]) == (13, 90)
    assert examined["largest_gap_s"] == pytest.approx(0.8)
    # Claims about unseen frames are left out, and each change is bracketed.
    assert "still" not in body
    for change, true in zip(body["changes"], (3, 5), strict=True):
        assert change["after_s"] < true <= change["time_s"]
    first = body["changes"][0]
    close = videos.overview(path, start_s=first["after_s"], end_s=first["time_s"])
    assert close["examined"]["every_frame"] is True
    assert [c["time_s"] for c in close["changes"]] == [3]


@pytest.mark.parametrize("frames, expected", [(40, 3), (30, 4)])
def test_few_key_frames_stop_early_and_continue(
    tmp_path, videos, monkeypatch, frames, expected
):
    """With 30 frames per call, the first change falls just after the first stop."""
    monkeypatch.setattr(overview, "SCAN_PIXELS", 640 * 360 * frames)
    path = app(tmp_path / "a.mp4", *X264, 2, "-g", 1000, "-sc_threshold", 0)
    found, start, calls = [], 0, 0
    while start is not None:
        body = videos.overview(path, start_s=start)
        found += [c["time_s"] for c in body["changes"]]
        assert body["examined"]["every_frame"] is ("stopped_at_s" not in body)
        start = body.get("stopped_at_s")
        calls += 1
    assert found == [3, 5, 7] and calls == expected


def test_shapes_and_single_frames(tmp_path, videos):
    flat = app(tmp_path / "flat.mp4", *X264, 0)
    phone = tmp_path / "phone.mp4"
    ffmpeg("-display_rotation", 90, "-i", flat, "-c", "copy", phone)
    body = videos.overview(phone)
    assert [c["time_s"] for c in body["changes"]] == [3, 5, 7]
    assert cells(body)[0].height > cells(body)[0].width
    one = clip(tmp_path / "one.gif", seconds=0.1)
    body = videos.overview(one)
    assert len(body["tiles"]) == 1 and body["changes"] == []
    wide = clip(tmp_path / "wide.mp4", *X264, 0, size="1024x16")
    assert sheet(videos.overview(wide)).width <= overview.SHEET[0]


def test_damage_names_the_unreadable_part(tmp_path, videos):
    path = clip(tmp_path / "a.mp4", *X264, 2, "-g", 10, size="320x240", seconds=3)
    data = bytearray(path.read_bytes())
    start = data.index(b"mdat")
    start += int.from_bytes(data[start - 4 : start], "big") * 3 // 10
    data[start : start + 1500] = bytes(1500)
    path.write_bytes(data)
    with pytest.raises(RequestError, match=r"Cannot decode.*between .* s.*start_s"):
        videos.overview(path)
    assert videos.overview(path, start_s=2.1)["examined"]["every_frame"]


def test_overview_over_stdio(tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    app(tmp_path / "bug.webm", "-b:v", "4M", scale=3)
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
            assert "overview" in {t.name for t in (await client.list_tools()).tools}
            reply = await client.call_tool("overview", {"path": "bug.webm"})
            assert not reply.isError, reply.content[0].text
            text, caption, image = reply.content
            assert reply.structuredContent is None and len(text.text) < 3000
            assert "4 tiles" in caption.text and image.type == "image"
            body = json.loads(text.text)
            assert [c["time_s"] for c in body["changes"]] == [3, 5, 7]
            picture = Image.open(io.BytesIO(base64.b64decode(image.data)))
            assert picture.size == (body["sheet"]["width"], body["sheet"]["height"])
            # Follow a reported change to the full picture.
            look = {"path": "bug.webm", "times_s": [body["changes"][0]["time_s"]]}
            seen = await client.call_tool("look", look)
            shown = Image.open(io.BytesIO(base64.b64decode(seen.content[2].data)))
            assert near(shown.getpixel((960, 520)), DIALOG)
            bad = await client.call_tool(
                "overview", {"path": "bug.webm", "start_s": 50}
            )
            assert bad.isError and "9.0" in bad.content[0].text

    asyncio.run(asyncio.wait_for(exercise(), 90))


def paint(path, colors, *args, rate=10, size=(64, 48)):
    """Encode one picture per entry: a color, or a function that draws an array."""
    raw = path.with_suffix(".raw")
    with raw.open("wb") as f:
        for color in colors:
            picture = np.zeros((size[1], size[0], 3), np.uint8)
            if callable(color):
                color(picture)
            else:
                picture[:] = color
            f.write(picture.tobytes())
    shape = ("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}")
    lossless = ("-c:v", "libx264rgb", "-qp", 0, "-preset", "ultrafast")
    ffmpeg(*shape, "-r", rate, "-i", raw, *(args or lossless), path)
    return path


def gray(level):
    return (level,) * 3


def pages(count):
    """Colors that all differ clearly from each other."""
    return [
        (40 + n * 67 % 200, 30 + n * 41 % 210, 20 + n * 97 % 220) for n in range(count)
    ]


def sparse(monkeypatch, size, frames):
    monkeypatch.setattr(overview, "SCAN_PIXELS", size[0] * size[1] * frames)


def test_following_a_change_finds_it_on_the_last_frame(tmp_path, videos, monkeypatch):
    """Encoders put key frames on cuts, so time_s is often the change itself."""
    keys = ("-force_key_frames", "expr:eq(mod(n,20),0)", "-g", 1000, *X264, 0)
    colors = [gray(40)] * 100 + [gray(200)] * 100
    path = paint(tmp_path / "a.mp4", colors, *keys)
    sparse(monkeypatch, (64, 48), 50)
    (change,) = videos.overview(path)["changes"]
    assert (change["after_s"], change["time_s"]) == (8, 10)
    close = videos.overview(path, start_s=8, end_s=10)
    assert [c["time_s"] for c in close["changes"]] == [10]
    assert close["still"] == [[8, 10]]
    assert close["activity"]["change"][-1] == 1
    # Ranges that share an end leave nothing out.
    found = [videos.overview(path, start_s=a, end_s=b) for a, b in ((7, 10), (10, 13))]
    assert [len(body["changes"]) for body in found] == [1, 0]


def test_slideshow_by_key_frames_lists_changes(tmp_path, videos, monkeypatch):
    colors = [c for c in pages(30) for _ in range(20)]
    keys = ("-force_key_frames", "expr:eq(mod(n,20),0)", "-g", 1000, *X264, 0)
    path = paint(tmp_path / "a.mp4", colors, *keys)
    sparse(monkeypatch, (64, 48), 100)
    body = videos.overview(path)
    assert body["examined"]["every_frame"] is False
    assert len(body["changes"]) == 20 and body["changes_omitted"] == 9


def test_unread_time_has_no_activity(tmp_path, videos, monkeypatch):
    times = "+".join(f"eq(n,{n})" for n in (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 290))
    keys = ("-force_key_frames", f"expr:{times}", "-g", 1000, *X264, 0)
    path = paint(tmp_path / "a.mp4", [gray(90)] * 300, *keys)
    sparse(monkeypatch, (64, 48), 100)
    body = videos.overview(path)
    assert body["examined"]["largest_gap_s"] == 20
    activity = body["activity"]["change"]
    assert activity[7:19] == [None] * 12 and activity[0] == 0 == activity[19]


def test_still_never_covers_a_change(tmp_path, videos):
    colors = [gray(v) for v in (100, 108, 92) for _ in range(20)]
    body = videos.overview(paint(tmp_path / "a.mp4", colors))
    assert [c["time_s"] for c in body["changes"]] == [4]
    assert body["still"] == [[0, 4], [4, 6]]


@pytest.mark.parametrize("frames", [6, 12, 30, 60, 120])
def test_interface_animations_are_changes(tmp_path, videos, frames):
    """A drawer slides over half the page at 60 fps, starting after one second."""

    def drawer(n):
        def draw(picture):
            picture[:] = 240
            share = min(1, max(0, (n - 59) / frames))
            picture[:, round(160 - 80 * share) :] = (40, 40, 90)

        return draw

    colors = [drawer(n) for n in range(60 + frames + 60)]
    body = videos.overview(paint(tmp_path / "a.mp4", colors, rate=60, size=(160, 90)))
    (change,) = body["changes"]
    assert change["time_s"] == pytest.approx(1, abs=0.04)
    assert change["until_s"] == pytest.approx(1 + frames / 60, abs=0.06)


def test_held_pictures_count_as_still_surroundings(tmp_path, videos):
    """A screen recorder writes a frame only when something changes."""
    full = paint(
        tmp_path / "full.mkv", [gray(40)] * 20 + [gray(200)] * 4 + [gray(90)] * 20
    )
    path = tmp_path / "a.mkv"
    keep = "select='eq(n,0)+eq(n,20)+eq(n,24)+eq(n,43)'"
    ffmpeg("-i", full, "-vf", keep, "-fps_mode", "vfr", "-c:v", "ffv1", path)
    assert [c["time_s"] for c in videos.overview(path)["changes"]] == [2, 2.4]


def test_shared_timestamps_have_no_frame_number(tmp_path, videos, monkeypatch):
    path = paint(tmp_path / "a.mp4", [gray(40)] * 5 + [gray(200)] * 5)
    videos.open(path)
    (video,) = videos._videos.values()
    real = overview.Reader.read

    def read(self, ids, *args, **options):
        # The decoder returns either of two frames with one timestamp.
        self._times = [n * 100_000 for n in range(10)]
        return real(self, ids, *args, **options)

    monkeypatch.setattr(overview.Reader, "read", read)
    video.times_us[6] = video.times_us[5]
    body = videos.overview(path)
    assert [(c["time_s"], c["frame"]) for c in body["changes"]] == [(0.5, None)]
    assert [(t["time_s"], t["frame"]) for t in body["tiles"]] == [(0, 0), (0.5, None)]


def test_caps_keep_the_largest_and_count_the_rest(tmp_path, videos):
    """Change n paints 2n more rows, and the pause after it grows too."""
    colors = []
    for n in range(26):

        def draw(picture, n=n):
            picture[: 2 * n + 2] = 255 if n % 2 else 120

        colors += [draw] * (6 + n)
    body = videos.overview(paint(tmp_path / "a.mp4", colors, size=(64, 54)))
    starts = [sum(6 + k for k in range(n)) / 10 for n in range(27)]
    assert [c["time_s"] for c in body["changes"]] == starts[6:26]
    assert body["changes_omitted"] == 5
    assert body["still"] == [[a, b] for a, b in pairwise(starts[6:])]
    assert body["still_omitted"] == 6


def test_changes_after_many_frames(tmp_path, videos):
    colors = [gray(40)] * 550 + [gray(200)] * 550 + [gray(90)] * 50
    body = videos.overview(paint(tmp_path / "a.mp4", colors, rate=50))
    assert [c["frame"] for c in body["changes"]] == [550, 1100]
    assert body["still"] == [[0, 11], [11, 22], [22, 23]]


def test_one_color_channel_is_enough(tmp_path, videos):
    colors = [(60, 60, 60)] * 10 + [(60, 60, 80)] * 10
    body = videos.overview(paint(tmp_path / "a.mp4", colors))
    assert [c["time_s"] for c in body["changes"]] == [1]


def test_choice_of_frames_stays_within_the_budget():
    choose, pixels = overview.choose, 1920 * 1080
    limit = overview.SCAN_PIXELS // pixels
    assert choose(5, 5 + limit, pixels, []) == (list(range(5, 5 + limit)), True)
    # Tiny pictures are limited by memory.
    assert len(choose(0, 10**6, 1, [])[0]) == overview.MAX_FRAMES
    # Too few key frames: read a complete first part.
    long = 100_000
    few = list(range(0, long, long // overview.MIN_KEYS))
    assert choose(0, long, pixels, few[:-1])[1] is True
    enough = [*few, long - 10]
    assert choose(0, long, pixels, enough) == ([*enough, long - 1], False)
    # Many: spread them, and keep both ends.
    ids, consecutive = choose(0, long, pixels, list(range(0, long, 50)))
    assert not consecutive and len(ids) == overview.MAX_KEYS + 2
    assert ids[0] == 0 and ids[-1] == long - 1
    # Large pictures allow fewer.
    ids, _ = choose(0, long, 7680 * 4320, list(range(0, long, 50)))
    assert len(ids) <= overview.SCAN_PIXELS // (7680 * 4320)
    # Reaching the last frame would decode everything after the last key frame.
    early = list(range(0, 1200, 100))
    assert choose(0, long, pixels, early) == (list(range(limit)), True)


def test_decoded_times_must_match_the_index(tmp_path, videos):
    path = clip(tmp_path / "a.mp4", *X264, 2)
    videos.open(path)
    (video,) = videos._videos.values()
    good = list(video.times_us)
    assert list(overview.Reader(path, good).read([0, 1, 2], (8, 8)))
    shifted = [t + 50_000 for t in good]
    with pytest.raises(RequestError, match="Cannot decode"):
        list(overview.Reader(path, shifted).read([0, 1, 2], (8, 8)))


def test_sheet_of_narrow_video_fits(tmp_path, videos):
    path = paint(tmp_path / "a.mp4", pages(20), size=(16, 1024))
    body = videos.overview(path, tiles=20)
    picture = sheet(body)
    assert len(body["tiles"]) == 20
    assert picture.width <= overview.SHEET[0] and picture.height <= overview.SHEET[1]


def test_small_change_in_noise_is_listed(tmp_path, videos):
    """Two still stretches that meet at a visible step have a change between them."""
    random = np.random.default_rng(0)

    def noisy(box):
        def draw(picture):
            picture[:] = random.normal(120, 45, picture.shape).clip(0, 255)
            if box:
                part = picture[100:170, 100:170]
                part[:] = (part.astype(int) + 40).clip(0, 255)

        return draw

    colors = [noisy(n >= 20) for n in range(40)]
    body = videos.overview(paint(tmp_path / "a.mp4", colors, size=(640, 360)))
    assert body["still"] == [[0, 2], [2, 4]]
    assert [c["time_s"] for c in body["changes"]] == [2]


def fade(start, stop, before, after, count):
    """Gray pictures that go from one level to another between two frames."""
    level = np.interp(range(count), [start, stop], [before, after])
    return [gray(round(v)) for v in level]


def test_a_fade_cut_by_a_range_end_is_listed_on_both_sides(
    tmp_path, videos, monkeypatch
):
    path = paint(tmp_path / "a.mp4", fade(60, 90, 40, 200, 150), rate=30)
    for start, end in ((0, 2.5), (2.5, 5), (2.2, 2.8), (0, 5)):
        body = videos.overview(path, start_s=start, end_s=end)
        (change,) = body["changes"]
        assert max(start, 2) <= change["time_s"] <= max(start, 2) + 0.15
        assert min(end, 3) - 0.15 <= change["until_s"] <= min(end, 3)
        assert body["moving"] == []
    sparse(monkeypatch, (64, 48), 40)
    found, start = [], 0
    while start is not None:
        body = videos.overview(path, start_s=start)
        found += body["changes"]
        start = body.get("stopped_at_s")
    assert found[0]["time_s"] < 2.2 and found[-1]["until_s"] > 2.8


def test_slow_drift_is_not_still(tmp_path, videos):
    """Neighboring frames and even half seconds look alike here."""
    body = videos.overview(paint(tmp_path / "a.mp4", fade(20, 40, 100, 140, 60)))
    (change,) = body["changes"]
    assert 2 < change["time_s"] <= 2.7 and 3.3 <= change["until_s"] <= 4
    assert change["area"] == 1 and len(body["still"]) == 2
    body = videos.overview(paint(tmp_path / "b.mp4", fade(10, 110, 60, 160, 120)))
    ((a, b),) = body["moving"]
    assert 1 < a <= 2.5 and 9.5 <= b <= 11 and body["changes"] == []
    assert body["still"] == [[0, a], [b, 12]]


def test_key_frames_show_pale_differences(tmp_path, videos, monkeypatch):
    """Large differences elsewhere must not pass for noise."""

    def pale(picture):
        picture[:] = 230
        picture[10:34, 10:38] = 210

    colors = [*pages(8), gray(230), pale, *pages(18)[10:]]
    keys = ("-force_key_frames", "expr:eq(mod(n,20),0)", "-g", 1000, *X264, 0)
    path = paint(tmp_path / "a.mp4", [c for c in colors for _ in range(20)], *keys)
    sparse(monkeypatch, (64, 48), 100)
    body = videos.overview(path)
    assert body["examined"]["every_frame"] is False
    assert [c["time_s"] for c in body["changes"]] == list(range(2, 36, 2))


def rolling(picture, n, seed):
    """A textured picture that moves steadily."""
    blocks = np.random.default_rng(seed).integers(30, 226, (12, 16, 3), np.uint8)
    large = np.kron(blocks, np.ones((picture.shape[0] // 12,) * 2 + (1,), np.uint8))
    picture[:] = np.roll(large, n, axis=1)


@pytest.mark.parametrize(
    "rate, repeat",
    [(60, 2), (120, 4), (60, 1), (25, 1), (10, 1), (5, 1), (3, 1), (2, 1)],
)
def test_motion_is_moving_and_its_cuts_are_exact(tmp_path, videos, rate, repeat):
    """repeat is how often each picture occurs, as in a 60 fps recording of 30 fps video."""
    seconds, colors = 12, []
    for n in range(seconds * rate):
        scene = n // (4 * rate)

        def draw(picture, n=n // repeat, scene=scene):
            rolling(picture, n, scene)

        colors.append(draw)
    path = paint(tmp_path / "a.mp4", colors, rate=rate, size=(128, 96))
    body = videos.overview(path)
    assert [c["time_s"] for c in body["changes"]] == [4, 8]
    assert all("until_s" not in c for c in body["changes"])
    ((a, b),) = body["moving"]
    assert a <= 4 / rate * repeat and b >= seconds - 2 * repeat / rate - 0.001
    assert body["still"] == []


def test_changes_close_together_are_all_shown(tmp_path, videos):
    flash = fade(60, 90, 40, 200, 150)
    flash[75] = gray(255)
    body = videos.overview(paint(tmp_path / "a.mp4", flash, rate=30))
    shown = [(c["time_s"], c["until_s"]) for c in body["changes"]]
    assert (2.5, 2.533333) in shown and len(shown) == 2
    assert shown[0][0] <= 2.15 and shown[0][1] >= 2.85

    def page(n):
        def draw(picture):
            picture[:] = 240 if n < 120 else 30
            share = min(1, max(0, (n - 138) / 30))
            picture[:, round(160 - 80 * share) :] = (90, 90, 250)

        return draw

    colors = [page(n) for n in range(300)]
    body = videos.overview(paint(tmp_path / "b.mp4", colors, rate=60, size=(160, 90)))
    assert any(c["time_s"] == 2 and "until_s" not in c for c in body["changes"])
    assert max(c.get("until_s", 0) for c in body["changes"]) == pytest.approx(
        2.8, abs=0.05
    )


def test_every_moment_is_still_moving_or_changing(tmp_path, videos):
    """Random videos and ranges: an empty answer only when nothing changed."""
    random = np.random.default_rng(5)
    for n in range(4):
        levels, truth = [], []
        while len(levels) < 200:
            last = levels[-1] if levels else 60
            levels += [last] * int(random.integers(1, 30))
            goal, length = int(random.integers(0, 256)), int(random.integers(1, 40))
            truth.append((len(levels), len(levels) + length))
            levels += (
                np.linspace(last, goal, length + 1)[1:].round().astype(int).tolist()
            )
        path = paint(tmp_path / f"{n}.mp4", [gray(v) for v in levels])
        for _ in range(12):
            a, b = sorted(random.choice(len(levels) - 1, 2, replace=False).tolist())
            body = videos.overview(path, start_s=a / 10, end_s=b / 10)
            part = levels[a : b + 1]
            differs = max(part) - min(part) >= 30
            assert bool(body["changes"] or body["moving"]) or not differs
            if len(set(part)) == 1:
                assert body["still"] == [[a / 10, b / 10]]
                assert body["changes"] == body["moving"] == []
            spans = [
                (c["time_s"], c.get("until_s", c["time_s"])) for c in body["changes"]
            ]
            for low, high in body["still"]:
                shown = levels[round(low * 10) : round(high * 10)]
                assert max(shown) - min(shown) < 30
                assert not any(s < high and e > low for s, e in spans + body["moving"])


def test_cuts_are_exact_in_a_compressed_recording(tmp_path, videos):
    """Compression makes repeated frames differ slightly from each other."""
    colors = []
    for n in range(480):

        def draw(picture, n=n):
            rolling(picture, n // 2 // 2, n // 120)
            picture[:] = picture // 2 + 60

        colors.append(draw)
    lossy = ("-c:v", "libx264", "-crf", 30, "-pix_fmt", "yuv420p")
    path = paint(tmp_path / "a.mp4", colors, *lossy, rate=60, size=(320, 240))
    body = videos.overview(path)
    assert [c["time_s"] for c in body["changes"]] == [2, 4, 6]
    assert all("until_s" not in c for c in body["changes"])


@pytest.mark.parametrize("start, stop, end", [(60, 75, 87), (6, 21, 90)])
def test_a_fade_near_the_end_or_start_is_one_change(tmp_path, videos, start, stop, end):
    path = paint(tmp_path / "a.mp4", fade(start, stop, 40, 240, end), rate=30)
    (change,) = videos.overview(path)["changes"]
    assert change["time_s"] == pytest.approx(start / 30, abs=0.05)
    assert change["until_s"] == pytest.approx(stop / 30, abs=0.05)


def test_a_faint_flash_inside_a_fade_is_shown(tmp_path, videos):
    levels = fade(60, 90, 40, 200, 150)
    levels[75] = gray(levels[75][0] + 50)
    body = videos.overview(paint(tmp_path / "a.mp4", levels, rate=30))
    assert [c["time_s"] for c in body["changes"] if c["until_s"] < 2.6] == [2.5]
    assert len(body["changes"]) == 2


@pytest.mark.parametrize("hold", [20, 60, 98, 200])
@pytest.mark.parametrize("noise", [0, 3])
def test_pages_between_gentle_fades_are_still(tmp_path, videos, hold, noise):
    """The ends of a fade have no visible step, like a drift, but the page is held."""
    random, levels = np.random.default_rng(1), [60] * 60
    for goal in (200, 90, 220, 50):
        levels += np.linspace(levels[-1], goal, 21)[1:].tolist() + [goal] * hold

    def draw(level):
        def page(picture):
            grain = random.normal(0, noise, picture.shape)
            picture[:] = (level + grain).round().clip(0, 255)

        return page

    path = paint(tmp_path / "a.mp4", [draw(v) for v in levels], rate=20)
    body = videos.overview(path)
    assert body["moving"] == []
    starts = [3 + n * (1 + hold / 20) for n in range(4)]
    assert len(body["changes"]) == 4 and len(body["still"]) == 5
    for change, start in zip(body["changes"], starts, strict=True):
        assert start <= change["time_s"] <= start + 0.25
        assert start + 0.75 <= change["until_s"] <= start + 1


@pytest.mark.parametrize("seconds", [50, 120])
def test_very_slow_drift_is_one_movement(tmp_path, videos, seconds):
    path = paint(tmp_path / "a.mp4", fade(0, seconds * 5, 60, 160, seconds * 5), rate=5)
    body = videos.overview(path)
    assert body["changes"] == [] and len(body["still"]) == 2
    ((a, b),) = body["moving"]
    assert a <= seconds / 7 and b >= seconds * 6 / 7


def test_a_movement_is_at_least_as_large_as_the_cut_in_it(tmp_path, videos):
    """A panel slides over the left half, then jumps to the right half."""

    def draw(n):
        def page(picture):
            picture[:] = 230
            if n < 50:
                picture[:, : min(32, 2 * max(0, n - 29))] = 30
            else:
                picture[:, 32 + 2 * min(16, n - 50) :] = 30

        return page

    body = videos.overview(
        paint(tmp_path / "a.mp4", [draw(n) for n in range(96)], rate=30)
    )
    spans = {c["time_s"]: c for c in body["changes"]}
    cut, movement = spans[1.666667], spans[1]
    assert cut["area"] == 1 and "until_s" not in cut
    assert movement["until_s"] > 2 and movement["area"] == 1
