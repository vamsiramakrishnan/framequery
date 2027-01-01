"""Overviews of recordings whose changes are known in advance."""

import asyncio
import base64
import io
import json
import os
import shutil
import sys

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
    assert body["examined"] == {"frames": 20, "of": 20, "every_frame": True}
    assert [c["time_s"] for c in body["changes"]] == [5]
    assert body["still"] == [[4.05, 5], [5, 6]]
    assert all(40 <= t["frame"] < 60 for t in body["tiles"])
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
    close = videos.overview(path, start_s=first["after_s"], end_s=first["time_s"] + 0.1)
    assert close["examined"]["every_frame"] is True
    assert [c["time_s"] for c in close["changes"]] == [3]


def test_few_key_frames_stop_early_and_continue(tmp_path, videos, monkeypatch):
    monkeypatch.setattr(overview, "SCAN_PIXELS", 640 * 360 * 40)
    path = app(tmp_path / "a.mp4", *X264, 2, "-g", 1000, "-sc_threshold", 0)
    found, start, calls = [], 0, 0
    while start is not None:
        body = videos.overview(path, start_s=start)
        found += [c["time_s"] for c in body["changes"]]
        assert body["examined"]["every_frame"] is ("stopped_at_s" not in body)
        start = body.get("stopped_at_s")
        calls += 1
    assert found == [3, 5, 7] and calls == 3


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
