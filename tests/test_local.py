"""Open ordinary files without a catalog, through the SDK and a real stdio MCP process."""

import asyncio
import base64
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from framequery import LocalVideos, RequestError
from PIL import Image
from torchcodec.decoders import VideoDecoder

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")


def ffmpeg(*args):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, args)],
        check=True,
        timeout=60,
    )


def clip(path, *args, size="96x64", rate=10, seconds=1.2):
    source = f"testsrc2=size={size}:rate={rate}:duration={seconds}"
    ffmpeg("-f", "lavfi", "-i", source, *args, path)
    return path


@pytest.fixture
def videos(tmp_path):
    with LocalVideos([tmp_path]) as v:
        yield v


def picture(row):
    data = base64.b64decode(row["png_base64"], validate=True)
    return Image.open(io.BytesIO(data))


X264 = ["-c:v", "libx264", "-bf"]


@pytest.mark.parametrize(
    ("name", "options"),
    [
        *((f"a.{ext}", [*X264, b]) for ext in ("mp4", "mov", "mkv") for b in (0, 2)),
        *((f"a.{ext}", []) for ext in ("webm", "avi", "gif")),
    ],
)
def test_open_and_look_match_decoder(tmp_path, videos, name, options):
    path = clip(tmp_path / name, *options)
    info = videos.open(name)
    assert info["path"] == str(path)
    assert (info["width"], info["height"], info["frames"]) == (96, 64, 12)
    assert info["duration_s"] == pytest.approx(1.2)
    assert info["fps"] == pytest.approx(10)
    assert info["variable_frame_rate"] is False and info["audio"] is False
    gold = VideoDecoder(path, seek_mode="exact", num_ffmpeg_threads=2)
    rows = videos.look(name, frames=[7, 0, 11])["frames"]
    assert [r["frame"] for r in rows] == [7, 0, 11]
    for r in rows:
        rgb = gold[r["frame"]].permute(1, 2, 0).contiguous().numpy()
        assert picture(r).tobytes() == rgb.tobytes()
        assert r["time_s"] == pytest.approx(r["frame"] / 10)
    rows = videos.look(name, times_s=[0.75, 0, 1.19])["frames"]
    assert [r["frame"] for r in rows] == [7, 0, 11]
    assert [r["requested_s"] for r in rows] == [0.75, 0, 1.19]


@pytest.mark.parametrize("suffix", ["webm", "mp4"])
def test_static_stretches_in_variable_rate_recordings(tmp_path, videos, suffix):
    """A screen recorder writes nothing while the screen is still."""
    path = clip(
        tmp_path / f"screen.{suffix}",
        "-vf",
        "select='lte(n,2)+eq(n,17)'",
        "-fps_mode",
        "vfr",
        rate=30,
        seconds=0.7,
    )
    info = videos.open(path)
    assert info["frames"] == 4 and info["variable_frame_rate"] is True
    rows = videos.look(path, times_s=[0.3, 0.56, 0.05, 0.58])["frames"]
    assert [r["frame"] for r in rows] == [2, 2, 1, 3]
    # Every reported time leads back to the same frame.
    times = [r["time_s"] for r in videos.look(path, frames=range(4))["frames"]]
    again = videos.look(path, times_s=times)["frames"]
    assert [r["frame"] for r in again] == [0, 1, 2, 3]


def test_rotated_phone_video_is_upright(tmp_path, videos):
    clip(tmp_path / "flat.mp4")
    path = tmp_path / "phone.mp4"
    ffmpeg("-display_rotation", 90, "-i", tmp_path / "flat.mp4", "-c", "copy", path)
    info = videos.open(path)
    assert (info["width"], info["height"]) == (64, 96)
    assert picture(videos.look(path, frames=[0])["frames"][0]).size == (64, 96)


def test_crop_and_scale(tmp_path, videos):
    path = clip(tmp_path / "a.mp4")
    (row,) = videos.look(path, frames=[2], crop=[8, 8, 72, 40], max_side=32)["frames"]
    assert picture(row).size == (32, 16)
    assert row["image"] == {"width": 32, "height": 16, "crop": [8, 8, 72, 40]}
    with pytest.raises(RequestError, match="96x64"):
        videos.look(path, frames=[2], crop=[0, 0, 100, 10])


def test_requests_explain_their_limits(tmp_path, videos):
    path = clip(tmp_path / "a.mp4")
    for args, text in [
        ({}, "times_s or frames"),
        ({"times_s": [0], "frames": [0]}, "times_s or frames"),
        ({"frames": []}, "times_s or frames"),
        ({"frames": [12]}, "0 to 11"),
        ({"frames": [-1]}, "0 to 11"),
        ({"frames": [True]}, "0 to 11"),
        ({"times_s": [1.2]}, "1.2"),
        ({"times_s": [-0.1]}, "1.2"),
        ({"times_s": [float("nan")]}, "1.2"),
        ({"frames": [0] * 9}, "at most 8"),
    ]:
        with pytest.raises(RequestError, match=text):
            videos.look(path, **args)


def test_files_outside_roots_and_non_videos_are_refused(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    outside = clip(tmp_path / "outside.mp4")
    (root / "link.mp4").symlink_to(outside)
    (root / "notes.mp4").write_text("not a video")
    (root / "folder.mp4").mkdir()
    # A playlist can make FFmpeg open other files or addresses.
    (root / "list.mp4").write_text(f"ffconcat version 1.0\nfile '{outside}'\n")
    (root / "hls.mp4").write_text("#EXTM3U\n#EXTINF:1,\nhttp://localhost/x.ts\n")
    (root / "cut.mp4").write_bytes(outside.read_bytes()[:600])
    clip(root / "stream.ts")
    with LocalVideos([root]) as videos:
        secret = tmp_path / "missing.mp4"
        for path in (outside, "../outside.mp4", "link.mp4", secret):
            with pytest.raises(RequestError, match="outside the allowed folders"):
                videos.open(path)
        with pytest.raises(RequestError, match="No such file"):
            videos.open("missing.mp4")
        with pytest.raises(RequestError, match="No such file"):
            videos.open("http://localhost/a.mp4")
        with pytest.raises(RequestError, match="not a file"):
            videos.open("folder.mp4")
        for name in ("notes.mp4", "list.mp4", "hls.mp4", "stream.ts"):
            with pytest.raises(RequestError, match="MP4"):
                videos.open(name)
        with pytest.raises(RequestError, match="cut.mp4"):
            videos.open("cut.mp4")


def test_audio_only_file(tmp_path, videos):
    path = tmp_path / "sound.mp4"
    ffmpeg("-f", "lavfi", "-i", "sine=duration=0.5", "-c:a", "aac", path)
    with pytest.raises(RequestError, match="no video"):
        videos.open(path)


def test_audio_flag(tmp_path, videos):
    path = tmp_path / "both.mp4"
    ffmpeg(
        *("-f", "lavfi", "-i", "testsrc2=size=96x64:rate=10:duration=1"),
        *("-f", "lavfi", "-i", "sine=duration=1", "-c:a", "aac", path),
    )
    assert videos.open(path)["audio"] is True


def test_overwritten_file_is_reported_then_reread(tmp_path, videos):
    path = clip(tmp_path / "run.mp4")
    before = videos.open(path)
    clip(path, seconds=0.5)
    with pytest.raises(RequestError, match="changed"):
        videos.look(path, frames=[0])
    after = videos.look(path, frames=[4])
    assert after["sha256"] != before["sha256"]
    clip(path, seconds=0.8)
    assert videos.open(path)["frames"] == 8


def test_many_files_keep_few_decoders_and_notice_changes(tmp_path):
    with LocalVideos([tmp_path], max_open=2) as videos:
        paths = [clip(tmp_path / f"{i}.mp4", seconds=0.3) for i in range(4)]
        for p in paths:
            videos.open(p)
        assert videos.decoders == 2
        assert videos.look(paths[0], frames=[2])["frames"][0]["frame"] == 2
        assert videos.decoders == 2
        clip(paths[1], seconds=0.5)
        with pytest.raises(RequestError, match="changed"):
            videos.look(paths[1], frames=[0])


def test_stdio_process_end_to_end(tmp_path):
    """The command a coding harness runs, with no catalog and no setup."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    path = clip(tmp_path / "bug.webm", size="1920x1080", seconds=0.5)
    gold = VideoDecoder(path, seek_mode="exact", num_ffmpeg_threads=2)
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
            tools = {t.name for t in (await client.list_tools()).tools}
            assert tools == {"open", "overview", "find_text", "look"}
            info = await client.call_tool("open", {"path": "bug.webm"})
            assert not info.isError, info.content[0].text
            assert json.loads(info.content[0].text)["frames"] == 5

            seen = await client.call_tool(
                "look", {"path": "bug.webm", "times_s": [0.25]}
            )
            text, caption, image = seen.content
            assert seen.structuredContent is None
            assert (image.type, image.mimeType) == ("image", "image/png")
            assert "frame 2" in caption.text and len(text.text) < 1000
            shown = Image.open(io.BytesIO(base64.b64decode(image.data)))
            assert shown.size == (1280, 720)

            crop = {"path": "bug.webm", "frames": [2], "crop": [600, 300, 1000, 500]}
            seen = await client.call_tool("look", crop)
            shown = Image.open(io.BytesIO(base64.b64decode(seen.content[2].data)))
            expected = gold[2][:, 300:500, 600:1000].permute(1, 2, 0).contiguous()
            assert shown.tobytes() == expected.numpy().tobytes()

            native = {"path": "bug.webm", "frames": [2], "max_side": 0}
            seen = await client.call_tool("look", native)
            shown = Image.open(io.BytesIO(base64.b64decode(seen.content[2].data)))
            assert shown.size == (1920, 1080)

            for args, hint in [
                ({"path": "gone.webm", "frames": [0]}, "No such file"),
                ({"path": "/etc/hostname", "frames": [0]}, "--root"),
                ({"path": "bug.webm", "times_s": [9]}, "0.5"),
                ({"path": "bug.webm", "frames": [99]}, "0 to 4"),
            ]:
                bad = await client.call_tool("look", args)
                assert bad.isError and hint in bad.content[0].text

    asyncio.run(asyncio.wait_for(exercise(), 90))


@pytest.mark.parametrize(
    "args",
    [["catalog"], ["--site", "x"], ["--detect"], ["catalog", "--site", "x"]],
)
def test_command_line_modes_do_not_mix(tmp_path, args):
    done = subprocess.run(
        [sys.executable, "-m", "framequery.agent", *args],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        stdin=subprocess.DEVNULL,
    )
    assert done.returncode == 2 and "usage:" in done.stderr
    assert list(Path(tmp_path).iterdir()) == []


def bars(path, *args, frames=12):
    """A white bar at position N in frame N. Needs no decoder to say which frame it is."""
    source = f"color=black:size={frames * 16}x64:rate=10:duration={frames / 10}"
    shape = "geq=lum='if(between(X,N*16,N*16+15),235,16)':cb=128:cr=128"
    ffmpeg("-f", "lavfi", "-i", source, "-vf", shape, *args, path)
    return path


def bar(row):
    columns = np.asarray(picture(row).convert("L")).mean(0)
    return int(columns.reshape(-1, 16).mean(1).argmax())


@pytest.mark.parametrize(
    ("name", "options"),
    [
        *((f"a.{ext}", [*X264, 2]) for ext in ("mp4", "mov", "mkv")),
        *((f"a.{ext}", []) for ext in ("webm", "avi", "gif")),
    ],
)
def test_pictures_show_the_requested_frame(tmp_path, videos, name, options):
    path = bars(tmp_path / name, *options)
    for part in (range(7), range(7, 12)):
        rows = videos.look(path, frames=part)["frames"]
        assert [bar(r) for r in rows] == list(part)
        rows = videos.look(path, times_s=[i / 10 + 0.05 for i in part])["frames"]
        assert [bar(r) for r in rows] == list(part)


@pytest.mark.parametrize("gop", [1, 3, 12])
@pytest.mark.parametrize("codec", ["mpeg4", "libx264"])
def test_avi_with_reordered_frames_is_refused(tmp_path, videos, codec, gop):
    """AVI stores no presentation times, so decoders shift or lose such frames."""
    path = bars(tmp_path / "a.avi", "-c:v", codec, "-bf", 2, "-g", gop)
    if (codec, gop) == ("libx264", 1):
        # The encoder turns reordering off, so every frame must be right.
        for part in (range(7), range(7, 12)):
            rows = videos.look(path, frames=part)["frames"]
            assert [bar(r) for r in rows] == list(part)
    else:
        # Copying the stream to MP4 would keep the wrong times.
        with pytest.raises(RequestError, match="AVI.*Re-encode.*not -c copy"):
            videos.look(path, frames=[3])


@pytest.mark.parametrize("codec", ["libx264", "mpeg4", "mjpeg"])
def test_avi_with_dropped_frames_keeps_its_times(tmp_path, videos, codec):
    source = bars(tmp_path / "full.mkv", "-c:v", "ffv1")
    path = tmp_path / "a.avi"
    drop = ["-vf", "select='not(eq(n,3)+eq(n,8))'", "-fps_mode", "vfr"]
    ffmpeg("-i", source, *drop, "-c:v", codec, "-bf", 0, path)
    shown = [0, 1, 2, 2, 4, 5, 6, 7, 7, 9, 10, 11]
    for part in (range(7), range(7, 12)):
        rows = videos.look(path, times_s=[i / 10 + 0.05 for i in part])["frames"]
        assert [bar(r) for r in rows] == [shown[i] for i in part]


def test_first_picture_must_be_at_the_start(tmp_path, videos, monkeypatch):
    """A second guard, for shifted files whose header does not admit reordering."""
    from framequery import local

    path = bars(tmp_path / "a.avi", "-c:v", "mpeg4", "-bf", 2)
    times = [i * 100_000 for i in range(12)]
    monkeypatch.setattr(local, "_scan", lambda _: (times, "mpeg4", False, [0]))
    with pytest.raises(RequestError, match="not at the start"):
        videos.open(path)


def test_picture_from_another_time_is_an_error(tmp_path, videos, monkeypatch):
    from framequery import local

    path = clip(tmp_path / "a.mp4")
    times, *rest = local._scan(path)
    times[5] += 30_000
    monkeypatch.setattr(local, "_scan", lambda _: (times, *rest))
    assert videos.look(path, frames=[4])["frames"][0]["frame"] == 4
    with pytest.raises(RequestError, match="another frame's time"):
        videos.look(path, frames=[5])


def test_trimmed_file_skips_hidden_frames(tmp_path, videos):
    """An edit list hides packets that are needed only to decode later ones."""
    bars(tmp_path / "full.mp4", *X264, 0, "-g", 12)
    path = tmp_path / "trim.mp4"
    ffmpeg("-ss", 0.4, "-i", tmp_path / "full.mp4", "-c", "copy", path)
    info = videos.open(path)
    assert info["frames"] == 8
    rows = videos.look(path, frames=range(8))["frames"]
    assert [bar(r) for r in rows] == list(range(4, 12))
    assert rows[0]["time_s"] == 0


def test_damaged_file_never_swaps_frames_on_retry(tmp_path, videos):
    path = clip(tmp_path / "a.mp4", *X264, 2, "-g", 10, size="320x240", seconds=3)
    data = bytearray(path.read_bytes())
    box = data.index(b"mdat")
    start = box + int.from_bytes(data[box - 4 : box], "big") * 3 // 10
    data[start : start + 1500] = bytes(1500)
    path.write_bytes(data)
    failures = 0
    for k in range(30):
        answers = []
        for _ in range(4):
            try:
                (row,) = videos.look(path, frames=[k])["frames"]
                answers.append(row["rgb_sha256"])
            except RequestError as exc:
                assert "Cannot decode" in str(exc) and "a.mp4" in str(exc)
                answers.append(None)
                failures += 1
        assert len(set(answers)) == 1, (k, answers)
    assert failures


def test_shared_timestamps_are_ambiguous(tmp_path, videos):
    # Matroska rounds to milliseconds, so 1,500 frames per second collide.
    path = clip(tmp_path / "a.mkv", *X264, 0, rate=1500, seconds=0.008)
    with pytest.raises(RequestError, match="share one timestamp"):
        videos.look(path, frames=range(8))


def test_playlist_cannot_pose_as_a_container(tmp_path, videos):
    from framequery.local import _container

    for kind in (b"free", b"skip", b"wide", b"mdat", b"moov", b"ftyp"):
        assert not _container(b"<!--" + kind + b"--><MPD ")
        assert _container(b"\0\0\0\x08" + kind + b"\0" * 8)
    # Older QuickTime files start with picture data of any size.
    assert _container(b"\x01\x11\x2b\xdbmdat" + b"\0" * 8)
    assert not _container(b"\n\t <free--><MPD ")
    (tmp_path / "a.mp4").write_bytes(b"<!--free--><MPD></MPD>")
    with pytest.raises(RequestError, match="not a supported video"):
        videos.open("a.mp4")


def test_packets_without_timestamps_are_explained(tmp_path, videos):
    full = clip(
        *(tmp_path / "full.mp4", *X264, 3, "-g", 10),
        *("-x264-params", "open-gop=1:b-adapt=0:scenecut=0"),
        seconds=4,
    )
    path = tmp_path / "trim.mkv"
    ffmpeg("-ss", 1.75, "-i", full, "-c", "copy", path)
    with pytest.raises(RequestError, match=r"no timestamp.*ffmpeg"):
        videos.open(path)


def test_index_must_agree_with_decoder(tmp_path, videos, monkeypatch):
    from framequery import local

    path = clip(tmp_path / "a.mp4")
    times, *rest = local._scan(path)
    for wrong in (times[:-1], [*times, times[-1] + 1]):
        monkeypatch.setattr(local, "_scan", lambda _, t=wrong: (t, *rest))
        with pytest.raises(RequestError, match="Cannot index"):
            videos.open(path)


def test_file_growing_during_open_is_refused(tmp_path, videos, monkeypatch):
    from framequery import local

    path = clip(tmp_path / "a.mkv")
    scan = local._scan

    def append(p):
        result = scan(p)
        with p.open("ab") as f:
            f.write(b"\0")
        return result

    monkeypatch.setattr(local, "_scan", append)
    with pytest.raises(RequestError, match="still being written"):
        videos.open(path)


def test_each_version_is_hashed_once(tmp_path, monkeypatch):
    from framequery import investigate, local

    calls = []
    for module in (local, investigate):
        original = module.fingerprint
        monkeypatch.setattr(
            module, "fingerprint", lambda p, f=original: calls.append(p) or f(p)
        )
    paths = [clip(tmp_path / f"{i}.mp4", seconds=0.3) for i in range(2)]
    with LocalVideos([tmp_path], max_open=1) as videos:
        for p in (*paths, *paths):
            videos.look(p, frames=[1])
    assert len(calls) == 2


def test_extreme_values_are_request_errors(tmp_path, videos):
    path = clip(tmp_path / "a.mp4")
    for t in (1e308, 10**400, float("inf")):
        with pytest.raises(RequestError, match="1.2"):
            videos.look(path, times_s=[t])
    for name in ("x" * 300, "", "a\0b", None):
        with pytest.raises(RequestError):
            videos.open(name)
