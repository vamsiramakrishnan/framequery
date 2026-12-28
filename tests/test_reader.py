"""Exercise online reads and recovery using a real closed-GOP video."""

import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from framequery import Session
from framequery import reader as backend
from framequery.execution import open_decoder
from framequery.reader import VideoReader


@pytest.fixture
def clip(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("requires ffmpeg")
    p = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=80x64:rate=10",
            "-frames:v",
            "45",
            "-c:v",
            "mpeg4",
            "-g",
            "15",
            "-threads",
            "1",
            str(p),
        ],
        check=True,
    )
    return p, Session(tmp_path / "cache")


@pytest.mark.parametrize("cap", [0, 1, 80 * 64 * 3 * 4])
def test_online_order_alias_and_budget(clip, cap):
    path, session = clip
    reader = VideoReader(path, session=session, cache_bytes=cap, readers=2)
    decoder = open_decoder(path)
    ids = [8, 8, 7, 6, 5, 27, 42, 4, 42, 27, 10, 10]
    for i in ids:
        actual = reader.get_frame_at(i)
        expected = decoder.get_frame_at(i)
        assert torch.equal(actual.data, expected.data)
        assert (
            actual.pts_seconds == expected.pts_seconds
            and actual.duration_seconds == expected.duration_seconds
        )
        assert reader.retained_bytes <= cap
        actual.data.zero_()
    assert (reader.hits > 0) == (cap > 1)
    for i in (-1, True, 45):
        with pytest.raises(IndexError):
            reader[i]


def test_failure_does_not_publish_slots(clip, monkeypatch):
    path, session = clip
    reader = VideoReader(path, session=session)
    reader[10]

    def failure(*args, **kwargs):
        raise OSError("injected")

    with monkeypatch.context() as patch:
        patch.setattr(backend, "decode_batch", failure)
        with pytest.raises(OSError, match="injected"):
            reader[9]
    assert reader.retained_bytes == 0
    assert torch.equal(reader[9], open_decoder(path).get_frame_at(9).data)
    assert reader.hits == 0


def test_concurrent_reads_and_replacement(clip):
    path, session = clip
    reader = VideoReader(path, session=session)
    ids = [7, 2, 3, 7, 3, 12, 4]
    with ThreadPoolExecutor(max_workers=3) as pool:
        data = list(pool.map(reader.__getitem__, ids))
    assert torch.equal(torch.stack(data), open_decoder(path).get_frames_at(ids).data)
    path.write_bytes(b"changed video")
    with pytest.raises(RuntimeError, match="changed"):
        reader[4]


def test_options(clip):
    path, session = clip
    for args in (
        {"readers": 0},
        {"readers": 257},
        {"cache_bytes": -1},
        {"cache_bytes": False},
    ):
        with pytest.raises(ValueError):
            VideoReader(path, session=session, **args)
