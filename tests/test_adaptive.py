"""Exact CPU reads, admission and eviction under mixed batched access."""

import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from framequery.adaptive import AdaptiveReader
from torchcodec.decoders import VideoDecoder


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("requires ffmpeg")
    path = tmp_path_factory.mktemp("adaptive") / "variable.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=80x64:rate=10",
            "-vf",
            "setpts=N+2*floor(N/4)",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            "25",
            "-c:v",
            "mpeg4",
            "-g",
            "8",
            "-threads",
            "1",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.fixture(scope="module")
def reference(video):
    decoder = VideoDecoder(
        video, dimension_order="NHWC", seek_mode="exact", num_ffmpeg_threads=2
    )
    return decoder.get_frames_in_range(0, len(decoder))


@pytest.mark.parametrize("budget", [0, 1, 16, 32 << 20])
def test_mixed_requests_and_ownership(video, reference, budget):
    reader = AdaptiveReader(video, region=(3, 7, 54, 48), cache_bytes=budget)
    assert len(reader) == 25
    for ids in ([19, 3, 3, 0], [4, 1, 18, 24, 1], [24, 0, 3, 4, 5], [], [3]):
        actual = reader.get_frames_at(iter(ids))
        assert torch.equal(actual.data, reference.data[ids, 7:48, 3:54])
        assert torch.equal(actual.pts_seconds, reference.pts_seconds[ids])
        assert torch.equal(actual.duration_seconds, reference.duration_seconds[ids])
        if len(ids) == 4:
            actual.data[1].zero_()
            assert torch.equal(actual.data[2], reference.data[3, 7:48, 3:54])
        actual.data.zero_()
        actual.duration_seconds.zero_()
        actual.pts_seconds.fill_(-1)
        assert reader.stats["retained_bytes"] <= budget
    if budget < 51 * 41 * 3 + 16:
        assert reader.stats["hits"] == reader.stats["retained_bytes"] == 0


def test_sparse_warmup_and_partial_tail(video):
    reader = AdaptiveReader(video, group_size=8, prefetch=True)
    reader.get_frames_at([1, 1, 2, 2, 24])
    snapshot = reader.stats
    assert snapshot["decoded_frames"] == snapshot["misses"] == 3
    assert snapshot["promotions"] == 0
    reader.get_frames_at([1, 2, 1])
    assert reader.stats["hits"] == 2
    assert reader.stats["decoded_frames"] == 3
    reader.get_frames_at([3])
    assert reader.stats["promotions"] == 1
    assert reader.stats["prefetched_frames"] == 5
    reader.get_frames_at([0, 1, 2, 3, 4, 5, 6, 7, 24])
    assert reader.stats["decoded_frames"] == 9
    assert snapshot["decoded_frames"] == 3


def test_hot_admission_never_speculatively_evicts(video):
    size = 80 * 64 * 3 + 16
    reader = AdaptiveReader(video, cache_bytes=size * 4, group_size=4, prefetch=True)
    reader.get_frames_at([0, 4, 5, 6])
    reader.get_frames_at([10])  # bypass a cold group at capacity
    assert reader.stats["evictions"] == 0
    reader.get_frames_at([1])  # only the requested frame can displace an LRU row
    assert reader.stats["evictions"] == 1
    assert reader.stats["prefetched_frames"] == 0
    assert reader.stats["retained_bytes"] == size * 4
    reader.get_frames_at([4, 5, 6, 1])
    assert reader.stats["hits"] == 4


@pytest.mark.parametrize("count,expected", [(0, False), (6, True), (7, False)])
def test_auto_uses_mean_gop(video, monkeypatch, count, expected):
    monkeypatch.setattr(
        VideoDecoder, "_get_key_frame_indices", lambda _: range(count), raising=False
    )
    reader = AdaptiveReader(video, group_size=4, promote_after=1)
    reader.get_frames_at([0])
    assert reader.stats["prefetch_enabled"] is expected
    assert reader.stats["decoded_frames"] == (4 if expected else 1)


def test_optional_map_and_override(video, monkeypatch):
    monkeypatch.delattr(VideoDecoder, "_get_key_frame_indices", raising=False)
    assert not AdaptiveReader(video).stats["prefetch_enabled"]
    assert AdaptiveReader(video, prefetch=True).stats["prefetch_enabled"]

    def broken(_):
        raise RuntimeError("Unavailable seek table")

    monkeypatch.setattr(VideoDecoder, "_get_key_frame_indices", broken, raising=False)
    assert not AdaptiveReader(video).stats["prefetch_enabled"]
    assert not AdaptiveReader(video, prefetch=False).stats["prefetch_enabled"]


def test_recovers_without_partial_admission(video, reference, monkeypatch):
    reader = AdaptiveReader(video, group_size=4, promote_after=1, prefetch=True)
    reader.get_frames_at([0])
    reader._step = 2
    decoder = reader._decoder
    original = decoder.get_frames_in_range

    def decode(start, stop):
        if start == 6:
            raise OSError("injected")
        return original(start, stop)

    monkeypatch.setattr(decoder, "get_frames_in_range", decode)
    with pytest.raises(OSError, match="injected"):
        reader.get_frames_at([4])
    assert reader.stats["retained_bytes"] == 0
    assert torch.equal(reader.get_frames_at([0, 7]).data, reference.data[[0, 7]])


def test_serialized_reads_and_source_replacement(video, reference, tmp_path):
    path = tmp_path / "copy.mkv"
    shutil.copyfile(video, path)
    reader = AdaptiveReader(path)
    requests = [[9, 3, 3], [1, 12, 4], [24], [2, 2, 9]]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for ids, batch in zip(
            requests, pool.map(reader.get_frames_at, requests), strict=True
        ):
            assert torch.equal(batch.data, reference.data[ids])
    path.write_bytes(b"replacement")
    with pytest.raises(RuntimeError, match="changed"):
        reader.get_frames_at([9])


def test_invalid_settings_and_ids(video):
    for kwargs in (
        {"cache_bytes": -1},
        {"group_size": 0},
        {"promote_after": True},
        {"threads": 0},
        {"prefetch": "always"},
        {"region": (1, 0, 81, 10)},
        {"region": (4, 1, 4, 3)},
    ):
        with pytest.raises(ValueError):
            AdaptiveReader(video, **kwargs)
    reader = AdaptiveReader(video)
    for idx in (-1, 25, False):
        with pytest.raises(IndexError):
            reader.get_frames_at([idx])
