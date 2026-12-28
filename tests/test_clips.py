"""Exact random windows and crops from a variable-rate, inter-coded video."""

import shutil
import subprocess

import pytest
import torch
from framequery import ClipStore
from torchcodec.decoders import VideoDecoder


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("requires ffmpeg")
    path = tmp_path_factory.mktemp("clips") / "sample.mkv"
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
            "24",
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


@pytest.mark.parametrize("region", [None, (3, 7, 54, 48)])
def test_exact_windows_and_reopen(clip, tmp_path, region):
    decoder = VideoDecoder(
        clip, dimension_order="NHWC", seek_mode="exact", num_ffmpeg_threads=2
    )
    store = ClipStore.open(clip, tmp_path, region=region, build=True, threads=2)
    assert len(store) == len(decoder) == 24
    left, top, right, bottom = region or (0, 0, 80, 64)
    ids = [23, 0, 4, 4, 3, 15, 7, 22, 0]
    expected = decoder.get_frames_at(ids)
    pixels = expected.data[:, top:bottom, left:right, :]
    for reader in (store, ClipStore.open(clip, tmp_path, region=region)):
        actual = reader.get_frames_at(ids)
        assert actual.data.device.type == "cpu" and actual.data.dtype == torch.uint8
        assert torch.equal(actual.data, pixels)
        assert torch.equal(actual.pts_seconds, expected.pts_seconds)
        assert torch.equal(actual.duration_seconds, expected.duration_seconds)
        actual.data[2].bitwise_not_()
        assert torch.equal(actual.data[3], pixels[3])
        actual.pts_seconds.fill_(-1)
        actual.duration_seconds.fill_(-1)
        again = reader.get_frames_at(ids)
        assert torch.equal(again.data, pixels)
        assert torch.equal(again.pts_seconds, expected.pts_seconds)
        assert torch.equal(again.duration_seconds, expected.duration_seconds)
    empty = store.get_frames_at([])
    assert empty.data.shape == (0, bottom - top, right - left, 3)
    assert empty.pts_seconds.shape == empty.duration_seconds.shape == (0,)


def test_bounds(clip, tmp_path):
    store = ClipStore.open(clip, tmp_path, build=True)
    for ids in ([-1], [0, len(store)]):
        with pytest.raises(IndexError):
            store.get_frames_at(ids)
    for region in ((-1, 0, 4, 8), (0, 0, 81, 64), (2, 4, 2, 8)):
        with pytest.raises(ValueError):
            ClipStore.open(clip, tmp_path, region=region, build=True)


def test_cache_binds_source_and_region(clip, tmp_path):
    path = tmp_path / "copy.mkv"
    shutil.copyfile(clip, path)
    cache = tmp_path / "cache"
    region = (0, 0, 40, 32)
    with pytest.raises(FileNotFoundError):
        ClipStore.open(path, cache, region=region)
    ClipStore.open(path, cache, region=region, build=True)
    with pytest.raises(FileNotFoundError):
        ClipStore.open(path, cache, region=(40, 32, 80, 64))
    # Adding padding changes the source fingerprint at the same path.
    with path.open("ab") as stream:
        stream.write(b"\x00\x00\x00\x08free")
    with pytest.raises(FileNotFoundError):
        ClipStore.open(path, cache, region=region)


def test_corrupt_store_and_identity(clip, tmp_path):
    store = ClipStore.open(clip, tmp_path, build=True)
    with store.path.open("r+b") as f:
        f.seek(64)
        x = f.read(1)
        f.seek(64)
        f.write(bytes([x[0] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        ClipStore.open(clip, tmp_path)
    store.path.write_bytes(b"short")
    with pytest.raises(ValueError, match="Truncated"):
        ClipStore.open(clip, tmp_path, build=True)


@pytest.mark.parametrize("radius, k", [(0, 1), (4, 5), (23, 2)])
def test_exact_search_against_full_numpy(clip, tmp_path, radius, k):
    import numpy as np

    ids = list(range(24))
    raw = VideoDecoder(clip, dimension_order="NHWC", seek_mode="exact").get_frames_at(
        ids
    )
    ref = raw.data[:, 7:48, 3:54].numpy().astype(np.int16)
    store = ClipStore.open(clip, tmp_path, region=(3, 7, 54, 48), build=True)
    index = store.appearance_index()
    del store
    for query in ids:
        distances = np.abs(ref - ref[query]).sum(axis=(1, 2, 3))
        expected = sorted(
            (int(distances[i]), i) for i in ids if abs(i - query) > radius
        )[:k]
        hits, n = index.nearest(query, k, radius)
        scan, total = index.nearest(query, k, radius, scan=True)
        assert hits == scan == expected
        assert n <= total
    with pytest.raises(ValueError):
        index.nearest(24, 1, 0)
    with pytest.raises(ValueError):
        index.nearest(0, 0, 0)


def test_conflicting_frame_counts_do_not_publish(clip, tmp_path, monkeypatch):
    from types import SimpleNamespace

    import torchcodec.decoders

    class Conflict:
        metadata = SimpleNamespace(num_frames_from_header=24)

        def __len__(self):
            return 23

    monkeypatch.setattr(
        torchcodec.decoders, "VideoDecoder", lambda *a, **kw: Conflict()
    )
    with pytest.raises(ValueError, match="counts disagree"):
        ClipStore.open(clip, tmp_path, build=True)
    assert not list(tmp_path.iterdir())


def test_pyramid_survives_store_release(clip, tmp_path):
    store = ClipStore.open(clip, tmp_path, region=(1, 3, 70, 51), build=True)
    pyramid = store.pyramid_index()
    pivot = store.appearance_index()
    del store
    for i in range(24):
        assert pyramid.nearest(i, 5, 4)[0] == pivot.nearest(i, 5, 4, scan=True)[0]
