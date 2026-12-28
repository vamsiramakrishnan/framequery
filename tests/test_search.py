"""End-to-end agreement of the compact search index with exhaustive RGB SAD."""

import shutil
import subprocess

import numpy as np
import pytest
import torch
from framequery import AdaptiveReader, SearchIndex
from torchcodec.decoders import VideoDecoder

ROI = (29, 7, 88, 58)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("requires ffmpeg")
    path = tmp_path_factory.mktemp("search") / "variable.mkv"
    # A constant corner creates exact ties. The larger ROI crosses its boundary.
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=96x64:rate=10",
            "-vf",
            "drawbox=w=32:h=32:c=black:t=fill,setpts=N+2*floor(N/4)",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            "53",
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
def full(clip):
    decoder = VideoDecoder(clip, dimension_order="NCHW", seek_mode="exact")
    return decoder.get_frames_in_range(0, len(decoder))


@pytest.fixture(scope="module")
def pixels(full):
    x, y, r, b = ROI
    return full.data[:, :, y:b, x:r].permute(0, 2, 3, 1).contiguous()


def exhaustive(pixels, queries, k, radius):
    rgb = pixels.numpy().astype(np.int16)
    result = []
    for i in queries:
        distances = np.abs(rgb - rgb[i]).sum(axis=(1, 2, 3))
        result.append(
            sorted((int(d), j) for j, d in enumerate(distances) if abs(i - j) > radius)[
                :k
            ]
        )
    return result


@pytest.mark.parametrize("horizon", [0, 3, 16, 64])
def test_exact_vfr_search_after_reopen(clip, tmp_path, pixels, horizon):
    config = {"region": ROI, "horizon": horizon}
    built = SearchIndex.open(clip, tmp_path, **config, build=True)
    assert len(built) == len(pixels) == 53
    assert built.stats["decoded_frames"] == 0
    idx = SearchIndex.open(clip, tmp_path, **config)
    assert idx.path == built.path
    queries = [52, 0, 16, 17, 16, 47, 48, 31, 3]
    for k, radius in [(1, 0), (5, 12), (80, 2), (1, 53)]:
        assert idx.nearest_many(queries, k=k, radius=radius) == exhaustive(
            pixels, queries, k, radius
        )
    assert idx.nearest(17) == exhaustive(pixels, [17], 1, 0)[0]
    if horizon >= len(idx):
        assert idx.stats["decoded_frames"] == 0
    if horizon == 0:
        assert idx.stats["decoded_frames"] > 0


def test_zero_distance_ties_choose_lowest_eligible_id(clip, tmp_path):
    idx = SearchIndex.open(clip, tmp_path, region=(0, 0, 15, 13), horizon=3, build=True)
    # The known match (0, 1) beats the best possible pair for every distant row.
    assert idx.nearest(0) == [(0, 1)]
    assert idx.stats["decoded_frames"] == 0
    # For late examples, equal-distance remote rows can still win by ID.
    assert idx.nearest(49, k=3) == [(0, 0), (0, 1), (0, 2)]
    assert idx.nearest(2, k=3, radius=2) == [(0, 5), (0, 6), (0, 7)]


def test_repeated_queries_share_verification(clip, tmp_path):
    once = SearchIndex.open(clip, tmp_path, horizon=0, build=True)
    many = SearchIndex.open(clip, tmp_path, horizon=0)
    wanted = once.nearest_many([7, 35], k=4, radius=3)
    actual = many.nearest_many([35, 7, 7, 35], k=4, radius=3)
    assert actual == [wanted[1], wanted[0], wanted[0], wanted[1]]
    assert many.stats["decoded_frames"] == once.stats["decoded_frames"] > 0


def test_ingest_delivers_projected_rows_and_preserves_index(
    clip, tmp_path, full, pixels
):
    cursor = 0

    def consume(start, batch):
        nonlocal cursor
        assert cursor == start
        cursor += len(batch)
        assert torch.equal(batch.data, pixels[start:cursor])
        assert torch.equal(batch.pts_seconds, full.pts_seconds[start:cursor])
        assert torch.equal(batch.duration_seconds, full.duration_seconds[start:cursor])
        batch.data.zero_()

    idx = SearchIndex.ingest(clip, tmp_path, consume, region=ROI, horizon=64)
    assert cursor == len(idx) == len(full)
    ids = list(range(len(idx)))
    assert idx.nearest_many(ids, k=3) == exhaustive(pixels, ids, 3, 0)
    assert idx.stats["decoded_frames"] == 0

    # Existing bounds cannot replace the caller's full ingestion pass.
    cursor = 0
    repeat = SearchIndex.ingest(clip, tmp_path, consume, region=ROI, horizon=64)
    assert cursor == len(full)
    assert repeat.path == idx.path


def test_reject_verification_pixel_drift(clip, tmp_path, monkeypatch):
    idx = SearchIndex.open(clip, tmp_path, horizon=0, build=True)
    read = AdaptiveReader.get_frames_at

    def changed(reader, ids):
        batch = read(reader, ids)
        batch.data[0, 0, 0, 0] ^= 1
        return batch

    monkeypatch.setattr(AdaptiveReader, "get_frames_at", changed)
    with pytest.raises(ValueError, match="Verification pixels"):
        idx.nearest(13)


def test_callback_failure_aborts_publication(clip, tmp_path):
    def fail(start, batch):
        raise RuntimeError("consumer failed")

    with pytest.raises(RuntimeError, match="consumer failed"):
        SearchIndex.ingest(clip, tmp_path, fail)
    assert not list(tmp_path.iterdir())
    with pytest.raises(FileNotFoundError):
        SearchIndex.open(clip, tmp_path)


def test_corruption_does_not_fall_back_to_an_unchecked_index(clip, tmp_path):
    idx = SearchIndex.open(clip, tmp_path, build=True)
    data = bytearray(idx.path.read_bytes())
    data[len(data) // 2] ^= 1
    idx.path.write_bytes(data)
    with pytest.raises(ValueError):
        SearchIndex.open(clip, tmp_path)


def test_cache_identity_and_mutation(clip, tmp_path):
    path = tmp_path / "copy.mkv"
    shutil.copyfile(clip, path)
    cache = tmp_path / "cache"
    idx = SearchIndex.open(path, cache, region=ROI, build=True)
    for options in [{"region": ROI, "horizon": 0}, {"region": (30, 7, 89, 58)}]:
        with pytest.raises(FileNotFoundError):
            SearchIndex.open(path, cache, **options)
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(FileNotFoundError):
        SearchIndex.open(path, cache, region=ROI)
    with pytest.raises((RuntimeError, ValueError)):
        idx.nearest(5)


def test_invalid_bounds(clip, tmp_path):
    for options in [{"horizon": -1}, {"horizon": 65}, {"region": (0, 1, 97, 64)}]:
        with pytest.raises(ValueError):
            SearchIndex.open(clip, tmp_path, **options, build=True)
    idx = SearchIndex.open(clip, tmp_path, build=True)
    for i in [-1, len(idx)]:
        with pytest.raises((IndexError, ValueError)):
            idx.nearest_many([4, i])
    for opts in [{"k": 0}, {"radius": -1}]:
        with pytest.raises(ValueError):
            idx.nearest(4, **opts)
    assert idx.stats["decoded_frames"] == 0


def test_seed_frames_shared_across_both_rounds(clip, tmp_path, pixels, monkeypatch):
    index = SearchIndex.open(clip, tmp_path, region=ROI, horizon=3, build=True)
    seen = []
    read = AdaptiveReader.get_frames_at

    def trace(reader, ids):
        seen.extend(ids)
        return read(reader, ids)

    monkeypatch.setattr(AdaptiveReader, "get_frames_at", trace)
    # Endpoints only have three local scores, middle rows have all five.
    ids = [0, 9, 13, 40, 52]
    assert index.nearest_many(ids, k=5) == exhaustive(pixels, ids, 5, 0)
    assert len(set(seen)) == len(seen) == index.stats["decoded_frames"]


def test_competing_ingest_must_match_existing_pixels(clip, tmp_path, monkeypatch):
    original = SearchIndex.open(clip, tmp_path, horizon=64, build=True)
    wanted = original.nearest(0)
    read = AdaptiveReader.get_frames_at

    def changed(reader, ids):
        batch = read(reader, ids)
        batch.data[0, 0, 0, 0] ^= 1
        return batch

    monkeypatch.setattr(AdaptiveReader, "get_frames_at", changed)
    with pytest.raises(ValueError, match="differs from the current ingest"):
        SearchIndex.ingest(clip, tmp_path, lambda start, batch: None, horizon=64)
    assert SearchIndex.open(clip, tmp_path, horizon=64).nearest(0) == wanted


def test_verification_timeline_rejected_on_retry(clip, tmp_path, monkeypatch):
    index = SearchIndex.open(clip, tmp_path, horizon=0, build=True)
    monkeypatch.setattr(AdaptiveReader, "__len__", lambda _: len(index) + 1)
    for _ in range(2):
        with pytest.raises(ValueError, match="timeline"):
            index.nearest(0)
