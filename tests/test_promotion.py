"""End-to-end promotion and eviction contracts with a local inter-coded source."""

import hashlib
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from framequery.corpus import Segment
from framequery.promotion import HotIndexPool
from framequery.search import SearchIndex


@pytest.fixture(scope="module")
def segment(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("requires ffmpeg")
    source = tmp_path_factory.mktemp("promotion") / "sample.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=10",
            "-frames:v",
            "10",
            "-c:v",
            "mpeg4",
            "-threads",
            "1",
            str(source),
        ],
        check=True,
    )
    return Segment(
        "s",
        str(source),
        hashlib.sha256(source.read_bytes()).hexdigest(),
        "dock",
        "right",
        0,
        1_000_000,
    )


def test_promote_after_repeat_only_and_restore(tmp_path, segment):
    pool = HotIndexPool(tmp_path, region=(1, 1, 50, 47))
    assert pool.open(segment) is None
    assert not pool.observe(segment)
    assert pool.open(segment) is None
    assert not pool.observe(segment)
    assert pool.observe(segment)
    index = pool.open(segment)
    assert index.nearest(0)
    same = HotIndexPool(tmp_path, region=(1, 1, 50, 47))
    assert same.open(segment).path == index.path
    assert HotIndexPool(tmp_path, horizon=3).open(segment) is None


def test_no_build_when_oversize_or_remote(tmp_path, segment, monkeypatch):
    def unexpected(*a, **kw):
        raise AssertionError("attempted to build")

    monkeypatch.setattr(SearchIndex, "open", unexpected)
    pool = HotIndexPool(tmp_path, promote_after=1, max_bytes=10)
    assert not pool.observe(segment)
    assert not pool.observe(replace(segment, uri="gs://bucket/sample", generation="34"))
    assert not list(tmp_path.rglob("*.fqbounds"))


def test_generation_checked_before_build_and_after_replacement(tmp_path, segment):
    pool = HotIndexPool(tmp_path, promote_after=1)
    with pytest.raises(ValueError, match="generation"):
        pool.observe(replace(segment, generation="c" * 64))
    assert not list(tmp_path.rglob("*.fqbounds"))
    local = tmp_path / "video"
    shutil.copyfile(segment.uri, local)
    row = replace(segment, uri=str(local))
    assert pool.observe(row)
    local.write_bytes(b"changed")
    with pytest.raises(ValueError, match="generation"):
        pool.open(row)


def test_eviction_and_restart_shrink_preserve_unmanaged_files(tmp_path, segment):
    size = SearchIndex.open(segment.uri, tmp_path, build=True).path.stat().st_size
    foreign = next(tmp_path.glob("*.fqbounds"))
    pool = HotIndexPool(tmp_path, promote_after=1, max_bytes=size * 2)
    a, b, c = (replace(segment, source_id=str(i)) for i in range(3))
    assert pool.observe(a) and pool.observe(b)
    loaded = pool.open(a)
    assert pool.observe(c)
    assert pool.open(b) is None
    assert pool.open(a) is not None and pool.open(c) is not None
    assert (
        sum(f.stat().st_size for f in tmp_path.rglob("*.fqbounds") if f != foreign)
        == 2 * size
    )
    extra = loaded.path.parent / "other.fqbounds"
    extra.write_bytes(b"untouched")
    HotIndexPool(tmp_path, max_bytes=0)
    assert not loaded.path.exists()
    assert loaded.nearest(0)
    assert foreign.exists() and extra.read_bytes() == b"untouched"


def test_threaded_calls_admit_once(tmp_path, segment, monkeypatch):
    pool = HotIndexPool(tmp_path, promote_after=2)
    real = SearchIndex.open
    builds = []

    def monitor(*a, **kw):
        if kw.get("build"):
            builds.append(True)
        return real(*a, **kw)

    monkeypatch.setattr(SearchIndex, "open", monitor)
    with ThreadPoolExecutor(max_workers=4) as workers:
        assert sum(workers.map(pool.observe, [segment] * 8)) == 7
    assert len(builds) == 1


def test_corrupt_index_fails_closed(tmp_path, segment):
    pool = HotIndexPool(tmp_path, promote_after=1)
    pool.observe(segment)
    pool.open(segment).path.write_bytes(b"bad header")
    with pytest.raises(ValueError):
        pool.open(segment)


@pytest.mark.parametrize(
    "config",
    [
        {"max_bytes": -1},
        {"promote_after": False},
        {"region": (0, 0, 1, 0)},
        {"horizon": 65},
    ],
)
def test_invalid_policies(tmp_path, config):
    with pytest.raises(ValueError):
        HotIndexPool(tmp_path, **config)


def test_rebuilt_missing_sidecar_does_not_double_count(tmp_path, segment):
    pool = HotIndexPool(tmp_path, promote_after=1)
    assert pool.observe(segment)
    old = pool.open(segment).path
    old.unlink()
    assert pool.open(segment) is None
    assert pool.observe(segment)
    assert pool._bytes == old.stat().st_size
