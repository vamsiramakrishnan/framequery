"""Anonymous, deterministic range transport tests. No cloud requests are made."""

import hashlib
import io
import json
import random
import shutil
import subprocess
from email.message import Message
from urllib.error import HTTPError

import pytest
from framequery import remote
from framequery.ranges import PacketMap
from framequery.remote import GCSReader, RangeError

DATA = bytes(range(97))
URI = "gs://sample-bucket/a file/μ.mp4"
URL = "https://storage.googleapis.com/sample-bucket/a%20file/%CE%BC.mp4"


class Response(io.BytesIO):
    def __init__(self, data, first, last):
        last = min(last, len(data) - 1)
        super().__init__(data[first : last + 1])
        self.status = 206
        self.headers = Message()
        self.headers["Content-Length"] = str(last - first + 1)
        self.headers["Content-Range"] = f"bytes {first}-{last}/{len(data)}"
        self.headers["x-goog-generation"] = "123"
        self.headers["ETag"] = '"file.abc"'
        self.fragment = 2

    def read(self, n=-1):
        return super().read(min(n, self.fragment))


class FakeGCS:
    def __init__(self):
        self.data = DATA
        self.calls = []
        self.change = lambda *_: None

    def open(self, req, *, timeout):
        assert timeout > 0 and req.get_header("Accept-encoding") == "identity"
        lo, hi = map(int, req.get_header("Range").removeprefix("bytes=").split("-"))
        assert 0 <= lo <= hi
        self.calls.append((lo, hi, req.full_url, req.get_header("If-match")))
        out = Response(self.data, lo, hi)
        self.change(lo, out)
        return out


@pytest.fixture
def gcs(monkeypatch):
    backend = FakeGCS()

    def opener(handler):
        assert handler.redirect_request() is None
        return backend

    monkeypatch.setattr(remote, "build_opener", opener)
    return backend


def reader(**options):
    return GCSReader(
        URI, **{"block_size": 8, "cache_bytes": 24, "read_ahead": 0, **options}
    )


def test_generation_ranges_and_lru(gcs):
    with reader(cache_bytes=16) as f:
        assert f.size == 97 and f.generation == "123" and f.etag == '"file.abc"'
        assert f.readable() and f.seekable() and not f.writable()
        assert f.read(8) == DATA[:8]
        assert f.read(1) == DATA[8:9]
        assert f.seek(0) == 0 and f.read(1) == DATA[:1]
        assert f.seek(16) == 16 and f.read(1) == DATA[16:17]
        assert f.seek(8) == 8 and f.read(1) == DATA[8:9]
        assert gcs.calls[0] == (0, 7, URL, None)
        assert gcs.calls[1:] == [
            (k, k + 7, URL + "?generation=123", '"file.abc"') for k in (8, 16, 8)
        ]
        assert f.stats == {
            "requests": 4,
            "bytes_fetched": 32,
            "cache_bytes": 16,
            "cache_hits": 2,
        }
        f.stats.clear()
        assert f.stats["requests"] == 4
    assert f.closed and f.stats["cache_bytes"] == 0
    f.close()
    for action in [
        f.read,
        f.tell,
        f.readable,
        f.seekable,
        lambda: f.seek(0),
        lambda: f.prefetch([]),
    ]:
        with pytest.raises(ValueError):
            action()


def test_explicit_generation_and_short_final_object(gcs):
    gcs.data = b"hi"
    with GCSReader(URL, generation=123, block_size=4) as f:
        assert gcs.calls == [(0, 3, URL + "?generation=123", None)]
        assert f.size == 2 and f.read() == b"hi"
        assert f.read(1) == b""
        assert f.seek(-1, 2) == 1 and f.read(None) == b"i"
        assert f.seek(13, 2) == 15 and f.read() == b"" and f.tell() == 15
        assert f.seek(-14, 1) == 1
        with pytest.raises(ValueError):
            f.seek(-3, 1)
        with pytest.raises(ValueError):
            f.seek(1, 4)
        assert f.tell() == 1
    with pytest.raises(RangeError, match="generation"):
        reader(generation="456")


def test_readinto_coalesces_and_bounds(gcs):
    with reader(read_ahead=1) as f:
        assert f.read(0) == b"" and f.tell() == 0
        with pytest.raises(TypeError):
            f.readinto(b"abc")
        target = bytearray(31)
        assert f.readinto(target) == 31 and bytes(target) == DATA[:31]
        assert [r[:2] for r in gcs.calls] == [(0, 7), (8, 31)]
        assert f.stats["cache_bytes"] == 24
        assert f.seek(95) == 95
        assert (
            f.readinto(target) == 2
            and target[:2] == DATA[95:]
            and target[2:] == DATA[2:31]
        )
        assert gcs.calls[-1][:2] == (88, 96)
        assert f.readinto(target) == 0


@pytest.mark.parametrize(
    "block,capacity,ahead", [(1, 1, 0), (3, 8, 0), (7, 42, 3), (32, 99, 8)]
)
def test_seek_parity_and_bounded_memory(gcs, block, capacity, ahead):
    rng = random.Random(19)
    with reader(block_size=block, cache_bytes=capacity, read_ahead=ahead) as f:
        ref = io.BytesIO(DATA)
        for _ in range(170):
            if rng.random() < 0.4:
                pos = rng.randrange(len(DATA) + 10)
                assert f.seek(pos) == ref.seek(pos)
            else:
                length = rng.choice([-1, 0, 2, 13, 90])
                assert f.read(length) == ref.read(length)
            assert f.tell() == ref.tell()
            assert f.stats["cache_bytes"] <= capacity
        assert all(
            lo % block == 0 and hi - lo + 1 <= capacity for lo, hi, _, _ in gcs.calls
        )


def test_prefetch_coalesces_and_preserves_existing(gcs):
    with reader(cache_bytes=32) as f:
        f.seek(1)
        f.prefetch([(33, 1), (16, 16), (18, 7), (0, 2), (25, 6)])
        assert f.tell() == 1
        assert [r[:2] for r in gcs.calls] == [(0, 7), (16, 39)]
        f.prefetch([(17, 5), (68, 1), (81, 1), (96, 1)])
        assert len(gcs.calls) == 5
        for pos in [17, 68, 81, 96]:
            f.seek(pos)
            assert f.read(1) == DATA[pos : pos + 1]
        assert len(gcs.calls) == 5
        assert f.stats["cache_bytes"] == 25


def test_prefetch_rejects_invalid_windows_and_does_not_commit_partial_results(gcs):
    with reader() as f:
        for ranges in [[(0, 25)], [(1, 1), (16, 19)], [(96, 2)], [(2, 0)], [(-1, 1)]]:
            with pytest.raises(ValueError):
                f.prefetch(ranges)
        for workers in (0, 9, False):
            with pytest.raises(ValueError):
                f.prefetch([], workers=workers)
        assert len(gcs.calls) == 1

        def corrupt_second(lo, response):
            if lo == 40:
                response.status = 200

        gcs.change = corrupt_second
        with pytest.raises(RangeError):
            f.prefetch([(16, 1), (40, 1)])
        assert f.tell() == 0 and f.stats["cache_bytes"] == 8
        assert f.read(1) == DATA[:1]


@pytest.mark.parametrize(
    "name,value",
    [
        ("Content-Range", "bytes 8-14/97"),
        ("Content-Range", "bytes 9-16/97"),
        ("Content-Range", "bytes 8-15/90"),
        ("Content-Range", "bytes 8-15/*"),
        ("Content-Length", "7"),
        ("Content-Length", None),
        ("x-goog-stored-content-length", "99"),
        ("x-goog-generation", "124"),
        ("x-goog-generation", None),
        ("ETag", '"other"'),
        ("ETag", None),
        ("ETag", 'W/"file.abc"'),
        ("Content-Encoding", "gzip"),
        ("Transfer-Encoding", "chunked"),
    ],
)
def test_bad_headers_fail_before_new_bytes(gcs, name, value):
    with reader() as f:
        f.seek(6)

        def corrupt(_lo, out):
            del out.headers[name]
            if value is not None:
                out.headers[name] = value

        gcs.change = corrupt
        with pytest.raises(RangeError):
            f.read(6)
        assert f.tell() == 6 and f.stats["bytes_fetched"] == 8
        gcs.change = lambda *_: None
        assert f.read(6) == DATA[6:12]


@pytest.mark.parametrize(
    "problem",
    ["truncated", "oversized", "invalid-status", "duplicate", "timeout", "http"],
)
def test_unusable_body_preserves_position_and_retry(gcs, problem):
    with reader() as f:
        f.seek(12)

        def corrupt(_lo, out):
            if problem == "truncated":
                out.truncate(3)
            if problem == "oversized":
                out.seek(8)
                out.write(b"!")
                out.seek(0)
            if problem == "invalid-status":
                out.status = 200
            if problem == "duplicate":
                out.headers["Content-Length"] = "8"
            if problem == "timeout":
                raise TimeoutError
            if problem == "http":
                raise HTTPError(URL, 412, "Precondition Failed", None, out)

        gcs.change = corrupt
        with pytest.raises(RangeError):
            f.read(3)
        assert f.tell() == 12 and f.stats["cache_bytes"] == 8
        gcs.change = lambda *_: None
        assert f.read(3) == DATA[12:15]


@pytest.mark.parametrize(
    "url",
    [
        "http://storage.googleapis.com/bucket/name",
        "https://example.org/bucket/name",
        "gs://foo",
        "gs:///name",
        "gs://foo/a?key=raw",
        "gs://foo/a#frag",
        "gs://foo/a\nb",
        "https://storage.googleapis.com/bucket/%ZZ",
        "https://user@storage.googleapis.com/bucket/key",
    ],
)
def test_rejects_unsupported_source_before_network(gcs, url):
    with pytest.raises(ValueError):
        GCSReader(url)
    assert not gcs.calls


@pytest.mark.parametrize(
    "options",
    [
        {"timeout": 0},
        {"timeout": float("nan")},
        {"generation": 0},
        {"generation": "123.0"},
        {"block_size": False},
        {"cache_bytes": 7},
        {"read_ahead": -1},
    ],
)
def test_invalid_options(gcs, options):
    with pytest.raises(ValueError):
        reader(**options)
    assert not gcs.calls


def test_torchcodec_decodes_file_like_source(gcs):
    torch = pytest.importorskip("torch")
    decoder = pytest.importorskip("torchcodec.decoders").VideoDecoder
    if not shutil.which("ffmpeg"):
        pytest.skip("requires FFmpeg CLI")
    gcs.data = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=64x48:rate=6",
            "-frames:v",
            "18",
            "-c:v",
            "mpeg4",
            "-g",
            "6",
            "-threads",
            "1",
            "-movflags",
            "frag_keyframe+empty_moov",
            "-f",
            "mp4",
            "-",
        ]
    )
    ids = [4, 13, 6, 4]
    expected = decoder(gcs.data, num_ffmpeg_threads=1).get_frames_at(ids)
    with reader(block_size=1024, cache_bytes=4096, read_ahead=1) as f:
        gcs_response = decoder(f, num_ffmpeg_threads=1).get_frames_at(ids)
        assert torch.equal(gcs_response.data, expected.data)
        assert torch.equal(gcs_response.pts_seconds, expected.pts_seconds)


def test_initial_prefetch_with_sidecar_is_pinned_and_coalesced(gcs):
    with reader(
        cache_bytes=32, generation=123, initial_ranges=[(6, 8), (24, 1), (96, 1)]
    ) as f:
        assert sorted((lo, hi) for lo, hi, _, _ in gcs.calls) == [
            (0, 15),
            (24, 31),
            (96, 103),
        ]
        assert all(url == URL + "?generation=123" for _, _, url, _ in gcs.calls)
        assert f.stats["cache_bytes"] == 25 and f.size == 97
        assert f.read(16) == DATA[:16]
        assert f.seek(96) == 96 and f.read(1) == DATA[96:]
        assert len(gcs.calls) == 3


def test_initial_prefetch_rejects_unknown_or_inconsistent_identity(gcs):
    with pytest.raises(ValueError, match="generation"):
        reader(initial_ranges=[(40, 1)])
    assert not gcs.calls

    def alter(lo, out):
        if lo:
            out.headers.replace_header("ETag", '"different"')

    gcs.change = alter
    with pytest.raises(RangeError):
        reader(initial_ranges=[(40, 1)], generation=123)
    gcs.change = lambda *_: None
    with pytest.raises(ValueError, match="end of object"):
        reader(initial_ranges=[(96, 2)], generation=123)


def _fixture(tmp_path, gcs, *, bf=0, fast=True):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("needs FFmpeg and ffprobe")
    path = tmp_path / "input.mp4"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=128x96:r=12",
        "-frames:v",
        "36",
        "-threads",
        "1",
        "-c:v",
        "libx264",
        "-bf",
        str(bf),
        "-g",
        "12",
    ]
    if fast:
        cmd.extend(["-movflags", "+faststart"])
    subprocess.run([*cmd, path], check=True)
    gcs.data = path.read_bytes()
    return path, hashlib.sha256(gcs.data).hexdigest()


def test_packet_map_local_and_pinned_reader(tmp_path, gcs):
    path, digest = _fixture(tmp_path, gcs)
    p = PacketMap.from_local(path, uri=URI, generation=123, source_sha256=digest)
    assert len(p) == 36 and len(json.loads(p.mapping)["frames"]) == 36
    assert p.windows([14, 13, 14]) == p.windows([14])
    for invalid in [-1, 36, True]:
        with pytest.raises(IndexError):
            p.windows([invalid])
    with p.reader([14, 13, 14]) as src:
        assert src.generation == "123" and src.tell() == 0
        assert src.read() == gcs.data
    with pytest.raises(ValueError, match="SHA-256"):
        PacketMap.from_local(path, uri=URI, generation=123, source_sha256="0" * 64)
    gcs.data = b"!" + gcs.data[1:]
    with pytest.raises(RangeError, match="disagrees"):
        p.reader([12])


@pytest.mark.parametrize("bf,fast", [(2, True), (0, False)])
def test_packet_map_rejects_reordering_or_late_index(tmp_path, gcs, bf, fast):
    path, digest = _fixture(tmp_path, gcs, bf=bf, fast=fast)
    with pytest.raises(ValueError):
        PacketMap.from_local(path, uri=URI, generation=123, source_sha256=digest)
    assert not gcs.calls
