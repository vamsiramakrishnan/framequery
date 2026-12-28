"""Authenticated range contract. No credential discovery or cloud access."""

import hashlib
import io
import shutil
import subprocess
import threading
import traceback
from email.message import Message
from urllib.error import HTTPError

import pytest
from framequery import GCSReader, PacketMap, RangeError, remote

auth = pytest.importorskip("google.auth")
credentials = pytest.importorskip("google.auth.credentials")
URI = "gs://test-bucket/robot/episode 0.mp4"
URL = "https://storage.googleapis.com/test-bucket/robot/episode%200.mp4?generation=7"


class Token(credentials.Credentials):
    def __init__(self):
        super().__init__()
        self.refreshes = 0

    def refresh(self, request):
        self.refreshes += 1
        self.token = f"offline-{self.refreshes}"

    def apply(self, headers, token=None):
        super().apply(headers, token)
        headers["x-goog-user-project"] = "never-forward-this"


class Transport:
    """Fake just the media endpoint. Use genuine Google credentials life cycle."""

    def __init__(self):
        self.data = bytes(range(240))
        self.requests = []
        self.status = lambda req: 206
        self.generation = "7"

    def open(self, request, *, timeout):
        assert request.full_url == URL
        assert request.get_header("X-goog-user-project") is None
        assert request.get_header("Authorization") in {
            "Bearer offline-1",
            "Bearer offline-2",
        }
        assert "Authorization" in request.unredirected_hdrs
        self.requests.append(request)
        status = self.status(request)
        headers = Message()
        if status != 206:
            headers["Location"] = "https://example.invalid/elsewhere"
            raise HTTPError(URL, status, "offline-error", headers, io.BytesIO())
        lo, hi = map(int, request.get_header("Range")[6:].split("-"))
        hi = min(hi, len(self.data) - 1)
        out = io.BytesIO(self.data[lo : hi + 1])
        out.status = status
        headers["Content-Range"] = f"bytes {lo}-{hi}/{len(self.data)}"
        headers["Content-Length"] = str(hi - lo + 1)
        headers["ETag"] = '"fixture"'
        headers["x-goog-generation"] = self.generation
        out.headers = headers
        return out


@pytest.fixture
def transport(monkeypatch):
    media = Transport()

    def opener(handler):
        assert handler.redirect_request() is None
        return media

    monkeypatch.setattr(remote, "build_opener", opener)
    monkeypatch.setattr(
        auth, "default", lambda **kwargs: pytest.fail("Unexpected ADC discovery")
    )
    return media


def test_adc_uses_read_scope_and_pinned_media(transport, monkeypatch):
    token = Token()

    def adc(*, scopes):
        assert scopes == ["https://www.googleapis.com/auth/devstorage.read_only"]
        return token, "test-project"

    monkeypatch.setattr(auth, "default", adc)
    with GCSReader(URI, generation=7, credentials="adc", block_size=16) as source:
        assert source.read(2) == transport.data[:2] and source.stats["requests"] == 1
        source.seek(96)
        assert source.read(3) == transport.data[96:99]
        assert source.stats["cache_hits"] == 1
        assert transport.requests[-1].get_header("If-match") == '"fixture"'
    assert token.refreshes == 1
    assert source.stats["cache_bytes"] == 0


def test_parallel_401_refreshes_once_for_rejected_token(transport):
    token = Token()
    barrier = threading.Barrier(2, timeout=5)

    def status(req):
        if req.get_header("Authorization") == "Bearer offline-1":
            barrier.wait()
            return 401
        return 206

    transport.status = status
    with GCSReader(
        URI, generation=7, credentials=token, block_size=16, initial_ranges=[(64, 16)]
    ) as source:
        assert token.refreshes == 2
        assert source.stats["requests"] == 4
        assert source.stats["bytes_fetched"] == 32
        source.seek(64)
        assert source.read(5) == transport.data[64:69]


@pytest.mark.parametrize(
    "code,count", [(401, 2), (403, 1), (412, 1), (302, 1), (307, 1)]
)
def test_failure_is_bounded_and_atomic(transport, code, count):
    token = Token()
    with GCSReader(URI, generation=7, credentials=token, block_size=16) as source:
        source.seek(32)
        transport.status = lambda req: code
        with pytest.raises(RangeError, match=str(code)):
            source.read(2)
        assert source.stats["requests"] == 1 + count
        assert token.refreshes == count
        assert source.tell() == 32
        assert source.stats["cache_bytes"] == 16
        transport.status = lambda req: 206
        transport.generation = "8"
        with pytest.raises(RangeError, match="generation"):
            source.read(2)
        assert source.tell() == 32
        assert source.stats["cache_bytes"] == 16


def test_no_token_leaks_or_anonymous_fallback(transport, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("PRIVATE_SENTINEL")

    token = Token()
    monkeypatch.setattr(auth, "default", fail)
    monkeypatch.setattr(token, "refresh", fail)
    for creds in ("adc", token, credentials.AnonymousCredentials()):
        with pytest.raises(RangeError) as exc:
            GCSReader(URI, generation=7, credentials=creds)
        assert "PRIVATE_SENTINEL" not in "".join(traceback.format_exception(exc.value))
    assert not transport.requests


def test_validates_generation_and_origin_before_adc(transport):
    with pytest.raises(ValueError, match="generation"):
        GCSReader(URI, credentials="adc")
    for uri in (
        "https://example.invalid/x",
        "gs://test-bucket/../x",
        "https://storage.googleapis.com/test-bucket/%2e%2e/x",
        URI + "?signed=1",
    ):
        with pytest.raises(ValueError):
            GCSReader(uri, generation=7, credentials="adc")
    with pytest.raises(TypeError):
        GCSReader(URI, generation=7, credentials="raw-token")
    assert not transport.requests


def test_private_packet_map_with_torchcodec(tmp_path, transport):
    torch = pytest.importorskip("torch")
    decoder = pytest.importorskip("torchcodec.decoders").VideoDecoder
    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        pytest.skip("requires FFmpeg CLI")
    path = tmp_path / "robot.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=12",
            "-frames:v",
            "96",
            "-threads",
            "1",
            "-c:v",
            "libx264",
            "-g",
            "12",
            "-bf",
            "0",
            "-movflags",
            "+faststart",
            path,
        ],
        check=True,
    )
    transport.data = path.read_bytes()
    packets = PacketMap.from_local(
        path,
        uri=URI,
        generation=7,
        source_sha256=hashlib.sha256(transport.data).hexdigest(),
    )
    ids = [17, 0, 74, 17]
    wanted = decoder(path, num_ffmpeg_threads=1).get_frames_at(ids)
    with packets.reader(ids, credentials=Token()) as cursor:
        actual = decoder(
            cursor, num_ffmpeg_threads=1, custom_frame_mappings=packets.mapping
        ).get_frames_at(ids)
        assert torch.equal(actual.data, wanted.data)
        assert torch.equal(actual.pts_seconds, wanted.pts_seconds)
        assert torch.equal(actual.duration_seconds, wanted.duration_seconds)
        assert cursor.stats["requests"] >= 1


if __name__ == "__main__":
    # Optional real footage replay. Only the source bytes and decoder are real.
    import json
    import sys
    from pathlib import Path

    import torch
    from torchcodec.decoders import VideoDecoder

    torch.set_num_threads(1)
    manifest = Path(__file__).resolve().parents[1] / "benchmarks/footage.json"
    sources = {row["path"]: row for row in json.loads(manifest.read_text())}
    ids = [10, 13, 35, 70, 72, 10]
    for name in ("warehouse/7_te6.mp4", "robotics/episode0.mp4"):
        path = Path(sys.argv[1]) / name
        media = Transport()
        media.data = path.read_bytes()
        if hashlib.sha256(media.data).hexdigest() != sources[name]["sha256"]:
            raise ValueError(name)
        wanted = VideoDecoder(path, num_ffmpeg_threads=1).get_frames_at(ids)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(remote, "build_opener", lambda _, media=media: media)
            with GCSReader(URI, generation=7, credentials=Token()) as cursor:
                actual = VideoDecoder(cursor, num_ffmpeg_threads=1).get_frames_at(ids)
                for field in ("data", "pts_seconds", "duration_seconds"):
                    if not torch.equal(getattr(actual, field), getattr(wanted, field)):
                        raise ValueError((name, field))
                print(name, len(media.data), cursor.stats)
