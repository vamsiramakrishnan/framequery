"""Scope and pixel provenance through the SDK and a real in-memory MCP client."""

import asyncio
import base64
import hashlib
import io
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from framequery.agent import create_server
from framequery.corpus import Corpus, Segment
from framequery.errors import RequestError
from framequery.evidence_cache import EvidenceCache
from framequery.investigate import Investigator
from framequery.tracks import Observation, TrackIndex
from PIL import Image
from torchcodec.decoders import VideoDecoder

START = 1_700_000_000_000_000
END = START + 1_200_000
SCOPE = {"site": "warehouse", "cameras": ["dock"]}


@pytest.fixture
def recording(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("requires FFmpeg CLI")
    path = tmp_path / "private-source.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=96x64:rate=10",
            "-frames:v",
            "12",
            "-threads",
            "1",
            "-c:v",
            "libx264",
            "-g",
            "6",
            "-bf",
            "0",
            "-movflags",
            "+faststart",
            path,
        ],
        check=True,
    )
    return Segment(
        "visible",
        str(path),
        hashlib.sha256(path.read_bytes()).hexdigest(),
        "warehouse",
        "dock",
        START,
        END,
        path.stat().st_size,
    )


@pytest.fixture
def corpus(recording, tmp_path):
    catalog = Corpus(tmp_path / "catalog")
    catalog.publish(
        [
            recording,
            replace(recording, source_id="hidden", camera="office"),
            replace(recording, source_id="other", site="another"),
        ]
    )
    return catalog


@pytest.fixture
def cache(tmp_path):
    db = EvidenceCache(tmp_path / "results", promote_after=1)
    try:
        yield db
    finally:
        db.close()


class Detector:
    """Cheap real frame statistic with explicit identity and invocation count."""

    def __init__(self, version):
        self.version = version
        self.frames = 0

    def identity(self, *, batch_size):
        return {
            "model": "rgb-sum",
            "version": self.version,
            "pipeline": {"batch_size": batch_size},
        }

    def __call__(self, images):
        self.frames += len(images)
        return [[{"sum": int(row.sum())}] for row in images]


def read_reply(result):
    """Rebuild rows from an image reply as a client would: JSON text, then image blocks."""
    assert not result.isError, result.content[0].text
    images = [b for b in result.content if b.type == "image"]
    assert all(b.mimeType == "image/png" for b in images)
    # Clients that prefer structuredContent would hide the pictures.
    assert not images or result.structuredContent is None
    assert all(len(b.text) < 4000 for b in result.content if b.type == "text")
    body = json.loads(result.content[0].text)
    for rows in body["rows"].values():
        for row in rows:
            row["png_base64"] = images[row["image"]["index"] - 1].data
    return body, images


def check_pixels(row, reference):
    assert row["height"] == 64 and row["width"] == 96
    expected = reference.data[0]
    rgb = expected.permute(1, 2, 0).contiguous().numpy()
    assert row["rgb_sha256"] == hashlib.sha256(rgb).hexdigest()
    png = base64.b64decode(row["png_base64"], validate=True)
    with Image.open(io.BytesIO(png)) as im:
        assert im.format == "PNG" and im.mode == "RGB"
        assert im.tobytes() == rgb.tobytes()
    assert row["pts"] == reference.pts_seconds.item()
    assert row["duration"] == reference.duration_seconds.item()
    assert row["time_us"] == START + 100_000 * row["frame"]


def test_scoped_sources_budgets_and_cached_half_open_interval(corpus, cache):
    with Investigator(corpus, **SCOPE, cache=cache, max_frames=10) as agent:
        assert [s["source_id"] for s in agent.segments(START, END)] == ["visible"]
        for source in ("hidden", "other", "gs://bucket/file", "/tmp/file"):
            with pytest.raises(ValueError):
                agent.inspect(START, END, {"visible": [0], source: [1]})
        for ids in ([], [True], [-1], [0] * 11):
            with pytest.raises(ValueError):
                agent.inspect(START, END, {"visible": ids})
        with pytest.raises(ValueError):
            agent.inspect(START, END, {"visible": [1] * 9}, images=True)
        with pytest.raises(ValueError):
            agent.inspect(START, END, {"visible": [0]}, detect=True)
        assert agent.stats["opened"] == 0
        agent.inspect(START + 100_000, END, {"visible": [1]})
        for a, b in ((START, START + 100_000), (START + 100_001, END)):
            with pytest.raises(ValueError, match="interval"):
                agent.inspect(a, b, {"visible": [1]})
        assert agent.stats["decoded"] == 1
        with pytest.raises(IndexError):
            agent.inspect(START, END, {"visible": [12]})
    with (
        Investigator(
            corpus, site="warehouse", cameras=["dock", "office"], max_sources=1
        ) as limited,
        pytest.raises(ValueError),
    ):
        limited.segments(START, END)


def test_provenance_duplicates_detector_and_cache_identity(corpus, recording, cache):
    detector = Detector("v1")
    frames = {"visible": [9, 1, 9]}
    ref = VideoDecoder(recording.uri, num_ffmpeg_threads=2).get_frames_at([9])
    with Investigator(corpus, **SCOPE, cache=cache, detector=detector) as agent:
        raw = agent.inspect(START, END, frames)["visible"]
        assert detector.frames == 0 and "detections" not in raw[0]
        assert "png_base64" not in raw[0]
        rows = agent.inspect(START, END, frames, detect=True, images=True)["visible"]
        assert [r["frame"] for r in rows] == [9, 1, 9]
        assert rows[0]["generation"] == recording.generation
        assert rows[0]["detections"] == [{"sum": int(ref.data[0].sum())}]
        check_pixels(rows[0], ref)
        rows[0]["detections"][0]["sum"] = -1
        assert rows[2]["detections"][0]["sum"] != -1
        assert detector.frames == 2
    with Investigator(corpus, **SCOPE, cache=cache, detector=detector) as repeat:
        again = repeat.inspect(START, END, frames, detect=True, images=True)["visible"]
        assert again[0] == rows[2]
        assert repeat.stats["opened"] == 0 and repeat.stats["reused"] == 2
    with Investigator(corpus, **SCOPE, cache=cache, detector=Detector("v2")) as changed:
        fresh = changed.inspect(START, END, frames, detect=True, images=True)["visible"]
        assert fresh[0]["model"] != rows[2]["model"]
        assert changed.stats["inferred"] == 2 and changed.stats["reused"] == 0


def test_original_pixels_survive_detector_mutation_and_scope_precedes_model(
    corpus, recording
):
    class MutatingDetector(Detector):
        def __call__(self, images):
            predictions = super().__call__(images)
            images.zero_()
            return predictions

    detector = MutatingDetector("mutation")
    with Investigator(corpus, **SCOPE, detector=detector) as agent:
        frames = {"visible": [5]}
        with pytest.raises(ValueError, match="interval"):
            agent.inspect(START, START + 500_000, frames, detect=True)
        assert detector.frames == 0
        row = agent.inspect(START, END, frames, detect=True, images=True)["visible"][0]
        check_pixels(
            row, VideoDecoder(recording.uri, num_ffmpeg_threads=2).get_frames_at([5])
        )
        assert detector.frames == 1


def test_local_mutation_invalidates_reader_and_cached_receipts(
    corpus, recording, cache
):
    with Investigator(corpus, **SCOPE, cache=cache) as agent:
        agent.inspect(START, END, {"visible": [1]})
        with open(recording.uri, "ab") as f:
            f.write(b"changed")
        with pytest.raises(RuntimeError, match="changed"):
            agent.inspect(START, END, {"visible": [1]})
        with pytest.raises(ValueError, match="generation"):
            agent.inspect(START, END, {"visible": [1]})
        assert agent.stats["reused"] == 0


def test_mcp_discovery_search_evidence_and_sanitized_errors(
    corpus, recording, tmp_path
):
    memory = pytest.importorskip("mcp.shared.memory")
    tracks = TrackIndex(tmp_path / "tracks", model="color-1")
    for source, camera in [
        ("visible", "dock"),
        ("hidden", "office"),
        ("other", "dock"),
    ]:
        tracks.publish(
            source,
            camera,
            [Observation(2, START + 200_000, "box", (0, 0, 12, 12), (1, 0))],
        )

    async def exercise(agent):
        async with memory.create_connected_server_and_client_session(
            create_server(agent)
        ) as client:
            tools = await client.list_tools()
            assert {t.name for t in tools.tools} == {
                "recordings",
                "evidence",
                "search_tracks",
                "views_at",
                "related_views",
            }
            interval = {"start_us": START, "end_us": END}
            segments = await client.call_tool("recordings", interval)
            assert not segments.isError
            assert "uri" not in segments.structuredContent["segments"][0]
            assert len(segments.structuredContent["segments"]) == 1
            found = await client.call_tool(
                "search_tracks",
                {**interval, "embedding": [1, 0], "label": "box"},
            )
            assert not found.isError
            (hit,) = found.structuredContent["candidates"]
            assert hit["source_id"] == "visible"
            result = await client.call_tool(
                "evidence",
                {
                    **interval,
                    "frames": {hit["source_id"]: [hit["frame"]]},
                    "images": True,
                    "detect": True,
                },
            )
            body, _ = read_reply(result)
            row = body["rows"]["visible"][0]
            check_pixels(
                row,
                VideoDecoder(recording.uri, num_ffmpeg_threads=2).get_frames_at([2]),
            )
            assert row["detections"][0]["sum"] > 0
            bad = await client.call_tool(
                "evidence", {**interval, "frames": {"hidden": [0]}}
            )
            assert bad.isError and "Evidence unavailable" in bad.content[0].text
            assert recording.uri not in bad.content[0].text
            Path(recording.uri).unlink()
            missing = await client.call_tool(
                "evidence", {**interval, "frames": {"visible": [2]}}
            )
            assert missing.isError and "Evidence unavailable" in missing.content[0].text
            assert "private-source" not in missing.content[0].text

    with Investigator(corpus, **SCOPE, tracks=tracks, detector=Detector("v1")) as agent:
        asyncio.run(exercise(agent))


def test_verified_private_media_over_mock_gcs(recording, tmp_path, monkeypatch):
    pytest.importorskip("google.auth")
    from framequery import remote
    from test_private_gcs import URI, Token, Transport

    transport = Transport()
    with open(recording.uri, "rb") as f:
        transport.data = f.read()
    monkeypatch.setattr(remote, "build_opener", lambda handler: transport)
    catalog = Corpus(tmp_path / "private")
    catalog.publish([replace(recording, generation="7", uri=URI)])
    with Investigator(catalog, **SCOPE, credentials=Token()) as agent:
        row = agent.inspect(START, END, {"visible": [3]}, images=True)["visible"][0]
        assert row["generation"] == "7" and transport.requests
        check_pixels(
            row, VideoDecoder(recording.uri, num_ffmpeg_threads=2).get_frames_at([3])
        )


def test_time_routes_across_segments_and_gaps(corpus, recording, cache):
    later = replace(
        recording, source_id="later", start_us=END, end_us=END + (END - START)
    )
    corpus.publish([later])
    with Investigator(
        corpus, site="warehouse", cameras=["dock", "missing"], cache=cache
    ) as agent:
        times = [END, START + 230_000, END, START - 1, END - 1]
        views = agent.at_times(times)
        assert all(r["missing"] == [] for r in views)
        assert views[0] == views[2] and views[3]["dock"] == []
        assert views[0]["dock"][0]["source_id"] == "later"
        assert views[4]["dock"][0]["source_id"] == "visible"
        anchor = views[1]["dock"][0]
        assert anchor["frame"] is None and anchor["time_us"] == START + 200_000
        assert anchor["requested_us"] == times[1]
        exact = agent.inspect(START, END, {"visible": [2]})["visible"][0]
        assert anchor["rgb_sha256"] == exact["rgb_sha256"]
        assert agent.stats["decoded"] == 4
        assert agent.at_times(times) == views and agent.stats["decoded"] == 4
        with pytest.raises(ValueError):
            agent.at_times([START], cameras=["office"])
        corpus.publish([replace(recording, source_id="alternate")])
        assert len(agent.at_times([START])[0]["dock"]) == 2


def test_ambiguous_cross_camera_scoping(corpus, tmp_path, recording):
    other = replace(recording, source_id="second", camera="side")
    corpus.publish([other])
    tracks = TrackIndex(tmp_path / "db", model="v1")
    for key, cam in [("visible", "dock"), ("hidden", "office"), ("second", "side")]:
        tracks.publish(
            key, cam, [Observation(1, START + 100000, "box", (0, 0, 20, 20), (1, 0))]
        )
    with Investigator(
        corpus, site="warehouse", cameras=["dock", "side"], tracks=tracks
    ) as agent:
        anchor = next(
            row
            for row in agent.search_tracks(START, END, [1, 0])
            if row["camera"] == "dock"
        )
        links = agent.related_views(
            START, END, anchor["track_id"], max_gap_us=1, min_score=0.95
        )
        assert [r["source_id"] for r in links] == ["second"]
        assert agent.search_tracks(END + 1, END + 10, [1, 0]) == []
        assert (
            agent.related_views(
                START, START + 1, anchor["track_id"], max_gap_us=500000, min_score=0
            )
            == []
        )


def test_promoted_nearest_requires_full_recording_and_scope(
    corpus, recording, cache, tmp_path
):
    from framequery import HotIndexPool
    from mcp.shared.memory import create_connected_server_and_client_session

    async def check_tool(engine, expected):
        async with create_connected_server_and_client_session(
            create_server(engine)
        ) as client:
            result = await client.call_tool(
                "nearest_frames",
                {
                    "start_us": START,
                    "end_us": END,
                    "source_id": "visible",
                    "query": 5,
                    "k": 3,
                    "radius": 1,
                },
            )
            assert not result.isError
            assert result.structuredContent["matches"] == expected

    pool = HotIndexPool(tmp_path / "hot", promote_after=2)
    with Investigator(corpus, cache=cache, hot_indexes=pool, **SCOPE) as engine:
        engine.inspect(START, END, {"visible": [5, 5]})
        with pytest.raises(ValueError, match="no available index"):
            engine.nearest(START, END, "visible", 5)
        engine.inspect(START, END, {"visible": [5]})
        assert engine.stats["decoded"] == 1
        with pytest.raises(ValueError, match="complete permitted"):
            engine.nearest(START, END, "hidden", 5)
        with pytest.raises(ValueError, match="complete permitted"):
            engine.nearest(START + 1, END, "visible", 5)
        with pytest.raises(ValueError, match="limit"):
            engine.nearest(START, END, "visible", 5, k=513)
        rgb = VideoDecoder(recording.uri)[:].int()
        distances = (rgb - rgb[5]).abs().sum((1, 2, 3)).tolist()
        top = sorted((d, i) for i, d in enumerate(distances) if abs(5 - i) > 1)[:3]
        expected = [
            {
                "source_id": "visible",
                "generation": recording.generation,
                "frame": i,
                "sad": d,
            }
            for d, i in top
        ]
        assert engine.nearest(START, END, "visible", 5, k=3, radius=1) == expected
        asyncio.run(check_tool(engine, expected))


def test_telemetry_join_before_decode(tmp_path, corpus, recording):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from mcp.shared.memory import create_connected_server_and_client_session

    log = tmp_path / "events.parquet"
    pq.write_table(
        pa.table(
            {
                "source_id": [
                    "visible",
                    "visible",
                    "hidden",
                    "other",
                    "visible",
                    "visible",
                    "visible",
                ],
                "generation": [recording.generation] * 6 + ["stale"],
                "time_us": [
                    START + 200_000,
                    START,
                    START,
                    START,
                    END,
                    START + 100_000,
                    START,
                ],
                "kind": ["door"] * 5 + ["alarm", "door"],
            }
        ),
        log,
    )

    async def exercise(engine):
        async with create_connected_server_and_client_session(
            create_server(engine)
        ) as client:
            result = await client.call_tool(
                "events", {"start_us": START, "end_us": END + 1, "kind": "door"}
            )
            assert not result.isError
            hits = result.structuredContent["events"]
            assert [r["time_us"] for r in hits] == [START, START + 200_000]
            assert all(
                r["source_id"] == "visible" and r["generation"] == recording.generation
                for r in hits
            )
            assert engine.stats["opened"] == 0
            views = await client.call_tool(
                "views_at", {"times_us": [r["time_us"] for r in hits]}
            )
            assert [
                v["dock"][0]["time_us"] for v in views.structuredContent["views"]
            ] == [START, START + 200_000]

    with Investigator(corpus, **SCOPE, event_log=log) as engine:
        assert engine.events(START, START + 1, "alarm") == []
        assert engine.events(START, END, "door' OR 1=1") == []
        assert engine.events(END, END + 1, "door") == []
        asyncio.run(exercise(engine))
    with (
        Investigator(corpus, **SCOPE, event_log=log, max_frames=1) as engine,
        pytest.raises(ValueError, match="Narrow"),
    ):
        engine.events(START, END, "door")


def png(row):
    return Image.open(io.BytesIO(base64.b64decode(row["png_base64"], validate=True)))


def test_crop_and_resize_keep_source_receipt(corpus, recording, cache):
    reference = VideoDecoder(recording.uri, num_ffmpeg_threads=2).get_frames_at([3])
    frames = {"visible": [3]}
    with Investigator(corpus, **SCOPE, cache=cache) as agent:
        full = agent.inspect(START, END, frames, images=True)["visible"][0]
        check_pixels(full, reference)
        crop = agent.inspect(START, END, frames, images=True, crop=(10, 4, 42, 20))
        crop = crop["visible"][0]
        expected = reference.data[0][:, 4:20, 10:42].permute(1, 2, 0).contiguous()
        assert png(crop).size == (32, 16)
        assert png(crop).tobytes() == expected.numpy().tobytes()
        assert crop["image"] == {"width": 32, "height": 16, "crop": [10, 4, 42, 20]}
        # The receipt always describes the complete source frame.
        assert crop["rgb_sha256"] == full["rgb_sha256"]
        assert (crop["width"], crop["height"]) == (96, 64)

        small = agent.at_times([START + 300_000], images=True, max_side=48)
        small = small[0]["dock"][0]
        assert png(small).size == (48, 32)
        assert small["image"] == {"width": 48, "height": 32, "crop": [0, 0, 96, 64]}
        average = reference.data[0].float().mean((1, 2))
        shown = torch.from_numpy(np.array(png(small))).float().mean((0, 1))
        assert (average - shown).abs().max() < 2
        # Never enlarge, and never serve one view from another view's cache entry.
        large = agent.inspect(START, END, frames, images=True, max_side=4000)
        assert png(large["visible"][0]).size == (96, 64)
        for args, size in [({}, (96, 64)), ({"crop": (10, 4, 42, 20)}, (32, 16))]:
            row = agent.inspect(START, END, frames, images=True, **args)["visible"][0]
            assert png(row).size == size
        for args in (
            {"crop": (0, 0, 97, 64)},
            {"crop": (5, 5, 5, 9)},
            {"crop": (0, 0, 8)},
            {"crop": (0.0, 0, 8, 8)},
            {"max_side": 0},
            {"max_side": True},
        ):
            with pytest.raises(RequestError):
                agent.inspect(START, END, frames, images=True, **args)
        with pytest.raises(RequestError, match="images"):
            agent.inspect(START, END, frames, max_side=40)


def test_mcp_images_are_image_blocks_and_duplicates_share_one(corpus, recording):
    from mcp.shared.memory import create_connected_server_and_client_session

    async def exercise(agent):
        async with create_connected_server_and_client_session(
            create_server(agent)
        ) as client:
            args = {"start_us": START, "end_us": END, "images": True}
            result = await client.call_tool(
                "evidence", {**args, "frames": {"visible": [9, 1, 9]}}
            )
            body, images = read_reply(result)
            rows = body["rows"]["visible"]
            assert [r["frame"] for r in rows] == [9, 1, 9]
            assert [r["image"]["index"] for r in rows] == [1, 2, 1]
            assert len(images) == 2
            decoder = VideoDecoder(recording.uri, num_ffmpeg_threads=2)
            check_pixels(rows[1], decoder.get_frames_at([1]))
            result = await client.call_tool(
                "evidence",
                {**args, "frames": {"visible": [1]}, "crop": [0, 0, 32, 32]},
            )
            body, _ = read_reply(result)
            assert png(body["rows"]["visible"][0]).size == (32, 32)
            # Metadata replies still carry structured rows for programs.
            plain = await client.call_tool(
                "evidence", {**args, "images": False, "frames": {"visible": [1]}}
            )
            assert plain.structuredContent == json.loads(plain.content[0].text)
            assert len(plain.content) == 1

    with Investigator(corpus, **SCOPE) as agent:
        asyncio.run(exercise(agent))


def test_mcp_errors_tell_the_agent_what_to_change(corpus, recording):
    from mcp.shared.memory import create_connected_server_and_client_session

    span = {"start_us": START, "end_us": END}

    async def exercise(agent):
        async with create_connected_server_and_client_session(
            create_server(agent)
        ) as client:

            async def error(tool, **args):
                result = await client.call_tool(tool, args)
                assert result.isError
                text = result.content[0].text
                assert "Evidence unavailable" in text
                assert "private-source" not in text and recording.uri not in text
                return text

            text = await error("recordings", start_us=END, end_us=START)
            assert "half-open interval" in text
            text = await error("evidence", **span, frames={"visible": [0] * 11})
            assert "11" in text and "10" in text
            text = await error(
                "evidence", **span, frames={"visible": list(range(9))}, images=True
            )
            assert "at most 8" in text
            text = await error("evidence", **span, frames={"visible": [12]})
            assert "12 frames" in text and "0 to 11" in text
            text = await error("evidence", **span, frames={"visible": [0]}, detect=True)
            assert "detector" in text
            text = await error(
                "evidence",
                **span,
                frames={"visible": [0]},
                images=True,
                crop=[0, 0, 200, 64],
            )
            assert "96x64" in text
            # A forbidden recording reads exactly like a nonexistent one.
            hidden = await error("evidence", **span, frames={"hidden": [0]})
            absent = await error("evidence", **span, frames={"absent": [0]})
            assert hidden.replace("hidden", "absent") == absent
            assert "recordings" in absent
            # Picture options without pictures are a mistake, not a no-op.
            for option in ({"crop": [0, 0, 8, 8]}, {"max_side": -4}):
                frames = {"visible": [0]}
                text = await error("evidence", **span, frames=frames, **option)
                assert "images" in text
            # A camera outside the allowlist is refused without naming others.
            text = await error("views_at", times_us=[START], cameras=["office"])
            assert "dock" in text

    with Investigator(corpus, **SCOPE, max_frames=10) as agent:
        asyncio.run(exercise(agent))


def test_track_errors_do_not_reveal_hidden_recordings(corpus, tmp_path):
    from mcp.shared.memory import create_connected_server_and_client_session

    tracks = TrackIndex(tmp_path / "db", model="v1")
    row = Observation(1, START + 100_000, "box", (0, 0, 20, 20), (1, 0, 0))
    tracks.publish("hidden", "office", [row])

    async def exercise(agent):
        async with create_connected_server_and_client_session(
            create_server(agent)
        ) as client:
            span = {"start_us": START, "end_us": END}
            search = {**span, "embedding": [1, 0]}
            result = await client.call_tool("search_tracks", search)
            assert not result.isError
            assert result.structuredContent["candidates"] == []
            tracks.publish("visible", "dock", [row])
            result = await client.call_tool("search_tracks", search)
            assert result.isError and "dimensions" in result.content[0].text
            result = await client.call_tool(
                "related_views",
                {**span, "track_id": "x", "max_gap_us": -1, "min_score": 0.5},
            )
            assert result.isError and "nonnegative" in result.content[0].text
            result = await client.call_tool(
                "search_tracks", {**search, "embedding": [1, 0, 0], "start_us": -5}
            )
            assert result.isError and "nonnegative" in result.content[0].text

    with Investigator(corpus, **SCOPE, tracks=tracks) as agent:
        asyncio.run(exercise(agent))


def test_pictures_across_cameras_and_recordings(corpus, recording):
    from mcp.shared.memory import create_connected_server_and_client_session

    corpus.publish(
        [
            replace(recording, source_id="second", camera="side"),
            replace(recording, source_id="later", start_us=END, end_us=2 * END - START),
        ]
    )
    times = [START + 300_000, END + 300_000]
    reference = VideoDecoder(recording.uri, num_ffmpeg_threads=2).get_frames_at([3])
    expected = reference.data[0].permute(1, 2, 0).contiguous().numpy().tobytes()

    async def exercise(agent):
        async with create_connected_server_and_client_session(
            create_server(agent)
        ) as client:
            result = await client.call_tool(
                "views_at", {"times_us": times[:1], "images": True}
            )
            assert not result.isError, result.content[0].text
            (views,) = json.loads(result.content[0].text)["views"]
            assert views["dock"][0]["image"]["width"] == 96
            assert views["side"][0]["image"]["width"] == 96

    with Investigator(corpus, site="warehouse", cameras=["dock", "side"]) as agent:
        native = agent.at_times(times, images=True)
        small = agent.at_times(times, images=True, crop=(0, 0, 64, 64), max_side=32)
        for views, size in ((native, (96, 64)), (small, (32, 32))):
            rows = [views[0]["dock"][0], views[0]["side"][0], views[1]["dock"][0]]
            assert [r["source_id"] for r in rows] == ["visible", "second", "later"]
            assert all(png(r).size == size for r in rows)
        assert png(native[0]["side"][0]).tobytes() == expected
        asyncio.run(exercise(agent))


def test_time_past_the_video_keeps_the_decoder(tmp_path, recording):
    catalog = Corpus(tmp_path / "long")
    catalog.publish([replace(recording, end_us=END + 5_000_000)])
    with Investigator(catalog, **SCOPE) as agent:
        agent.at_times([START])
        for late in (END, END + 1_000_000):
            with pytest.raises(RequestError, match="No presentation interval"):
                agent.at_times([late])
        agent.at_times([START + 100_000])
        assert agent.stats["opened"] == 1
