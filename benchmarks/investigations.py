"""Deterministic MCP investigations with a hand-cached TorchCodec control."""

import argparse
import asyncio
import base64
import hashlib
import json
import tempfile
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
import torch
from framequery import (
    Corpus,
    EvidenceCache,
    FasterRCNN,
    Investigator,
    Segment,
    SSDLite,
    pipeline_fingerprint,
)
from framequery.agent import create_server
from gripper import windows
from mcp.shared.memory import create_connected_server_and_client_session
from multicam import inputs
from torchcodec.decoders import VideoDecoder
from torchvision.io import encode_png

LABELS = json.loads(Path(__file__).with_name("receiving_labels.json").read_text())
GRID = [
    LABELS["first_frame"] + i * LABELS["stride"] for i in range(LABELS["sample_count"])
]
BATCH = 8
INTERVAL = {"start_us": 0, "end_us": 250_000_000}


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def media(root, case):
    if case == "receiving":
        path = root / LABELS["source"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != LABELS["sha256"]:
            raise ValueError("Receipt mismatch")
        return [
            Segment(
                "receiving", str(path), LABELS["sha256"], case, "dock", 0, 247_780_867
            )
        ], {}
    videos, telemetry = inputs(root, False)
    segments = []
    for (ep, cam), path in videos.items():
        start = int(ep[-1]) * 30_000_000
        segments.append(
            Segment(
                ep + "-" + cam,
                str(path),
                hashlib.sha256(path.read_bytes()).hexdigest(),
                case,
                cam,
                start,
                start + 30_000_000,
            )
        )
    return segments, telemetry


class HandCache:
    """Persistent decoders, exact sorted unique reads, cached results and image reuse."""

    tracks = None

    def __init__(self, segments, model):
        self.sources = {s.source_id: s for s in segments}
        self.model = model
        self.identity = (
            pipeline_fingerprint(**model.identity(batch_size=BATCH)) if model else None
        )
        self.decoders = {}
        self.data = {}
        self.png = {}
        self.stats = {"decoded": 0, "inferred": 0, "opened": 0, "reused": 0}

    def segments(self, start_us, end_us):
        return [
            {
                "source_id": s.source_id,
                "generation": s.generation,
                "camera": s.camera,
                "start_us": s.start_us,
                "end_us": s.end_us,
            }
            for s in sorted(
                self.sources.values(), key=lambda x: (x.start_us, x.camera, x.source_id)
            )
            if s.start_us < end_us and s.end_us > start_us
        ]

    def inspect(self, start_us, end_us, frames, *, detect, images):
        results = {}
        for name, ids in frames.items():
            s = self.sources[name]
            if name not in self.decoders:
                self.decoders[name] = VideoDecoder(
                    s.uri,
                    dimension_order="NCHW",
                    seek_mode="exact",
                    num_ffmpeg_threads=2,
                )
                self.stats["opened"] += 1
            d = self.decoders[name]
            missing = sorted({i for i in ids if (name, i) not in self.data})
            self.stats["reused"] += len(set(ids)) - len(missing)
            for start in range(0, len(missing), BATCH):
                group = missing[start : start + BATCH]
                fb = (
                    d.get_frames_in_range(group[0], group[-1] + 1)
                    if group[-1] - group[0] + 1 == len(group)
                    else d.get_frames_at(group)
                )
                self.stats["decoded"] += len(group)
                for i, frame, t, dur in zip(
                    group,
                    fb.data,
                    fb.pts_seconds.tolist(),
                    fb.duration_seconds.tolist(),
                    strict=True,
                ):
                    rgb = frame.permute(1, 2, 0).contiguous().numpy()
                    row = {
                        "frame": i,
                        "source_id": name,
                        "camera": s.camera,
                        "generation": s.generation,
                        "site": s.site,
                        "pts": t,
                        "duration": dur,
                        "height": rgb.shape[0],
                        "width": rgb.shape[1],
                        "time_us": s.start_us
                        + round((t - d.metadata.begin_stream_seconds) * 1e6),
                        "rgb_sha256": hashlib.sha256(rgb).hexdigest(),
                    }
                    self.data[name, i] = (frame, row)
                if detect:
                    for i, p in zip(group, self.model(fb.data), strict=True):
                        self.data[name, i][1].update(model=self.identity, detections=p)
                    self.stats["inferred"] += len(group)
            output = []
            for i in ids:
                frame, receipt = self.data[name, i]
                row = receipt.copy()
                if not start_us <= row["time_us"] < end_us:
                    raise ValueError("Out of scope")
                if not detect:
                    row.pop("model", None)
                    row.pop("detections", None)
                if images:
                    if (name, i) not in self.png:
                        self.png[name, i] = base64.b64encode(
                            encode_png(frame.contiguous(), compression_level=1).numpy()
                        ).decode()
                    row["png_base64"] = self.png[name, i]
                output.append(row)
            results[name] = output
        return results


def transitions(telemetry):
    # Independent scalar state machine over both grippers. The oracle uses NumPy diff.
    out = {}
    for ep, path in telemetry.items():
        table = pq.read_table(
            path, columns=["frame_index", "timestamp", "observation.state"]
        )
        edges = []
        previous = None
        for row in table.to_pylist():
            state = row["observation.state"]
            current = state[6] > 0.5 and state[13] > 0.5
            if previous is not None and current != previous:
                edges.append(
                    [row["frame_index"], round(row["timestamp"] * 1e6), current]
                )
            previous = current
        out[ep] = edges
    return out


def tool_body(reply):
    """Decode a tool reply, restoring each picture to its row."""
    if reply.isError:
        raise ValueError(reply.content[0].text)
    if reply.structuredContent is not None:
        return reply.structuredContent
    images = [b.data for b in reply.content if b.type == "image"]

    def restore(value):
        if isinstance(value, list):
            return [restore(v) for v in value]
        if not isinstance(value, dict):
            return value
        row = {k: restore(v) for k, v in value.items() if k != "image"}
        if "image" in value:
            row["png_base64"] = images[value["image"]["index"] - 1]
        return row

    return restore(json.loads(reply.content[0].text))


async def investigate(client, case):
    # The same tool policy runs against both backends. No labels guide the actions.
    async def call(name, **args):
        return tool_body(await client.call_tool(name, args))

    sources = (await call("recordings", **INTERVAL))["segments"]
    if case == "receiving":
        request = {sources[0]["source_id"]: GRID}
    else:
        edges = await call("gripper_transitions")
        request = {
            s["source_id"]: [
                j
                for i, _, _ in edges[s["source_id"].split("-")[0]]
                for j in range(i - 4, i + 4)
            ]
            for s in sources
        }
    rows = (
        await call("evidence", **INTERVAL, frames=request, detect=case == "receiving")
    )["rows"]
    if any([r["frame"] for r in rows[key]] != ids for key, ids in request.items()):
        raise ValueError("Incomplete evidence")
    if case == "receiving":
        candidates = []
        for i, r in enumerate(rows["receiving"]):
            scores = sorted(
                [
                    d["confidence"]
                    for d in r["detections"]
                    if d["label"] == "person" and d["confidence"] >= 0.5
                ],
                reverse=True,
            )
            if len(scores) >= 2:
                candidates.append((scores[1], i))
        found = sorted(i for _, i in candidates)
        # Request the highest-confidence image for inspection, or the first negative for review.
        follow = {"receiving": [GRID[max(candidates)[1] if candidates else 0]]}
    else:
        found = []
        follow = {}
        for ep, events in edges.items():
            names = [
                s["source_id"] for s in sources if s["source_id"].startswith(ep + "-")
            ]
            if len(names) != 3:
                raise ValueError("Incomplete camera set")
            for j, (frame, stamp, _) in enumerate(events):
                for name in names:
                    anchor = rows[name][j * 8 + 4]
                    if abs(round(anchor["pts"] * 1e6) - stamp) > 1:
                        raise ValueError("Camera drift")
                found.append([ep, frame])
            follow.update({name: [events[0][0]] for name in names})
    photos = (
        await call("evidence", **INTERVAL, frames=follow, images=True, max_side=0)
    )["rows"]
    for name, images in photos.items():
        refs = {r["frame"]: r["rgb_sha256"] for r in rows[name]}
        for row in images:
            if not row.get("png_base64") or refs[row["frame"]] != row["rgb_sha256"]:
                raise ValueError("Photo differs from finding")
    return {"sources": sources, "evidence": rows, "images": photos, "findings": found}


async def trial(root, case, mode, repeat, detector=SSDLite, runs=3):
    # Fresh session, including model weights, input verification, publication and MCP initialization.
    with tempfile.TemporaryDirectory() as directory, ExitStack() as cleanup:
        start = perf_counter()
        segments, telemetry = media(root, case)
        model = detector(threshold=0.5) if case == "receiving" else None
        if mode == "hand":
            engine = HandCache(segments, model)
        else:
            corpus = Corpus(directory)
            corpus.publish(segments)
            cache = EvidenceCache(Path(directory) / "cache.sqlite", promote_after=1)
            cleanup.callback(cache.close)
            engine = cleanup.enter_context(
                Investigator(
                    corpus,
                    site=case,
                    cameras=[s.camera for s in segments],
                    detector=model,
                    cache=cache,
                    batch_size=BATCH,
                )
            )
        server = create_server(engine)
        if telemetry:

            @server.tool()
            def gripper_transitions() -> dict[str, list[list]]:
                """Find changes of the joint gripper state in the configured episodes."""
                return transitions(telemetry)

        async with create_connected_server_and_client_session(server) as client:
            await client.list_tools()
            setup = perf_counter() - start
            elapsed = []
            receipts = []
            for _ in range(runs):
                t = perf_counter()
                report = await investigate(client, case)
                elapsed.append(perf_counter() - t)
                receipts.append(digest(report))
            if len(set(receipts)) != 1:
                raise ValueError("Repeated evidence mismatch")
        if case == "receiving":
            truth = LABELS["positive_sample_indices"]
        else:
            truth = [[ep, i] for ep, p in telemetry.items() for i in windows(p)[0]]
        return {
            "case": case,
            "mode": mode,
            "repeat": repeat,
            "setup_s": setup,
            "investigations_s": elapsed,
            "total_s": setup + sum(elapsed),
            "report_sha256": receipts[0],
            "model": model.identity(batch_size=BATCH) if model else None,
            "stats": engine.stats,
            "found": report["findings"],
            "truth": truth,
            "frames": sum(map(len, report["evidence"].values())),
            "images": sum(map(len, report["images"].values())),
        }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--case", choices=["receiving", "robotics"])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--rcnn", action="store_true")
    args = parser.parse_args()
    detector = FasterRCNN if args.rcnn else SSDLite
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Warm lazy model imports and framework dispatch with no data from any trial.
    if args.case != "robotics":
        detector()(torch.zeros((1, 3, 320, 320), dtype=torch.uint8))
    for case in [args.case] if args.case else ["receiving", "robotics"]:
        expected = None
        for i in range(args.trials):
            for mode in (
                ["hand", "framequery"] if i % 2 == 0 else ["framequery", "hand"]
            ):
                row = await trial(args.root.resolve(), case, mode, i, detector)
                if expected is not None and row["report_sha256"] != expected:
                    raise ValueError(f"{case} report mismatch")
                expected = row["report_sha256"]
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
