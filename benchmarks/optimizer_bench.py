"""Three related lookups per recording. The timed paths never see reference answers."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import torch
import torchcodec
from fetch_optimizer import load
from framequery import Optimizer, Signal, SSDLite, sequences
from torchcodec.decoders import VideoDecoder

BATCH = 4
CACHE = 128 << 20
ASK = ((0.5, 4, 4), (0.75, 8, 4), (0.30, 4, 2))


def digest(x):
    return hashlib.sha256(x).hexdigest()


class Cached:
    """Independent hand-written CPU control. One decoder, sorted misses, shared raw scores."""

    def __init__(self, path, n):
        self.video = VideoDecoder(
            path, dimension_order="NHWC", seek_mode="exact", num_ffmpeg_threads=2
        )
        if len(self.video) != n:
            raise ValueError("Changed frame count")
        self.rgb = {}
        self.scores = {}
        self.receipts = {}
        self.used = 0

    def get(self, ids):
        missing = sorted(set(ids) - self.rgb.keys())
        for start in range(0, len(missing), BATCH):
            selected = missing[start : start + BATCH]
            if selected[-1] - selected[0] + 1 == len(selected):
                fb = self.video.get_frames_in_range(selected[0], selected[-1] + 1)
            else:
                fb = self.video.get_frames_at(selected)
            self.used += fb.data.nbytes + 16 * len(selected)
            if self.used > CACHE:
                raise ValueError("Exceeded the common cache limit")
            self.rgb.update(
                zip(
                    selected,
                    zip(
                        fb.data,
                        fb.pts_seconds.tolist(),
                        fb.duration_seconds.tolist(),
                        strict=True,
                    ),
                    strict=True,
                )
            )
            yield selected, fb.data.permute(0, 3, 1, 2)

    def first(self, windows, threshold, score, stream):
        # A full sorted pass saves seeks. The other control probes one row
        # per unresolved window and quits at the first positive.
        def fill(ids):
            for batch, images in self.get(ids):
                self.scores.update(zip(batch, score(images), strict=True))

        if stream:
            fill([i for w in windows for i in w])
        else:
            while True:
                need = set()
                for window in windows:
                    for i in window:
                        if i not in self.scores:
                            need.add(i)
                            break
                        if self.scores[i] >= threshold:
                            break
                if not need:
                    break
                fill(need)
        return [
            next((i for i in w if self.scores[i] >= threshold), None) for w in windows
        ]


class Evidence:
    """Deliver one exact RGB digest and both time fields per distinct requested ID."""

    def __init__(self, backend):
        self.backend = backend
        self.records = {}

    def add(self, ids):
        todo = sorted(set(ids) - self.records.keys())
        for start in range(0, len(todo), BATCH):
            chunk = todo[start : start + BATCH]
            if isinstance(self.backend, Cached):
                for _ in self.backend.get(chunk):
                    pass
                rows = [self.backend.rgb[i] for i in chunk]
            else:
                fb = self.backend.reader.get_frames_at(chunk)
                rows = zip(
                    fb.data,
                    fb.pts_seconds.tolist(),
                    fb.duration_seconds.tolist(),
                    strict=True,
                )
            for i, (frame, pts, dt) in zip(chunk, rows, strict=True):
                self.records[i] = [digest(frame.contiguous().numpy()), pts, dt]


def warehouse(backend, signal, n, stream, pilot):
    grid = [(2 * i + 1) * n // 32 for i in range(16)]
    evaluated = 0
    result = []
    evidence = Evidence(backend)
    for threshold, width, stride in ASK:
        windows = [grid[i : i + width] for i in range(0, len(grid) - width + 1, stride)]
        if isinstance(backend, Cached):
            ids = backend.first(windows, threshold, signal.evaluate, stream)
            evaluated = len(backend.scores)
        else:
            answer = backend.find(
                windows,
                signal.at_least(threshold),
                mode="first",
                schedule="wave" if pilot else "auto",
            )
            if not answer.complete:
                raise ValueError("Incomplete result")
            evaluated += answer.pixel_frames
            ids = [x[0] if x else None for x in answer.matches]
        evidence.add(i for i in ids if i is not None)
        result.append(ids)
    return result, evidence.records, evaluated


def robot(backend, row, pilot):
    table = pq.read_table(
        row["telemetry"], columns=["frame_index", "timestamp", "observation.state"]
    )
    axis = np.arange(row["frames"])
    if not (
        np.array_equal(table["frame_index"], axis)
        and np.allclose(np.asarray(table["timestamp"]), axis / 50, atol=4e-6, rtol=0)
    ):
        raise ValueError("Unaligned telemetry")
    state = np.asarray(table["observation.state"].to_pylist())[:, [6, 13]]
    if not np.isfinite(state).all():
        raise ValueError("Missing motor state")
    # Ask for every crossing, then both arms' open-to-close cycles within 2 seconds.
    changes = np.diff(
        (state > 0.5).astype(np.int8), axis=0, prepend=(state[:1] > 0.5).astype(np.int8)
    )
    result = {}
    evidence = Evidence(backend)
    for j, arm in enumerate(("left", "right")):
        column = changes[:, j]
        if isinstance(backend, Cached):
            positive = np.flatnonzero(column > 0).tolist()
            negative = np.flatnonzero(column < 0).tolist()
        else:
            signal = (
                Signal(arm, lambda ids, a=column: a.take(ids), pixels=False)
                if pilot
                else Signal.series(arm, column)
            )

            def lookup(test):
                answer = backend.find([range(len(axis))], test, mode="all")
                if not answer.complete:
                    raise ValueError("Incomplete result")
                return list(answer.matches[0])

            positive = lookup(signal.at_least(1))
            negative = lookup(signal.below(0))
        result[arm + "_open"], result[arm + "_close"] = positive, negative
        if isinstance(backend, Cached):
            ends = np.array(negative, dtype=int)
            positions = np.searchsorted(ends, positive, side="right")
            pairs = [
                [i, negative[p]]
                for i, p in zip(positive, positions, strict=True)
                if p < len(ends) and negative[p] - i <= 100
            ]
        else:
            pairs = sequences([positive, negative], 100)
        result[arm + "_cycles"] = pairs
    evidence.add(
        k
        for name, events in result.items()
        if not name.endswith("_cycles")
        for i in events
        for k in (i - 1, i)
    )
    return result, evidence.records, 0


def near_white():
    # Pixel-only investigation. Score the densest 8x8 tile in the image.
    count = Signal.patch(
        "near-white count", lambda rgb: rgb.amin(1) >= 250, size=(8, 8), stride=8
    )
    return Signal(
        "near-white fraction", lambda images: (count.evaluate(images) / 64).tolist()
    )


def timed(row, method, model, pilot):
    start = perf_counter()
    for name in ("video", "telemetry"):
        if (
            name in row
            and digest(row[name].read_bytes())
            != row["sha256" if name == "video" else "telemetry_sha256"]
        ):
            raise ValueError("Source changed")
    path, n = row["video"], row["frames"]
    if method == "framequery":
        backend = Optimizer(path, batch_size=BATCH, cache_bytes=CACHE)
        if len(backend.reader) != n:
            raise ValueError("Changed frame count")
    else:
        backend = Cached(path, n)

    def center(images):
        w = images.shape[-1]
        return [
            max(
                (
                    d["confidence"]
                    for d in boxes
                    if d["label"] == "person"
                    and 2 * w / 3 <= d["bbox"][0] + d["bbox"][2] < 4 * w / 3
                ),
                default=0.0,
            )
            for boxes in model(images)
        ]

    ready = perf_counter()
    if row["domain"] == "warehouse":
        result, receipts, evaluated = warehouse(
            backend,
            near_white() if model is None else Signal("person in center third", center),
            n,
            method == "stream",
            pilot,
        )
    else:
        result, receipts, evaluated = robot(backend, row, pilot)
    wire = json.dumps(
        [result, receipts], separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode()
    end = perf_counter()
    decoded = (
        len(backend.rgb)
        if isinstance(backend, Cached)
        else backend.reader.stats["decoded_frames"]
    )
    return {
        "source": row["id"],
        "method": method,
        "open_s": ready - start,
        "seconds": end - start,
        "decoded": decoded,
        "inferred": evaluated if model else 0,
        "answer": result,
        "evidence": len(receipts),
        "sha256": digest(wire),
    }


def run(root, trials, domain, pilot, confirm=False):
    source = "warehouse" if domain == "patch" else domain
    rows = [r for r in load(root, confirm=confirm) if r["domain"] == source]
    methods = (
        ["stream", "framequery"]
        if domain == "robot"
        else ["stream", "wave", "framequery"]
    )
    for trial in range(trials):
        # Cold decoders and score caches. A model is loaded once per corpus sweep.
        for method in methods if trial % 2 == 0 else methods[::-1]:
            started = perf_counter()
            model = SSDLite(threshold=0.05) if domain == "warehouse" else None
            setup = perf_counter() - started
            print(
                json.dumps(
                    {
                        "trial": trial,
                        "domain": domain,
                        "method": method,
                        "setup_s": setup,
                        "weights": model.weights if model else None,
                        "torch": str(torch.__version__),
                        "torchcodec": torchcodec.__version__,
                        "cpus": sorted(os.sched_getaffinity(0)),
                    }
                ),
                flush=True,
            )
            for row in rows:
                print(
                    json.dumps(dict(trial=trial, **timed(row, method, model, pilot))),
                    flush=True,
                )
            del model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("domain", choices=["warehouse", "robot", "patch"])
    p.add_argument("--trials", type=int, default=2)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Exclude import and dispatch initialization on both sides. Each timed
    # sweep still constructs and hashes fresh model weights when applicable.
    if not args.pilot:
        import subprocess
        from tempfile import TemporaryDirectory

        from torchcodec.decoders import VideoDecoder as WarmDecoder

        with TemporaryDirectory() as tmp:
            image = Path(tmp) / "warm.mkv"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-threads",
                    "1",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=gray:s=256x240",
                    "-vframes",
                    "4",
                    "-c:v",
                    "ffv1",
                    "-threads",
                    "1",
                    str(image),
                ],
                check=True,
            )
            warm = (
                WarmDecoder(image, num_ffmpeg_threads=2)
                .get_frames_at([0, 1, 2, 3])
                .data
            )
        if args.domain == "warehouse":
            SSDLite(threshold=0.05)(warm)
        elif args.domain == "patch":
            near_white().evaluate(warm)
        else:
            import io

            import pyarrow as pa

            f = io.BytesIO()
            pq.write_table(pa.table({"row": [1]}), f)
            pq.read_table(io.BytesIO(f.getvalue()))
        del warm
    from torchcodec._core import get_ffmpeg_library_versions

    get_ffmpeg_library_versions()
    run(args.root, args.trials, args.domain, args.pilot, args.confirm)
