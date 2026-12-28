"""Replay real Mobile ALOHA cabinet gripper events. See footage.json for sources."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import torch
from torchcodec import FrameBatch
from torchcodec.decoders import VideoDecoder
from torchcodec.transforms import CenterCrop


def timed(fn):
    t = perf_counter()
    value = fn()
    return value, perf_counter() - t


def windows(path):
    table = pq.read_table(
        path, columns=["frame_index", "timestamp", "observation.state"]
    )
    np.testing.assert_array_equal(table["frame_index"], np.arange(1500))
    np.testing.assert_allclose(
        table["timestamp"], np.arange(1500) / 50, atol=1e-6, rtol=0
    )
    # Left and right grippers in the pinned ALOHA state schema. Either edge counts.
    state = np.asarray(table["observation.state"].to_pylist())
    both = (state[:, [6, 13]] > 0.5).all(axis=1)
    events = (np.flatnonzero(np.diff(both)) + 1).tolist()
    ids = [frame for i in events for frame in range(i - 4, i + 4)]
    if (
        len(ids) != 64
        or sorted(set(ids)) != ids
        or min(ids) < 0
        or max(ids) >= len(table)
    ):
        raise ValueError("Expected eight disjoint, complete windows in capture order")
    return events, ids


def arrays(batch):
    return tuple(
        t.numpy() for t in (batch.data, batch.pts_seconds, batch.duration_seconds)
    )


def digest(batch):
    rgb, pts, duration = arrays(batch)
    if rgb.shape != (64, 224, 224, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 64 RGB uint8 crops")
    if any(t.shape != (64,) or t.dtype != np.float64 for t in (pts, duration)):
        raise ValueError("Unexpected timing metadata")
    return [hashlib.sha256(t).hexdigest() for t in (rgb, pts, duration)]


def benchmark(root, record, cache, baseline_only=False):
    source = root / record["path"]
    telemetry = root / record["parquet_path"]
    region = tuple(record["region"])
    for path, key in ((source, "sha256"), (telemetry, "parquet_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != record[key]:
            raise ValueError(f"Input digest changed for {path}")
    (events, ids), planning = timed(lambda: windows(telemetry))

    def decoder(transforms=None, threads=2):
        return VideoDecoder(
            source,
            dimension_order="NHWC",
            seek_mode="exact",
            num_ffmpeg_threads=threads,
            transforms=transforms,
        )

    # Initialize lazy transform imports and FFmpeg before any setup clocks.
    decoder([CenterCrop((224, 224))]).get_frame_at(0)
    direct, setup = timed(decoder)
    native, native_setup = timed(lambda: decoder([CenterCrop((224, 224))]))

    single, setup1 = timed(lambda: decoder(threads=1))
    native1, native_setup1 = timed(lambda: decoder([CenterCrop((224, 224))], threads=1))

    def project(reader=direct):
        batch = reader.get_frames_at(ids)
        x, y, r, b = region
        return FrameBatch(
            batch.data[:, y:b, x:r].contiguous(),
            batch.pts_seconds,
            batch.duration_seconds,
        )

    # Best-case answer cache for just these 64 known frames. Each call owns its bytes.
    resident, populate = timed(lambda: arrays(project()))
    expected = digest(FrameBatch(*(torch.from_numpy(t) for t in resident)))
    np.testing.assert_allclose(resident[1], np.array(ids) / 50, atol=1e-12, rtol=0)
    readers = {
        "torchcodec": project,
        "torchcodec1": lambda: project(single),
        "torchcodec_crop1": lambda: native1.get_frames_at(ids),
        "torchcodec_crop": lambda: native.get_frames_at(ids),
        "numpy": lambda: FrameBatch(*(torch.from_numpy(t.copy()) for t in resident)),
    }
    costs = {
        "torchcodec": setup,
        "torchcodec1": setup1,
        "torchcodec_crop1": native_setup1,
        "torchcodec_crop": native_setup,
        "numpy": setup + populate,
    }
    if not baseline_only:
        from framequery import ClipStore

        store, costs["store"] = timed(
            lambda: ClipStore.open(source, cache, region=region, build=True, threads=2)
        )
        readers["store"] = lambda: store.get_frames_at(ids)

    # Warm and verify every route once, then rotate order. Exclude checks from timing.
    first = {}
    modes = list(readers)
    for trial in range(13):
        offset = trial % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            result, elapsed = timed(readers[mode])
            checks = digest(result)
            del result
            if checks != expected:
                raise ValueError(
                    f"{source.name}: {mode} changed pixels or timing metadata"
                )
            if not trial:
                # The first direct request already populated the compact NumPy answer.
                first[mode] = costs[mode] + (
                    populate if mode == "torchcodec" else elapsed
                )
            else:
                yield {
                    "source": record["path"],
                    "events": events,
                    "ids": ids,
                    "unique": len(set(ids)),
                    "mode": mode,
                    "trial": trial,
                    "wall_s": elapsed,
                    "setup_s": costs[mode],
                    "plan_s": planning,
                    "first_s": first[mode],
                    "rgb_sha256": checks[0],
                    "pts_sha256": checks[1],
                    "duration_sha256": checks[2],
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--cache", type=Path, help="Parent for a fresh, temporary cache"
    )
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    files = json.loads(Path(__file__).with_name("footage.json").read_text())
    robots = [f for f in files if "parquet_path" in f]
    if len(robots) != 2:
        raise ValueError("Expected two pinned ALOHA episodes")
    for record in robots:
        with tempfile.TemporaryDirectory(dir=args.cache) as tmp:
            for row in benchmark(args.root, record, Path(tmp), args.baseline_only):
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
