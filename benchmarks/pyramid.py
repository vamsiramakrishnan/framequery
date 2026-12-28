"""Fixed CPU replay against a resident TorchCodec RGB cache. No query-result caching."""

import argparse
import hashlib
import io
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from clip_reads import MANIFEST, extractor, timed
from framequery import PyramidIndex
from framequery._native import AppearanceIndex

SOURCES = (
    "warehouse/supply.mp4",
    "robotics/episode0.mp4",
    "robotics/episode1.mp4",
    "warehouse/7_te6.mp4",
    "warehouse/3_te1.mp4",
    "warehouse/7_te7.mp4",
    "warehouse/7_te8.mp4",
)
MODES = ("scan", "pivot", "pyramid")


def materialize(path, region):
    left, top, right, bottom = region
    reader, get = extractor(path, region, 2)
    n = len(reader)
    if reader.metadata.num_frames_from_header not in (n, None, 0):
        raise ValueError("Inconsistent frame counts")
    if (left + right, top + bottom) == (reader.metadata.width, reader.metadata.height):
        _, get = extractor(path, region, 2, True)
    buf = io.BytesIO()
    for start in range(0, n, 24):
        ids = list(range(start, min(start + 24, n)))
        batch = get(ids)
        rgb = batch.data.numpy()
        if (
            rgb.shape != (len(ids), bottom - top, right - left, 3)
            or rgb.dtype != np.uint8
        ):
            raise ValueError("Unexpected projected frame")
        buf.write(rgb)
    return buf.getvalue(), n


def benchmark(root, record):
    source = record["path"]
    path = root / source
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(path)
    region = record["region"]
    # Warm lazy imports and dispatch without retaining the decoder or any frames.
    _, init = extractor(path, region, 2, True)
    init([0])
    del init
    (pixels, n), decode = timed(materialize, path, region)
    w, h = region[2] - region[0], region[3] - region[1]
    pyramid, build = timed(PyramidIndex, pixels, w, h)
    pivot, pivot_build = timed(AppearanceIndex, pixels, w * h * 3)
    yield {
        "path": source,
        "n": n,
        "rgb_bytes": len(pixels),
        "sha256": hashlib.sha256(pixels).hexdigest(),
        "cache_s": decode,
        "pyramid_s": build,
        "pivot_s": pivot_build,
        "index_bytes": pyramid.index_bytes,
    }
    for k, radius, count in [(1, 0, n), (5, 12, min(384, n))]:
        queries = random.Random(9734 + k).sample(range(n), count)
        # Equal clock boundaries for every method. Alternate which runs first.
        for start in range(0, count, 24):
            part = queries[start : start + 24]
            offset = start // 24 % 3
            timings = {}
            digests = {}
            checks = {}
            for mode in MODES[offset:] + MODES[:offset]:
                idx = pivot if mode == "pivot" else pyramid
                scan = mode == "scan"
                t = perf_counter()
                answers = [idx.nearest(i, k, radius, scan=scan) for i in part]
                timings[mode] = perf_counter() - t
                hits = [r[0] for r in answers]
                if not all(len(a) == k for a in hits):
                    raise AssertionError("Incomplete answers")
                digests[mode] = hashlib.sha256(json.dumps(hits).encode()).hexdigest()
                checks[mode] = sum(r[1] for r in answers)
            if len(set(digests.values())) != 1:
                raise AssertionError((source, start, k, "rank or distance mismatch"))
            adjacent = sum(
                abs(i - a[0][1]) == 1 for i, a in zip(part, hits, strict=True)
            )
            yield {
                "path": source,
                "k": k,
                "radius": radius,
                "start": start,
                "queries": len(part),
                "wall_s": timings,
                "sha256": digests,
                "verified": checks,
                "adjacent": adjacent,
            }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("files", nargs="*")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    records = {r["path"]: r for r in json.loads(MANIFEST.read_text())}
    for name in args.files or SOURCES:
        for row in benchmark(args.root, records[name]):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
