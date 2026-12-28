"""Charge ingest, checked reopen and verification on the same exact queries."""

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path

import torch
from clip_reads import MANIFEST, extractor, timed
from framequery import PyramidIndex, SearchIndex
from pyramid import SOURCES, materialize

TASKS = [(1, 0), (5, 12), (5, 32)]


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def trial(root, cache, record, reference):
    name = record["path"]
    path = root / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(name)
    region = record["region"]
    # Warm framework imports and first dispatch on a separate decoder.
    extractor(path, region, 2)[1]([0])

    def baseline():
        return materialize(path, region)

    count = 0

    def consume(start, batch):
        nonlocal count
        if start != count:
            raise ValueError("Out-of-order ingest")
        count += len(batch)

    def ingest():
        return SearchIndex.ingest(path, cache, consume, region=region)

    if SOURCES.index(name) % 2:
        fresh, ingest_s = timed(ingest)
        (pixels, n), cache_s = timed(baseline)
    else:
        (pixels, n), cache_s = timed(baseline)
        fresh, ingest_s = timed(ingest)
    if count != n or len(fresh) != n:
        raise ValueError("Frame count mismatch")
    size = fresh.path.stat().st_size
    del fresh
    expected = next(r for r in reference if r["path"] == name and "n" in r)
    if hashlib.sha256(pixels).hexdigest() != expected["sha256"]:
        raise ValueError("RGB cache differs from scan reference")
    left, top, right, bottom = region
    resident, build_s = timed(PyramidIndex, pixels, right - left, bottom - top)
    reopened, reopen_s = timed(lambda: SearchIndex.open(path, cache, region=region))
    yield {
        "path": name,
        "n": n,
        "rgb_bytes": len(pixels),
        "rgb_sha256": hashlib.sha256(pixels).hexdigest(),
        "cache_s": cache_s,
        "pyramid_s": build_s,
        "ingest_s": ingest_s,
        "reopen_s": reopen_s,
        "disk_bytes": size,
        "index_bytes": reopened.index_bytes,
    }

    for j, (k, radius) in enumerate(TASKS):
        # Replay every original query, plus a new radius outside the stored band.
        queries = random.Random(9734 + k).sample(range(n), n if k == 1 else min(n, 384))
        if radius == 32:
            queries = queries[:24]

        def run(mode, queries, k, radius):
            if mode == "selective":
                return reopened.nearest_many(queries, k=k, radius=radius)
            return [
                resident.nearest(i, k, radius, scan=mode == "scan")[0] for i in queries
            ]

        before = reopened.stats
        times, results = {}, {}
        modes = ["pyramid", "selective"]
        if (j + SOURCES.index(name)) % 2:
            modes.reverse()
        for mode in modes:
            answers, times[mode] = timed(run, mode, queries, k, radius)
            if not all(len(a) == k for a in answers):
                raise ValueError("Incomplete results")
            results[mode] = [
                digest(answers[i : i + 24]) for i in range(0, len(answers), 24)
            ]
        if radius == 32:
            # Additional challenge outside the 16-frame band, with a fresh scan.
            results["scan"] = [digest(run("scan", queries, k, radius))]
        else:
            results["scan"] = [
                r["sha256"]["scan"]
                for r in reference
                if r["path"] == name and r.get("k") == k
            ]
        if not all(v == results["scan"] for v in results.values()):
            raise ValueError((name, k, radius, results))
        work = {key: v - before[key] for key, v in reopened.stats.items()}
        yield dict(
            path=name,
            k=k,
            radius=radius,
            wall_s=times,
            sha256={mode: digest(hashes) for mode, hashes in results.items()},
            **work,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("files", nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    reference = [
        json.loads(row)
        for row in (MANIFEST.parent.parent / "evidence" / "pyramid.jsonl")
        .read_text()
        .splitlines()
    ]
    records = {r["path"]: r for r in json.loads(MANIFEST.read_text())}
    for name in args.files or SOURCES:
        with tempfile.TemporaryDirectory() as cache:
            for row in trial(args.root, cache, records[name], reference):
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
