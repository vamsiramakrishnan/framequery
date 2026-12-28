"""Paired online read experiment. See ADAPTIVE.md for request and timing contracts."""

import argparse
import hashlib
import json
import math
import random
from collections import OrderedDict
from pathlib import Path
from statistics import median

FILES = ("warehouse/supply.mp4", "warehouse/7_te6.mp4", "robotics/episode0.mp4")
BUDGET = {"scrub": 32 << 20, "sparse": 32 << 20, "pressure": 8 << 20}
ROW = 224 * 224 * 3 + 16


def traces(n):
    rng = random.Random(873)
    # Interleave six locations. Their 19-frame spans need not align with cache groups.
    anchors = [round((n - 19) * i / 7) for i in range(1, 7)]
    clustered = [
        a + rng.randrange(16) for _ in range(8) for a in rng.sample(anchors, 6)
    ]
    for kind, starts in [
        ("scrub", clustered),
        ("sparse", rng.sample(range(n - 3), 16)),
        ("pressure", clustered),
    ]:
        yield kind, [list(range(i, i + 4)) for i in starts]


def exact_lru(read, budget):
    """One sorted batch of missing frames per request. Compact, independent rows."""
    import numpy as np
    import torch
    from clip_reads import arrays
    from torchcodec import FrameBatch

    cap = budget // ROW
    cache = (np.empty((cap, 224, 224, 3), np.uint8), *np.empty((2, cap), np.float64))
    slots = OrderedDict()
    stats = {"decoded_frames": 0}

    def get(ids):
        for i in ids:
            if i in slots:
                slots.move_to_end(i)
        missing = sorted(set(ids) - slots.keys())
        if missing:
            batch = read(missing)
            stats["decoded_frames"] += len(missing)
            for i in missing:
                slots[i] = (
                    len(slots) if len(slots) < cap else slots.popitem(last=False)[1]
                )
            dst = [slots[i] for i in missing]
            for a, t in zip(cache, arrays(batch), strict=True):
                a[dst] = t.numpy()
            if ids == missing:
                return batch
        src = np.asarray([slots[i] for i in ids])
        return FrameBatch(*(torch.from_numpy(a[src]) for a in cache))

    return get, lambda: stats.copy()


def prepare(mode, src, region, center, budget):
    from clip_reads import extractor, resident

    if mode == "adaptive":
        from framequery.adaptive import AdaptiveReader

        reader = AdaptiveReader(src, region=region, cache_bytes=budget, threads=2)
        return reader.get_frames_at, lambda: reader.stats.copy()
    decoder, read = extractor(src, region, 2, center)
    if mode == "numpy":
        n = len(decoder)
        return resident(read, n), lambda: {"decoded_frames": n}
    return exact_lru(read, budget)


def replay(mode, src, region, center, requests, budget):
    from clip_reads import timed, trial

    (read, stats), setup = timed(prepare, mode, src, region, center, budget)
    cold, sha = trial(read, requests)
    first = stats()
    warm, again = trial(read, requests)
    if sha != again:
        raise AssertionError((src, mode, "replay mismatch"))
    return {
        "mode": mode,
        "sha": sha,
        "setup_s": setup,
        "cold_s": sum(cold),
        "warm_s": sum(warm),
        "first": first,
        "final": stats(),
    }


def run(root, record, pressure):
    from clip_reads import extractor

    src = root / record["path"]
    if hashlib.sha256(src.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(src)
    region = tuple(record["region"])
    dec, read = extractor(src, region)
    n, meta = len(dec), dec.metadata
    center = region[:2] == (meta.width // 2 - 112, meta.height // 2 - 112)
    # Initialize imports and codecs outside the clocks, never reuse this decoder.
    read([0])
    if center:
        extractor(src, region, 2, True)[1]([0])
    del dec, read
    modes = ["lru", "adaptive"]
    if not pressure and n * ROW <= 300 << 20:
        modes.append("numpy")
    for kind, requests in traces(n):
        if (kind == "pressure") != pressure:
            continue
        ref = None
        for repeat in range(3):
            start = repeat % len(modes)
            for mode in modes[start:] + modes[:start]:
                row = replay(mode, src, region, center, requests, BUDGET[kind])
                if ref is None:
                    ref = row["sha"]
                if row["sha"] != ref:
                    raise AssertionError((src, mode, "pixel or timing mismatch"))
                yield {
                    "path": record["path"],
                    "trace": kind,
                    "repeat": repeat,
                    "frames": n,
                    "requests": len(requests),
                    "distinct": len({i for ids in requests for i in ids}),
                    **row,
                }


def check(rows):
    if len(rows) != 66:
        raise ValueError("Expected both regular and pressure runs")
    print(
        "source trace method setup_ms first_ms repeat_ms total_ms cumulative_ms decoded"
    )
    for path in FILES:
        for kind, budget in BUDGET.items():
            subset = [r for r in rows if r["path"] == path and r["trace"] == kind]
            modes = (
                {"adaptive", "lru"}
                if path == FILES[0] or kind == "pressure"
                else {"adaptive", "lru", "numpy"}
            )
            if len(subset) != 3 * len(modes):
                raise ValueError((path, kind))
            for mode in sorted(modes):
                trials = [r for r in subset if r["mode"] == mode]
                if {r["repeat"] for r in trials} != {0, 1, 2}:
                    raise ValueError((path, kind, mode))
                fields = ("setup_s", "cold_s", "warm_s")
                values = [median(r[k] for r in trials) for k in fields]
                totals = [sum(r[k] for k in fields) for r in trials]
                values.extend([median(totals), sum(totals)])
                for r in trials:
                    if not all(math.isfinite(r[k]) and r[k] > 0 for k in fields):
                        raise ValueError((path, kind, "timing"))
                    if mode == "adaptive":
                        for phase, calls in [("first", 1), ("final", 2)]:
                            stats = r[phase]
                            if (
                                stats["retained_bytes"] > budget
                                or stats["hits"] + stats["misses"]
                                != calls * 4 * r["requests"]
                                or stats["misses"] + stats["prefetched_frames"]
                                != stats["decoded_frames"]
                            ):
                                raise ValueError((path, kind, "accounting"))
                    if r["final"]["decoded_frames"] < r["distinct"]:
                        raise ValueError((path, kind, "coverage"))
                print(
                    path,
                    kind,
                    mode,
                    *(round(1000 * x, 3) for x in values),
                    trials[0]["final"]["decoded_frames"],
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?")
    p.add_argument("--check", type=Path)
    p.add_argument(
        "--pressure",
        action="store_true",
        help="Only run the matched 8 MiB eviction stress case",
    )
    args = p.parse_args()
    if args.check:
        rows = [json.loads(line) for line in args.check.read_text().splitlines()]
        if not rows:
            raise ValueError("No rows")
        references = {}
        for r in rows:
            # The pressure run must reproduce the identical scrub trace.
            key = (r["path"], "scrub" if r["trace"] == "pressure" else r["trace"])
            result = r["sha"], r["requests"], r["distinct"]
            if len(r["sha"]) != 64 or references.setdefault(key, result) != result:
                raise ValueError((key, "output disagreement"))
        for version in sorted({r["version"] for r in rows}):
            print(version)
            check([r for r in rows if r["version"] == version])
        return
    if not args.root:
        p.error("supply the footage directory or --check")
    import torch
    from clip_reads import MANIFEST

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    records = {r["path"]: r for r in json.loads(MANIFEST.read_text())}
    with torch.inference_mode():
        for path in FILES:
            for row in run(args.root, records[path], args.pressure):
                print(json.dumps({"version": "auto", **row}), flush=True)


if __name__ == "__main__":
    main()
