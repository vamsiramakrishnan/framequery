"""Exercise the real catalog with synthetic references to just over 1 PB of video."""

import json
import statistics
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import duckdb
import pyarrow
from framequery.corpus import Corpus, Segment

COUNT = 6_666_667
DURATION = 300_000_000
SIZE = 150_000_000  # 4 Mbps, five minutes
CAMERAS = 1_000
PER_SITE = 100
DAILY = 288
DAY = DAILY * DURATION


def rows():
    # Emit input ordered by day and site as a production import would.
    for day in range((COUNT - 1) // (DAILY * CAMERAS) + 1):
        for first in range(0, CAMERAS, PER_SITE):
            site = f"site-{first // PER_SITE}"
            for slot in range(day * DAILY, (day + 1) * DAILY):
                start = slot * DURATION
                for camera in range(first, first + PER_SITE):
                    i = slot * CAMERAS + camera
                    if i >= COUNT:
                        break
                    key = f"{i:08d}"
                    yield Segment(
                        key,
                        f"gs://example-media/{key}.mp4",
                        str(i + 1),
                        site,
                        f"cam-{camera}",
                        start,
                        start + DURATION,
                        SIZE,
                    )


def benchmark(root):
    corpus = Corpus(root)
    t = perf_counter()
    count = corpus.publish(rows())
    publish = perf_counter() - t
    if count != COUNT:
        raise ValueError("Expected complete catalog")
    corpus = Corpus(root)
    parts = list(root.glob("*/*.parquet"))
    result = {
        "synthetic_metadata_only": True,
        "duckdb": duckdb.__version__,
        "pyarrow": pyarrow.__version__,
        "objects": count,
        "cameras": CAMERAS,
        "sites": CAMERAS // PER_SITE,
        "represented_bytes": count * SIZE,
        "publish_seconds": publish,
        "parquet_shards": len(parts),
        "parquet_bytes": sum(p.stat().st_size for p in parts),
        "manifest_bytes": sum(p.stat().st_size for p in root.glob("*.sqlite*")),
        "lookups": [],
    }
    boundary = 10 * DAY
    cameras = (401, 402, 403)
    for name, start, end, slots in [
        (
            "midnight",
            boundary - 6_000_000,
            boundary + 6_000_000,
            [DAILY * 10 - 1, DAILY * 10],
        ),
        ("aligned", boundary, boundary + DURATION, [DAILY * 10]),
        ("beyond_archive", 25 * DAY, 25 * DAY + 1, []),
    ]:
        expected = [
            (f"{s * CAMERAS + c:08d}", f"cam-{c}", s * DURATION)
            for s in slots
            for c in cameras
        ]
        elapsed = []
        for _ in range(21):
            t = perf_counter()
            selected = corpus.find("site-4", start, end, [f"cam-{c}" for c in cameras])
            elapsed.append((perf_counter() - t) * 1e3)
            if [(r.source_id, r.camera, r.start_us) for r in selected] != expected:
                raise ValueError("Wrong candidate set")
        result["lookups"].append(
            {
                "name": name,
                "candidate_shards": len(corpus.shards("site-4", start, end)),
                "expected_objects": len(expected),
                "returned_objects": len(selected),
                "referenced_bytes": sum(r.size_bytes for r in selected),
                "first_ms": elapsed[0],
                "warm_median_ms": statistics.median(elapsed[1:]),
                "warm_ms": elapsed[1:],
            }
        )
    # Two fresh local workers. Include process startup in the first call.
    args = (
        "site-4",
        boundary - 6_000_000,
        boundary + 6_000_000,
        [f"cam-{c}" for c in cameras],
    )
    expected_rows = corpus.find(*args)
    elapsed = []
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        for _ in range(21):
            t = perf_counter()
            selected = corpus.find(*args, executor=pool)
            elapsed.append((perf_counter() - t) * 1e3)
            if selected != expected_rows:
                raise ValueError("Worker partitioning changed ordered evidence")
    result["midnight_process_pool"] = {
        "max_workers": 2,
        "first_ms": elapsed[0],
        "warm_median_ms": statistics.median(elapsed[1:]),
        "warm_ms": elapsed[1:],
    }
    return result


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        print(json.dumps(benchmark(Path(tmp)), indent=2))
