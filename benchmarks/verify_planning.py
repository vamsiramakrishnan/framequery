"""Rebuild timing tables after checking completeness and independent digests."""

import argparse
import json
import math
import random
import re
from pathlib import Path

SOURCES = {
    "warehouse/supply.mp4": 7426,
    "robotics/episode0.mp4": 1500,
    "robotics/episode1.mp4": 1500,
    "warehouse/7_te6.mp4": 301,
    "warehouse/3_te1.mp4": 250,
    "warehouse/7_te7.mp4": 299,
    "warehouse/7_te8.mp4": 253,
}
MODES = {"scan", "pivot", "pyramid"}


def require(ok, label):
    if not ok:
        raise ValueError(f"Invalid {label}")


def seconds(v):
    return math.isfinite(v) and v > 0


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_search(root):
    rows = read(root / "pyramid.jsonl")
    oracle = read(root / "oracle_pyramid.jsonl")
    require({r["path"] for r in rows} == set(SOURCES), "input set")
    require(len(oracle) == 3 * len(SOURCES), "oracle count")
    for path, n in SOURCES.items():
        header, *blocks = [r for r in rows if r["path"] == path]
        require(header["n"] == n and header["rgb_bytes"] == n * 224 * 224 * 3, path)
        require(
            all(seconds(header[m + "_s"]) for m in ("cache", "pivot", "pyramid")),
            "build time",
        )
        require(
            header["index_bytes"]
            == n * (784 * 2 + 49 * 4) + math.ceil(n / 16) * 49 * 8,
            "memory",
        )
        require(
            {"path": path, "sha256": header["sha256"]} in oracle,
            "independent full RGB crop",
        )
        require(all(r["k"] in (1, 5) for r in blocks), "unexpected query")
        for k, radius, count in [(1, 0, n), (5, 12, min(384, n))]:
            ids = random.Random(9734 + k).sample(range(n), count)
            subset = [r for r in blocks if r["k"] == k]
            for start, r in zip(range(0, count, 24), subset, strict=True):
                q = ids[start : start + 24]
                require(
                    (r["start"], r["queries"], r["radius"]) == (start, len(q), radius),
                    "coverage",
                )
                require(
                    0 <= r["adjacent"] <= (len(q) if not radius else 0),
                    "neighbor count",
                )
                require(
                    all(
                        set(r[key]) == MODES for key in ("wall_s", "verified", "sha256")
                    ),
                    "methods",
                )
                require(all(map(seconds, r["wall_s"].values())), "elapsed time")
                eligible = sum(
                    max(0, i - radius) + max(0, n - i - radius - 1) for i in q
                )
                require(r["verified"]["scan"] == eligible, "eligible candidates")
                require(
                    all(k * len(q) <= v <= eligible for v in r["verified"].values()),
                    "verification count",
                )
                sha = r["sha256"]["scan"]
                require(
                    re.fullmatch("[0-9a-f]{64}", sha)
                    and set(r["sha256"].values()) == {sha},
                    "search parity",
                )
                if start == 0:
                    require(
                        {"path": path, "sha256": sha, "k": k, "queries": len(q)}
                        in oracle,
                        "NumPy top k",
                    )
    return rows


def totals(rows, name, k):
    headers = [r for r in rows if "n" in r]
    batches = [r for r in rows if "k" in r and (not k or r["k"] == k)]
    cache, pivot, build = (
        sum(r[m + "_s"] for r in headers) for m in ("cache", "pivot", "pyramid")
    )
    scan, old, new = (
        sum(r["wall_s"][m] for r in batches) for m in ("scan", "pivot", "pyramid")
    )
    checks, candidates = (
        sum(r["verified"][m] for r in batches) for m in ("pyramid", "scan")
    )
    count = sum(r["queries"] for r in batches)
    t = build + new
    alt = old + pivot
    print(
        f"| {name} | {k or 'Both'} | {count:,} | {checks / candidates:.3%} | {scan:.4f} | {alt:.4f} | {t:.4f} | {scan / t:.2f}× | {alt / t:.2f}× | {(cache + scan) / (cache + t):.2f}× | {(cache + min(scan, alt)) / (cache + t):.2f}× |"
    )


def cameras(root):
    rows = read(root / "multicam.jsonl")
    modes = ["manual", "compiled", "adaptive"]
    require(
        len(rows) == 9
        and {(r["trial"], r["mode"]) for r in rows}
        == {(i, m) for i in range(3) for m in modes},
        "camera coverage",
    )
    require(
        len({r["digest"] for r in rows}) == 1
        and re.fullmatch("[a-f0-9]{64}", rows[0]["digest"]),
        "camera parity",
    )
    for r in rows:
        require(r["decoded"] == 384 and r["delivered_per_call"] == 512, "camera count")
        require(
            len(r["reads_s"]) == 8 and all(map(seconds, [r["setup_s"], *r["reads_s"]])),
            "camera observations",
        )
        require(
            math.isclose(r["total_s"], r["setup_s"] + sum(r["reads_s"])),
            "camera elapsed time",
        )
    return [sum(r["total_s"] for r in rows if r["mode"] == m) for m in modes]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[1] / "evidence",
    )
    root = p.parse_args().root
    rows = check_search(root)
    manual, compiled, adaptive = cameras(root)
    print("# Exact search and camera replay\n")
    print(
        "All times are seconds. See [protocol](../PLANNING.md) for the cache boundary and query definitions.\n"
    )
    print(
        "| Source | RGB cache s | Pivot build s | Pyramid build s | RGB bytes | Extra pyramid bytes | Adjacent top-one wins |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        if "n" in r:
            adjacent = sum(
                q["adjacent"]
                for q in rows
                if q["path"] == r["path"] and q.get("k") == 1
            )
            print(
                f"| {r['path']} | {r['cache_s']:.4f} | {r['pivot_s']:.4f} | {r['pyramid_s']:.4f} | {r['rgb_bytes']:,} | {r['index_bytes']:,} | {adjacent:,} / {r['n']:,} |"
            )
    print(
        "\nEach row pays the full cost of building each index once per source. The last two columns add the measured RGB preparation time to both sides. Best uses the faster total of scan and pivot for that row. Pixel checks count candidates reaching the exact verifier, including early cutoffs.\n"
    )
    print(
        "| Source | k | Queries | Pixel checks | Scan s | Pivot s | Pyramid s | vs scan | vs pivot | From video vs scan | From video vs best |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for path in SOURCES:
        for k in [1, 5]:
            totals([r for r in rows if r["path"] == path], Path(path).stem, k)
    for k in [1, 5, None]:
        totals(rows, "All", k)
    print(
        "\nAll ranked IDs and integer distances matched. Independent full-frame crops matched on all seven sources. NumPy checked the first 24 queries of each source and k, 336 searches in total.\n"
    )
    print("## Camera replay\n")
    print(
        f"Across three fresh sessions of eight deliveries per path, the hand cache took {manual:.3f} s, materialization took {compiled:.3f} s ({manual / compiled:.2f}×) and adaptive readers took {adaptive:.3f} s ({manual / adaptive:.2f}×). All 72 deliveries agreed."
    )


if __name__ == "__main__":
    main()
