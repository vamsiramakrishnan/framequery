"""Check the persisted index replay and regenerate its timing tables offline."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from verify_planning import SOURCES, read, require, seconds


def check(root):
    rows = read(root / "selective.jsonl")
    original = read(root / "pyramid.jsonl")
    require(len(rows) == 4 * len(SOURCES), "row count")
    for source, n in SOURCES.items():
        group = [r for r in rows if r["path"] == source]
        require(len(group) == 4, "source coverage")
        header, *batches = group
        reference = [r for r in original if r["path"] == source]
        require(
            header["n"] == n and header["rgb_bytes"] == n * 224 * 224 * 3, "RGB size"
        )
        require(reference[0]["sha256"] == header["rgb_sha256"], "source RGB")
        require(
            header["disk_bytes"] == 80 + n * (784 * 2 + 16 * 4 + 32), "persistence size"
        )
        require(
            header["index_bytes"] == reference[0]["index_bytes"] + n * (16 * 4 + 32),
            "array size",
        )
        require(
            all(
                seconds(header[f"{stage}_s"])
                for stage in ("cache", "pyramid", "ingest", "reopen")
            ),
            "setup time",
        )
        for r, (k, radius, count) in zip(
            batches, [(1, 0, n), (5, 12, min(384, n)), (5, 32, 24)], strict=True
        ):
            require(
                (r["k"], r["radius"], r["queries"]) == (k, radius, count),
                "query coverage",
            )
            hashes = r["sha256"]
            require(
                set(hashes) == {"pyramid", "scan", "selective"}
                and len(set(hashes.values())) == 1
                and re.fullmatch("[0-9a-f]{64}", hashes["scan"]),
                "answer digest",
            )
            if radius != 32:
                blocks = [b["sha256"]["scan"] for b in reference if b.get("k") == k]
                require(
                    len(blocks) == math.ceil(count / 24)
                    and hashlib.sha256(json.dumps(blocks).encode()).hexdigest()
                    == hashes["scan"],
                    "original scan",
                )
            times = r["wall_s"]
            require(
                set(times) == {"pyramid", "selective"}
                and all(map(seconds, times.values())),
                "query time",
            )
            unresolved = count - r["resolved_without_decode"]
            require(
                0 <= unresolved <= count
                and unresolved <= r["decoded_frames"]
                and unresolved <= r["verified_pairs"] <= unresolved * (n - 1),
                "work",
            )
            if radius == 32:
                require(unresolved == count, "out-of-band coverage")
            if not unresolved:
                require(r["decoded_frames"] == 0, "unnecessary reads")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "evidence",
    )
    rows = check(p.parse_args().root)
    setups = [r for r in rows if "n" in r]
    tasks = [r for r in rows if "k" in r]
    print("# Selective decoding on real video\n")
    print(
        "The [protocol](../SELECTIVE.md) defines the two pipelines. Times are elapsed seconds. The resident pipeline builds a full in-memory RGB cache and pyramid. The compact pipeline ingests the recording once, persists its bounds, then reopens them.\n"
    )
    print(
        "| Source | RGB bytes | Sidecar bytes | Array bytes | RGB s | Pyramid build s | Ingest s | Reopen s |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in [
        *setups,
        {
            key: sum(r[key] for r in setups)
            for key in setups[0]
            if key not in ("path", "rgb_sha256")
        },
    ]:
        print(
            f"| {r.get('path', 'All')} | {r['rgb_bytes']:,} | {r['disk_bytes']:,} | {r['index_bytes']:,} | {r['cache_s']:.4f} | {r['pyramid_s']:.4f} | {r['ingest_s']:.4f} | {r['reopen_s']:.4f} |"
        )
    print("\n## Query work\n")
    print(
        "Each row includes complete rankings. Reads are display IDs passed to TorchCodec during verification. A decoder can reconstruct additional reference pictures. Repeated reads count again. The last two columns omit setup.\n"
    )
    print(
        "| Source | k | Radius | Queries | Resolved without reads | Reads | Pixel pairs | Resident s | Compact s |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in tasks:
        print(
            f"| {r['path']} | {r['k']} | {r['radius']} | {r['queries']:,} | {r['resolved_without_decode']:,} | {r['decoded_frames']:,} | {r['verified_pairs']:,} | {r['wall_s']['pyramid']:.5f} | {r['wall_s']['selective']:.5f} |"
        )
    print("\n## From compressed video\n")
    print(
        "Each row charges all setup once across the seven sources. Each query group ran once in the order shown with a shared verification reader per source. Totals use unrounded component times. A ratio above one favors the compact index.\n"
    )
    print(
        "| Job | Queries | Resolved without reads | Reads | Resident s | Compact s | Resident / compact |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for label, radii in [
        ("Top one", [0]),
        ("Top five ±12", [12]),
        ("Top five ±32", [32]),
        ("Original suite", [0, 12]),
        ("All", [0, 12, 32]),
    ]:
        selected = [r for r in tasks if r["radius"] in radii]
        count, proved, reads = (
            sum(r[key] for r in selected)
            for key in ["queries", "resolved_without_decode", "decoded_frames"]
        )
        resident = sum(r["cache_s"] + r["pyramid_s"] for r in setups) + sum(
            r["wall_s"]["pyramid"] for r in selected
        )
        compact = sum(r["ingest_s"] + r["reopen_s"] for r in setups) + sum(
            r["wall_s"]["selective"] for r in selected
        )
        print(
            f"| {label} | {count:,} | {proved:,} | {reads:,} | {resident:.3f} | {compact:.3f} | {resident / compact:.3f}× |"
        )


if __name__ == "__main__":
    main()
