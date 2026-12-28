"""Sixteen different full-timeline ROI and confidence queries. Include the first materialization."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import framequery as fq
from common import BATCH, Detector, baseline, configure


def queries():
    for area in [
        (0, 0, 640, 360),
        (0, 0, 320, 360),
        (320, 0, 640, 360),
        (160, 72, 480, 288),
    ]:
        for confidence in (0.5, 0.6, 0.7, 0.8):
            yield area, confidence


def reference(rows, area, confidence):
    x, y, r, b = area
    return [
        d
        for d in rows
        if d["confidence"] >= confidence
        and x * 2 <= d["bbox"][0] + d["bbox"][2] < 2 * r
        and y * 2 <= d["bbox"][1] + d["bbox"][3] < 2 * b
    ]


def emit(**args):
    print(json.dumps(args), flush=True)


def check(records):
    a, b, *rest = records
    assert a["kind"] == "fused" and b["kind"] == "materialized"
    assert len(rest) == 16 and a["hashes"] == b["hashes"] == [
        row["sha"] for row in rest
    ]
    assert len({(tuple(r["region"]), r["confidence"]) for r in rest}) == 16
    assert any(row["count"] > 0 for row in rest)
    total = sum(row["wall_s"] for row in rest)
    print(
        f"Independent {total:.3f} s, shared in-memory control {a['wall_s']:.3f} s, persisted {b['wall_s']:.3f} s, including build {b['build_s']:.3f} s. {total / b['wall_s']:.2f}x vs independent and {a['wall_s'] / b['wall_s']:.2f}x vs fused"
    )
    print(
        "All rows checked.",
        sum(r["count"] for r in rest),
        "matches;",
        sum(bool(r["count"]) for r in rest),
        "nonempty requests.",
    )


def sha(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check(list(map(json.loads, args.path.read_text().splitlines())))
        return
    path = args.path
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "26030565dfc44e0af94312740cbeb4bf39211b2f39e4a1f0518e9a45a5b23110"
    )
    configure()
    model = Detector()
    setup = model.identity()
    start = time.perf_counter()
    dense = baseline(path, model)
    ref = [reference(dense, *q) for q in queries()]
    wall = time.perf_counter() - start
    emit(kind="fused", wall_s=wall, hashes=list(map(sha, ref)), identity=setup)
    with tempfile.TemporaryDirectory() as tmp:
        start = time.perf_counter()
        writer = fq.Session(tmp, detector=model, identity=setup, batch_size=BATCH)
        with writer.snapshot(path, build=True) as snapshot:
            size = snapshot.path.stat().st_size
        build = time.perf_counter() - start
        per_request = []
        results = []
        for area, confidence in queries():
            t = time.perf_counter()
            # Independent read sessions include fresh source hashing, reload and verification.
            session = fq.Session(tmp, identity=setup, batch_size=BATCH)
            results.append(
                session.scan(path).region(*area).detect(confidence=confidence).collect()
            )
            per_request.append(time.perf_counter() - t)
        elapsed = time.perf_counter() - start
        assert results == ref
        emit(
            kind="materialized",
            build_s=build,
            bytes=size,
            requests_s=per_request,
            wall_s=elapsed,
            hashes=list(map(sha, results)),
        )
        for (area, confidence), expected in zip(queries(), ref, strict=True):
            start = time.perf_counter()
            rows = reference(baseline(path, model), area, confidence)
            wall = time.perf_counter() - start
            assert rows == expected
            emit(
                kind="separate",
                region=area,
                confidence=confidence,
                count=len(rows),
                wall_s=wall,
                sha=sha(rows),
            )


if __name__ == "__main__":
    main()
