"""Measure snapshot publication, repeated reads, and identical output-resident controls."""

import argparse
import gc
import json
import platform
import random
import tempfile
import time
from pathlib import Path
from statistics import median

import duckdb
import pyarrow as pa
from framequery.catalog import Catalog, pipeline_fingerprint, query_table


def queries():
    rng = random.Random(96371)
    for i in range(32):
        a = rng.randrange(120)
        b = rng.randrange(a + 30, 241)
        x, y = rng.randrange(161), rng.randrange(91)
        yield {
            "frame_range": (a, b),
            "time_range": (a / 15, b / 15),
            "label": [None, None, None, "person", None, "car", None, "cell phone"][
                i % 8
            ],
            "region": (x, y, x + 480, y + 270),
            "min_confidence": (0.5, 0.6, 0.75)[i % 3],
        }


def python_query(rows, *, frame_range, time_range, label, region, min_confidence):
    x1, y1, x2, y2 = region
    lo, hi = frame_range
    a, b = time_range
    return [
        r
        for r in rows
        if lo <= r["frame"] < hi
        and a <= r["timestamp"] < b
        and (label is None or r["label"] == label)
        and r["confidence"] >= min_confidence
        and x1 <= (r["bbox"][0] + r["bbox"][2]) / 2 < x2
        and y1 <= (r["bbox"][1] + r["bbox"][3]) / 2 < y2
    ]


def sql_query(snapshot, *, frame_range, time_range, label, region, min_confidence):
    x1, y1, x2, y2 = region
    statement = """SELECT * FROM detections
        WHERE frame >= ? AND frame < ? AND timestamp >= ? AND timestamp < ?
        AND confidence >= ?
        AND (bbox[1]+bbox[3])*0.5 >= ? AND (bbox[1]+bbox[3])*0.5 < ?
        AND (bbox[2]+bbox[4])*0.5 >= ? AND (bbox[2]+bbox[4])*0.5 < ?"""
    args = [*frame_range, *time_range, min_confidence, x1, x2, y1, y2]
    if label is not None:
        statement += " AND label=?"
        args.append(label)
    return snapshot.sql(statement, args)


def captured(path):
    trials = [json.loads(s) for s in path.read_text().splitlines()]
    first = sorted(
        (row for row in trials if row["trial"] == 1), key=lambda r: r["name"]
    )
    assert [r["name"] for r in first] == ["test1", "test2", "test3"]
    for row in first:
        for trial in trials:
            if row["name"] == trial["name"]:
                assert all(row[k] == trial[k] for k in ("source", "identity", "rows"))
    return first


def timed(fn):
    start = time.perf_counter_ns()
    out = fn()
    return (time.perf_counter_ns() - start) * 1e-6, out


def bench(rows, keys, plans, folder, round_id):
    store = Catalog(folder)
    times = {}
    times["publish_ms"], written = timed(
        lambda: [store.write(r, **k) for r, k in zip(rows, keys, strict=True)]
    )
    times["open_ms"], loaded = timed(lambda: [store.open(**k) for k in keys])
    times["memory_table_build_ms"], tables = timed(
        lambda: [
            pa.Table.from_pylist(r, schema=s.table.schema)
            for r, s in zip(rows, loaded, strict=True)
        ]
    )
    expected = [python_query(rows[i], **q) for i, q in plans]

    # Compare full rows before timing. SQL order is unspecified without ORDER BY.
    def ordered(r):
        return sorted(json.dumps(x, sort_keys=True) for x in r)

    for (i, q), ref in zip(plans, expected, strict=True):
        assert loaded[i].query(**q).to_pylist() == ref
        assert query_table(tables[i], **q).to_pylist() == ref
        assert ordered(sql_query(loaded[i], **q).to_pylist()) == ordered(ref)
    measures = [
        ("python_list_ms", lambda: [python_query(rows[i], **q) for i, q in plans]),
        ("arrow_memory_ms", lambda: [query_table(tables[i], **q) for i, q in plans]),
        ("snapshot_arrow_ms", lambda: [loaded[i].query(**q) for i, q in plans]),
        ("snapshot_sql_ms", lambda: [sql_query(loaded[i], **q) for i, q in plans]),
    ]
    start = round_id % len(measures)
    for name, fn in measures[start:] + measures[:start]:
        times[name], results = timed(fn)
        assert list(map(len, results)) == list(map(len, expected))
        del results
    total_bytes = sum(s.path.stat().st_size for s in written)
    for snap in loaded + written:
        snap.close()
    return times, total_bytes, sum(map(len, expected)), sum(bool(x) for x in expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "evidence" / "dense.jsonl",
    )
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    records = captured(args.predictions)
    keys = [
        {
            "source_sha256": r["source"],
            "pipeline_sha256": pipeline_fingerprint(**r["identity"]),
        }
        for r in records
    ]
    rows = [r["rows"] for r in records]
    requests = list(queries())
    plans = [(i, q) for q in requests for i in range(len(rows))]
    raw = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(args.rounds + 1):
            gc.collect()
            times, nbytes, hits, nonempty = bench(
                rows, keys, plans, Path(tmp) / str(i), i
            )
            if i:
                raw.append(times)
            else:
                warmup = times
    print(
        json.dumps(
            {
                "keys": keys,
                "platform": platform.system(),
                "python": platform.python_version(),
                "pyarrow": pa.__version__,
                "duckdb": duckdb.__version__,
                "rows": list(map(len, rows)),
                "ipc_bytes": nbytes,
                "queries": len(plans),
                "nonempty": nonempty,
                "matching_rows": hits,
                "raw_ms": raw,
                "warmup_ms": warmup,
                "median_ms": {k: median(r[k] for r in raw) for k in raw[0]},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
