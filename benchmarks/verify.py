"""Recompute benchmark comparisons from the recorded frame IDs, output hashes, rows and timings."""

import hashlib
import json
import math
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "evidence"
NAMES = ("test1", "test2", "test3")


def read(file):
    return list(map(json.loads, (DATA / (file + ".jsonl")).read_text().splitlines()))


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def total(rows, key="wall_s"):
    return sum(median(r[key] for r in rows if r["name"] == name) for name in NAMES)


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    d, g, c, p, h = (read(f) for f in ("dense", "gates", "confirm", "repeat", "paired"))
    assert (len(d), len(g), len(c), len(p), len(h)) == (9, 69, 54, 18, 33)
    src = {r["name"]: r["sha256"] for r in read("sources")}
    ref = {}
    for row in d:
        name = row["name"]
        assert row["source"] == src[name] and row["identity"] == d[0]["identity"]
        assert ref.setdefault(name, row["rows"]) == row["rows"]
    assert len({(r["name"], r["trial"]) for r in d}) == 9
    assert sum(map(len, ref.values())) == 250
    base = total(d)
    print(f"All-frame reference: 720 frames, 250 predictions, {base:.3f} seconds")
    ix = [r for r in g if r["kind"] == "index"]
    assert len(ix) == 9 and all(r["size"] == 664764 for r in ix)
    print(
        f"All three indexes: {total(ix, 'build_s'):.4f} seconds to build, {total(ix, 'reopen_s'):.4f} seconds to reopen"
    )
    plans = {}
    for row in g + c:
        if row["kind"] == "index":
            continue
        name = row["name"]
        ids = row["ids"]
        assert ids == sorted(set(ids)) and all(0 < i < 240 for i in ids)
        assert plans.setdefault((name, row["threshold"]), ids) == ids
        expected = [item for item in ref[name] if item["frame"] in ids]
        assert len(expected) == row["count"] and digest(expected) == row["sha"]
        assert math.isfinite(row["wall_s"]) and row["wall_s"] > 0
    print(
        "Change  Trials  Frames  Boxes  Fresh manual   Warm index  vs dense   vs manual"
    )
    for th in (0.25, 1, 2, 4, 8, 16):
        rows = [r for r in g if r.get("threshold") == th]
        times = []
        reps = 3 if th in (1, 8) else 1
        for mode in ("manual", "rust"):
            subset = [r for r in rows if r["kind"] == mode]
            assert (
                len({(r["name"], r["trial"]) for r in subset})
                == len(subset)
                == 3 * reps
            )
            times.append(total(subset))
        first = [r for r in subset if r["trial"] == 1]
        n = sum(len(r["ids"]) for r in first)
        hits = sum(r["count"] for r in first)
        ratios = (
            f"{base / times[1]:7.2f}x   {times[0] / times[1]:6.2f}x"
            if n
            else "empty, excluded"
        )
        print(
            f"{th:5.2f}   {reps:3}    {n:3}     {hits:3}    {times[0]:9.4f}s   {times[1]:9.4f}s  {ratios}"
        )
    print("Follow-up, with equivalent precomputed masks")
    for th in (4, 8):
        first, hot, manual = (
            total([r for r in c if r["kind"] == mode and r["threshold"] == th])
            for mode in ("first", "hot", "manual_hot")
        )
        print(
            f"Change {th}: first {first:.4f}s / hot {hot:.4f}s / manual hot {manual:.4f}s, hot speedup vs indexed manual {manual / hot:.2f}x"
        )
    print("Isolated paired follow-up, test2 only, change >= 8")
    times = {}
    slices = {}
    for mode in (
        "dense",
        "manual_first",
        "cold",
        "manual_warm",
        "warm",
        "raw_tc",
        "raw_fq",
    ):
        rows = [r for r in h if r["mode"] == mode]
        raw = mode.startswith("raw")
        assert sorted(r["trial"] for r in rows) == list(range(1, 10 if raw else 4))
        if raw:
            assert all(len(r["pts"]) == r["count"] == 16 for r in rows)
            assert (
                len(
                    {
                        (r["sha"], tuple(r["pts"]))
                        for r in h
                        if r["mode"].startswith("raw")
                    }
                )
                == 1
            )
        else:
            expected = [r for r in ref["test2"] if r["frame"] in plans[("test2", 8)]]
            assert len(expected) == 27 and all(
                r["sha"] == digest(expected) for r in rows
            )
        slices[mode] = [r["wall_s"] for r in rows]
        times[mode] = median(slices[mode])
        print(
            f"{mode:14} {times[mode]:.4f}s (range {min(slices[mode]):.4f}-{max(slices[mode]):.4f})"
        )
    for a, b in [
        ("dense", "cold"),
        ("manual_first", "cold"),
        ("dense", "warm"),
        ("manual_warm", "warm"),
        ("raw_tc", "raw_fq"),
    ]:
        print(f"{a} / {b} = {times[a] / times[b]:.2f}x")
    a, b, *requests = p
    assert a["hashes"] == b["hashes"] == [r["sha"] for r in requests]
    assert len({(tuple(r["region"]), r["confidence"]) for r in requests}) == 16
    for row in requests:
        x, y, r, bottom = row["region"]
        result = []
        for item in ref["test2"]:
            x1, y1, x2, y2 = item["bbox"]
            if (
                item["confidence"] >= row["confidence"]
                and x * 2 <= x1 + x2 < r * 2
                and y * 2 <= y1 + y2 < bottom * 2
            ):
                result.append(item)
        assert len(result) == row["count"] and digest(result) == row["sha"]
    print(
        f"16 queries: independent {sum(r['wall_s'] for r in requests):.3f}s, fused {a['wall_s']:.3f}s, persisted {b['wall_s']:.3f}s incl build {b['build_s']:.3f}s"
    )
    print(
        f"Speedup over independent {sum(r['wall_s'] for r in requests) / b['wall_s']:.2f}x, over fused {a['wall_s'] / b['wall_s']:.2f}x"
    )
    print(
        "All recorded outputs and selected frame IDs verified against saved controls."
    )


if __name__ == "__main__":
    main()
