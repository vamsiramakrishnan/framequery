"""Validate saved comparisons and calculate ratios. Python standard library only."""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(name):
    return [
        json.loads(line)
        for line in (ROOT / "evidence" / f"{name}.jsonl").read_text().splitlines()
    ]


def table(title, headers):
    print("##", title)
    print()
    print("| " + " | ".join(headers) + " |")
    print("|" + "---|" * len(headers))


def row(*args):
    print("| " + " | ".join(map(str, args)) + " |")


def select(rows, **filters):
    return [r for r in rows if all(r[k] == v for k, v in filters.items())]


def timings(rows, path, kind):
    data = select(rows, path=path, kind=kind)
    modes = {"tc1", "tc2", "store", "numpy"}
    if path.startswith("robotics/") or path.endswith("supply.mp4"):
        modes.add("tc_crop")
    if kind != "planned":
        modes.add("tc_lru")
    require(len(data) == len(modes) * 3, (path, kind, "trials"))
    for trial in range(3):
        subset = select(data, trial=trial)
        require({r["mode"] for r in subset} == modes, (path, kind, "modes"))
        require(
            len({(r["sha"], r["frames"]) for r in subset}) == 1,
            (path, kind, "output mismatch"),
        )
        for r in subset:
            require(sum(r["latencies_s"]) == r["wall_s"] > 0, (path, kind, "time"))
    return {m: median(r["wall_s"] for r in select(data, mode=m)) for m in modes}


def summarize(paths):
    all_reads = load("clip_reads")
    s = load("appearance")
    gripper = load("gripper")
    builds = select(all_reads, kind="build")
    require(sorted(x["path"] for x in builds) == sorted(paths), "incomplete footage")
    print("# Captured CPU results\n")
    print(
        f"{len(builds)} videos · {sum(r['frames'] for r in builds):,} frames · {sum(r['store_bytes'] for r in builds) / 1e9:.3f} GB projected RGB and timestamps\n"
    )
    table(
        "Materialization and 24 online four-frame reads",
        [
            "File",
            "Frames",
            "Store MB",
            "Build s",
            "Reopen s",
            "NumPy build s",
            "Best TC ms",
            "Store ms",
            "NumPy ms",
            "TC / store",
            "NumPy / store",
            "Est. windows to repay build",
        ],
    )

    def best(v):
        return min(x for k, x in v.items() if k.startswith("tc"))

    def ratio(a, b):
        return f"{a / b:.2f}×"

    for b in builds:
        p = b["path"]
        require(
            b["store_bytes"] == 80 + b["frames"] * (224 * 224 * 3 + 16),
            "invalid store size",
        )
        v = timings(all_reads, p, "online")
        tc, store, mem = best(v), v["store"], v["numpy"]
        repay = 24 * b["build_s"] / (tc - store) if tc > store else float("inf")
        row(
            Path(p).stem,
            b["frames"],
            round(b["store_bytes"] / 1e6, 1),
            round(b["build_s"], 3),
            round(b["reopen_s"], 3),
            round(b["numpy_s"], 3),
            round(tc * 1000, 2),
            round(store * 1000, 2),
            round(mem * 1000, 2),
            ratio(tc, store),
            ratio(mem, store),
            round(repay, 1),
        )
    print()
    table(
        "Aggregate of 72 four-frame windows, giving on-demand decoders free setup",
        [
            "File",
            "Best TC reads s",
            "Store reads ms",
            "TC / store warm",
            "TC / store incl. store build",
            "NumPy / store incl. both builds",
        ],
    )
    for b in builds:
        data = select(all_reads, path=b["path"], kind="online")
        totals = {
            m: sum(x["wall_s"] for x in select(data, mode=m))
            for m in {r["mode"] for r in data}
        }
        cost = b["build_s"] + totals["store"]
        row(
            Path(b["path"]).stem,
            round(best(totals), 4),
            round(totals["store"] * 1000, 2),
            ratio(best(totals), totals["store"]),
            ratio(best(totals), cost),
            ratio(b["numpy_s"] + totals["numpy"], cost),
        )
    print()
    table(
        "Sorted union reads and MobileNetV3 classification",
        [
            "File",
            "Planned TC / store",
            "Planned NumPy / store",
            "Model direct TC / store",
            "Model best TC incl. LRU / store",
            "Model NumPy / store",
            "Store model ms",
        ],
    )
    for path in paths:
        u = timings(all_reads, path, "planned")
        m = timings(all_reads, path, "classify")
        miss = best({k: v for k, v in m.items() if k != "tc_lru"})
        row(
            Path(path).stem,
            ratio(best(u), u["store"]),
            ratio(u["numpy"], u["store"]),
            ratio(miss, m["store"]),
            ratio(best(m), m["store"]),
            ratio(m["numpy"], m["store"]),
            round(m["store"] * 1000, 1),
        )
    print()
    table(
        "Two gripper signals, eight event windows",
        [
            "Episode",
            "Best TC ms",
            "Store ms",
            "Cached answers ms",
            "TC / store",
            "Cached answers / store",
            "First TC s",
            "First store s",
            "12 runs TC / store",
        ],
    )
    for p in (p for p in paths if p.startswith("robotics/")):
        events = select(gripper, source=p)
        require(
            len(events) == 72
            and len(
                {
                    tuple(
                        x[key]
                        for key in ("rgb_sha256", "duration_sha256", "pts_sha256")
                    )
                    for x in events
                }
            )
            == 1,
            "gripper mismatch",
        )
        require(
            all(
                len(x["events"]) == 8 and x["unique"] == len(set(x["ids"])) == 64
                for x in events
            ),
            "event coverage",
        )
        v = {
            m: median(x["wall_s"] for x in select(events, mode=m))
            for m in [
                "torchcodec",
                "torchcodec_crop",
                "torchcodec1",
                "torchcodec_crop1",
                "numpy",
                "store",
            ]
        }
        tc = min(x for key, x in v.items() if key.startswith("torchcodec"))
        totals = {m: sum(r["wall_s"] for r in select(events, mode=m)) for m in v}
        require(
            all(len(select(events, mode=m)) == 12 for m in v), "incomplete gripper runs"
        )
        row(
            Path(p).stem,
            round(1000 * tc, 3),
            round(1000 * v["store"], 3),
            round(1000 * v["numpy"], 3),
            ratio(tc, v["store"]),
            ratio(v["numpy"], v["store"]),
            round(
                min(x["first_s"] for x in events if x["mode"].startswith("torchcodec")),
                3,
            ),
            round(select(events, mode="store")[0]["first_s"], 3),
            ratio(
                min(v for k, v in totals.items() if k.startswith("torchcodec")),
                totals["store"],
            ),
        )
    print()
    table(
        "Exact nearest frames on resident bytes",
        [
            "Source",
            "k",
            "Exclusion ± frames",
            "Index s",
            "Queries",
            "Scan total ms",
            "Indexed total ms",
            "Scan / index",
            "Median paired",
            "Adjacent top hit",
            "Verified candidates",
        ],
    )
    require(len(s) == len(paths) * 72, "incomplete queries")
    for group in [[p] for p in paths] + [
        [p for p in paths if p.startswith("robotics/")],
        paths,
    ]:
        for k, radius in [(1, 0), (5, 12)]:
            q = [
                r
                for r in s
                if r["path"] in group and r["k"] == k and r["radius"] == radius
            ]
            require(
                len(q) == 36 * len(group) == len({(r["path"], r["query"]) for r in q}),
                "query coverage",
            )
            for r in q:
                require(
                    len(r["hits"]) == k
                    and sorted(r["hits"]) == r["hits"]
                    and k <= r["verified"] <= r["candidates"]
                    and all(abs(i - r["query"]) > radius for d, i in r["hits"]),
                    "invalid top k",
                )
            scan = sum(r["scan_s"] for r in q)
            ix = sum(r["indexed_s"] for r in q)
            init = sum(select(q, path=p)[0]["index_s"] for p in group)
            name = (
                Path(group[0]).stem
                if len(group) == 1
                else "Both robots"
                if len(group) == 2
                else "All videos"
            )
            row(
                name,
                k,
                radius,
                round(init, 3),
                len(q),
                round(1000 * scan, 2),
                round(1000 * ix, 2),
                ratio(scan, ix),
                f"{median(r['scan_s'] / r['indexed_s'] for r in q):.2f}×",
                sum(abs(r["query"] - r["hits"][0][1]) == 1 for r in q),
                f"{sum(r['verified'] for r in q) / sum(r['candidates'] for r in q):.2%}",
            )


if __name__ == "__main__":
    summarize(
        [
            r["path"]
            for r in json.loads((ROOT / "benchmarks" / "footage.json").read_text())
        ]
    )
