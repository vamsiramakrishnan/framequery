"""Verify raw receipts against an independent full-grid oracle, offline (Python 3.10+)."""

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_optimizer import load

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "evidence"


def require(ok, detail):
    if not ok:
        raise ValueError(f"Inconsistent optimizer evidence: {detail}")


def expected(row, ref):
    frames = ref["frames"]
    for i, (rgb, pts, duration) in frames.items():
        require(
            0 <= int(i) < row["frames"]
            and len(bytes.fromhex(rgb)) == 32
            and math.isfinite(pts)
            and math.isfinite(duration)
            and duration > 0,
            row["id"],
        )
    if row["domain"] == "warehouse":
        grid = [(2 * i + 1) * row["frames"] // 32 for i in range(16)]
        require(set(frames) == set(map(str, grid)), row["id"])
        if "fraction" in ref:
            scores = ref["fraction"]
            require(
                len(scores) == 16
                and all(0 <= x <= 1 and (x * 64).is_integer() for x in scores),
                row["id"],
            )
        else:
            scores = ref["center"]
            require(
                len(ref["center"]) == len(ref["person"]) == 16
                and all(
                    0 <= x <= y <= 1
                    for x, y in zip(ref["center"], ref["person"], strict=True)
                ),
                row["id"],
            )
        answer = []
        for threshold, width, starts in (
            (0.5, 4, [0, 4, 8, 12]),
            (0.75, 8, [0, 4, 8]),
            (0.3, 4, [0, 2, 4, 6, 8, 10, 12]),
        ):
            answer.append(
                [
                    next(
                        (
                            grid[i]
                            for i in range(j, j + width)
                            if scores[i] >= threshold
                        ),
                        None,
                    )
                    for j in starts
                ]
            )
        ids = {i for a in answer for i in a if i is not None}
    else:
        answer = {}
        ids = set()
        for arm in ("left", "right"):
            opening, closing = ref[arm + "_open"], ref[arm + "_close"]
            require(not set(opening).intersection(closing), row["id"])
            for tag, events in (("_open", opening), ("_close", closing)):
                require(events == sorted(set(events)), row["id"])
                answer[arm + tag] = events
                ids.update(t for event in events for t in [event - 1, event])
            answer[arm + "_cycles"] = []
            for i in opening:
                choices = [k for k in closing if i < k <= i + 100]
                if choices:
                    answer[arm + "_cycles"].append([i, min(choices)])
        require(set(map(str, ids)) == set(frames), row["id"])
        for i in ids:
            _, ts, dt = frames[str(i)]
            require(abs(ts - i / 50) < 1e-6 and abs(dt - 0.02) < 1e-6, row["id"])
    evidence = {i: frames[str(i)] for i in ids}
    wire = json.dumps(
        [answer, evidence], sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    return answer, len(ids), hashlib.sha256(wire).hexdigest()


def verify_run(lines, domain, rows, reference):
    methods = (
        ["stream", "framequery"]
        if domain == "robot"
        else ["stream", "wave", "framequery"]
    )
    source = "warehouse" if domain == "patch" else domain
    totals = {m: [] for m in methods}
    it = iter(lines)
    environment = None
    for trial in range(2):
        for m in methods if not trial else methods[::-1]:
            entry = next(it)
            require(
                (entry["trial"], entry["domain"], entry["method"])
                == (trial, domain, m),
                m,
            )
            config = (entry["torch"], entry["torchcodec"], entry["cpus"])
            if environment is None:
                environment = config
            require(
                0 <= entry["setup_s"] < math.inf
                and len(set(entry["cpus"])) == 2
                and config == environment,
                m,
            )
            require(
                entry["weights"]
                == (
                    "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"
                    if domain == "warehouse"
                    else None
                ),
                m,
            )
            t = Counter(seconds=entry["setup_s"], open_s=entry["setup_s"])
            for key, row in rows.items():
                if row["domain"] != source:
                    continue
                x = next(it)
                require((x["trial"], x["method"], x["source"]) == (trial, m, key), key)
                answer, count, digest = expected(row, reference[key])
                require(
                    (x["answer"], x["evidence"], x["sha256"])
                    == (answer, count, digest),
                    key,
                )
                require(0 <= x["open_s"] <= x["seconds"] < math.inf, key)
                if source == "warehouse":
                    require(count <= x["decoded"] <= 16, key)
                    require(
                        x["inferred"] == (0 if domain == "patch" else x["decoded"]), key
                    )
                    require(m != "stream" or x["decoded"] == 16, key)
                else:
                    require(x["decoded"] == count and x["inferred"] == 0, key)
                for field in ("seconds", "open_s", "decoded", "inferred", "evidence"):
                    t[field] += x[field]
            totals[m].append(t)
    require(next(it, None) is None, "extra records")
    return totals


def table(results):
    summed = {m: a + b for m, (a, b) in results.items()}
    best = min(r["seconds"] for m, r in summed.items() if m != "framequery")
    print(
        "| Method | Run 1 s | Run 2 s | Total s | Open + setup s | Decoded IDs | Model inputs | Evidence IDs |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m, t in summed.items():
        a, b = results[m]
        print(
            f"| {m} | {a['seconds']:.3f} | {b['seconds']:.3f} | {t['seconds']:.3f} | {t['open_s']:.3f} | {t['decoded']} | {t['inferred']} | {t['evidence']} |"
        )
    q = summed["framequery"]
    print(
        f"\nFastest cached control / FrameQuery **{best / q['seconds']:.3f}×**. At the measured FrameQuery setup and open cost, even free query execution would cap this ratio at {best / q['open_s']:.2f}×.\n"
    )
    return best, q["seconds"]


def accuracy(ref, labels, rows):
    for q in ("person", "center"):
        pairs = []
        for name, clip in labels.items():
            key = "warehouse/" + name
            require(
                clip["frames"]
                == [(2 * i + 1) * rows[key]["frames"] // 32 for i in range(16)],
                key,
            )
            uncertain = set(clip["uncertain" if q == "person" else "center_uncertain"])
            pairs.extend(
                (y, p >= 0.5, i not in uncertain)
                for i, (y, p) in enumerate(zip(clip[q], ref[key][q], strict=True))
            )

        def show(title, p):
            gold = sum(y for y, _ in p)
            tp = sum(y and x for y, x in p)
            fp = sum(not y and x for y, x in p)
            alarms = f"{fp}/{len(p) - gold}" if len(p) > gold else "no negatives"
            print(f"| {title} | {len(p)} | {tp}/{gold} | {alarms} | {tp / gold:.1%} |")

        show(q, [(y, p) for y, p, _ in pairs])
        show(q + " excluding uncertain", [(y, p) for y, p, ok in pairs if ok])
        if q == "center":
            show(
                "center, four-sample windows",
                [
                    (
                        any(x[0] for x in pairs[i : i + 4]),
                        any(x[1] for x in pairs[i : i + 4]),
                    )
                    for i in range(0, len(pairs), 4)
                ],
            )


def replay(ref, strong):
    """Count possible probes with all scores known. No wall-clock assumptions."""
    print("## Can a cheaper detector screen the expensive one?\n")
    print(
        "Offline replay over 48 disjoint windows in the original 12 industrial recordings. Ask whether **any** sample passes Faster R-CNN at 0.5 in the center. This changes the query from earliest to existence. Counts exclude the cost of obtaining the cheaper scores and are not speedups.\n"
    )
    print(
        "| Strategy | Faster R-CNN inputs | Positive windows found |\n|---|---:|---:|"
    )
    totals = Counter()
    for k, row in strong.items():
        low = ref[k]["center"]
        for j in range(0, 16, 4):
            ids = list(range(j, j + 4))
            ranked = sorted(ids, key=lambda i: -low[i])
            eligible = {i for i in ids if row["center"][i] >= 0.5}
            totals["gold"] += bool(eligible)
            for strategy, order in (
                ("chronological", ids),
                ("ranked", ranked),
                ("filtered", [i for i in ranked if low[i] >= 0.5]),
            ):
                for i in order:
                    totals[strategy] += 1
                    if i in eligible:
                        totals[strategy + " hits"] += 1
                        break
    gold = totals["gold"]
    print(f"| Exhaustive | {len(strong) * 16} | {gold}/{gold} |")
    for strategy, title in (
        ("chronological", "Chronological until hit"),
        ("ranked", "SSDLite priority with fallback"),
        ("filtered", "Drop SSDLite scores below 0.5"),
    ):
        hits = totals[strategy + " hits"]
        require(strategy == "filtered" or hits == gold, strategy)
        print(f"| {title} | {totals[strategy]} | {hits}/{gold} |")


def suite(root, rows, ref, title, suffix=""):
    require(rows.keys() == ref.keys(), title)
    print(f"## {title}\n")
    robots = [r for r in rows.values() if r["domain"] == "robot"]
    events = [expected(r, ref[r["id"]])[0] for r in robots]
    count = sum(
        len(v) for e in events for k, v in e.items() if not k.endswith("cycles")
    )
    times = sum(
        len(set().union(*(v for k, v in e.items() if not k.endswith("cycles"))))
        for e in events
    )
    cycles = sum(len(v) for e in events for k, v in e.items() if k.endswith("cycles"))
    warehouses = [r for r in rows.values() if r["domain"] == "warehouse"]
    windows = len(warehouses) * 14
    positives = sum(
        i is not None
        for row in warehouses
        for group in expected(row, ref[row["id"]])[0]
        for i in group
    )
    ids = sum(len(ref[r["id"]]["frames"]) for r in robots)
    print(
        f"{len(warehouses)} industrial recordings and {len(robots)} robot episodes, {sum(r['frames'] for r in rows.values()):,} source frames. All methods matched the exhaustive reference on {positives} positive and {windows - positives} negative warehouse windows, {count} arm transitions at {times} ticks, {cycles} open-to-close sequences and {ids} robot evidence frames.\n"
    )
    totals = []
    for domain in ("warehouse", "robot"):
        path = root / f"optimizer_{domain}{suffix}.jsonl"
        result = verify_run(
            map(json.loads, path.read_text().splitlines()), domain, rows, ref
        )
        print(f"### {domain.title()}\n")
        totals.append(table(result))
    base, query = map(sum, zip(*totals, strict=True))
    print(
        f"Combined with the best complete control per domain, {base:.3f} s / {query:.3f} s = **{base / query:.3f}×**.\n"
    )


def report(root):
    rows = {r["id"]: r for r in load(".")}
    ref = json.loads((root / "optimizer_oracle.json").read_text())
    labels = json.loads((HERE / "optimizer_labels.json").read_text())["clips"]
    require(len(ref) == len(rows) == 30 and ref.keys() == rows.keys(), "sources")
    more = {r["id"]: r for r in load(".", confirm=True)}
    require(len(more) == 10 and not more.keys() & rows.keys(), "held-out IDs")
    all_rows = list(rows.values()) + list(more.values())
    for key in ("sha256", "telemetry_sha256"):
        hashes = [r[key] for r in all_rows if key in r]
        require(len(set(hashes)) == len(hashes), key)
    confirm = root / "confirmation"
    final = json.loads((confirm / "optimizer_oracle.json").read_text())
    print("# Window optimizer measurements\n")
    print(
        "Ratios divide the faster cached TorchCodec control by FrameQuery. Above 1× favors FrameQuery. We verified answers, returned frame IDs, RGB hashes, timestamps and durations. Warehouse results cover the 16-sample grid per recording. Robot queries cover every telemetry tick.\n"
    )
    print(
        "Times include source verification, decoder and applicable model setup. Tables sum two sweeps in opposite method order. Decoded IDs count materialized frames, excluding internal codec work. The stream control batches sorted misses. The wave control probes one ID per unresolved window.\n"
    )
    suite(confirm, more, final, "Fresh recordings after freezing the optimizer")
    suite(root, rows, ref, "Revised scheduling on the original recordings")
    suite(root, rows, ref, "Pilot with round-based probes", "_pilot")
    print("## Additional model-free warehouse test\n")
    patch = json.loads((root / "optimizer_patch_oracle.json").read_text())
    require(set(patch) == {"warehouse/" + k for k in labels}, "patch sources")
    hit_count = 0
    for key, v in patch.items():
        require(v["frames"] == ref[key]["frames"], key)
        hit_count += sum(
            i is not None for group in expected(rows[key], v)[0] for i in group
        )
    print(
        f"Near-white patch coverage. All methods matched the independent NumPy calculation on {hit_count} positive and {len(labels) * 14 - hit_count} negative windows. Separate exploratory workload on the same videos.\n"
    )
    table(
        verify_run(
            map(json.loads, (root / "optimizer_patch.jsonl").read_text().splitlines()),
            "patch",
            rows,
            patch,
        )
    )
    fresh_labels = json.loads(
        (HERE / "confirmation" / "optimizer_labels.json").read_text()
    )["clips"]
    print("## Person detection quality at a fixed 0.5 threshold\n")
    print(
        "One blinded visual annotation pass per set by a language-model reviewer, without human adjudication. The center zone is the middle third of the frame width. Detectors see full images. The four-sample window test is the first of three investigations. SSDLite supplied the timed predicate. Faster R-CNN is a separate accuracy check. These estimates do not establish general person recall or task success.\n"
    )
    quality(confirm, more, final, fresh_labels, "Fresh recordings")
    quality(root, rows, ref, labels, "Original recordings")
    replay(ref, json.loads((root / "optimizer_strong.json").read_text()))


def quality(root, rows, ref, labels, title):
    require(
        {"warehouse/" + k for k in labels}
        == {k for k in rows if k.startswith("warehouse/")},
        title,
    )
    for clip in labels.values():
        require(
            len(clip["person"]) == len(clip["center"]) == 16
            and all(
                0 <= c <= p <= 1
                for c, p in zip(clip["center"], clip["person"], strict=True)
            ),
            title,
        )
        for k in ("uncertain", "center_uncertain"):
            require(set(clip[k]) <= set(range(16)), title)
    strong = json.loads((root / "optimizer_strong.json").read_text())
    for name, results in (
        ("SSDLite", ref),
        ("Faster R-CNN", strong),
    ):
        if results is not ref:
            require(set(results) == {"warehouse/" + k for k in labels}, name)
            for key, v in results.items():
                require(v["frames"] == ref[key]["frames"], key)
                expected(rows[key], v)
        print(f"### {title}, {name}\n")
        print(
            "| Target | Units | Found / positive | False alarms / negative | Recall |\n|---|---:|---:|---:|---:|"
        )
        accuracy(results, labels, rows)
        positive = correct = 0
        for name, clip in labels.items():
            for j in range(0, 16, 4):
                grid = range(j, j + 4)
                gold = next((i for i in grid if clip["center"][i]), None)
                if gold is not None:
                    positive += 1
                    found = next(
                        (
                            i
                            for i in grid
                            if results["warehouse/" + name]["center"][i] >= 0.5
                        ),
                        None,
                    )
                    correct += gold == found
        print(
            f"\nCorrect earliest labeled sample in {correct}/{positive} positive four-sample windows.\n"
        )


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else EVIDENCE)
