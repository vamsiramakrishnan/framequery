"""Reconcile archived MCP and Qwen receipts without importing any model libraries."""

import argparse
import ast
import json
import math
import re
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
MODES = ("hand", "framequery")
SSD, RCNN = "ssdlite320_mobilenet_v3_large", "fasterrcnn_resnet50_fpn_v2"


def read(root, name):
    return [
        json.loads(line) for line in (root / f"{name}.jsonl").read_text().splitlines()
    ]


def check(valid, detail):
    if not valid:
        raise ValueError(f"Invalid {detail}")


def seconds(values):
    check(
        all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in values),
        "timer",
    )


def gold(root):
    labels = json.loads((HERE / "receiving_labels.json").read_text())
    ids = labels["positive_sample_indices"]
    check(
        labels["sample_count"] == 41
        and ids == sorted(set(ids))
        and len(ids) == 24
        and set(ids) <= set(range(41)),
        "warehouse labels",
    )
    episodes = {}
    for row in read(root, "gripper"):
        ep, events = Path(row["source"]).stem, row["events"]
        check(
            episodes.setdefault(ep, events) == events
            and len(events) == 8
            and events == sorted(set(events)),
            "gripper oracle",
        )
    check(set(episodes) == {"episode0", "episode1"}, "episodes")
    return {
        "receiving": ids,
        "robotics": [[ep, i] for ep in sorted(episodes) for i in episodes[ep]],
    }


def trial(row, truth, reports, detector=SSD, runs=3):
    case, mode = row["case"], row["mode"]
    dock = case == "receiving"
    times, setup = row["investigations_s"], row["setup_s"]
    seconds([setup, *times, row["total_s"]])
    check(
        len(times) == runs and math.isclose(row["total_s"], setup + sum(times)),
        "session total",
    )
    frames, images = (41, 1) if dock else (384, 6)
    check((row["frames"], row["images"]) == (frames, images), "frame counts")
    stats = row["stats"]
    check(
        stats["decoded"] == frames + (images if mode == "framequery" else 0)
        and stats["decoded"] + stats["reused"] == (frames + images) * runs
        and stats["opened"] == images
        and stats["inferred"] == (frames if dock else 0),
        "work counters",
    )
    model = row["model"]
    check(
        (
            model["model"] == detector
            and model["pipeline"]["threshold"] == 0.5
            and model["pipeline"]["batch_size"] == 8
        )
        if dock
        else model is None,
        "detector",
    )
    check(row["truth"] == truth[case], "gold IDs")
    found = row["found"]
    if dock:
        check(all(type(i) is int and 0 <= i < 41 for i in found), "warehouse IDs")
    else:
        check(
            all(
                ep in ("episode0", "episode1") and type(i) is int and 0 <= i < 1500
                for ep, i in found
            ),
            "robotics IDs",
        )
    predicted = {json.dumps(i) for i in found}
    check(len(predicted) == len(found), "duplicate findings")
    sha = row["report_sha256"]
    result = (sha, model, found)
    check(
        re.fullmatch("[0-9a-f]{64}", sha)
        and reports.setdefault((case, detector), result) == result,
        "report parity",
    )
    tp = len(predicted.intersection(map(json.dumps, truth[case])))
    return f"{tp}/{len(truth[case])}", f"{tp}/{len(found)}" if found else "—"


def overview(rows, truth, reports, detector=SSD):
    cases, repeats = (tuple(truth), 3) if detector == SSD else (("receiving",), 1)
    expected = {(c, m, n) for c in cases for m in MODES for n in range(repeats)}
    check(
        len(rows) == len(expected)
        and {(r["case"], r["mode"], r["repeat"]) for r in rows} == expected,
        "trial coverage",
    )
    totals = [0.0, 0.0]
    for case in cases:
        times = []
        for i, mode in enumerate(MODES):
            group = [r for r in rows if (r["case"], r["mode"]) == (case, mode)]
            for r in group:
                recall, precision = trial(r, truth, reports, detector)
            cold = median(r["setup_s"] + r["investigations_s"][0] for r in group)
            warm = median(t for r in group for t in r["investigations_s"][1:])
            total = sum(r["total_s"] for r in group)
            totals[i] += total
            times.append((cold, 1000 * warm, total))
        name = (
            "Robotics"
            if case == "robotics"
            else ("Receiving SSDLite" if detector == SSD else "Receiving Faster R-CNN")
        )
        print(
            f"| {name} | {repeats} | {recall} | {precision} | "
            + " | ".join(f"{x:.3f} / {y:.3f}" for x, y in zip(*times, strict=True))
            + f" | {times[0][2] / times[1][2]:.3f}× |"
        )
    return totals


def routing(root, truth, reports):
    # Read literal prompts and model identities without importing torch or transformers.
    constants = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in ast.parse((HERE / "routed.py").read_text()).body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in {"QUESTIONS", "REVISION", "WEIGHTS"}
    }
    forward, reverse = read(root, "routed"), read(root, "routed_reverse")
    check(tuple(r["mode"] for r in forward) == MODES, "forward run order")
    check(tuple(r["mode"] for r in reverse) == MODES[::-1], "reverse run order")
    reference = []
    observations = {m: [] for m in MODES}
    for row in forward + reverse:
        routes, load = row["routes"], row["load_s"]
        check(
            row["model_revision"] == constants["REVISION"]
            and row["weights"] == constants["WEIGHTS"]
            and len(routes) == 8,
            "router identity",
        )
        seconds([load, *[r["route_s"] for r in routes]])
        decisions = []
        for i, (r, prompt) in enumerate(
            zip(routes, constants["QUESTIONS"], strict=True)
        ):
            check(
                (r["gold"], r["question"]) == prompt and ("result" in r) == (i < 2),
                "question or execution",
            )
            a, b = r["ab"], r["ba"]
            check(
                math.isfinite(a)
                and math.isfinite(b)
                and r["raw"] == ("receiving" if a >= 0 else "robotics")
                and r["selected"] == ("receiving" if a >= b else "robotics"),
                "route scoring",
            )
            decisions.append((r["raw"], r["selected"]))
            if i < 2:
                t = r["result"]
                check(
                    (t["mode"], t["case"], t["repeat"])
                    == (row["mode"], r["selected"], 0),
                    "executed path",
                )
                trial(t, truth, reports, runs=1)
        check(not reference or decisions == reference, "paired routing decisions")
        reference = decisions
        first = sum(r["route_s"] for r in routes[:2])
        rest = sum(r["route_s"] for r in routes[2:])
        work = sum(r["result"]["total_s"] for r in routes[:2])
        observations[row["mode"]].append((load, first, work, rest))
    raw, paired = (
        sum(r[key] == r["gold"] for r in routes) for key in ("raw", "selected")
    )
    executed = sum(r["selected"] == r["gold"] for r in routes[:2])
    print(
        f"Qwen2.5-0.5B-Instruct chose the right tool for {raw}/8 prompts in the original tool order and {paired}/8 when scoring both orders. Decisions agreed across all runs. Only the first two prompts executed investigations, with {executed}/2 correctly routed.\n"
    )
    print(
        "Seconds sum two fresh starts per backend, [cached TorchCodec first](routed.jsonl) then [FrameQuery first](routed_reverse.jsonl).\n"
    )
    print(
        "| Backend | Model load | Route executed prompts | Execute | End to end | Other routes | All timed work |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    totals = []
    for mode, samples in observations.items():
        load, first, work, rest = map(sum, zip(*samples, strict=True))
        total = load + first + work
        totals.append(total)
        name = "Cached TorchCodec" if mode == "hand" else "FrameQuery"
        print(
            f"| {name} | {load:.3f} | {first:.3f} | {work:.3f} | {total:.3f} | {rest:.3f} | {total + rest:.3f} |"
        )
    print(
        f"\nThe executed prompts including model load gave {totals[0] / totals[1]:.3f}×. End-to-end totals exclude the six routing-only prompts."
    )


def event_replay(root, truth):
    rows = read(root, "event_replay")
    check([r["mode"] for r in rows] == [*MODES, *MODES[::-1]], "event order")
    expected = [int(ep[-1]) * 30_000_000 + i * 20_000 for ep, i in truth["robotics"]]
    totals = dict.fromkeys(MODES, 0.0)
    for row in rows:
        setup, times = row["setup_s"], row["investigations_s"]
        seconds([setup, *times, row["total_s"]])
        check(
            len(times) == 6 and math.isclose(setup + sum(times), row["total_s"]),
            "event timers",
        )
        groups = row["events_us"]
        check(
            list(map(len, groups)) == [4, 4, 4, 4, 8, 8]
            and groups[4] == groups[0] + groups[2]
            and groups[5] == groups[1] + groups[3]
            and all(
                abs(x - y) <= 1
                for x, y in zip(sorted(groups[4] + groups[5]), expected, strict=True)
            ),
            "event times",
        )
        check(
            row["events_us"] == rows[0]["events_us"]
            and row["report_sha256"] == rows[0]["report_sha256"]
            and re.fullmatch("[0-9a-f]{64}", row["report_sha256"]),
            "event report parity",
        )
        totals[row["mode"]] += row["total_s"]
    hand, fq = totals.values()
    print("## Overlapping telemetry queries\n")
    print(
        f"Six [event queries](event_replay.jsonl) per start, two starts per backend. "
        f"Both returned matching views for 16/16 transitions. Totals including setup were "
        f"{hand:.3f} / {fq:.3f} s ({hand / fq:.3f}×).\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=HERE.parent / "evidence")
    root = parser.parse_args().root
    truth, reports = gold(root), {}
    print("# Agent investigations\n")
    print(
        "Times show cached TorchCodec / FrameQuery. Cold includes setup and the first investigation. Warm pools the next two calls per start. Both are medians. Totals include every start. Higher than 1× favors FrameQuery.\n"
    )
    print(
        "| Case | Starts per backend | Recall | Precision | Cold s | Warm ms | Total s | Ratio |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    a, b = overview(read(root, "investigations"), truth, reports)
    overview(read(root, "receiving_rcnn"), truth, reports, RCNN)
    print(
        f"\nPrimary MCP workloads took {a:.3f} / {b:.3f} s ({a / b:.3f}×). The single-start Faster R-CNN comparison is exploratory and excluded from this total.\n"
    )
    print(
        "[Primary](investigations.jsonl) and [exploratory](receiving_rcnn.jsonl) report digests match between backends within each task and model. Scores count distinct [sample labels](../benchmarks/receiving_labels.json) or [gripper transitions](gripper.jsonl) once, regardless of replay count. Robotics checks telemetry alignment across cameras.\n"
    )
    event_replay(root, truth)
    print("## Local Qwen router\n")
    routing(root, truth, reports)


if __name__ == "__main__":
    main()
