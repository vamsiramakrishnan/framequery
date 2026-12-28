"""Investigate six overlapping questions about gripper state across three views."""

import argparse
import asyncio
import json
import tempfile
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from framequery import Corpus, EvidenceCache, Investigator
from framequery.agent import create_server
from gripper import windows
from investigations import HandCache, digest, media, transitions
from mcp.shared.memory import create_connected_server_and_client_session
from multicam import VIEWS

SPAN = 30_000_000
QUESTIONS = [
    (a, b, kind)
    for a, b in [(0, SPAN), (SPAN, 2 * SPAN), (0, 2 * SPAN)]
    for kind in ("rise", "fall")
]


class ClockCache(HandCache):
    """Exploit the verified, gapless 50 Hz grid on this corpus for O(1) frame lookup."""

    def __init__(self, segments, facts):
        super().__init__(segments, None)
        self.event_log = facts

    def events(self, start_us, end_us, kind):
        return [
            r
            for r in self.event_log
            if r["kind"] == kind and start_us <= r["time_us"] < end_us
        ]

    def at_times(self, times_us, *, cameras=None, detect=False, images=False):
        views = [{c: [] for c in VIEWS} for _ in times_us]
        for s in self.sources.values():
            positions = [
                i for i, t in enumerate(times_us) if s.start_us <= t < s.end_us
            ]
            if not positions:
                continue
            frames = [(times_us[i] - s.start_us) // 20_000 for i in positions]
            rows = self.inspect(
                s.start_us,
                s.end_us,
                {s.source_id: frames},
                detect=detect,
                images=images,
            )
            for i, row in zip(positions, rows[s.source_id], strict=True):
                views[i][s.camera].append(
                    dict(row, frame=None, requested_us=times_us[i])
                )
        return views


async def run(root, mode):
    with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
        start = perf_counter()
        segments, files = media(root, "robotics")
        edges = transitions(files)
        facts = [
            {
                "source_id": s.source_id,
                "generation": s.generation,
                "time_us": s.start_us + stamp,
                "kind": "rise" if state else "fall",
            }
            for s in segments
            if s.camera == "high"
            for _, stamp, state in edges[s.source_id.split("-")[0]]
        ]
        if mode == "hand":
            engine = ClockCache(segments, facts)
        else:
            log = Path(directory) / "events.parquet"
            pq.write_table(pa.Table.from_pylist(facts), log)
            corpus = Corpus(directory)
            corpus.publish(segments)
            cache = EvidenceCache(Path(directory) / "receipts", promote_after=1)
            stack.callback(cache.close)
            engine = stack.enter_context(
                Investigator(
                    corpus, site="robotics", cameras=VIEWS, cache=cache, event_log=log
                )
            )
        reports, elapsed = [], []
        async with create_connected_server_and_client_session(
            create_server(engine)
        ) as client:
            await client.list_tools()
            setup = perf_counter() - start

            async def call(tool, **args):
                reply = await client.call_tool(tool, args)
                if reply.isError:
                    raise RuntimeError(reply.content[0].text)
                return reply.structuredContent

            for a, b, kind in QUESTIONS:
                t = perf_counter()
                hits = (await call("events", start_us=a, end_us=b, kind=kind))["events"]
                # Sample the center of a 20 ms display interval to absorb rounding of telemetry.
                times = [r["time_us"] + 10_000 for r in hits]
                views = (await call("views_at", times_us=times))["views"]
                photos = (await call("views_at", times_us=times[:1], images=True))[
                    "views"
                ]
                for stamp, view in zip(times, views, strict=True):
                    for camera in VIEWS:
                        (row,) = view[camera]
                        if abs(row["time_us"] + 10_000 - stamp) > 1:
                            raise ValueError("Camera drift")
                for camera in VIEWS:
                    image = photos[0][camera][0]
                    if (
                        not image["png_base64"]
                        or image["rgb_sha256"] != views[0][camera][0]["rgb_sha256"]
                    ):
                        raise ValueError("Bad photo")
                reports.append([hits, views, photos])
                elapsed.append(perf_counter() - t)

        # Check all six result sets against independent array operations on original telemetry.
        import numpy as np

        gold = []
        for ep, path in files.items():
            frames, _ = windows(path)
            state = np.asarray(
                pq.read_table(path, columns=["observation.state"])[
                    "observation.state"
                ].to_pylist()
            )
            for i in frames:
                direction = "rise" if np.all(state[i, [6, 13]] > 0.5) else "fall"
                gold.append((int(ep[-1]) * SPAN + i * 20_000, direction))
        ids = []
        for (a, b, kind), (hits, _, _) in zip(QUESTIONS, reports, strict=True):
            want = [t for t, k in gold if a <= t < b and k == kind]
            got = [r["time_us"] for r in hits]
            if len(want) != len(got) or any(
                abs(x - y) > 1 for x, y in zip(want, got, strict=True)
            ):
                raise ValueError("Incorrect event selection")
            ids.append(got)
        return {
            "mode": mode,
            "setup_s": setup,
            "investigations_s": elapsed,
            "total_s": setup + sum(elapsed),
            "events_us": ids,
            "report_sha256": digest(reports),
            "stats": engine.stats,
        }


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    reference = None
    for mode in ("hand", "framequery", "framequery", "hand"):
        row = await run(args.root.resolve(), mode)
        if reference and row["report_sha256"] != reference:
            raise ValueError("Different answers")
        reference = row["report_sha256"]
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
