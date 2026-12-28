"""Matched replay against a single live decoder and a future-aware offline batch."""

import argparse
import hashlib
import json
import random
import statistics
import tempfile
import time
from pathlib import Path


def traces():
    rng = random.Random(611)

    def weave(steps):
        out = []
        for off in steps:
            out.extend(rng.sample([k + off for k in (0, 48, 96, 144)], 4))
        return out

    return {
        "advance": weave([23, 25, 27, 29, 31]),
        "rewind": weave([31, 29, 27, 25, 23]),
        "mixed": weave([24, 26, 28, 26, 24, 21]),
        "random": rng.sample(range(240), 20),
    }


def run(root):
    import torch
    from framequery import Session
    from framequery.execution import open_decoder
    from framequery.reader import VideoReader

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        session = Session(tmp)
        for clip in ("test1.mp4", "test2.mp4", "test3.mp4"):
            path = root / clip
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            start = time.perf_counter()
            idx, _ = session.indexes.open(path)
            build = time.perf_counter() - start
            assert idx.keyframes == [0, 48, 96, 144, 192]
            open_decoder(path).get_frame_at(0)
            for case, ids in traces().items():
                ref = None
                for mode in ("one", "online", "offline"):
                    t = time.perf_counter()
                    if mode == "online":
                        reader = VideoReader(
                            path, session=session, cache_bytes=16 << 20
                        )
                    else:
                        reader = open_decoder(path)
                    setup = time.perf_counter() - t
                    t = time.perf_counter()
                    if mode == "offline":
                        batch = reader.get_frames_at(ids)
                        outputs = [
                            (x, float(p))
                            for x, p in zip(batch.data, batch.pts_seconds, strict=True)
                        ]
                    else:
                        outputs = []
                        for i in ids:
                            f = reader.get_frame_at(i)
                            outputs.append((f.data, f.pts_seconds))
                    elapsed = time.perf_counter() - t
                    sha = hashlib.sha256()
                    for k, (rgb, pts) in zip(ids, outputs, strict=True):
                        assert abs(k / 15 - pts) < 1e-9
                        sha.update(rgb.contiguous().numpy())
                    actual = sha.hexdigest()
                    if ref is None:
                        ref = actual
                    assert ref == actual
                    print(
                        json.dumps(
                            {
                                "source": digest,
                                "clip": clip,
                                "case": case,
                                "ids": ids,
                                "mode": mode,
                                "wall_s": elapsed,
                                "setup_s": setup,
                                "index_build_s": build,
                                "sha": actual,
                                "hits": getattr(reader, "hits", 0),
                                "cache_bytes": getattr(reader, "retained_bytes", 0),
                                "rgb_frames": getattr(reader, "decoded", len(ids)),
                            }
                        ),
                        flush=True,
                    )
                    del reader, outputs


def check(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    assert len(rows) == 36
    print(
        "Trace     one_ms  online_ms offline_ms  median paired speedup  cache hits per clip"
    )
    for case, ids in traces().items():
        groups = []
        for clip in ("test1.mp4", "test2.mp4", "test3.mp4"):
            group = [r for r in rows if r["case"] == case and r["clip"] == clip]
            assert [x["mode"] for x in group] == ["one", "online", "offline"]
            assert len({(x["sha"], x["source"]) for x in group}) == 1
            assert all(x["ids"] == ids and x["cache_bytes"] <= 16 << 20 for x in group)
            groups.append(group)
        times = [
            1000 * statistics.median(g[i]["wall_s"] for g in groups) for i in range(3)
        ]
        ratio = statistics.median(g[0]["wall_s"] / g[1]["wall_s"] for g in groups)
        print(
            f"{case:8s} {times[0]:7.1f} {times[1]:9.1f} {times[2]:10.1f} {ratio:21.2f}x {groups[0][1]['hits']:12d}/{len(ids)}"
        )
    print(
        "Median index construction, milliseconds",
        round(statistics.median(r["index_build_s"] for r in rows) * 1000, 1),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    (check if args.check else run)(args.path)
