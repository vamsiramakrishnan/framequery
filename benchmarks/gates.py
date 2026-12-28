"""Exact full-screen Y-change predicate. Compare early execution with a manual PyAV pass + TorchCodec."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import av
import framequery as fq
import numpy as np
from common import BATCH, NAMES, THRESHOLDS, Detector, baseline, configure


def scan(path, threshold):
    # Independent reference filter. Evaluate original Y, ignore row padding.
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 1
        prev = None
        ids = []
        for i, f in enumerate(video.decode(stream)):
            plane = f.planes[0]
            curr = (
                np.frombuffer(plane, np.uint8)
                .reshape(f.height, plane.line_size)[:, : f.width]
                .astype(np.int16)
            )
            if prev is not None and np.abs(curr - prev).sum() >= threshold * curr.size:
                ids.append(i)
            prev = curr
    return ids


def run(root, model, refs, paths, cases):
    for t in range(3):
        for name in NAMES[t:] + NAMES[:t]:
            path = paths / f"{name}.mp4"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert refs[name]["source"] == digest
            cache = root / f"{name}-{t}"
            engine = fq.Session(cache, detector=model, batch_size=BATCH)
            start = time.perf_counter()
            _index, status = engine.indexes.open(path)
            build = time.perf_counter() - start
            assert status == "built"
            start = time.perf_counter()
            new = fq.Session(cache, detector=model, batch_size=BATCH)
            _, status = new.indexes.open(path)
            disk = time.perf_counter() - start
            assert status == "disk"
            print(
                json.dumps(
                    {
                        "kind": "index",
                        "name": name,
                        "trial": t + 1,
                        "build_s": build,
                        "reopen_s": disk,
                        "size": engine.indexes.path_for(bytes.fromhex(digest))
                        .stat()
                        .st_size,
                    }
                ),
                flush=True,
            )
            for th in cases:
                if t and th not in (1, 8):
                    continue
                q = engine.scan(path).changed(th)
                ids = q.frame_indices()
                expected = [x for x in refs[name]["rows"] if x["frame"] in ids]
                for mode in (
                    ("rust", "manual")
                    if (t + NAMES.index(name)) % 2 == 0
                    else ("manual", "rust")
                ):
                    start = time.perf_counter()
                    if mode == "rust":
                        rows = q.collect()
                    else:
                        keep = scan(path, th)
                        rows = baseline(path, model, keep) if keep else []
                    wall = time.perf_counter() - start
                    if mode == "manual":
                        assert keep == ids
                    assert rows == expected, (name, th, mode, rows[:1], expected[:1])
                    print(
                        json.dumps(
                            {
                                "kind": mode,
                                "trial": t + 1,
                                "name": name,
                                "threshold": th,
                                "wall_s": wall,
                                "ids": ids,
                                "count": len(rows),
                                "sha": hashlib.sha256(
                                    json.dumps(rows, sort_keys=True).encode()
                                ).hexdigest(),
                            }
                        ),
                        flush=True,
                    )


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("inputs", type=Path)
    args.add_argument("--thresholds", nargs="+", type=float, default=list(THRESHOLDS))
    a = args.parse_args()
    configure()
    detector = Detector()
    rows = (
        (Path(__file__).resolve().parents[1] / "evidence/dense.jsonl")
        .read_text()
        .splitlines()
    )
    refs = {r["name"]: r for r in map(json.loads, rows) if r["trial"] == 1}
    assert all(r["identity"] == detector.identity() for r in refs.values())
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp), detector, refs, a.inputs, a.thresholds)


if __name__ == "__main__":
    main()
