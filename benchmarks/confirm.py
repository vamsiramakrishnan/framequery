"""Compare a fresh and a resident exact query with an equally preindexed TorchCodec implementation."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import av
import framequery as fq
import numpy as np
from common import BATCH, NAMES, Detector, baseline, configure


def build_signals(path):
    sums = []
    with av.open(str(path)) as inp:
        stream = inp.streams.video[0]
        stream.codec_context.thread_count = 1
        prev = None
        for frame in inp.decode(stream):
            p = frame.planes[0]
            y = (
                np.frombuffer(p, dtype=np.uint8)
                .reshape(frame.height, p.line_size)[:, : frame.width]
                .astype(np.int16)
            )
            if prev is not None:
                sums.append(np.abs(y - prev).sum())
            prev = y
    return np.asarray(sums), frame.width * frame.height


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("inputs", type=Path)
    args = arg.parse_args()
    configure()
    model = Detector()
    root = Path(__file__).resolve().parents[1] / "evidence"
    refs = {
        r["name"]: r
        for r in map(json.loads, (root / "dense.jsonl").read_text().splitlines())
        if r["trial"] == 1
    }
    for name in NAMES:
        entry = refs[name]
        assert entry["identity"] == model.identity()
        src = args.inputs / (name + ".mp4")
        assert entry["source"] == hashlib.sha256(src.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            t = time.perf_counter()
            signal, area = build_signals(src)
            manual_build = time.perf_counter() - t
            ready = fq.Session(Path(tmp) / "hot", detector=model, batch_size=BATCH)
            ready.indexes.open(src)
            plans = ["first", "hot", "manual_hot"]
            for th in (8, 4):
                expected_ids = (1 + np.flatnonzero(signal >= th * area)).tolist()
                expected = [q for q in entry["rows"] if q["frame"] in expected_ids]
                assert ready.scan(src).changed(th).frame_indices() == expected_ids
                for trial in range(3):
                    for kind in plans[trial:] + plans[:trial]:
                        t = time.perf_counter()
                        if kind == "manual_hot":
                            ids = (1 + np.flatnonzero(signal >= th * area)).tolist()
                            rows = baseline(src, model, ids) if ids else []
                        else:
                            session = (
                                fq.Session(
                                    Path(tmp) / f"new-{trial}-{th}",
                                    detector=model,
                                    batch_size=BATCH,
                                )
                                if kind == "first"
                                else ready
                            )
                            rows = session.scan(src).changed(th).collect()
                        elapsed = time.perf_counter() - t
                        assert rows == expected, (name, kind, th)
                        print(
                            json.dumps(
                                {
                                    "name": name,
                                    "threshold": th,
                                    "kind": kind,
                                    "trial": trial + 1,
                                    "manual_build_s": manual_build,
                                    "wall_s": elapsed,
                                    "ids": expected_ids,
                                    "count": len(rows),
                                    "sha": hashlib.sha256(
                                        json.dumps(rows, sort_keys=True).encode()
                                    ).hexdigest(),
                                }
                            ),
                            flush=True,
                        )


if __name__ == "__main__":
    main()
