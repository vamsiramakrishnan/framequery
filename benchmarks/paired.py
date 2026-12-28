"""Single-host paired benchmark of the nonempty high-change clip. Run from an installed wheel."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from common import BATCH, Detector, baseline, configure, decoder
from confirm import build_signals
from framequery import Session
from gates import scan


def sha(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def batch_hashes(chunks):
    rgb = hashlib.sha256()
    pts = []
    for _, fb in chunks:
        rgb.update(fb.data.contiguous().numpy())
        pts.extend(fb.pts_seconds.tolist())
    return rgb.hexdigest(), pts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    path = args.path.resolve()
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "26030565dfc44e0af94312740cbeb4bf39211b2f39e4a1f0518e9a45a5b23110"
    )
    configure()
    detector = Detector()
    refs = list(
        map(
            json.loads,
            (Path(__file__).resolve().parents[1] / "evidence/dense.jsonl")
            .read_text()
            .splitlines(),
        )
    )
    ref = next(r for r in refs if r["name"] == "test2")
    assert detector.identity() == ref["identity"]
    signal, area = build_signals(path)
    ids = (np.flatnonzero(signal >= 8 * area) + 1).tolist()
    keep = set(ids)
    expected = [r for r in ref["rows"] if r["frame"] in keep]
    assert len(ids) == 16 and len(expected) == 27
    with TemporaryDirectory() as tmp:
        warm = Session(Path(tmp) / "warm", detector=detector, batch_size=BATCH)
        query = warm.scan(path).changed(8)
        assert query.frame_indices() == ids
        rawref = batch_hashes(query.batches())
        modes = ["dense", "cold", "manual_first", "warm", "manual_warm"]
        for trial in range(3):
            for mode in modes[2 * trial :] + modes[: 2 * trial]:
                t = perf_counter()
                if mode == "dense":
                    # Give dense the mask free. This makes the reported speedup conservative.
                    rows = [r for r in baseline(path, detector) if r["frame"] in keep]
                elif mode == "manual_first":
                    selected = scan(path, 8)
                    rows = baseline(path, detector, selected)
                elif mode == "manual_warm":
                    selected = (np.flatnonzero(signal >= 8 * area) + 1).tolist()
                    rows = baseline(path, detector, selected)
                elif mode == "cold":
                    new = Session(
                        Path(tmp) / f"run-{trial}", detector=detector, batch_size=BATCH
                    )
                    rows = new.scan(path).changed(8).collect()
                else:
                    rows = query.collect()
                elapsed = perf_counter() - t
                assert rows == expected
                if mode.startswith("manual"):
                    assert selected == ids
                print(
                    json.dumps(
                        {
                            "trial": trial + 1,
                            "mode": mode,
                            "wall_s": elapsed,
                            "count": len(rows),
                            "sha": sha(rows),
                        }
                    ),
                    flush=True,
                )
        for trial in range(9):
            for mode in ["raw_tc", "raw_fq"] if trial % 2 else ["raw_fq", "raw_tc"]:
                start = perf_counter()
                if mode == "raw_tc":
                    direct = decoder(path)
                    chunks = [
                        (group, direct.get_frames_at(group))
                        for group in (ids[:BATCH], ids[BATCH:])
                    ]
                else:
                    chunks = list(query.batches())
                wall = perf_counter() - start
                digest, pts = batch_hashes(chunks)
                assert (digest, pts) == rawref
                print(
                    json.dumps(
                        {
                            "trial": trial + 1,
                            "mode": mode,
                            "wall_s": wall,
                            "count": len(pts),
                            "sha": digest,
                            "pts": pts,
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
