"""Exact nearest-example retrieval. Same cached TorchCodec RGB, native scan or index."""

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path

import torch
from clip_reads import MANIFEST, timed
from framequery import ClipStore


def run(root, record):
    src = root / record["path"]
    if hashlib.sha256(src.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(src)
    with tempfile.TemporaryDirectory(dir=root) as cache:
        store, build = timed(
            lambda: ClipStore.open(src, cache, region=record["region"], build=True)
        )
        idx, setup = timed(store.appearance_index)
        n = len(store)
        # Repeated search with different frame examples, no answer cache.
        for radius, k in [(0, 1), (12, 5)]:
            rng = random.Random(812 + k)
            queries = rng.sample(range(n), 36)
            idx.nearest(n // 2, k, radius, scan=True)
            idx.nearest(n // 2, k, radius)
            for i, q in enumerate(queries):

                def read(scan, q=q, k=k, radius=radius):
                    return idx.nearest(q, k, radius, scan=scan)

                pair = {}
                for mode in [True, False] if i % 2 else [False, True]:
                    pair[mode] = timed(read, mode)
                (want, candidates), baseline = pair[True]
                (got, verified), actual = pair[False]
                if got != want or len(got) != k:
                    raise AssertionError((src, q, got, want))
                yield {
                    "path": record["path"],
                    "frames": n,
                    "build_s": build,
                    "index_s": setup,
                    "query": q,
                    "radius": radius,
                    "k": k,
                    "hits": got,
                    "verified": verified,
                    "candidates": candidates,
                    "scan_s": baseline,
                    "indexed_s": actual,
                }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("files", nargs="*")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for r in reversed(json.loads(MANIFEST.read_text())):
        if args.files and Path(r["path"]).name not in args.files:
            continue
        for row in run(args.root, r):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
