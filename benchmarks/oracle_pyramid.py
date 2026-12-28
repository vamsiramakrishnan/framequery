"""Independently check one complete batch of every search against full RGB."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torchcodec.decoders import VideoDecoder


def check(path, region, n):
    left, top, right, bottom = region
    rgb = np.empty((n, bottom - top, right - left, 3), dtype=np.uint8)
    decoder = VideoDecoder(
        path, dimension_order="NCHW", num_ffmpeg_threads=2, seek_mode="exact"
    )
    if len(decoder) != n:
        raise ValueError("Invalid timeline")
    for start in range(0, n, 12):
        stop = min(start + 12, n)
        batch = decoder.get_frames_in_range(start, stop)
        rgb[start:stop] = (
            batch.data[:, :, top:bottom, left:right].permute(0, 2, 3, 1).numpy()
        )

    yield {"sha256": hashlib.sha256(rgb).hexdigest()}
    for k, radius in [(1, 0), (5, 12)]:
        # Match the first timed block, using no production search or crop code.
        sample = random.Random(9734 + k).sample(range(n), n if k == 1 else min(n, 384))
        answers = []
        distances = np.empty(n, np.int64)
        for i in sample[:24]:
            for start in range(0, n, 8):
                chunk = rgb[start : start + 8]
                diff = np.subtract(chunk, rgb[i], dtype=np.int16)
                np.abs(diff, out=diff)
                distances[start : start + len(chunk)] = diff.sum(axis=(1, 2, 3))
            eligible = [
                (int(d), j) for j, d in enumerate(distances) if abs(j - i) > radius
            ]
            answers.append(sorted(eligible)[:k])
        yield {
            "k": k,
            "queries": len(answers),
            "sha256": hashlib.sha256(json.dumps(answers).encode()).hexdigest(),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("results", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads(Path(__file__).with_name("footage.json").read_text())
    rows = [json.loads(line) for line in args.results.read_text().splitlines()]
    for info in rows:
        if "n" not in info:
            continue
        name = info["path"]
        src = next(r for r in manifest if r["path"] == name)
        path = args.root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != src["sha256"]:
            raise ValueError(name)
        for result in check(path, src["region"], info["n"]):
            expected = info["sha256"]
            if "k" in result:
                row = next(
                    r
                    for r in rows
                    if r["path"] == name
                    and r.get("k") == result["k"]
                    and r["start"] == 0
                )
                expected = row["sha256"]["pyramid"]
            if result["sha256"] != expected:
                raise ValueError((name, result, expected))
            print(json.dumps({"path": name, **result}), flush=True)


if __name__ == "__main__":
    main()
