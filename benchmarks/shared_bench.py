"""Compare real models with independent TorchCodec, manual sharing, and FrameQuery."""

import argparse
import gc
import hashlib
import json
import math
import os
import random
import resource
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODES = ("independent", "manual", "framequery")
CASES = ("pair_sparse", "trio_sparse", "trio_dense", "pair_parallel")
NAMES = ("mobile", "shuffle", "detector")


def jobs(case, trial):
    rng = random.Random(1601 + trial)
    return (
        list(range(12))
        if case == "trio_dense"
        else [i + rng.randrange(18) for i in range(0, 240, 20)]
    )


def check(path):
    meta, *rows = map(json.loads, path.read_text().splitlines())
    clips = meta["files"]
    assert meta["kind"] == "setup" and len(clips) == 3 and len(set(clips.values())) == 3
    data = {(r["case"], r["clip"], r["trial"], r["mode"]): r for r in rows}
    assert len(rows) == len(data) == 3 * 3 * len(CASES) * len(MODES)
    checks = 0
    print(
        "case              Independent   Manual  FrameQuery   vs independent  vs manual  CPU saved vs independent"
    )
    for case in CASES:
        comparisons = []
        for clip in clips:
            for t in range(1, 4):
                group = [data[case, clip, t, mode] for mode in MODES]
                for m, r in enumerate(group):
                    assert r["indices"] == jobs(case, t)
                    assert all(
                        0 < r[k] < math.inf for k in ("wall_s", "cpu_s", "open_s")
                    )
                    assert r["output"] == group[0]["output"]
                    assert len(r["output"]) == (4 if case.startswith("pair") else 41)
                    assert all(len(bytes.fromhex(h)) == 32 for h in r["output"])
                    if m:
                        checks += len(r["output"])
                comparisons.append(group)
        times = [
            1000 * statistics.median(g[i]["wall_s"] for g in comparisons)
            for i in range(3)
        ]
        ratios = [
            statistics.median(g[i]["wall_s"] / g[2]["wall_s"] for g in comparisons)
            for i in (0, 1)
        ]
        saving = 1 - sum(g[2]["cpu_s"] for g in comparisons) / sum(
            g[0]["cpu_s"] for g in comparisons
        )
        print(
            f"{case:<16} {times[0]:10.1f} ms {times[1]:6.1f} ms {times[2]:7.1f} ms {ratios[0]:11.2f}x {ratios[1]:10.2f}x {saving:15.1%}"
        )
    print(
        f"{len(rows)} trials, {checks} matching tensor digests including presentation times."
    )
    print("Wall times are pooled medians. Speedups are the medians of paired ratios.")
    print(
        f"Peak process RSS over all modes {max(r['rss_kib'] for r in rows) / 1024:.1f} MiB."
    )


def run(folder):
    import torch
    import torchcodec
    import torchvision
    from framequery.execution import Consumer, iter_shared
    from torchcodec.decoders import VideoDecoder
    from torchvision.models import (
        MobileNet_V3_Small_Weights,
        ShuffleNet_V2_X0_5_Weights,
        mobilenet_v3_small,
        shufflenet_v2_x0_5,
    )
    from torchvision.models.detection import (
        SSDLite320_MobileNet_V3_Large_Weights,
        ssdlite320_mobilenet_v3_large,
    )

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    paths = [folder / f"test{i}.mp4" for i in range(1, 4)]
    weights = [
        MobileNet_V3_Small_Weights.DEFAULT,
        ShuffleNet_V2_X0_5_Weights.DEFAULT,
        SSDLite320_MobileNet_V3_Large_Weights.DEFAULT,
    ]
    builders = [mobilenet_v3_small, shufflenet_v2_x0_5, ssdlite320_mobilenet_v3_large]
    models = [
        fn(weights=w, progress=False).eval()
        for fn, w in zip(builders, weights, strict=True)
    ]
    transform, other = [w.transforms() for w in weights[:2]]
    assert type(transform) is type(other)
    for attr in (
        "crop_size",
        "resize_size",
        "mean",
        "std",
        "interpolation",
        "antialias",
    ):
        assert getattr(transform, attr) == getattr(other, attr)

    def detector(x):
        return models[2](list(x.float().div_(255.0).unbind()))

    def reader(path):
        return VideoDecoder(
            path,
            dimension_order="NCHW",
            device="cpu",
            seek_mode="exact",
            num_ffmpeg_threads=1,
        )

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def digest(t):
        return hashlib.sha256(t.contiguous().numpy()).hexdigest()

    def signatures(out, ids, count):
        signatures = []
        for i, name in enumerate(NAMES[:count]):
            data, stamps = out[name]
            assert all(
                abs(n / 15 - p) < 1e-9
                for n, p in zip(ids, stamps.tolist(), strict=True)
            )
            signatures.append(digest(stamps))
            if i < 2:
                assert data.shape == (len(ids), 1000)
                signatures.append(digest(data))
            else:
                assert len(data) == len(ids)
                for result in data:
                    assert set(result) == {"boxes", "scores", "labels"}
                    signatures.extend(
                        digest(result[k]) for k in ("boxes", "scores", "labels")
                    )
        return signatures

    @torch.inference_mode()
    def independent(dec, i, ids):
        frames = dec.get_frames_at(ids)
        output = (
            models[i]((transform if i == 0 else other)(frames.data))
            if i < 2
            else detector(frames.data)
        )
        return output, frames.pts_seconds

    @torch.inference_mode()
    def classify(i, feed):
        return models[i](feed)

    @torch.inference_mode()
    def measure(path, mode, case, trial, pool):
        gc.collect()
        ids = jobs(case, trial)
        count = 2 if case.startswith("pair") else 3
        t0 = time.perf_counter()
        decs = [reader(path) for _ in range(count if mode == "independent" else 1)]
        open_s = time.perf_counter() - t0
        start = time.perf_counter()
        cpu = time.process_time()
        if mode == "independent":
            if pool is None:
                out = {NAMES[i]: independent(dec, i, ids) for i, dec in enumerate(decs)}
            else:
                fut = [pool.submit(independent, d, i, ids) for i, d in enumerate(decs)]
                out = {NAMES[i]: f.result() for i, f in enumerate(fut)}
        elif mode == "manual":
            frames = decs[0].get_frames_at(ids)
            feed = transform(frames.data)
            if pool is None:
                out = {
                    NAMES[i]: (classify(i, feed), frames.pts_seconds) for i in (0, 1)
                }
            else:
                fut = [pool.submit(classify, i, feed) for i in (0, 1)]
                out = {
                    NAMES[i]: (f.result(), frames.pts_seconds)
                    for i, f in enumerate(fut)
                }
            if count == 3:
                out["detector"] = (detector(frames.data), frames.pts_seconds)
        else:
            consumers = {NAMES[i]: Consumer(ids, models[i], transform) for i in (0, 1)}
            if count == 3:
                consumers["detector"] = Consumer(ids, detector)
            out = {
                b.name: (b.data, b.pts_seconds)
                for b in iter_shared(decs[0], consumers, batch_size=12)
            }
        cpu_s = time.process_time() - cpu
        wall_s = time.perf_counter() - start
        return {
            "clip": path.name,
            "mode": mode,
            "trial": trial,
            "case": case,
            "indices": ids,
            "wall_s": wall_s,
            "cpu_s": cpu_s,
            "open_s": open_s,
            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "output": signatures(out, ids, count),
        }

    print(
        json.dumps(
            {
                "kind": "setup",
                "torch": torch.__version__,
                "vision": torchvision.__version__,
                "codec": torchcodec.__version__,
                "affinity": sorted(os.sched_getaffinity(0)),
                "files": {p.name: sha(p) for p in paths},
                "weights": {
                    w.url: sha(
                        Path(torch.hub.get_dir()) / "checkpoints" / w.url.split("/")[-1]
                    )
                    for w in weights
                },
            }
        ),
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=2) as workers:
        for case in CASES:
            pool = workers if case == "pair_parallel" else None
            if pool:
                torch.set_num_threads(1)
            for mode in MODES:
                measure(paths[0], mode, case, 0, pool)
            for path in paths:
                for t in range(1, 4):
                    ref = None
                    for mode in MODES[t - 1 :] + MODES[: t - 1]:
                        row = measure(path, mode, case, t, pool)
                        if ref is None:
                            ref = row["output"]
                        assert row["output"] == ref, (case, path, t, mode)
                        print(json.dumps(row), flush=True)
                print(case, path.name, file=sys.stderr, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--inputs", type=Path)
    choice.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        check(args.check)
    else:
        run(args.inputs)
