"""Run paired exact ROI reads and fixed-model queries, with and without resident data."""

import argparse
import hashlib
import json
import random
import tempfile
from collections import OrderedDict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision
from framequery import ClipStore
from torchcodec import FrameBatch
from torchcodec.decoders import VideoDecoder
from torchcodec.transforms import CenterCrop

MANIFEST = Path(__file__).with_name("footage.json")


def timed(fn, *args):
    t = perf_counter()
    x = fn(*args)
    return x, perf_counter() - t


def digest(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.numpy())
    return h.hexdigest()


def arrays(fb):
    return fb.data, fb.pts_seconds, fb.duration_seconds


def extractor(path, region, threads=2, native=False):
    l, t, r, b = region
    d = VideoDecoder(
        path,
        num_ffmpeg_threads=threads,
        dimension_order="NHWC",
        seek_mode="exact",
        transforms=[CenterCrop([b - t, r - l])] if native else None,
    )

    def get(ids):
        seq = ids[-1] - ids[0] + 1 == len(ids) and all(
            i == ids[0] + j for j, i in enumerate(ids)
        )
        fb = d.get_frames_in_range(ids[0], ids[-1] + 1) if seq else d.get_frames_at(ids)
        if native:
            return fb
        return FrameBatch(
            fb.data[:, t:b, l:r].contiguous(), fb.pts_seconds, fb.duration_seconds
        )

    return d, get


def lru(reader, capacity):
    frames = OrderedDict()

    def get(ids):
        missing = sorted(set(ids).difference(frames))
        if len(missing) == len(ids) and ids == missing:
            fb = reader(ids)
            for i, row in zip(ids, zip(*arrays(fb), strict=True), strict=True):
                frames[i] = row
        else:
            if missing:
                frames.update(
                    zip(
                        missing, zip(*arrays(reader(missing)), strict=True), strict=True
                    )
                )
            fb = FrameBatch(
                *(torch.stack(v) for v in zip(*(frames[i] for i in ids), strict=True))
            )
        for i in ids:
            frames.move_to_end(i)
        while len(frames) > capacity:
            frames.popitem(last=False)
        return fb

    return get


def resident(reader, n):
    data = np.empty((n, 224, 224, 3), dtype=np.uint8)
    times = np.empty((2, n), dtype=np.float64)
    for i in range(0, n, 12):
        j = min(i + 12, n)
        fb = reader(list(range(i, j)))
        data[i:j] = fb.data.numpy()
        times[0, i:j] = fb.pts_seconds.numpy()
        times[1, i:j] = fb.duration_seconds.numpy()

    def get(ids):
        ix = np.asarray(ids, dtype=np.intp)
        return FrameBatch(*(torch.from_numpy(a[ix]) for a in (data, *times)))

    return get


def trial(read, requests, model=None):
    elapsed = []
    h = hashlib.sha256()
    for ids in requests:
        start = perf_counter()
        fb = read(ids)
        out = model(fb.data) if model is not None else None
        elapsed.append(perf_counter() - start)
        h.update(bytes.fromhex(digest(*arrays(fb))))
        if out is not None:
            h.update(bytes.fromhex(digest(out)))
        del fb, out
    return elapsed, h.hexdigest()


def benchmark(root, record, cache, model):
    src = root / record["path"]
    if hashlib.sha256(src.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(src)
    region = tuple(record["region"])
    (dec, read), setup = timed(extractor, src, region)
    n = len(dec)
    center = region[:2] == (
        dec.metadata.width // 2 - 112,
        dec.metadata.height // 2 - 112,
    )
    readers = {"tc2": read, "tc1": extractor(src, region, 1)[1]}
    if center:
        readers["tc_crop"] = extractor(src, region, 2, True)[1]
    for reader in readers.values():
        reader([0, 1, 2, 3])
    readers["tc_lru"] = lru(
        extractor(src, region, 2, center)[1], (32 << 20) // (224 * 224 * 3)
    )
    store, build = timed(lambda: ClipStore.open(src, cache, region=region, build=True))
    store_bytes = store.path.stat().st_size
    del store
    store, reopen = timed(lambda: ClipStore.open(src, cache, region=region))
    readers["store"] = store.get_frames_at
    # Independent full-timeline RGB control. Use the native center crop where possible.
    (_, control), open_s = timed(extractor, src, region, 2, center)
    readers["numpy"], populate = timed(resident, control, n)
    h = hashlib.sha256()
    for i in range(0, n, 24):
        ids = list(range(i, min(i + 24, n)))
        expect = readers["numpy"](ids)
        actual = store.get_frames_at(ids)
        for a, b in zip(arrays(expect), arrays(actual), strict=True):
            if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
                raise AssertionError((src, i, "full check"))
        h.update(bytes.fromhex(digest(*arrays(actual))))
    yield {
        "kind": "build",
        "path": record["path"],
        "frames": n,
        "source_bytes": src.stat().st_size,
        "store_bytes": store_bytes,
        "build_s": build,
        "reopen_s": reopen,
        "tc_s": setup,
        "numpy_s": open_s + populate,
        "full_digest": h.hexdigest(),
        "region": region,
    }
    rng = random.Random(393)
    for rep in range(3):
        windows = [list(range(i, i + 4)) for i in rng.sample(range(n - 3), 24)]
        union = sorted({j for w in windows for j in w})
        for kind, reqs in [
            ("online", windows),
            ("planned", [union[j : j + 16] for j in range(0, len(union), 16)]),
            ("classify", windows[:6]),
        ]:
            modes = [m for m in readers if not (kind == "planned" and m == "tc_lru")]
            offset = (2 * rep) % len(modes)
            expected = None
            for m in modes[offset:] + modes[:offset]:
                times, sha = trial(
                    readers[m], reqs, model if kind == "classify" else None
                )
                if expected is not None and sha != expected:
                    raise AssertionError((src, kind, rep, m, "outputs changed"))
                expected = sha
                yield {
                    "kind": kind,
                    "path": record["path"],
                    "trial": rep,
                    "mode": m,
                    "wall_s": sum(times),
                    "latencies_s": times,
                    "sha": sha,
                    "frames": sum(map(len, reqs)),
                }


def classifier():
    # Identical preprocessing for fixed 224x224 uint8 crops, no resizing.
    w = torchvision.models.MobileNet_V3_Small_Weights.DEFAULT
    net = torchvision.models.mobilenet_v3_small(weights=w, progress=False).eval()
    mean = torch.tensor(w.transforms().mean)
    std = torch.tensor(w.transforms().std)

    def run(rgb):
        return net(((rgb.float() / 255 - mean) / std).permute(0, 3, 1, 2))

    run(torch.zeros((4, 224, 224, 3), dtype=torch.uint8))
    return run


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("files", nargs="*")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = classifier()
    for r in json.loads(MANIFEST.read_text()):
        if args.files and Path(r["path"]).name not in args.files:
            continue
        with tempfile.TemporaryDirectory(dir=args.root) as cache:
            for row in benchmark(args.root, r, cache, model):
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
