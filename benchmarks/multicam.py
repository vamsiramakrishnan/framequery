"""Three synchronized views, two Mobile ALOHA episodes, two overlapping consumers."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import pyarrow.parquet as pq
import torch
from framequery.adaptive import AdaptiveReader
from framequery.multicam import CameraWindow, MultiCameraPlan
from gripper import windows
from torchcodec import FrameBatch
from torchcodec.decoders import VideoDecoder
from torchcodec.transforms import CenterCrop

VIEWS = ("high", "left", "right")
WRISTS = {
    "episode0": (
        "2b35992036e6dcee7d4df6d1675d55d1dd2d658b2d65442737e709895699a2f0",
        "3aa92e6b6bd0e39f6de530ea6a270671db7350cdc101c9d9030c775539c708c1",
    ),
    "episode1": (
        "cddd842c5e515b3184570dbf4c71b75005345364318d97e95194026cc700a48c",
        "4157a2aabcb9f196bd9f6ec0a57cf285c4e9c2b80422d143faeb96d8704f9de5",
    ),
}
CROP = (208, 128, 432, 352)


def inputs(root, fetch):
    videos = {}
    telemetry = {}
    for rec in json.loads(Path(__file__).with_name("footage.json").read_text()):
        if "parquet_path" not in rec:
            continue
        src = root / rec["path"]
        ep = src.stem

        def verify(path, sha):
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError(f"Input digest mismatch for {path}")

        verify(src, rec["sha256"])
        videos[ep, "high"] = src
        telemetry[ep] = root / rec["parquet_path"]
        verify(telemetry[ep], rec["parquet_sha256"])
        for cam, sha in zip(VIEWS[1:], WRISTS[ep], strict=True):
            path = src.with_name(f"{ep}_{cam}.mp4")
            if not path.exists() and fetch:
                url = rec["url"].replace("cam_high", f"cam_{cam}_wrist")
                with urlopen(url, timeout=90) as response:
                    content = response.read()
                if hashlib.sha256(content).hexdigest() != sha:
                    raise ValueError(f"Remote digest mismatch for {path}")
                with path.open("xb") as f:
                    f.write(content)
            verify(path, sha)
            videos[ep, cam] = path
    if len(videos) != 6:
        raise ValueError("Expected six streams")
    return videos, telemetry


def decoder(path):
    return VideoDecoder(
        path,
        dimension_order="NHWC",
        seek_mode="exact",
        num_ffmpeg_threads=2,
        transforms=[CenterCrop((224, 224))],
    )


def transform(key, rgb):
    # The same lossless layout conversion for every camera and control.
    return rgb.permute(0, 3, 1, 2).contiguous()


def hand_plan(requests, readers):
    # These cameras are exactly 50 Hz, so the baseline can use telemetry row numbers.
    routes = {}
    for key in readers:
        ep, cam = key
        ids = []
        segments = []
        for i, (e, cams, frames) in enumerate(requests):
            if ep == e and cam in cams:
                segments.append((i, slice(len(ids), len(ids) + len(frames))))
                ids.extend(frames)
        unique = sorted(set(ids))
        rank = {j: i for i, j in enumerate(unique)}
        fb = readers[key].get_frames_at(unique)
        batch = FrameBatch(transform(key, fb.data), fb.pts_seconds, fb.duration_seconds)
        routes[key] = (batch, torch.tensor([rank[j] for j in ids]), segments)

    def run():
        outputs = [dict.fromkeys(cams) for _, cams, _ in requests]
        for key, (batch, positions, segments) in routes.items():
            fields = tuple(
                x.index_select(0, positions)
                for x in (batch.data, batch.pts_seconds, batch.duration_seconds)
            )
            for i, span in segments:
                outputs[i][key[1]] = FrameBatch(*(x[span] for x in fields))
        return outputs

    return run, sum(len(x[0]) for x in routes.values())


def check(result, requests):
    h = hashlib.sha256()
    for (ep, cams, ids), outputs in zip(requests, result, strict=True):
        if tuple(outputs) != tuple(cams):
            raise ValueError("Camera order changed")
        for camera, fb in outputs.items():
            if fb.data.shape != (len(ids), 3, 224, 224) or fb.data.dtype != torch.uint8:
                raise ValueError("Unexpected crop")
            if fb.pts_seconds.tolist() != [i / 50 for i in ids]:
                raise ValueError("Telemetry alignment changed")
            h.update(f"{ep}/{camera}".encode())
            for x in (fb.data, fb.pts_seconds, fb.duration_seconds):
                h.update(x.numpy())
    return h.hexdigest()


def events_for(telemetry):
    requests = []
    for ep, path in telemetry.items():
        events, _ = windows(path)
        requests.extend((ep, VIEWS, list(range(t - 4, t + 4))) for t in events)
        requests.extend(
            (ep, ("right", "left"), list(range(t - 2, t + 2))) for t in reversed(events)
        )
    return requests


def oracle(videos, telemetry):
    # Independent full-RGB, per-window decode. No coalescing or native crop.
    readers = {
        k: VideoDecoder(
            path, dimension_order="NCHW", seek_mode="exact", num_ffmpeg_threads=2
        )
        for k, path in videos.items()
    }
    requests = events_for(telemetry)
    results = []
    for ep, cams, ids in requests:
        out = {}
        for cam in cams:
            fb = readers[ep, cam].get_frames_at(ids)
            out[cam] = FrameBatch(
                fb.data[:, :, 128:352, 208:432].contiguous(),
                fb.pts_seconds,
                fb.duration_seconds,
            )
        results.append(out)
    return check(results, requests)


def trial(mode, videos, telemetry, repeats):
    start = perf_counter()
    requests = events_for(telemetry)
    if mode == "adaptive":
        readers = {
            k: AdaptiveReader(v, region=CROP, cache_bytes=12 << 20)
            for k, v in videos.items()
        }
    else:
        readers = {k: decoder(v) for k, v in videos.items()}
    if mode == "manual":
        run, cache_frames = hand_plan(requests, readers)
    else:
        clocks = {k: [i / 50 for i in range(len(r))] for k, r in readers.items()}
        times = {
            ep: pq.read_table(path, columns=["timestamp"])["timestamp"].to_pylist()
            for ep, path in telemetry.items()
        }
        specs = [
            CameraWindow(ep, cams, [times[ep][i] for i in ids])
            for ep, cams, ids in requests
        ]
        plan = MultiCameraPlan(clocks, specs, tolerance=1e-6)
        if (plan.unique_frames, plan.requested_frames) != (384, 512):
            raise ValueError("Wrong routing counts")

        if mode == "compiled":
            run = plan.materialize(readers, transform=transform)
            cache_frames = plan.unique_frames
        else:

            def run():
                return plan.read(readers, transform=transform)

    setup = perf_counter() - start
    wall = []
    digest = None
    for _ in range(repeats):
        t = perf_counter()
        output = run()
        wall.append(perf_counter() - t)
        sha = check(output, requests)
        del output
        if digest and sha != digest:
            raise ValueError("Repeat mismatch")
        digest = sha
    if mode == "adaptive":
        cache_frames = sum(r.stats["decoded_frames"] for r in readers.values())
    if cache_frames != 384:
        raise ValueError("Expected 384 total decoded frames")
    return {
        "mode": mode,
        "setup_s": setup,
        "reads_s": wall,
        "total_s": setup + sum(wall),
        "decoded": cache_frames,
        "delivered_per_call": 512,
        "digest": digest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fetch-wrists", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    videos, telemetry = inputs(args.root, args.fetch_wrists)
    # Initialize shared runtime imports and thread pools before all measurements.
    windows(next(iter(telemetry.values())))
    decoder(next(iter(videos.values()))).get_frames_at([0])
    modes = ["manual", "compiled", "adaptive"]
    reference = oracle(videos, telemetry)
    for rep in range(3):
        for mode in modes[rep:] + modes[:rep]:
            gc.collect()
            record = trial(mode, videos, telemetry, 8)
            if reference and record["digest"] != reference:
                raise ValueError("Plan changed output")
            print(json.dumps({"trial": rep, **record}), flush=True)


if __name__ == "__main__":
    main()
