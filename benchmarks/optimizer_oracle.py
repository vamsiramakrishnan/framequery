"""Exhaustive reference for the optimizer trial. Requires cached detector weights."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from fetch_optimizer import load, verify
from framequery import FasterRCNN, SSDLite
from torchcodec.decoders import VideoDecoder
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    SSDLite320_MobileNet_V3_Large_Weights,
)

WEIGHTS = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"


def crossings(row):
    table = pq.read_table(
        row["telemetry"], columns=["frame_index", "timestamp", "observation.state"]
    )
    if len(table) != row["frames"]:
        raise ValueError("Telemetry length mismatch")
    events = {"left_open": [], "left_close": [], "right_open": [], "right_close": []}
    previous = {}
    for i, record in enumerate(table.to_pylist()):
        if record["frame_index"] != i or not math.isclose(
            record["timestamp"], i / 50, abs_tol=4e-6
        ):
            raise ValueError("Unaligned motor readings")
        for arm, channel in (("left", 6), ("right", 13)):
            value = record["observation.state"][channel]
            if not math.isfinite(value):
                raise ValueError("Invalid motor reading")
            high = value > 0.5
            if i and previous[arm] != high:
                events[f"{arm}_open" if high else f"{arm}_close"].append(i)
            previous[arm] = high
    ids = sorted(
        {index for times in events.values() for i in times for index in (i - 1, i)}
    )
    return events, ids


def reference(row, detector, batch_size=4):
    video = VideoDecoder(
        row["video"], device="cpu", seek_mode="exact", num_ffmpeg_threads=2
    )
    if len(video) != row["frames"]:
        raise ValueError("Video length mismatch")
    warehouse = row["domain"] == "warehouse"
    if warehouse:
        ids = [(2 * i + 1) * len(video) // 32 for i in range(16)]
        result = {"fraction": []} if detector is None else {"person": [], "center": []}
    else:
        result, ids = crossings(row)
    evidence = {}
    last = -math.inf
    for offset in range(0, len(ids), batch_size):
        group = ids[offset : offset + batch_size]
        batch = video.get_frames_at(group)
        for i, img, pts, duration in zip(
            group,
            batch.data,
            batch.pts_seconds.tolist(),
            batch.duration_seconds.tolist(),
            strict=True,
        ):
            if not pts > last or not duration > 0 or img.dtype != torch.uint8:
                raise ValueError(f"Invalid frame at {row['id']} {i}")
            if not warehouse and (
                abs(pts - i / 50) > 1e-6 or abs(duration - 0.02) > 1e-6
            ):
                raise ValueError("Video and telemetry clocks disagree")
            rgb = img.permute(1, 2, 0).contiguous().numpy()
            evidence[str(i)] = [hashlib.sha256(rgb).hexdigest(), pts, duration]
            last = pts
        if warehouse and detector is None:
            for image in batch.data.numpy():
                white = np.all(image >= 250, axis=0)
                h, w = (n // 8 for n in white.shape)
                tiles = white[: 8 * h, : 8 * w].reshape(h, 8, w, 8)
                result["fraction"].append(float(tiles.mean(axis=(1, 3)).max()))
        elif warehouse:
            width = batch.data.shape[-1]
            for detections in detector(batch.data):
                person = center = 0.0
                for item in detections:
                    if item["label"] == "person":
                        person = max(person, item["confidence"])
                        x0, _, x1, _ = item["bbox"]
                        if 1 / 3 <= (x0 + x1) / (2 * width) < 2 / 3:
                            center = max(center, item["confidence"])
                result["person"].append(person)
                result["center"].append(center)
    return {**result, "frames": evidence}


def run(root, *, strong=False, patch=False, confirm=False):
    verify(root, confirm=confirm)
    rows = load(root, confirm=confirm)
    if patch:
        return {r["id"]: reference(r, None) for r in rows if r["domain"] == "warehouse"}
    if strong:
        rows = [r for r in rows if r["domain"] == "warehouse"]
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        expected = "dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf"
        model, batch_size = FasterRCNN, 2
    else:
        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        expected = WEIGHTS
        model, batch_size = SSDLite, 4
    filename = weights.url.rsplit("/", 1)[1]
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / filename
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected detector weights")
    detector = model(threshold=0.05)
    return {row["id"]: reference(row, detector, batch_size) for row in rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    compare = parser.add_mutually_exclusive_group()
    compare.add_argument(
        "--patch", action="store_true", help="Exhaustive pixel-only checks"
    )
    compare.add_argument(
        "--strong",
        action="store_true",
        help="Check warehouse frames separately with Faster R-CNN, batch 2",
    )
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2 if args.strong else 1)
    torch.set_num_interop_threads(1)
    print(
        json.dumps(
            run(args.root, strong=args.strong, patch=args.patch, confirm=args.confirm),
            allow_nan=False,
        )
    )
