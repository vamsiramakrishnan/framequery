"""Shared, fixed model and input contract. No private source files or external inference."""

import torch
from framequery import SSDLite
from torchcodec.decoders import VideoDecoder

NAMES = ("test1", "test2", "test3")
BATCH = 12
THRESHOLDS = (0.25, 1, 2, 4, 8, 16)


def decoder(path):
    return VideoDecoder(
        path,
        num_ffmpeg_threads=1,
        device="cpu",
        dimension_order="NCHW",
        seek_mode="exact",
    )


class Detector(SSDLite):
    def __init__(self):
        super().__init__()
        self(torch.zeros(BATCH, 3, 360, 640, dtype=torch.uint8))


def baseline(path, detector, ids=None):
    video = decoder(path)
    if ids is None:
        ids = range(len(video))
    rows = []
    for pos in range(0, len(ids), BATCH):
        part = list(ids[pos : pos + BATCH])
        batch = video.get_frames_at(part)
        stamps = batch.pts_seconds.tolist()
        out = detector(batch.data)
        for i, pts, items in zip(part, stamps, out, strict=True):
            rows.extend(dict(frame=i, timestamp=pts, **item) for item in items)
    return rows


def configure():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
