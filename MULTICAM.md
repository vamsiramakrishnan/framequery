# Synchronize cameras with telemetry

Use `MultiCameraPlan` when several consumers need overlapping windows of the same recordings. A stream key is an `(episode, camera)` pair. Adjacent episodes can reuse camera names and start their clocks at zero without sharing frames.

```python
from framequery import CameraWindow, MultiCameraPlan
from torchcodec.decoders import VideoDecoder

paths = {
    ("a", "high"): "footage/robotics/episode0.mp4",
    ("a", "left"): "footage/robotics/episode0_left.mp4",
    ("b", "high"): "footage/robotics/episode1.mp4",
}
readers = {
    key: VideoDecoder(path, dimension_order="NHWC", seek_mode="exact",
                      num_ffmpeg_threads=2)
    for key, path in paths.items()
}
# These specific Mobile ALOHA recordings are 50 Hz, with origin zero.
clocks = {key: [n / 50 for n in range(len(r))] for key, r in readers.items()}
windows = [
    CameraWindow("a", ["high", "left"], [5.48, 5.50, 5.52]),
    CameraWindow("a", ["left"], [5.52, 5.50, 5.52]),
    CameraWindow("b", ["high"], [5.40, 5.42]),
]
plan = MultiCameraPlan(clocks, windows, tolerance=1e-6)
assert (plan.requested_frames, plan.unique_frames) == (11, 8)
replay = plan.materialize(readers, transform=lambda key, x: x.permute(0, 3, 1, 2))
result = replay()
assert result[1]["left"].pts_seconds.tolist() == [5.52, 5.50, 5.52]
```

Use `plan.read(readers)` for a single pass. Either method accepts a deterministic, frame-local `transform(key, data)` returning a 4D tensor with one image per input. A transform runs on unique rows before fan-out. Each read returns one ordered camera mapping per input window. Each value is a TorchCodec FrameBatch with independent rows, original presentation times and durations. A materialized replay holds the unique transformed union in process memory and avoids further decoder or transform calls. Discard the callable when the source or preprocessing changes. The reader and transform must return stable tensors without scratch-buffer reuse.

Pass the true presentation timeline for each stream, in increasing display order. Supply `offsets={("a", "left"): 0.012}` to add 12 ms to the left camera's clock when matching episode times. The closest frame wins, with ties going to the earlier frame. The tolerance applies independently to each camera, so pairwise skew can reach twice that tolerance. A missing match fails the whole plan. Returned PTS must exactly match the declared timeline. For variable-rate video, use measured PTS. The planner cannot infer clock drift, camera identity or sensor calibration from the pixels. Ensure the reader mapping matches the input timelines.

The existing Rust batch planner sorts and deduplicates requests per stream. `batch_size` limits the unique frames decoded in a single call. Output storage scales with all requested rows. Materialization also keeps the unique transformed batches. An `AdaptiveReader` can instead bound its retained pixel cache across changing requests.

## Real replay

The [benchmark](benchmarks/multicam.py) uses the first two [Mobile ALOHA cabinet episodes](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet/tree/4f8b75295bdeb3d2056cbd234ac07db030d2bb56) from LeRobot, with high, left wrist and right wrist views. It verifies all six AV1 files and both telemetry files by SHA-256. Each episode has eight transitions of the joint gripper condition in [gripper.py](benchmarks/gripper.py). One consumer takes eight images around each transition from all cameras. A second asks for the middle four images from both wrists in reversed event order. Actual Parquet timestamps are aligned with 1 µs tolerance.

Each delivery returns 512 images, 384 distinct. Each method decodes the same 384 requested positions per session. The materialized union contains 57.8 MB of crop pixels. One delivered batch is 77.1 MB. These counts exclude decoder reference frames, timing metadata and allocator overhead.

| Path | Median first delivery incl. setup | Median later delivery | Total across 3 × 8 deliveries | Speed relative to hand cache |
| --- | ---: | ---: | ---: | ---: |
| Hand-shared TorchCodec cache | 1.162 s | 31.14 ms | 4.006 s | 1.00× |
| Materialized plan | 1.203 s | 37.33 ms | 4.217 s | 0.95× |
| Plan with adaptive readers | 0.965 s | 58.22 ms | 4.069 s | 0.98× |

The hand control uses validated telemetry frame numbers directly. It sorts the union per video, applies native 224×224 CenterCrop and converts NHWC to contiguous NCHW once per unique image. The materialized plan uses the same decoder, preprocessing and cache contents. Adaptive readers instead slice decoded RGB and retain cropped rows with a 12 MiB budget per stream. Their layout conversion runs once per unique image per delivery. All 72 checks matched a separate full-RGB, per-window TorchCodec oracle on image bytes, timing, order and camera routing.

Three rotated trials start fresh readers and charge telemetry loading, planning, decoder construction, cache population and all eight output deliveries. Timings exclude cold framework imports, input file digest checks, the oracle and output hashing. This shared CPU host used two allowed CPU cores, two FFmpeg threads per decoder and one Torch thread. Timing variation across sessions exceeded the gap between methods. The [raw times](evidence/multicam.jsonl) show no reliable advantage over optimized hand sharing. Use the generic planner to enforce alignment and prevent duplicate work.

Run from the project root after installing test dependencies. The first command also fetches the licensed warehouse inputs used by the other benchmarks. Use two available CPU IDs on Linux.

```bash
python benchmarks/fetch_footage.py footage
taskset -c 6,7 python benchmarks/multicam.py footage --fetch-wrists > multicam-run.jsonl
python -m pytest -q tests/test_multicam.py
```
