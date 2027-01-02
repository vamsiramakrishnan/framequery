# FrameQuery 0.1.0 · experimental investigation build

FrameQuery plans exact video reads in Rust and runs them through TorchCodec. An [investigation](INVESTIGATIONS.md) can start from a telemetry event, open synchronized camera views, then request full-resolution evidence with source versions, timestamps and RGB hashes. Use the Python SDK or the local MCP server.

**[Window query optimizer](OPTIMIZER.md).** Find any, first or all matches, reuse scores across overlapping questions and return unresolved frames when a budget runs out. In [two sweeps of ten fresh recordings](evidence/optimizer.md), FrameQuery took 22.324 s against 20.598 s for optimized cached TorchCodec (0.923×). All 56 sampled industrial windows and 55 robot transitions agreed with the reference. Detector accuracy is reported separately.

**How fast is a complete investigation?** In [matched real-footage trials](evidence/investigations.md), deterministic MCP workflows took 22.41 s against 23.84 s for a hand-cached TorchCodec pipeline. Adding a constrained local language model to select the workflow gave 1.002× across both run orders. Both paths returned identical evidence. SSDLite found 13 of 24 positive warehouse samples. Telemetry located all 16 robot transitions. The cached control was faster on warm repeats.

[Warehouse and robotics benchmarks](PLANNING.md) cover exact [nearest-frame search](evidence/planning.md), [bounded online reads](ADAPTIVE.md) and [synchronized camera replay](MULTICAM.md). See the [earlier clip study](CLIPS.md) for fixed-crop retrieval and model inference.

**Cached search.** Across 13,784 queries on seven videos, the Rust pyramid took 4.019 s including construction. A native scan of the same TorchCodec RGB cache took 201.089 s and the previous index took 25.168 s. Charging all three for preparing RGB reduced the gains to 6.01× and 1.54×. All frame rankings and distances matched. [See the full results and limits](PLANNING.md).

**Storage-constrained search.** [SearchIndex](SELECTIVE.md) builds bounds in the ingestion pass and decodes only unresolved comparisons. Its files took 19.18 MB for 1.735 GB of crop RGB. The [13,952-query replay](evidence/selective.md) matched every ranking. The compact path took 188.09 s including ingestion and verification, compared with 40.13 s for the resident pyramid. Use the resident path when its pixels fit in memory and latency matters.

**Detector planning.** One 240-frame query selected 16 frames. The first query took 1.086 s including index construction, against 14.023 s for batched dense inference and 1.297 s for a hand-optimized early filter. All 27 requested detection rows matched exactly. Raw decoding was at parity. See [the benchmarking protocol](BENCHMARKS.md) before interpreting the ratios.

## Look inside a video from a coding agent

Run `framequery-mcp` with no catalog to let an agent open the videos in a folder and see frames as images. After [installing](#install) with `.[agent,text]`, register it with your MCP client. In Claude Code:

```bash
claude mcp add framequery -- framequery-mcp --root /path/to/project
```

| Tool | Use |
|---|---|
| `open` | Duration, frame count, frame rate, size, codec and whether there is audio. |
| `overview` | What changes and when, moving and still stretches, and one contact sheet of distinct pictures with their times. Repeat it on a shorter range for detail. |
| `find_text` | When and where words are on screen, such as an error message, with a box that fits `crop`. Recognition runs locally. It needs the `text` extra. |
| `look` | Up to eight frames as images, by `times_s` or `frames`. Add `crop` to read small text. `max_side` defaults to 1280 pixels. Use 0 for native pixels. |

[Single files](INVESTIGATIONS.md#single-files) covers the Python equivalent, supported formats and folder access. [Overviews](INVESTIGATIONS.md#overviews) explains what an overview can miss, and [Text search](INVESTIGATIONS.md#text-search) what a search can miss.

## Install

From a checkout, use Rust 1.85 or newer and a Python 3.10+ virtual environment. The Rust core has no FFmpeg link dependency. The Python build uses maturin and PyO3. For the full test suite, install shared FFmpeg libraries and put `ffmpeg` and `ffprobe` on your path. The tested environment used CPython 3.12.16, FFmpeg 7.1.6 and the CPU wheels below.

```bash
cargo test --release --locked
cargo run --release --example index
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 torchvision==0.29.2 torchcodec==1.0.0
python -m pip install '.[test]'
python -B -m pytest -q tests
```

For Python applications, use `python -m pip install '.[torch]'` for video reading or `python -m pip install '.[detect,sql]'` to include detection and SQL. Build the local wheel with `maturin build --release --locked`.

Use `python -m pip install '.[agent]'` for the SDK and `framequery-mcp`. Add the `gcs` extra for private buckets.

## A first query

```python
from framequery import Session, SSDLite

model = SSDLite()
session = Session(".framequery", detector=model, identity=model.identity())
query = (
    session.scan("test2.mp4")
    .changed(8)
    .detect()
    .select("timestamp", "label", "bbox", "confidence")
)
print(query.explain())
rows = query.collect()
```

Here the user specifically wants frames where the mean absolute change in 8-bit luma since the preceding frame is at least eight levels. Frame zero has no predecessor. The first eligible frame of a time window compares against its actual predecessor even when that predecessor lies outside the window. A static subject may be excluded by this definition. Omit `changed` when you need all detections. Neither a class predicate nor a region on its own introduces a motion test.

Use `between(4, 12)` for seconds or `region(160, 72, 480, 288)` for a pixel rectangle. Both are half-open. Boxes are included if their centers lie inside the rectangle. When combined with a change test, the rectangle also defines the luma measurement and must align with the tile grid (20 × 18 by default) or the image edge. The detector sees the whole frame. Use `query.batches()` for TorchCodec tensors and `query.frame_indices()` for pre-inference candidates. `explain()` can build a missing index.

SSDLite downloads its default weights on first construction. The adapter emits detections above a configurable confidence floor of 0.5 by default. Custom callables receive NCHW uint8 RGB tensors and return one iterable per image containing mappings with label, confidence and bbox in left, top, right, bottom order. Use deterministic, frame-local models whose predictions are invariant to batch membership. Stateful trackers or context-dependent models need different execution semantics.

## Repeated analytics

```python
with session.snapshot("test2.mp4", build=True) as snapshot:
    result = snapshot.sql(
        "SELECT label, count(*) AS boxes FROM detections "
        "WHERE confidence >= ? GROUP BY label ORDER BY label",
        [0.65],
    )
print(result.to_pylist())
assert query.collect() == rows
```

Building a snapshot explicitly runs one complete inference pass. Subsequent matching sessions can query it with the same identity and no detector. Identity must encode all output-affecting settings, including the exact weights and preprocessing. Pass `use_catalog=False` to `collect` to bypass a snapshot. Keep model and source immutable during a session. Snapshot storage and SQL are described in [CATALOG.md](CATALOG.md).

## Rust and execution paths

Use `framequery = { path = "/path/to/framequery" }` in Cargo.toml. [examples/index.rs](examples/index.rs) shows the complete native API. Supply display-order luma planes and presentation timestamps to Builder, save the resulting Index and reload with a verified source fingerprint. The core implements exact integer region sums, timestamp search, physical planning, routing for shared frame reads and a bounded online scheduler. It can operate with a decoder of your choice.

- [ONLINE.md](ONLINE.md) covers the keyframe-aware VideoReader for requests that arrive individually. Prefer batched reads when all indices are known.
- [EXECUTION.md](EXECUTION.md) covers multiple consumers, identical transform reuse and explicit CUDA/NVDEC execution with a hardware probe. CPU is the default. CUDA was unavailable on the test host.
- [CORPUS.md](CORPUS.md) covers sharded metadata, parallel queries and the synthetic petabyte reference test. [TRACKS.md](TRACKS.md) covers candidate retrieval and cross-camera ambiguity. [PROMOTION.md](PROMOTION.md) explains the disk budget for frequently queried recordings.
- [REMOTE.md](REMOTE.md) covers GCSReader and PacketMap for public and private Google Cloud Storage objects. The convenience map requires a local copy, a trusted generation receipt and a specific MP4 layout. Session takes local paths. Investigator also accepts cataloged GCS objects.
- [examples/detect.py](examples/detect.py) runs a full local demonstration. [BENCHMARKS.md](BENCHMARKS.md) documents the captured data and reruns.

## Limits and persistence

The local indexer uses PyAV to read a single unrotated video stream with strictly increasing presentation timestamps, constant geometry and planar 8-bit luma. It supports variable presentation intervals. For these indexed operations, dimensions are limited to 16,843,009 pixels so even a full-white 8-bit difference fits a 32-bit sum. Each transition uses four bytes per cell of the padded tile grid. Choose coarser tiles for long recordings. Source fingerprints and sidecar checksums detect source changes and accidental damage. They cannot authenticate an untrusted cache. A fresh session hashes the file, and reuse within a session checks file metadata. A decoder may accept a truncated video as a shorter valid stream, so validate source completeness at ingest when needed.

The session keeps a configurable number of indexes resident. Full indexes, Arrow snapshots and collected results need memory proportional to the input or number of rows. Shared batches bound decoded frames per step, not the routing tables or caller-retained results. There is no distributed cache or automatic eviction of on-disk snapshots. This is a tested prototype and has not been published to a registry.
