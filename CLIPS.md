# Exact clip retrieval and visual search

This study describes the original pivot index. The [follow-up](PLANNING.md) retests it with a faster native scan and a spatial and temporal index on the same RGB data.

**Decision.** Keep compressed video for one-off jobs. Materialize a fixed field of view when callers repeatedly request short, unpredictable windows and you can afford the storage. If a pipeline already caches the same pixels, the new opportunity is exact search over the cache. The results below give no basis for promising a general 100× acceleration.

## What changed

`ClipStore` decodes an immutable file once through CPU TorchCodec. It stores every frame in a fixed pixel rectangle, its presentation time and duration. Rust's `AppearanceIndex` searches those same bytes with provable lower bounds. Nothing is resized, subsampled, quantized or removed based on motion. The default region is the entire image. A crop answers only requests for that crop.

```python
from framequery import ClipStore

store = ClipStore.open(
    "footage/robotics/episode0.mp4", ".framequery",
    region=(208, 128, 432, 352), build=True,
)
batch = store.get_frames_at([275, 276, 277, 275])
assert tuple(batch.data.shape) == (4, 224, 224, 3)

index = store.appearance_index()
hits, verified = index.nearest(275, k=5, radius=12)
assert hits == index.nearest(275, k=5, radius=12, scan=True)[0]
```

The result uses independent NHWC uint8 CPU tensors and float64 timing. Indices are zero-based. A radius of 12 excludes the example and all frames within 12 positions on either side. Results are sorted pairs of integer distance and frame ID. Equal distances favor the lower frame ID. The search returns fewer than k hits when fewer candidates exist. This answers “which other frames have the smallest sum of absolute RGB differences in this rectangle?” It cannot infer whether a gripper succeeded, a safety incident occurred, or two poses are semantically equivalent.

## Results that change the decision

The [measurements](evidence/footage.md) include every source and control. The comparator for each video is the fastest eligible median, with faster than 1× favoring FrameQuery. Times are local CPU measurements on a shared host.

| Workload | Observed result | Implication |
|---|---|---|
| Warehouse receiving, 24 random requests of four frames each | 1,856.50 ms for the best on-demand path, 3.57 ms for the warm store, 3.65 ms for a full NumPy cache | 520× over repeated decoding, 1.02× over cached pixels |
| Same footage, 72 requests including one store build | 5.466 s on demand, 29.714 s with the store | The store loses at this volume. The warm-rate estimate crosses over near 385 windows if the access pattern persists. |
| Four forklift aisle clips, 72 requests per clip | 1.39–2.68× including the store build vs on demand. 0.85–1.04× vs building the full NumPy cache | Short, expensive-to-seek archives amortize sooner. |
| Two robot episodes, random four-frame windows | 38.76–72.75× warm vs on demand. 0.11–0.14× with build across 72 windows | Decode these small AV1 episodes on demand for short jobs. |
| Robot gripper events, 64 ordered frames per episode | 98.79× and 101.28× at the median vs on demand. 33.89× and 44.78× by total elapsed time over 12 repetitions. 0.95–1.12× vs copying cached answers at the median | Cache just the 64 frames when the requests are known. Slower outliers matter. |
| MobileNetV3 Small, six four-frame requests per trial | 1.30–8.94× over direct decoding plus inference, 0.91–1.05× vs the best path including cache hits | The model still runs on all requested inputs. |
| Top five visually closest frames outside ±12 | 13.74× across the robot pair, 3.59× on warehouse receiving and 4.11× across all eight clips vs an optimized Rust scan on the same resident bytes | Search can save work even after decode is optimized. |

### The stricter search result

Across 576 distinct (example, k, radius) requests, the optimized native scan took 13.377 s and the indexed searches took 2.564 s. The index cost another 6.358 s. That is **5.22× warm, 1.50× with index creation, and 1.08× when both sides also pay the same 50.223 s to prepare RGB**. These are ratios of total timed components from the search run, with a shared store cost added once on each side. A faster hand-built RGB cache could improve the control further.

For k=1 with just the query excluded, 282 of 288 winners were immediate neighbors. Those lookups achieved 27.11× in aggregate. The more useful k=5 search also excludes nearby frames. It checks 16.33% of eligible frames at pixel level. The time gap is in frames, so it covers different elapsed times at different frame rates. Both tests use other frames in the same video. No cross-video or semantic-search claim follows.

The index picks eight evenly spaced reference frames. For a query q, candidate c and pivot p, the reverse triangle inequality gives `abs(d(q,p) - d(c,p)) <= d(q,c)`. The maximum over pivots remains safe. After ordering by this bound, apply it separately to 64 disjoint byte blocks and sum their maxima. Only candidates that can improve the current distance and ID pair reach exact pixel verification. The native scan uses the same integer distance code, starts with the closest eligible frames in time to establish a strong cutoff and stops accumulating once the cutoff is exceeded. It needs no pivot table. A separate NumPy oracle and randomized Rust tests check ranking, ties and boundaries.

## Scope of exactness

All 12,394 projected RGB frames, presentation times and durations matched an independently decoded TorchCodec control. Every timed route checked its output against the other routes outside the timed section. The classifier trials include full float32 logit digests for 576 delivered frame positions, counting repeats. All 576 search rankings and distances matched the native scan. Unit tests include a variable-rate fixture, odd crop origins, boundary errors, duplicates, mutable output isolation, changed source bytes, corruption and inconsistent counts. This establishes exact output equivalence under the tested pipeline. There are no warehouse safety labels, task-success evaluations or real-world accuracy measurements in these tests.

The implementation refuses conflicting container and decoder frame counts. During development a variable-rate MPEG-4 MP4 reported 24 frames in the header and TorchCodec exposed 23. The comparison uses a separate, valid variable-rate Matroska fixture. Matching metadata cannot prove that the original recording was complete.

## Costs and limits

- The store uses `80 + n × (3 × height × width + 16)` bytes per source on disk, with the payload fully resident in process memory. All projected stores together would occupy 1.866 GB for 127.0 MB of encoded input. The 4 min 8 s receiving video alone needs 1.118 GB for a 224×224 crop. It reopened in 1.46 s. At 30 fps one hour at this crop size would use about 16.26 GB. Partition long recordings before using this prototype.
- Source hashes, decoder versions, thread count and coordinates bind the entry. Building includes source hashing, decoding, cropping, checksum, file sync, publication and validated load. Reopening hashes the video and checks every stored byte. Files must be immutable during use. This local cache needs same-filesystem hard links and a trusted, access-controlled directory. Decoded frames can contain sensitive imagery. Manage retention and deletion explicitly.
- The optional in-memory search index adds about 2,080 bytes per frame plus temporary query space. It is rebuilt per instance and shares immutable pixels. Stride is capped to prevent overflow of the 32-bit distance. There is no automated admission, disk eviction, GPU speed measurement or claim of performance on an entire warehouse fleet.

## How the comparison works

Three rotated-order trials per source issue 24 seeded, distinct random starts per trial. The four-frame windows can overlap. Readers persist for the whole video. Direct TorchCodec uses exact seeks, contiguous ranges or sorted ID batches, one and two FFmpeg threads, and native CenterCrop on compatible clips. A fourth option caches cropped frames with a 32 MiB logical LRU budget. Views may retain whole backing batches. A separate NumPy control holds the full projected timeline and performs the same copy-out as the store. The planned test reads only the sorted, deduplicated union in chunks of 16. It does not reconstruct individual windows.

The classifier receives the first six windows of each trial again. These are guaranteed LRU hits. It uses the same pretrained MobileNetV3 Small, RGB normalization, no resizing, eval mode and inference mode. This tests both genuinely hot caches and repeated direct decoding. It excludes model loading, warm-up, timing instrumentation outside the calls, output hashing and session startup. The reader order rotates in steps of two, so tiny cache-to-cache differences are sensitive to order. The total-of-72 comparison conservatively gives on-demand decoding free setup. The window repayment estimate uses warm medians and assumes continuing misses at a similar rate. It does not predict future LRU hit rates.

The gripper query takes both edges of the condition that both position channels 6 and 13 exceed 0.5. Each event selects four frames before the edge and four starting at it. The 64 known IDs go through one sorted batch. Shared Parquet planning is measured separately and excluded from the read timings. Twelve rotated trials compare four direct decoder configurations and a cache of only those 64 answers against the full store. First-use figures include setup and delivery. Search uses 36 seeded examples per task per source, alternating which method runs first. Full scan cost is measured on resident data with index construction excluded. Search and read jobs overlapped on separate CPU sets during part of the capture, sharing memory bandwidth. Timing ratios are directional.

## Footage and reproduction

Input receipts, credits, URLs, exact pixel rectangles and SHA-256 values are in [footage.json](benchmarks/footage.json). No raw media, model weights or cached pixels are distributed.

- [Warehouse receiving](https://www.dvidshub.net/video/458413/635th-supply-chain-group-receiving-goods), Ryan J Law, 88th Air Base Wing, 2016. This is edited footage, with several viewpoints. The appearance of U.S. Department of War (DoW) visual information does not imply or constitute DoW endorsement.
- [Four fixed industrial aisle recordings](https://doi.org/10.17632/xjmtb22pff.1), Oğuzhan Önal and Emre Dandıl, 2024, CC BY 4.0, via Voxel51. Tests project original pixels to a fixed rectangle. These show factory material handling.
- [Forklift night yard demo](https://github.com/YanggaY/Forklift-Safety-Monitoring-System-Using-YOLO-and-OpenCV), optional. The source does not specify a media license. Review the rights before retrieving it.
- [Mobile ALOHA cabinet task](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet/tree/4f8b75295bdeb3d2056cbd234ac07db030d2bb56), high camera from episodes 0 and 1 with synchronized telemetry.

The tested host used Linux x86-64 AMD EPYC 9V74, Python 3.12.16, CPU Torch 2.16.0, TorchVision 0.29.2, TorchCodec 1.0.0, FFmpeg 7.1.6, NumPy 2.5.5 and PyArrow 27.0.0. Use the source install in the README or the supplied local wheel. The wheel requires CPython 3.10+ and glibc 2.34+ on x86-64 Linux. Rust source builds require Rust 1.85+ and maturin. The model weight digest is `047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f`.

Verify the recorded results offline from the project root. This checks timing records, compared hashes and ranking shape. Re-execution is required to independently establish numeric equivalence.

```bash
python benchmarks/verify_footage.py | diff -u evidence/footage.md -
cargo test --release --locked --all-features
python -B -m pytest -q tests
```

For a fresh run, use a separate working copy to preserve the original evidence. The download step fetches public inputs. The optional yard demo is required for the complete eight-video report. For a seven-video run omit that option, pass the seven desired basenames after the footage path to the read and search scripts, and inspect the raw results. The full verifier deliberately rejects missing clips. TorchVision downloads missing weights. Use two available CPU cores on an otherwise idle host, with at least 3 GB of free working disk and adequate RAM for two copies of the largest crop plus runtime and decoder allocations.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/fetch_footage.py footage --include-yard
python benchmarks/fetch_footage.py footage --verify-only --include-yard
taskset -c 0,1 python benchmarks/clip_reads.py footage > evidence/clip_reads.jsonl
taskset -c 0,1 python benchmarks/gripper.py footage --cache footage > evidence/gripper.jsonl
taskset -c 0,1 python benchmarks/appearance.py footage > evidence/appearance.jsonl
python benchmarks/verify_footage.py > evidence/footage.md
```
