# Exact search on cached TorchCodec video

**Use the pyramid for repeated visual lookups on an existing RGB timeline.** Across 13,784 queries it took 4.019 seconds including construction. Our previous exact index took 25.168 seconds. Starting with compressed files, both needed another 35.279 seconds to prepare identical pixels. This reduced the gain from 6.26× to **1.54×**.

A narrow workload cleared 100×. Finding the nearest other frame for every frame in the seven videos took 1.203 seconds including index construction, versus 171.860 seconds for a vectorized scan of the resident pixels. That is **142.91×**. In 11,234 of 11,529 cases the winner was the previous or next frame. The warehouse receiving video contributed 97% of the scan time. A workload that excludes nearby frames is a better indicator for retrieval across time.

The [ingestion and selective decoding study](SELECTIVE.md) reruns these queries after dropping the decoded timeline. It includes an additional 168 queries beyond the stored neighborhood.

## What each comparison pays for

| Job | Queries | Native scan on cached RGB | Earlier pivot index | Pyramid index | Gain vs scan | Gain vs pivot |
|---|---:|---:|---:|---:|---:|---:|
| Closest other frame | 11,529 | 171.860 s | 15.436 s | 1.203 s | 142.91× | 12.84× |
| Five matches outside ±12 frames | 2,255 | 29.229 s | 14.840 s | 2.972 s | 9.84× | 4.99× |
| Both jobs on the same RGB cache | 13,784 | 201.089 s | 25.168 s | 4.019 s | 50.04× | 6.26× |
| Both jobs from compressed video | 13,784 | 236.368 s | 60.447 s | 39.298 s | 6.01× | 1.54× |

The first two rows each pay the entire index build. The combined rows pay once per source. Ratios use summed elapsed time. The measured builds took 5.108 s for the eight-pivot index and 0.156 s for the pyramid. Even giving a pre-existing pivot index free construction, its 20.061 s of lookups took 4.99× as long as building and querying the pyramid. There was no query-result cache.

The last row adds the same measured RGB preparation time once to each competing path. It includes decoder construction, batched full-timeline decode, projection and packing in memory. No disk snapshot is needed. This is a sum of measured stages, with warm OS file pages possible. Even zero-cost search would cap the speedup at 6.70× against this from-video scan and 1.71× against the previous index at this query volume if RGB preparation stays unchanged.

[Per-source times and checks](evidence/planning.md) include slower cases. On one 301-frame forklift clip the top-five pyramid run took 497 ms vs 268 ms for the pivot path. One block of 24 queries accounted for 339 ms. We retained all observations. Each search ran once per method on a shared CPU host. These are workload measurements, without confidence intervals or production traffic weights.

## Use the index

```python
from framequery import ClipStore

store = ClipStore.open(
    "footage/robotics/episode0.mp4", ".framequery",
    region=(208, 128, 432, 352), build=True,
)
index = store.pyramid_index()
matches, checked = index.nearest(731, k=5, radius=12)
assert matches == index.nearest(731, k=5, radius=12, scan=True)[0]
print(matches, checked, index.index_bytes)
```

For an existing immutable buffer use `PyramidIndex(pixels, width, height)` directly. The bytes contain consecutive row-major RGB24 frames, without padding. Converting a tensor with `.tobytes()` adds a copy. The timed trials prepared a shared packed buffer directly. Opening a persistent [ClipStore](CLIPS.md) also pays file integrity and storage costs. The Rust entry point is `framequery::pyramid::PyramidIndex::new`.

Results are ordered pairs of integer distance and zero-based frame ID within one recording. Frames within the inclusive radius are ineligible. Ties favor the smaller frame ID. The distance is the sum of absolute differences over all RGB channels in a fixed 224×224 crop in this study. The metric measures pixel similarity. These tests give no evidence about semantic retrieval, model accuracy or safety-event recall.

### Why pruning is exact

The absolute difference of two sums never exceeds the sum of their absolute differences. For each frame the Rust code stores sums over disjoint 8×8 tiles and 32×32 blocks. It also stores the minimum and maximum of each block sum over 16-frame groups. Distance from the query sum to that closed interval lower-bounds the distance to every member of the group. Adding bounds on disjoint cells preserves the inequality.

Nearby eligible frames seed the heap. Successively tighter bounds can discard a group or frame only when it cannot improve the current worst pair, including the ID tie-break. Every remaining candidate goes through the same integer pixel comparison as the native scan. The scan gets the same temporal seeds, AVX2 dispatch and 1 KiB early cutoffs. It pays zero index cost. The portable implementation uses the same thresholds.

The cache held 1,735,437,312 bytes across the seven sources if retained together. Auxiliary arrays totalled 20,620,572 bytes, about 1.19% extra. The benchmark processes one source at a time. Of 64,194,931 eligible comparisons, 301,104 reached pixel verification. In the worst case weak bounds still require an exhaustive scan.

## Other workloads

- [Bounded online reads](ADAPTIVE.md) took 80.291 s vs 83.968 s for a persistent, batched TorchCodec LRU over 27 paired sessions. Warehouse scrubbing gained 1.54× at the median, while sparse forklift queries fell to 0.74×. The traces were simulated and reused after tuning.
- [Multi-camera replay](MULTICAM.md) shared 384 distinct rows across 512 destinations from six robot streams. Including setup, materialization reached 0.95× and adaptive readers 0.98× against a hand-shared TorchCodec cache. The planner gives callers explicit clock alignment, deduplication and order restoration. We measured no speed advantage over optimized manual sharing.

## Reproduction and accuracy

The [manifest](benchmarks/footage.json) pins all source digests, licensing and crop coordinates. Search used the warehouse receiving clip, two Mobile ALOHA cabinet episodes and four forklift clips. The initial run used receiving, both episodes and `7_te6`. The remaining three forklift clips were appended with the same protocol. The six-view replay also uses [pinned wrist streams](benchmarks/multicam.py) and both Parquet telemetry files. Videos and model weights are excluded from the repository.

The search harness uses CPU TorchCodec 1.0.0, PyTorch 2.16.0, FFmpeg 7.1.6 and a release Rust extension on an AMD EPYC 9V74 host. Two allowed cores, one Torch thread and two decoder threads were used. Other processes shared the host. Input hashing, a separate warm-up, framework imports and answer verification are outside timers. The harness rotates method order in blocks of 24. It shuffles every frame once for top one and samples up to 384 distinct examples per video for top five. A frame used in both tasks has a different k and exclusion radius. Search times include Python calls and returned rankings.

All three paths matched SHA-256 digests over complete ordered IDs and distances in every block. A separate NCHW decode with full-frame slicing reproduced every RGB byte by digest. An independent NumPy implementation exhaustively ranked the first 24 queries for each video and task, 336 in total. Unit tests cover ties, odd shapes, cutoffs, invalid inputs, cache pressure, duplicate requests, time offsets and timing drift.

Install the [test dependencies](README.md#install). Use two available CPU IDs in place of the examples if needed. The first two commands download public inputs. The remaining commands work offline.

```bash
python benchmarks/fetch_footage.py footage
taskset -c 6,7 python benchmarks/multicam.py footage --fetch-wrists > multicam.jsonl
taskset -c 0,1 python benchmarks/pyramid.py footage > pyramid.jsonl
python benchmarks/oracle_pyramid.py footage pyramid.jsonl > oracle_pyramid.jsonl
python benchmarks/verify_planning.py .
python benchmarks/verify_planning.py | diff -u evidence/planning.md -
python benchmarks/adaptive.py --check evidence/adaptive.jsonl
cargo test --release --locked --all-features
python -m pytest -q tests
```

The first verification command reads fresh measurements. The second checks the committed [search](evidence/pyramid.jsonl), [independent checks](evidence/oracle_pyramid.jsonl) and [replay](evidence/multicam.jsonl) against the report. See [online read reproduction](ADAPTIVE.md#reproduce) for the separate bounded-cache trials.
