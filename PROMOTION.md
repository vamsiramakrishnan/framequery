# Promote repeatedly inspected local recordings

Use `HotIndexPool` when an investigation service wants to retain [compact search bounds](SELECTIVE.md) only for frequently inspected sources. Pass an authorized, immutable local [Segment](CORPUS.md) to `observe` once per investigation. A hit or a successful build returns true. Calling `open` alone never promotes a source.

```python
from framequery.promotion import HotIndexPool

pool = HotIndexPool(".framequery", region=(208, 128, 432, 352),
                    horizon=16, promote_after=3, max_bytes=256 << 20)

def investigate(segment, query):
    if pool.observe(segment):
        index = pool.open(segment)
        if index is not None:
            return index.nearest(query, k=5, radius=12)
    return None  # Use the application's regular path on a miss.
```

## Admission and lifetime

- Counts are keyed by source ID, SHA-256 generation, region and temporal horizon. The default threshold is three observations. Up to 4,096 unpromoted keys are kept in memory, with the oldest unused counters discarded. Counters reset on restart. Changing the source generation starts a new count.
- A candidate must match the local SHA-256 generation before building. A metadata probe obtains the display count and projection size. A file that would exceed the budget is declined before full indexing. Admission reserves space by evicting the least recently used files before the build. If the build fails, earlier evictions remain in effect.
- The caller reaching the threshold pays for one full sequential index build. The pool serializes calls, including builds. A successful open or observation refreshes recency. Use a trusted directory with **one pool owner** per root. Separate workers should route requests to that owner or use separate roots. Remote URIs bypass promotion.
- The reserved subdirectory `framequery-hot-v1` holds managed files. Leave it exclusively to the pool. Other application caches in the parent directory are unaffected. Restarting discovers published files and restores approximate LRU order from modification times. A reduced limit applies at startup. A zero limit clears managed files and disables admission.
- The byte limit counts managed index payloads on disk. It excludes the original compressed files, directory entries, allocator and filesystem overhead, crash remnants and arrays held by active readers. The source must remain available for exact verification. After eviction an already opened index can finish queries using its resident arrays. Budget checks apply to stored files and never truncate a ranking or silently downsample the video.

These are synchronous local optimizations. Benchmark promotion with its full build cost before enabling it for latency-sensitive work. If a decoded RGB timeline fits in memory, the [resident pyramid](PLANNING.md) was faster on our real-video replay.
