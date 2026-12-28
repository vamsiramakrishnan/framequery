# Search an archive without retaining every RGB frame

**Choose the resident pyramid for throughput. Choose SearchIndex when the decoded working set is too large to keep.** On seven recordings the compact files totalled 19.18 MB for 1.735 GB of packed crop pixels, a 90.46× reduction in retained data. Both paths still require the original compressed video for building. The compact path also needs that video for later verification.

On the [original 13,784 queries](PLANNING.md) the resident pyramid took **39.82 s** including RGB construction. Ingest, persistence, checked reopen and selective search took **156.85 s**. With the 168 additional queries the totals were **40.13 s** and **188.09 s** respectively. All 13,952 rankings and integer distances matched. The 100× end-to-end target was missed. The resident path remains available without any changes to caller code.

## Build while doing useful work

```python
from framequery import SearchIndex

source = "footage/robotics/episode0.mp4"
crop = (208, 128, 432, 352)

def consume(start, frames):
    # Run the existing ingestion job here. The example counts delivered images.
    print(start, len(frames), frames.data.shape)

index = SearchIndex.ingest(source, ".framequery", consume, region=crop)
print(index.nearest(731, k=5, radius=12))
print(index.stats)

# After a process restart, the same configuration locates the persisted index.
reopened = SearchIndex.open(source, ".framequery", region=crop)
orders = reopened.nearest_many([731, 1, 731], k=5, radius=32)
assert orders[0] == orders[2]
```

`ingest` runs one sequential CPU TorchCodec pass even if an index exists. The callback gets a zero-based start and an NHWC uint8 FrameBatch with original presentation times and durations. Summaries are taken before the callback, so callers can mutate their batch. A callback exception aborts publication of a new index. Callers manage their own external side effects.

For a standalone build use `SearchIndex.open(source, cache, region=crop, build=True)`. It only decodes on a miss. Without `build=True`, a miss raises FileNotFoundError. The default crop covers the full image. Crop edges use half-open pixel coordinates. The immutable source, crop, horizon, thread count, decoder versions and index format determine the cache key. Keep the cache directory trusted. Checksums detect corruption and incompatible competing writes. They do not authenticate a malicious writer.

## Exactness and cost

- **During ingestion**, Rust records the sum of each 8×8 RGB tile and the exact sum of absolute channel differences to the preceding 16 display frames. The horizon is configurable from 0 through 64. The serialized file also includes a SHA-256 digest of each projected frame. A 224×224 projection uses 1,664 bytes per frame with the default horizon, plus an 80-byte file overhead.
- **At reopen**, the reader verifies the source fingerprint and sidecar, reconstructs coarser 32×32 sums and 16-frame temporal envelopes, and defers decoder setup until an unresolved query needs pixels.
- **At query time**, distances inside the stored band are already exact. Eligible neighbors establish a cutoff. The same [integer bounds](PLANNING.md#why-pruning-is-exact) used by the resident implementation discard only candidates that cannot beat that cutoff. If the band has too few eligible scores, a first round verifies up to k candidates with the lowest bounds. The second round checks remaining competitors. Returned pairs are ordered by integer RGB distance and then frame ID. The radius excludes the query and every frame within that many positions on either side.
- **During verification**, each group shares sorted frame reads and retains the first batch of seed frames across rounds. Each re-decoded crop must match its ingestion digest. Mismatches fail the search. Query order and repeats are preserved. The method returns up to k exact results per query, even when all local scores are excluded.

The compact index has no persistent RGB cache. Its arrays used 21.73 MB across all sources. This excludes temporary buffers, decoder state, candidate lists and output. Ingestion retains up to one horizon of previous crops and a decode batch, with additional copies during packing. Each verification group has at most 128 distinct queries, reduced for large crops and long timelines. Candidate metadata can still be linear in the recording length for a single query. Weak bounds may require all eligible frames. Different groups can request the same frame again. Codec dependencies can force additional internal reconstruction.

## Measured trade-off

The [full report](evidence/selective.md) separates construction, reopening, queries and verification reads. The [raw observations](evidence/selective.jsonl) preserve per-source times and answer digests.

- **Top one** resolved 11,044 of 11,529 queries entirely from the index. On Mobile ALOHA episode 1, all 1,500 needed zero verification reads. Across all sources the remaining 485 queries still required 2,932 frame reads.
- **Top five outside ±12** resolved only 14 of 2,255 without reads. Queries for distant frames defeated the local cutoff. The 384 warehouse receiving queries alone requested 16,143 frames across groups on a 7,426-frame video.
- **Top five outside ±32** excludes the entire stored band. These 168 additional queries test the fallback path across every source. The test checks exact frame IDs, rank, tie handling and integer distances. It makes no claim about downstream model accuracy.

For the first two workloads the harness checks every block of 24 rankings against the [archived native scan digests](evidence/pyramid.jsonl) and a fresh resident pyramid. It checks the RGB cache against the original full-timeline digest. The extra workload uses a fresh exhaustive native scan. Only the resident pyramid and the new compact path contribute timing measurements. The compact path gets the complete list for grouping and the resident implementation searches each example directly over the in-memory array. Neither implementation caches answer lists.

Each source starts from compressed video. The resident path pays for in-memory RGB projection and pyramid construction. The compact path pays for the full ingestion pass with a counting consumer, persistence including fsync, validation, dropping the initial index and one checked reopen. It keeps the verification reader across the three tasks. Time spent in the consumer includes only counting rows. There is no assumption of a free pre-existing ingestion pass. Framework warm-up, benchmark hashing and the independent scan are outside the timers. Each task ran once, so low-latency timings are sensitive to scheduling noise. After launching the replay we added checks for competing writers and failed reader retries, plus a query group cap for longer videos. The run used fresh files, had no retries and stayed below the new cap. The final wheel passed the full test suite.

## Reproduce

Use the [test environment](README.md#install) with CPU TorchCodec 1.0.0, PyTorch 2.16.0 and FFmpeg 7.1.6. The measured run used one Torch thread and two decoder threads per process. Three processes shared a CPU host, each pinned to its own pair of cores for receiving, the two robot episodes and the four forklift clips respectively. Times sum work per source. A sequential rerun can use any two available cores.

```bash
python benchmarks/fetch_footage.py footage
taskset -c 0,1 python benchmarks/selective.py footage > selective.jsonl
python benchmarks/verify_selective.py | diff -u evidence/selective.md -
python -m pytest -q tests/test_search.py
```

The verification command above checks the committed evidence without downloading footage. To check a fresh run, put the new selective.jsonl and a copy of evidence/pyramid.jsonl in a directory, then pass that directory to benchmarks/verify_selective.py.
