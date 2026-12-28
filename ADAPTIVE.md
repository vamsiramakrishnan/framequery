# On-demand video windows

Use `AdaptiveReader` for a local recording when the next frame indices arrive online. It opens one exact CPU TorchCodec decoder, retains requested crops and may fill short intervals after repeated misses. If the entire request is known, pass all IDs together. For frequent scans of a small clip, a fully materialized array may be cheaper.

```python
from framequery import AdaptiveReader

reader = AdaptiveReader(
    "footage/warehouse/supply.mp4",
    region=(400, 176, 624, 400),
    cache_bytes=32 << 20,
)
batch = reader.get_frames_at([1137, 1138, 1137, 1136])
again = reader.get_frames_at([1139, 1140])
print(reader.stats)
```

The result is a TorchCodec `FrameBatch` with independent NHWC RGB uint8 pixels and float64 presentation times and durations. Zero-based IDs preserve order and repeats. The optional crop uses half-open left, top, right and bottom pixel edges. Use an immutable local file and recreate the reader after replacing it. Calls on one reader serialize.

## Admission

- On a miss the requested rows can occupy free space. By default a second call missing in the same 16-frame display interval promotes that group. Only demand in a promoted group can evict older rows.
- With `prefetch="auto"`, a known mean gap between keyframes above four frames enables filling the remaining holes of a promoted group. This is a performance hint from the decoder's optional private keyframe mapping. If unavailable, speculative reads stay off. Override with `prefetch=True` or `False`. Extra rows must fit in vacant slots after reserving space for demand.
- The cache budget covers stored pixels, PTS and duration. It excludes Python metadata, decoder state, temporary batches and output. A 224×224 crop consumes 150,544 bytes per retained row, so 32 MiB permits 222 rows and 8 MiB permits 55. Setting the budget to zero disables storage.
- `decoded_frames` counts frame IDs requested from TorchCodec, including extra materialization. The codec can reconstruct additional pictures internally. A higher count can still win when a few contiguous reads replace many seeks.

## CPU benchmark

The [input manifest](benchmarks/footage.json) pins the original recordings, attribution, usage terms, SHA-256 digests and 224×224 crops. The traces are seeded simulations of browsing those real videos. They are not observed customer traffic.

- **Scrub** interleaves six timeline locations. Each of eight rounds visits every location in random order and requests a random four-frame window in its 19-frame span. This yields 48 requests and 87 distinct frames.
- **Sparse** uses 16 random four-frame windows across the whole source. Each source has 59–64 distinct frames in this trace.
- **Pressure** replays the scrub trace under 8 MiB, forcing evictions. Both other cases have 32 MiB.

Each trial starts with a fresh reader and performs the trace twice. Timed work includes decoder open, cache allocation, fill, every seek and output delivery. Imports, warm-up on separate decoders, file identity checks by the harness and post-read verification are outside the timer. The adaptive reader's file checks are included. Input files may already be in the OS page cache. Runs rotate method order and use one PyTorch thread, two FFmpeg threads and two pinned CPU cores. Other benchmark processes shared the host on separate cores.

The **LRU** control uses a persistent exact TorchCodec decoder with compact NumPy slots under the same payload limit. It marks requested hits as recent before inserting misses. It batches sorted missing IDs, reads contiguous ranges when possible and uses native center crops where applicable. **NumPy** pays for an entire decoded 224×224 timeline, then gathers requested rows. It runs on the 301-frame industrial clip (45.3 MB) and the 1,500-frame robot episode (225.8 MB), beyond the bounded readers' budgets. The warehouse timeline would require 1.12 GB, above the 300 MiB resident-control cap. The [full-store study](CLIPS.md) includes a separate resident measurement for that clip.

## Measured results

Across all 27 pairs of online sessions, exact TorchCodec LRU took 83.968 s and adaptive took 80.291 s, a **1.046×** ratio. The best median gain was 1.54× on warehouse scrubbing. A full NumPy cache won on forklift scrubbing when given enough memory. Sparse aisle access took 35% longer with adaptive, which decoded 32 extra frames. The data show no 100× win for online reads against this baseline.

Times are median seconds per session including setup, first pass and replay, with three fresh starts per method. The ratios compare the medians and the sums of all three complete trials. Values above 1× favor adaptive. The last two columns show cumulative decoded IDs per session and median replay time alone, in LRU / adaptive order. Under pressure the replay still incurs misses.

| Source | Trace | LRU s | Adaptive s | Full NumPy s | Median ratio | Sum ratio | Decoded IDs | Replay ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Warehouse receiving | scrub | 3.840 | 2.492 | — | 1.54× | 1.68× | 87 / 150 | 2.33 / 2.87 |
| Forklift aisle | scrub | 3.821 | 3.096 | 2.217 | 1.23× | 1.20× | 87 / 176 | 2.74 / 3.38 |
| Mobile ALOHA | scrub | 0.220 | 0.224 | 2.024 | 0.98× | 1.03× | 87 / 87 | 4.38 / 3.49 |
| Warehouse receiving | sparse | 1.579 | 1.590 | — | 0.99× | 1.00× | 64 / 64 | 0.99 / 1.14 |
| Forklift aisle | sparse | 1.474 | 1.989 | 2.284 | 0.74× | 0.78× | 59 / 91 | 0.77 / 1.19 |
| Mobile ALOHA | sparse | 0.161 | 0.148 | 1.998 | 1.09× | 1.12× | 64 / 64 | 1.24 / 1.25 |
| Warehouse receiving | pressure | 7.513 | 7.893 | — | 0.95× | 0.95× | 206 / 210 | 3621.31 / 3455.52 |
| Forklift aisle | pressure | 8.484 | 8.921 | — | 0.95× | 0.95× | 206 / 203 | 3868.70 / 4270.00 |
| Mobile ALOHA | pressure | 0.543 | 0.395 | — | 1.38× | 1.39× | 206 / 189 | 193.75 / 168.95 |

**Equivalence.** Every pass matched the LRU control's SHA-256 over ordered RGB bytes, PTS and durations. The current policy study delivered 19,200 frame positions across all methods and repeats, counting overlapping windows. The test measures frame delivery. It contains no model or task labels.

**Policy tuning.** The [raw trials](evidence/adaptive.jsonl) also preserve the original pilot. Under pressure, speculative fills displaced useful rows, driving decoded IDs to 770, 785 and 910 on the warehouse, aisle and robot respectively, versus 206 for LRU. Using only vacant capacity for speculation and disabling it on short GOPs brought those counts down to 210, 203 and 189. We reran all methods on the same inputs and traces after tuning, so the results are in-sample. The table uses only the `auto` records. Fresh runs reproduce the current policy.

## Reproduce

Use the tested environment from [CLIPS.md](CLIPS.md). From the project root, verify the checked-in receipts offline with the Python standard library.

```bash
python benchmarks/adaptive.py --check evidence/adaptive.jsonl
```

For a fresh run, place the manifest inputs under `footage`, then use two available cores. The first command below downloads the licensed public corpus. The benchmark itself uses the three listed inputs and needs no network or model weights.

```bash
python benchmarks/fetch_footage.py footage
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 3,4 python benchmarks/adaptive.py footage > run.jsonl
taskset -c 3,4 python benchmarks/adaptive.py footage --pressure >> run.jsonl
python benchmarks/adaptive.py --check run.jsonl
```
