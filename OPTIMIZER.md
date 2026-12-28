# Exact window queries

Find any witness, the earliest match, or every match across overlapping sets of display frames. A signal supplies a measurement. Only an explicit condition changes which frames qualify. The library contains no camera names, learned thresholds, scene presets, or task-specific rules.

**Measured result.** On ten recordings held back until the optimizer was frozen, cached TorchCodec took 20.598 s and FrameQuery took 22.324 s across two sweeps, **0.923×**. Both produced the same answers and evidence. The prior 30 recordings gave 0.986× with the revised scheduler. [Raw measurements and accuracy checks](evidence/optimizer.md) include the slower pilot, per-run times, materialized frames and setup costs.

**Recall limit.** The optimizer preserved every requested answer, including each exact first match. At threshold 0.5 on the fresh industrial set, SSDLite missed all 60 visually positive center samples. Faster R-CNN found 50 of 60 on the same pixels in a separate accuracy run. The four-sample window results were 0/16 and 14/16 respectively. A cheaper model is unsafe as an exclusion test here. The independent review was provisional and had few negatives.

**Where time went.** The two controls and FrameQuery materialized the same 104 of 11,900 robot frame positions per sweep. All three industrial paths scored the same 64 images on the fresh set. At the measured setup and open costs, even free query execution falls short of 100×. In the separate model-free patch trial, the wave control used 192 probes against FrameQuery’s 384 across two passes. FrameQuery took 95.458 s against 75.686 s. A high hit rate can reward early stopping even when the decoder needs to seek backwards.

## Example

Given a local recording and a numeric reading for every display frame, find the first frame in each window where a motor is active and the image contains a near-white patch. The example asks about brightness directly. A bright patch alone says nothing about object identity.

```python
from framequery import Session, Signal


def inspect(path, readings, windows, active_level):
    opt = Session(".framequery", batch_size=4).optimize(path, cache_bytes=128 << 20)
    motor = Signal.series("motor", readings)
    bright = Signal.patch(
        "near-white pixels", lambda rgb: rgb.amin(1) >= 250, size=(8, 8), stride=8
    )
    conditions = motor.at_least(active_level), bright.at_least(48)
    answer = opt.find(windows, *conditions, mode="first", max_frames=64)
    if not answer.complete:
        answer = opt.find(windows, *conditions, mode="first")
    if not answer.complete:
        raise ValueError(answer.unresolved)
    ids = sorted({i for hits in answer.matches for i in hits})
    evidence = opt.reader.get_frames_at(ids) if ids else None
    return answer, evidence
```

Use `windows=[range(start, end), ...]` for half-open intervals or lists of arbitrary display IDs for sampled questions. Each window is a set. Duplicate and out-of-order IDs are normalized. Results preserve window order. Empty windows are complete. A sampled search makes no claim about unexamined instants. Fetching evidence returns NHWC RGB bytes, presentation timestamps and durations in seconds.

| Mode | Complete result for each window | Safe early stop |
|---|---|---|
| `any` (default) | One qualifying ID or an empty tuple | A single verified hit, including one in cache |
| `first` | Earliest qualifying ID or an empty tuple | A hit with all earlier candidates excluded |
| `all` | All qualifying IDs in increasing order | Every candidate resolved |

Check `answer.complete` before claiming absence. `answer.unresolved` lists unknown IDs by window. A missing value can become irrelevant, for example when another condition in an AND is false. An unknown before a known hit blocks `first`, while `any` can return the hit. Unknowns are retried on the next call. Repeating a tiny budget can continually retry the same missing reading. Resolve the missing source or raise the budget to advance.

## Execution

- A `Signal(name, evaluate, cost=...)` callback takes NCHW uint8 CPU RGB and returns one finite score or `None` per frame. Set `pixels=False` for a callback taking a tuple of frame IDs. `Signal.series` snapshots a dense finite NumPy column. The caller must validate clock alignment. `Signal.patch` uses integer prefix differences on a caller-provided NHW boolean mask to count true pixels in full, stride-aligned patches and returns the maximum count.
- Use `at_least` or `below` to compare raw scores. Metadata runs before pixel callbacks. Within each group, the planner orders conditions by cost divided by estimated probability of stopping. For `combine="and"` that probability is `1 - pass_rate`. For `combine="or"` it is `pass_rate`. Inspect the order with `opt.explain(*conditions, combine="and")`. All-dense queries use vectorized comparisons with no pixel reads.
- Rust schedules each ID once across all windows. For `any`, `priority={id: score}` prefers higher scores within a window, then IDs shared by more windows, then earlier IDs. Missing priorities default to zero. Cached witnesses can win first. Independent probes in a round run in display order. A hint from `session.scan(path).changed(level).frame_indices()` can prioritize motion without excluding static objects. Only use motion as a filter if the question requires motion.
- `first` switches to sorted batches when the next round would seek backwards. `schedule="wave"` keeps one next probe per unresolved window, which can save evaluations at the price of extra seeks. Budgeted probes also use rounds. `max_frames` caps distinct frames sent to fresh pixel callbacks across one call, including RGB cache hits. It does not limit individual model calls or internal decoder work. `pixel_frames` and `evaluated` count fresh frame probes and callback rows respectively.
- One CPU optimizer owns an exact-seek reader, a byte-limited RGB cache and a scalar LRU keyed by signal object and display ID. Reuse the same immutable signal for different thresholds. Make a fresh signal when changing preprocessing, model weights, prompts or telemetry. Callbacks must be deterministic, read-only, frame-local and independent of batch membership. Only finite scores enter the LRU. Dense snapshots, unique IDs, window membership, per-call results and temporary batches are separate from the cache limits. Partition large recordings accordingly.
- `Session.optimize` inherits batch size. Pass a detector explicitly through a signal. The recording must be immutable. File-token checks guard against local replacement before and after a query. The optimizer does not persist scores or invoke a hosted model.

For ordered events use `sequences(stages, max_gap)`, where each stage is a sorted, duplicate-free list of display IDs. It returns the earliest complete chain per viable start, with strictly increasing IDs and an inclusive maximum gap per step. Rust builds links backwards so a locally early dead end cannot suppress a later valid path. For example, `sequences([[0, 1], [1, 4], [8]], 4)` returns `[[0, 4, 8], [1, 4, 8]]`. Split stages by track before matching if identity matters. The gap is measured in frames, so convert time constraints explicitly for variable frame rates.

## What the benchmark measures

**Independent check.** Four new industrial clips and six new Mobile ALOHA episodes were acquired after freezing the planner. They contain 533 H.264 frames and 11,900 AV1 frames. They are distinct recordings from known settings. Eight of 56 industrial windows are positive under the specified detector. A single episode has no gripper crossings. This small test checks transfer across recordings, with no claim of generalization to an unknown site.

**Original trial.** Twelve industrial clips comprise seven aisle clips, four production clips and a separate USACE Memphis forklift recording. Eighteen robot episodes cover six tasks, including shrimp. The initial 30 sources were new to this benchmark relative to the earlier project studies. We reused them after observing the pilot to test chronological batching and dense telemetry. The pilot used round-based probes, scalar callbacks and no synthetic warm-up. These changes and varying CPU load preclude a controlled attribution of the difference. Manifests contain hashes, source attribution and dimensions. Near-duplicate screening excluded overlapping industrial candidates. No source video or weights ship with the code.

**Industrial question.** Take 16 display IDs at the midpoints of equal frame-count bins. Find the first sample in each window with a person whose predicted box center is in the middle horizontal third. Run three related requests with (threshold, width, step) of (0.50, 4, 4), (0.75, 8, 4), (0.30, 4, 2). All methods use the same full-frame SSDLite weights with a 0.05 emission floor. A separate exhaustive reference checks every grid point. The additional model-free trial replaces detector confidence with the maximum fraction of pixels having all RGB channels at least 250 in any non-overlapping 8×8 tile. NumPy separately verifies those scores' query results. This measures a literal pixel property.

**Robot question.** Verify Parquet frame IDs and 50 Hz timestamps, then find every crossing of the 0.5 gripper threshold on state channels 6 and 13. Return before-and-after full RGB evidence. Find each opening followed by a closing within 100 frames. The independent reference walks every row. These predicates describe motor state. A successful grasp would require separate labels.

**Controls.** Both retain a persistent TorchCodec decoder per recording, sorted unique misses, contiguous range reads, a 128 MiB RGB and timing payload budget, batch size four, two decoder threads and shared raw scores. The stream control fills the full requested grid once. The wave control stops per window and reuses scores across thresholds. The robot control uses vectorized threshold crossings, binary search for sequences and only requested evidence reads. We take the faster complete control per domain over both sweeps. No per-clip selection. FrameQuery uses TorchCodec for decoding too.

**Accounting.** The timer includes local source checksums, fresh decoder construction, model construction and weight hashing once per corpus sweep, telemetry, planning, inference, evidence retrieval, full RGB digests and compact JSON serialization. Timing excludes downloads, imports, a synthetic dispatch warm-up, reference generation, process exit and log output. No persistent score cache survives a sweep. Local filesystem pages may be warm. Two pinned logical CPUs per process, one PyTorch compute thread, shared host, opposite order in the second sweep. Ratios near parity are descriptive. The endpoints are serialized query answers and evidence digests. There is no network or agent reasoning in this benchmark.

**Accuracy.** The blinded visual checks use one model-assisted annotation pass without human adjudication. The report separates agreement with the executable query from agreement with those provisional labels. Adjacent samples are correlated. Faster R-CNN at 480/864 image limits is a separate quality check. The replay counts expensive probes using recorded scores and ignores the cost of obtaining cheap scores. It cannot establish wall-clock speedup.

## Reproduce

Run `python -I -S benchmarks/verify_optimizer.py | diff -u evidence/optimizer.md -` for offline verification. It recomputes expected answers and evidence digests from the reference records, checks both orders and every timed result, and rebuilds the tables. Reproducing the source-level reference requires the original inputs.

For a full run use the [installation instructions](README.md#install), PyArrow and the specified CPU packages. Review source terms before using `--fetch`. The pinned shrimp dataset card omits a license. Omit `--fetch` to verify existing local copies. Cache the default TorchVision detector weights first. Choose two available logical CPUs for `taskset`.

```bash
root=/path/to/inputs
out=$(mktemp -d)
for split in original confirmation; do
  flags=()
  folder="$out"
  if [ "$split" = confirmation ]; then
    flags=(--confirm)
    folder="$out/confirmation"
    mkdir "$folder"
  fi
  python benchmarks/fetch_optimizer.py "$root" --fetch "${flags[@]}"
  for domain in robot warehouse; do
    taskset -c 0,1 python benchmarks/optimizer_bench.py "$root" "$domain" "${flags[@]}" > "$folder/optimizer_$domain.jsonl"
  done
  taskset -c 0,1 python benchmarks/optimizer_oracle.py "$root" "${flags[@]}" > "$folder/optimizer_oracle.json"
  taskset -c 0,1 python benchmarks/optimizer_oracle.py "$root" --strong "${flags[@]}" > "$folder/optimizer_strong.json"
done
for domain in robot warehouse; do
  taskset -c 0,1 python benchmarks/optimizer_bench.py "$root" "$domain" --pilot > "$out/optimizer_${domain}_pilot.jsonl"
done
taskset -c 0,1 python benchmarks/optimizer_bench.py "$root" patch > "$out/optimizer_patch.jsonl"
taskset -c 0,1 python benchmarks/optimizer_oracle.py "$root" --patch > "$out/optimizer_patch_oracle.json"
python -I -S benchmarks/verify_optimizer.py "$out"
```
