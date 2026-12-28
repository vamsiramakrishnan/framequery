# What reached 10×

The comparison unit is one complete query, including delivery of detector rows. Asking for changed frames is different from asking for all detections. The test uses the same explicit filter in each arm. For the dense arm we give it the answer to the frame filter for free and apply it to the final rows. The stronger manual arm evaluates it before inference.

## Primary paired experiment

The installed Python wheel ran three rotated trials on the nonempty clip at the strict threshold. We chose that clip after the wider sweep because the other two had no eligible frames. It is a follow-up on the same data, not an independent holdout. With a mean absolute luma change of at least eight, 16 of 240 frames were eligible. All five paths returned exactly the same 27 predictions, including ordering, frame indices, timestamps, scores, class names and box coordinates.

| Path | Median | Range |
| --- | ---: | ---: |
| TorchCodec batched dense inference | 14.023 s | 13.804–14.333 s |
| Manual early filter with a new PyAV scan | 1.297 s | 1.116–1.407 s |
| FrameQuery, new index on disk | 1.086 s | 0.867–1.107 s |
| TorchCodec with resident NumPy change scores | 1.184 s | 0.703–1.205 s |
| FrameQuery with resident index | 0.827 s | 0.719–0.859 s |

The first-use speedup is 12.91× over dense inference and 1.19× over manual early filtering. The manual and library preindexed runs have overlapping ranges. With the same 16 frame IDs and two batches, a separate nine-pair raw-frame test measured 55.9 ms for direct TorchCodec and 56.1 ms for FrameQuery. RGB digests and timestamps matched. No model work was timed in the raw comparison.

These local runs included file open, planning, requested decoding and model execution. First use includes source hashing, index construction, atomic publication and sync. Warm runs reuse the in-memory change index. The OS page cache was warm. Timings exclude imports, model loading, a warm-up batch and result verification. They represent an already running application on a shared host. The model was SSDLite320 MobileNet V3 Large, with its default COCO weights and score floor of 0.5. Agreement with dense outputs does not establish real-world detector accuracy.

## Sensitivity across three camera clips

All inputs have 240 H.264 frames, 640 × 360 and 15 fps. They are controlled derivatives from three Intel sample videos. The first 240 frames receive successive timestamps without duplication. Results sum per-clip medians. The selection sweep used three passes at 1 and 8, one pass elsewhere. The dense reference took 47.128 s for 720 frames and produced 250 rows. Sorted batched reads use one FFmpeg thread and batches of 12. PyTorch used three threads.

| Required mean change | Inferred frames | Matching rows | FrameQuery warm | Fresh manual filter | Speedup over dense |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 493 | 233 | 30.781 s | 34.033 s | 1.53× |
| 1 | 252 | 196 | 18.141 s | 18.513 s | 2.60× |
| 2 | 148 | 103 | 8.591 s | 9.752 s | 5.49× |
| 4 | 75 | 69 | 4.139 s | 5.725 s | 11.39× |
| 8 | 16 | 27 | 1.123 s | 2.154 s | 41.96× |
| 16 | 0 | 0 | Excluded | Excluded | Empty |

The three 664,764-byte indexes took a combined 0.816 s to build and 4.2 ms to reopen in this run. The 41.96× figure includes two empty clips. A separate three-pass follow-up gave both paths resident change information. At threshold four, the library took 3.794 s compared with manual 3.685 s. At eight, it took 0.721 s compared with manual 0.816 s. Runs occurred at different levels of host contention. Compare within a matched run. The installed-wheel paired comparison above is the main latency result.

## Repeating queries and sharing work

Sixteen distinct full-timeline region and confidence queries on test2 all produced nonempty results. They returned 630 matching rows across overlapping requests. Sixteen independent passes took 261.527 s. One Arrow snapshot plus sixteen verified reopens took 15.432 s, including 15.341 s to build. A single hand-shared TorchCodec pass and in-memory filtering took 16.101 s. That is 16.95× over repeated work and 1.04× over explicit reuse. This workload was run once. The snapshot also works across processes. Timings for tiny, already-resident data favor Python list filtering.

Other references cover [online access](ONLINE.md), [multi-model execution](EXECUTION.md), [Arrow and SQL](CATALOG.md) and [public GCS](REMOTE.md). A public GCS trial used an existing generation-matched sidecar. Clustered access transferred 13.77× fewer bytes and ran 1.50× faster. Uniform access ran 3.14× slower. These are single network observations. A CPU-only host could verify only that CUDA requests fail explicitly when unavailable.

## Check the evidence

Run from the project directory. The first command needs only the Python standard library. Other commands use the installed dependencies. These checks compare recorded results. They do not fetch media or execute new inference.

```bash
python -B benchmarks/verify.py
python -B benchmarks/online.py --check evidence/online.jsonl
python -B benchmarks/shared_bench.py --check evidence/shared.jsonl
python -B benchmarks/remote_bench.py --verify
python -B benchmarks/repeat.py --check evidence/repeat.jsonl
```

## Replay the experiments

Captured with Linux x86-64 on a shared AMD EPYC 9V74 host, Rust 1.101.0, maturin 1.17.1, Python 3.12.16, FFmpeg 7.1.6 with libx264, PyAV 19.1.0, NumPy 2.5.5, Torch 2.16.0+cpu, TorchVision 0.29.2+cpu, TorchCodec 1.0.0+cpu, PyArrow 27.0.0 and DuckDB 2.0.1. Run in a fresh source copy to preserve the original evidence. The scripts deliberately verify the original input digests. Different FFmpeg and x264 builds may yield different files. Substitute available CPU IDs.

```bash
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
inputs=$(mktemp -d)
mkdir "$inputs/sources"
for f in people-detection.mp4 car-detection.mp4 person-bicycle-car-detection.mp4; do
  curl -fLsS "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/$f" -o "$inputs/sources/$f"
done
python benchmarks/prepare.py "$inputs" > "$inputs/manifest.jsonl"
diff -u evidence/sources.jsonl "$inputs/manifest.jsonl"
taskset -c 0-2 python benchmarks/dense.py "$inputs" >evidence/dense.jsonl
taskset -c 0-2 python benchmarks/gates.py "$inputs" >evidence/gates.jsonl
taskset -c 0-2 python benchmarks/confirm.py "$inputs" >evidence/confirm.jsonl
taskset -c 3-5 python benchmarks/repeat.py "$inputs/test2.mp4" >evidence/repeat.jsonl
taskset -c 0-2 python benchmarks/paired.py "$inputs/test2.mp4" >evidence/paired.jsonl
python benchmarks/verify.py
```

Source media and third-party model weights are not redistributed. TorchVision will fetch missing weights. The shared-model, remote, catalog and online benchmarks have separate instructions in their respective documents.
