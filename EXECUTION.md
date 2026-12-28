# Run multiple models on one video

FrameQuery decodes the sorted union of requested frame numbers. Each distinct frame enters the decoder once per plan. The decoder may internally read other frames to reconstruct them. Consumers can request different subsets, orderings and duplicates. Assign the same deterministic transform object to multiple consumers to compute it once over their shared input rows.

```python
from framequery.execution import Consumer, run_shared
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    ShuffleNet_V2_X0_5_Weights,
    mobilenet_v3_small,
    shufflenet_v2_x0_5,
)

a = MobileNet_V3_Small_Weights.IMAGENET1K_V1
b = ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1
# These specific classifier weights use the same resize, crop and normalization.
prepare = a.transforms()
jobs = {
    "mobile": Consumer([40, 8, 40], mobilenet_v3_small(weights=a).eval(), prepare),
    "shuffle": Consumer([8, 16], shufflenet_v2_x0_5(weights=b).eval(), prepare),
}
out = run_shared("video.mp4", jobs, batch_size=8)
assert len(out["mobile"]) == 3
```

The example uses the optional detection dependencies and downloads pretrained weights on first use. Different transform objects are independent, even if their configurations compare equal. Reuse requires identical semantics. Put a detector's own preprocessing in its consumer if it expects different input. The runtime does not infer equivalence of learned model layers.

## Input and output contracts

- Pass a path, encoded bytes, a TorchCodec-compatible seekable file object or a decoder implementing `get_frames_at(indices)`. A supplied decoder owns its own seeking guarantees and must emit NCHW RGB tensors and a one-dimensional `pts_seconds` tensor. The caller owns any open files. Factory readers use exact seeking and one FFmpeg thread. A complete scan for an exact frame map can dominate opening a remote file.
- Indices are zero-based and nonnegative. The Rust planner sorts and combines all requests ahead of execution. Planning metadata scales with the number of requests and consumers. The size limit applies to distinct decoded rows per step and to rows per model call. Many duplicate requests can trigger multiple bounded model calls.
- Use frame-local, deterministic functions. The transform takes an NCHW tensor and returns a tensor with the same number of rows. The model receives that tensor, or the original frames if no transform is set. The runner uses Torch inference mode. Set modules to evaluation mode and place them on the requested device before submission. Operations depending on neighboring frames, batch statistics, random draws or execution order can change behavior when batched differently.
- A model returns a tensor with one row per input, a dictionary of batched outputs, or a list or tuple containing one result per input, such as detector dictionaries. Wrap models returning multiple heads in a dictionary to distinguish heads from a sequence of per-frame outputs. The executor isolates shared input tensors from in-place consumer operations. It executes models serially and uses additional copies where necessary.
- `run_shared` returns a dictionary of lists in each consumer's original order. It retains all outputs. For a bounded stream use `iter_shared`. Each `BatchResult` has `name`, `positions` in that consumer's original request, source `indices`, `pts_seconds`, and `data`. Results arrive in decoding order. Release each chunk as you finish processing it.

```python
from framequery.execution import iter_shared

for chunk in iter_shared("video.mp4", jobs, batch_size=8):
    print(chunk.name, chunk.positions, chunk.indices, chunk.pts_seconds)
```

## CUDA and NVDEC

The default device is CPU. Pass `device="cuda:0"` to open an NVDEC reader. CUDA-enabled PyTorch, TorchCodec with the NVDEC backend and compatible hardware and driver libraries must be present. GPU requests fail if CUDA is unavailable, if a decoded batch is on the wrong device, or if TorchCodec reports CPU fallback or an unknown fallback state. Supplied decoders must expose a known fallback status. For an explicit NVDEC choice use a source or a reader created with `open_decoder(source, device="cuda:0")`. Preconstructed decoders retain their own backend settings. GPU validation checks tensor placement at execution boundaries. It cannot detect a CPU operation hidden inside a custom model that moves the output back to the GPU.

```bash
python benchmarks/gpu_probe.py /path/to/video.mp4 --device cuda:0
```

The probe checks hardware status and compares up to eight CPU and CUDA frames, including timestamps. It then runs two reductions over shared CUDA inputs and checks reordered and duplicate outputs against direct CUDA results. RGB comparison defaults to exact equality. An explicit `--max-rgb-error N` allows a maximum integer channel difference and records the choice. Exit codes are 0 for a verified pass, 1 for a failed check, and 2 for unavailable CUDA. This host had a CPU-only PyTorch build. Hardware performance and correctness remain unverified.

## Reproduce the CPU comparison

Run from the package root in an environment with the native extension and the optional detection dependencies. Substitute two CPU IDs and the directory containing test1.mp4, test2.mp4 and test3.mp4. The source hashes, versions and model weight digests are in the first line of evidence/shared.jsonl.

```bash
python benchmarks/shared_bench.py --check evidence/shared.jsonl
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 3,4 python benchmarks/shared_bench.py --inputs /path/to/inputs > /tmp/fq-shared.jsonl
python benchmarks/shared_bench.py --check /tmp/fq-shared.jsonl
```

All modes use the same TorchCodec settings. Independent pipelines decode for each model. The manual baseline decodes once and hands one prepared tensor directly to the two classifiers. FrameQuery performs planning, routing and shared execution. The manual implementation assumes all consumers ask for the same frames and that the models never mutate inputs. The benchmark supplies this favorable case deliberately. Both classifiers use their own ImageNet weights. The trio adds SSDLite320 MobileNet V3 Large with COCO weights and separate detector preprocessing.

Each matched comparison uses twelve frame indices, sampled across a clip for sparse tests or the first twelve frames for dense tests. Three trials per clip rotate mode order on three local clips. Predicted logits, detector boxes, scores, labels and timestamps are checked by tensor digest. Timers include the execution calls and exclude model loading, reader construction, warm-up and hashing. Reader opening costs are recorded separately. The parallel row compares two one-thread baseline workers against FrameQuery's serial dispatch with one Torch thread. Other rows run each model in sequence with two Torch threads. Wall speedups are medians of paired ratios. CPU savings use total process seconds. Process RSS is the high-water mark across all methods. These short trials on a shared host are directional.
