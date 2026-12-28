"""Probe an actual TorchCodec NVDEC decode and the shared CUDA dispatch path."""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def probe(source, device, max_rgb_error):
    import torch
    import torchcodec
    from framequery.execution import Consumer, decode_batch, open_decoder, run_shared

    if torch.device(device).type != "cuda":
        raise ValueError("The hardware probe requires a CUDA device")
    if not 0 <= max_rgb_error <= 255:
        raise ValueError("Invalid RGB error threshold")
    report = {
        "torch": torch.__version__,
        "torchcodec": torchcodec.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "devices": torch.cuda.device_count(),
        "requested": device,
        "nvdec_verified": False,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    if not report["cuda_available"]:
        try:
            open_decoder(source, device=device)
        except RuntimeError as exc:
            report.update(status="unavailable", reason=str(exc))
            return report
        raise AssertionError("GPU request unexpectedly accepted without CUDA")
    try:
        reader = open_decoder(source, device=device)
        cpu = open_decoder(source)
        if len(reader) != len(cpu) or not len(cpu):
            raise ValueError("Different or empty CPU and CUDA frame counts")
        ids = sorted({i * (len(cpu) - 1) // 7 for i in range(8)})
        gpu_batch = decode_batch(reader, ids, device=device)
        reference = decode_batch(cpu, ids)
        torch.cuda.synchronize(device)
        report.update(
            gpu=torch.cuda.get_device_name(device),
            nvdec_verified=True,
            status_detail=str(reader.cpu_fallback),
            frames=ids,
        )
        torch.testing.assert_close(
            gpu_batch.pts_seconds.cpu(), reference.pts_seconds, atol=1e-8, rtol=0
        )
        error = (gpu_batch.data.cpu().to(torch.int16) - reference.data).abs()
        report.update(
            max_rgb_error=int(error.max()),
            allowed_max_rgb_error=max_rgb_error,
            mean_rgb_error=float(error.float().mean()),
        )
        if report["max_rgb_error"] > max_rgb_error:
            raise ValueError(
                "CUDA and CPU pixels differ beyond the specified tolerance"
            )

        def prepare(x):
            return x.to(torch.int32)

        def sums(x):
            return x.sum((2, 3))

        def maxima(x):
            return x.amax((2, 3))

        jobs = {
            "sums": Consumer(ids, sums, prepare),
            "maxima": Consumer(ids[::-1] + ids[:1], maxima, prepare),
        }
        out = run_shared(source, jobs, device=device, batch_size=4)
        for name, job in jobs.items():
            positions = [ids.index(i) for i in job.indices]
            expected = job.model(prepare(gpu_batch.data))[positions]
            torch.testing.assert_close(torch.stack(out[name]), expected, rtol=0, atol=0)
        torch.cuda.synchronize(device)
        report.update(status="passed", verified_outputs=sum(map(len, out.values())))
    except (RuntimeError, AssertionError, ValueError, OSError, ImportError) as exc:
        report.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-rgb-error", type=int, default=0)
    args = parser.parse_args()
    result = probe(args.source, args.device, args.max_rgb_error)
    print(json.dumps(result, indent=2))
    sys.exit({"passed": 0, "failed": 1, "unavailable": 2}[result["status"]])
