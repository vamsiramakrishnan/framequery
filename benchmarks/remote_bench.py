"""Benchmark ranges against full-object TorchCodec on a pinned public GCS sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

import torch
import torchcodec
from framequery.remote import GCSReader
from torchcodec.decoders import VideoDecoder

URI = "gs://cloud-samples-data/video/gbikes_dinosaur.mp4"
URL = "https://storage.googleapis.com/cloud-samples-data/video/gbikes_dinosaur.mp4"
GEN = "1551215365254966"
DIGEST = "1edd2dc26a3382c6790927dcb9e2aa19dbaa8716e97983022c61d29f991186f1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def emit(**kw):
    print(json.dumps(kw), flush=True)


def index(source):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_packets",
        "-show_entries",
        "packet=pts,duration,flags,pos,size",
        "-of",
        "json",
        source,
    ]
    packets = json.loads(subprocess.check_output(cmd))["packets"]
    table = [
        {
            "pts": p["pts"],
            "duration": p["duration"],
            "key_frame": int("K" in p["flags"]),
        }
        for p in sorted(packets, key=lambda p: p["pts"])
    ]
    assert len(table) == 1282
    keys = [i for i, p in enumerate(table) if p["key_frame"]]
    assert len(keys) == 42
    common = [keys[len(keys) * i // 4] for i in (1, 2, 3)]
    cluster = [
        k + offset
        for j in range(4)
        for k in common
        for offset in (2 + j * 2, 12 + j * 3)
    ]
    broad = [int((i + 0.5) * len(table) / 24) for i in range(24)]
    assert [p["pts"] for p in packets] == sorted(p["pts"] for p in packets)
    offsets = [
        (int(p["pos"]), int(p["size"]), bool("K" in p["flags"])) for p in packets
    ]
    return (
        offsets,
        json.dumps({"frames": table}).encode(),
        {
            "clustered": cluster,
            "uniform": [k for i in range(4) for k in broad[i::4]],
        },
    )


def windows(offsets, ids, total):
    # This MP4 has a front-loaded moov, monotone packet PTS and no B-frames.
    # Cover startup to the first video packet, then each requested GOP prefix.
    selected = set(ids)
    limits = {}
    key = None
    for i, (pos, size, is_key) in enumerate(offsets):
        if is_key:
            key = pos
        if i in selected:
            assert key is not None
            limits[key] = pos + size
    first_pos, first_size, _ = offsets[0]
    limits[0] = first_pos + first_size
    return [(lo, min(hi + 65536, total) - lo) for lo, hi in sorted(limits.items())]


def run(source, mapping, ids):
    t = time.monotonic()
    decoder = VideoDecoder(
        source,
        device="cpu",
        dimension_order="NHWC",
        num_ffmpeg_threads=1,
        custom_frame_mappings=mapping,
    )
    opened = time.monotonic()
    frames = decoder.get_frames_at(ids)
    elapsed = time.monotonic()
    timings = {"open_s": opened - t, "batch_s": elapsed - opened}
    return frames, timings


class LoggedReader(GCSReader):
    def __init__(self, *args, **kwargs):
        self.log = []
        super().__init__(*args, **kwargs)

    def _fetch(self, start, end):
        t = time.monotonic()
        payload = super()._fetch(start, end)
        self.log.append(
            {
                "start": start,
                "end": end,
                "bytes": len(payload),
                "elapsed_s": time.monotonic() - t,
                "sha256": sha(payload),
            }
        )
        print(f"GET {start}-{end}", file=sys.stderr, flush=True)
        return payload


def fingerprint(batch):
    return {
        "rgb": sha(batch.data.contiguous().numpy()),
        "pts": sha(batch.pts_seconds.contiguous().numpy()),
    }


def verify():
    """Check captured response lengths, output parity, timestamps and timing arithmetic."""
    root = Path(__file__).resolve().parents[1] / "evidence"
    seen = {}
    count = 0
    for filename, mode in (
        ("remote", "ranges"),
        ("remote_prefetch", "prefetch"),
        ("remote_initial", "initial"),
    ):
        rows = [
            json.loads(line)
            for line in (root / (filename + ".jsonl")).read_text().splitlines()
        ]
        assert len(rows) == 5
        control = rows[0]
        assert control["sha256"] == DIGEST and control["generation"] == GEN
        assert control["mode"] == "full_get" and control["bytes"] == 64_979_698
        for j, case in enumerate(("clustered", "uniform")):
            baseline, result = rows[1 + 2 * j : 3 + 2 * j]
            assert baseline["case"] == result["case"] == case
            assert (
                result["verified"]
                and baseline["mode"] == "full_decode"
                and result["mode"] == mode
            )
            assert len(baseline["ids"]) == len(set(baseline["ids"])) == 24
            for field in ("ids", "rgb", "pts"):
                key = case, field
                assert (
                    baseline[field]
                    == result[field]
                    == seen.setdefault(key, baseline[field])
                )
            stats = result["stats"]
            assert stats["requests"] == len(result["log"])
            assert stats["cache_bytes"] <= result.get("cache_limit", 8 * 1024**2)
            assert stats["bytes_fetched"] == sum(e["bytes"] for e in result["log"])
            for e in result["log"]:
                assert e["bytes"] == e["end"] - e["start"] + 1
                assert 0 <= e["start"] <= e["end"] < control["bytes"]
                assert len(e["sha256"]) == 64
            assert (
                abs(
                    baseline["full_s"]
                    - control["fetch_s"]
                    - baseline["open_s"]
                    - baseline["batch_s"]
                )
                < 1e-8
            )
            assert (
                abs(
                    result["total_s"]
                    - result["init_s"]
                    - result["open_s"]
                    - result["batch_s"]
                )
                < 1e-8
            )
            print(
                f"{mode:9s} {case:9s} {stats['requests']:2d} GETs {stats['bytes_fetched']:9,d} bytes "
                f"({control['bytes'] / stats['bytes_fetched']:.2f}x full/range), "
                f"{result['total_s']:.3f}s vs {baseline['full_s']:.3f}s full"
            )
            count += len(result["ids"])
    print(f"{count} frame positions checked across six recorded comparisons.")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "sample",
        nargs="?",
        type=Path,
        help="Previously downloaded copy to construct a reusable mapping",
    )
    p.add_argument("--block-size", type=int, default=2 * 1024**2)
    p.add_argument("--read-ahead", type=int, default=0)
    p.add_argument(
        "--cases",
        choices=["clustered", "uniform"],
        nargs="+",
        default=["clustered", "uniform"],
    )
    p.add_argument(
        "--live",
        action="store_true",
        help="Explicitly fetch the pinned public sample and issue live HTTP ranges",
    )
    p.add_argument(
        "--prefetch",
        action="store_true",
        help="Use exact packet offsets for this public fixture",
    )
    p.add_argument("--cache-bytes", type=int, default=8 * 1024**2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--initial",
        action="store_true",
        help="Coalesce the first probe with the sidecar ranges",
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Recompute captured results without network access",
    )
    args = p.parse_args()
    if args.verify:
        verify()
        return
    if args.sample is None:
        p.error("provide a local reference MP4 or pass --verify")
    if args.initial and not args.prefetch:
        p.error("--initial requires --prefetch")
    if not args.live:
        p.error("pass --live to issue requests to the anonymous public GCS endpoint")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert sha(args.sample.read_bytes()) == DIGEST
    t = time.monotonic()
    offsets, mapping, cases = index(args.sample)
    idx_s = time.monotonic() - t
    run(args.sample, mapping, [0])
    req = Request(URL + "?generation=" + GEN, headers={"Accept-Encoding": "identity"})
    t = time.monotonic()
    with urlopen(req, timeout=90) as response:
        assert response.status == 200 and response.headers["x-goog-generation"] == GEN
        body = response.read()
        etag = response.headers["etag"]
    full_fetch = time.monotonic() - t
    assert sha(body) == DIGEST
    emit(
        mode="full_get",
        url=URL,
        generation=GEN,
        etag=etag,
        sha256=DIGEST,
        bytes=len(body),
        fetch_s=full_fetch,
        torch=torch.__version__,
        torchcodec=torchcodec.__version__,
        mapping_bytes=len(mapping),
        mapping_s=idx_s,
        mapping_sha256=sha(mapping),
        packet_sidecar_bytes=len(json.dumps(offsets).encode()) if args.prefetch else 0,
    )
    for case in args.cases:
        ids = cases[case]
        reference, base = run(body, mapping, ids)
        expected = fingerprint(reference)
        assert len(ids) == len(reference.data) == 24
        emit(
            mode="full_decode",
            case=case,
            ids=ids,
            **expected,
            **base,
            full_s=full_fetch + sum(base.values()),
        )
        t = time.monotonic()
        with LoggedReader(
            URI,
            generation=GEN,
            block_size=args.block_size,
            read_ahead=args.read_ahead,
            cache_bytes=args.cache_bytes,
            timeout=60,
            initial_ranges=windows(offsets, ids, args.sample.stat().st_size)
            if args.initial
            else (),
            workers=args.workers,
        ) as remote:
            if args.prefetch and not args.initial:
                remote.prefetch(
                    windows(offsets, ids, remote.size), workers=args.workers
                )
            init = time.monotonic() - t
            result, timings = run(remote, mapping, ids)
            assert (
                remote.etag == etag
                and remote.size == len(body)
                and remote.generation == GEN
            )
            assert torch.equal(reference.data, result.data) and torch.equal(
                reference.pts_seconds, result.pts_seconds
            )
            assert sum(r["bytes"] for r in remote.log) == remote.stats["bytes_fetched"]
            assert all(
                sha(body[r["start"] : r["end"] + 1]) == r["sha256"] for r in remote.log
            )
            emit(
                mode=("initial" if args.initial else "prefetch")
                if args.prefetch
                else "ranges",
                cache_limit=args.cache_bytes,
                workers=args.workers if args.prefetch else 1,
                case=case,
                ids=ids,
                **fingerprint(result),
                **timings,
                init_s=init,
                total_s=init + sum(timings.values()),
                block_size=args.block_size,
                read_ahead=args.read_ahead,
                stats=remote.stats,
                log=remote.log,
                verified=True,
            )
            del result
        del reference


if __name__ == "__main__":
    main()
