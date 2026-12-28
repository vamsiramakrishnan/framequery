"""Mobile ALOHA visual retrieval, checked against gripper-state transitions."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import torch
import torchvision
from framequery.catalog import pipeline_fingerprint
from framequery.tracks import Observation, TrackIndex
from gripper import windows
from multicam import CROP, VIEWS, decoder, inputs
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

WEIGHTS = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"


def transitions(path):
    events, ids = windows(path)
    states = pq.read_table(path, columns=["observation.state"]).column(0).to_pylist()
    # An exact transition requires this same joint condition to change at t.
    on = (np.asarray(states)[:, [6, 13]] > 0.5).all(axis=1)
    truth = {i: bool(on[i]) for i in range(1, len(on)) if on[i - 1] != on[i]}
    if list(truth) != events:
        raise AssertionError("Unexpected transitions")
    return truth, ids


@torch.inference_mode()
def trial(root, db):
    videos, telemetry = inputs(root, False)
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    backbone = mobilenet_v3_small(weights=weights, progress=False).eval()
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.split("/")[-1]
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("Unexpected model checkpoint")
    preprocess = weights.transforms()
    model = pipeline_fingerprint(
        model="mobilenet_v3_small.features.avgpool",
        version=WEIGHTS,
        pipeline={
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "crop": CROP,
            "transform": repr(preprocess),
            "batch_size": 16,
        },
    )
    begin = perf_counter()
    index = TrackIndex(db, model=model)
    observations, edges = {}, {}
    for ep, path in telemetry.items():
        truth, ids = transitions(path)
        edges[ep] = truth
        for camera in VIEWS:
            key = f"{ep}/{camera}"
            fb = decoder(videos[ep, camera]).get_frames_at(ids)
            if fb.pts_seconds.tolist() != [i / 50 for i in ids]:
                raise ValueError("Frame/telemetry mismatch")
            vectors = []
            for batch in fb.data.permute(0, 3, 1, 2).split(16):
                x = backbone.features(preprocess(batch))
                vectors.extend(backbone.avgpool(x).flatten(1).tolist())
            observations[key] = {i: v for i, v in zip(ids, vectors, strict=True)}
            rows = [
                Observation(i, i * 20_000, "window", CROP, v)
                for i, v in observations[key].items()
            ]
            index.publish(key, camera, rows, max_gap_us=20_000)
    ingest = perf_counter() - begin
    # Both episode clocks start at zero. Scope by episode before associating views.
    begin = perf_counter()
    index = TrackIndex(db, model=model)
    links = []
    checks = []
    for ep, truth in edges.items():
        other = next(e for e in edges if e != ep)
        target = f"{other}/high"
        for i, direction in truth.items():
            query = observations[f"{ep}/high"][i]
            anchor = index.search(
                query,
                source_ids=[f"{ep}/high"],
                start_us=i * 20_000,
                end_us=i * 20_000 + 1,
                k=1,
            )[0]
            candidates = index.links(
                anchor["track_id"],
                source_ids=[f"{ep}/{view}" for view in VIEWS],
                max_gap_us=0,
                min_score=0.2,
            )
            for c in candidates:
                if (
                    c["frame"] != c["anchor_frame"]
                    or c["camera"] == "high"
                    or not i - 4 <= c["frame"] < i + 4
                ):
                    raise AssertionError("Incorrect interval or camera")
            links.extend(candidates)

            # The unverified comparison is between windows on the other episode.
            guess = index.search(query, k=1, source_ids=[target])[0]
            event = next(t for t in edges[other] if t - 4 <= guess["frame"] < t + 4)
            hit = index.search(
                query,
                k=1,
                source_ids=[target],
                verify=lambda h, other=other, direction=direction: (
                    edges[other].get(h["frame"]) == direction
                ),
            )[0]
            # Independent exhaustive cosine over only the eligible transition frames.
            q = np.array(query)
            eligible = [t for t, on in edges[other].items() if on == direction]
            matrix = np.array([observations[target][t] for t in eligible])
            scores = matrix @ q / (np.linalg.norm(q) * np.linalg.norm(matrix, axis=1))
            if (
                hit["frame"] != eligible[np.argmax(scores)]
                or abs(hit["score"] - max(scores)) > 1e-12
            ):
                raise AssertionError("Filtered retrieval changed the best valid match")
            checks.append(
                {
                    "source": ep,
                    "query": i,
                    "rising": direction,
                    "target": target,
                    "unfiltered_window": event,
                    "same_direction": edges[other][event] == direction,
                    "filtered_frame": hit["frame"],
                    "oracle_frame": eligible[np.argmax(scores)],
                    "wrist_frames": {c["camera"]: c["frame"] for c in candidates},
                }
            )
    return {
        "model": model,
        "checkpoint_sha256": WEIGHTS,
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "streams": len(videos),
        "observations": sum(map(len, observations.values())),
        "queries": sum(map(len, edges.values())),
        "unverified_top_window_same_direction": sum(
            q["same_direction"] for q in checks
        ),
        "verified_top_transition_matches_numpy": sum(
            q["filtered_frame"] == q["oracle_frame"] for q in checks
        ),
        "synchronized_wrist_candidates": len(links),
        "ambiguous": sum(c["status"] == "ambiguous" for c in links),
        "database_bytes": db.stat().st_size,
        "build_s": ingest,
        "reopen_and_queries_s": perf_counter() - begin,
        "checks": checks,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with tempfile.TemporaryDirectory() as root:
        print(json.dumps(trial(args.root, Path(root) / "tracks.db"), indent=2))
