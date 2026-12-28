# Search observed regions and check proposed handoffs

Use a local `TrackIndex` for one authorized working set of immutable source versions. Supply detected boxes and embeddings from the same pipeline. An example vector can represent an image or a text query encoded into the same space. FrameQuery does not infer object identity, calibration or model compatibility.

```python
from framequery.tracks import Observation, TrackIndex

# Small numeric fixtures. Use content- or generation-specific IDs in production.
index = TrackIndex("tracks.db", model="example-v1")
index.publish("v1", "dock", [
    Observation(10, 400_000, "tote", (0, 0, 20, 40), (1, 0)),
    Observation(11, 440_000, "tote", (2, 0, 22, 40), (0.9, 0.1)),
])
index.publish("v2", "sorter", [
    Observation(93, 660_000, "tote", (45, 2, 75, 37), (0.8, 0.2)),
])

allowed = ["v1", "v2"]
observed = index.search(
    (1, 0), source_ids=allowed, label="tote", k=1,
    start_us=400_000, end_us=500_000,
    verify=lambda hit: hit["frame"] == 11,
)[0]
track = observed["track_id"]
assert len(index.observations(track, source_ids=allowed)) == 2
proposals = index.links(
    track, source_ids=allowed, max_gap_us=250_000, min_score=0.9,
)
assert proposals[0]["camera"] == "sorter"
```

## Contracts

- Provide one complete, bounded source per publication, with a stable camera ID. Use nonnegative display indices, nonnegative integer microseconds in a shared clock, and pixel rectangles in left, top, right, bottom order. Rotate the model key for a change in detector, embedding model, transform or calibration. The existing `pipeline_fingerprint` helper can bind those inputs.
- Publication sorts observations and commits a complete SQLite transaction. Reordering the same input is safe. Conflicting observations or tracking parameters for the same source and model require a new revision. Vector dimensions must agree within a model. The index uses SQLite with JSON support.
- Within a source, a detection joins a prior track only if each is the other's unique best intersection-over-union match among eligible observations with the same label. By default IoU must be at least 0.5 and the timestamp gap at most 250 ms. Tied matches begin new tracks. This heuristic can fragment tracks at occlusions or confuse similar objects.
- Search ranks all eligible rows by float64 cosine similarity, breaking ties by source, frame and track ID. Time filters are half-open. The optional verifier receives a JSON-ready hit before truncation. If a row fails, other observations of its track remain eligible. The first k distinct verified tracks win. A predicate can check pixels, timestamps or business events. Search cannot recover an omitted detection.
- Cross-camera proposals use the highest same-label pair score within the caller's absolute time tolerance. Each camera returns the leading candidates above `min_score` within `margin` of the best score. Results are marked `ambiguous` when the runner-up falls within that margin, even if it is just below threshold. Links preserve both frame references. They never combine tracks. Constrain the candidate set by site, time and physical camera topology first.
- Derive `source_ids` from an authorization decision on the server. Both endpoints of a link must pass source and time filters. The optional `start_us` and `end_us` filters apply to `search`, `links` and `observations`. An empty list allows nothing. Omitting it searches the whole model scope. Keep unrelated tenants in separate trusted stores. SQLite filters metadata and scores the remaining vectors exhaustively. Storage grows with observation count and embedding width. Limit the working set with the [corpus catalog](CORPUS.md) before ranking.

## Mobile ALOHA replay

The [replay](benchmarks/track_replay.py) uses the [six real streams and two telemetry files](MULTICAM.md). It embeds the 224×224 center crop for eight frames surrounding each joint gripper-state transition. Eight events per episode across two episodes and three views yield 384 observations. Fixed boxes represent windows here. The unit tests separately exercise moving boxes and competing matches.

Each upper-camera transition queries the other episode's upper camera. Of 16 searches, only **five** first-ranked unverified windows had the same direction of the transition. Requiring the exact transition frame with matching direction before top-k selection matched an independent exhaustive NumPy ranking in **16 of 16** searches. The direction comes from the telemetry predicate in [gripper.py](benchmarks/gripper.py). This checks ranking under a known constraint on a preselected set of windows. It does not measure event discovery recall, identity accuracy or grasp success.

Within each episode, a zero time gap and cosine threshold of 0.2 produced 32 synchronized wrist-window candidates. There is only one fixed window per camera at a given time in this example. The scope explicitly excludes other episodes whose clocks also start at zero.

The [recorded CPU run](evidence/track_replay.json) took 3.47 s for telemetry loading, decoding, pretrained MobileNetV3-Small feature extraction, linking and publishing. Reopening, all queries and the exhaustive checks took another 0.17 s. The database used 2,056,192 bytes. Timing excludes source verification, framework imports and loading the checkpoint. This is a functional replay with a single timing sample.

With the [test dependencies](README.md#install), populate the recordings following [MULTICAM.md](MULTICAM.md). The first replay may download the pinned ImageNet checkpoint through torchvision. CPU IDs are examples.

```bash
taskset -c 5,6 python benchmarks/track_replay.py footage
python -m pytest -q tests/test_tracks.py
```
