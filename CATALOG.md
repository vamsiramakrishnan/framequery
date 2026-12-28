# Reuse detection results

A catalog entry is a complete set of predictions for one source and one model pipeline. Publish it once, then answer additional questions without re-decoding the video or running inference again. Reuse is exact with respect to the stored rows. It cannot recover detections omitted by the producing model or pipeline.

Install the `sql` extra for Arrow IPC and DuckDB. The catalog module imports each optional dependency only when needed.

## Publish and query

For a configured FrameQuery session, use its full-video snapshot. Passing `build=True` runs the detector only on a miss. The session wraps the supplied model identity with its own runtime settings. Reuse the session API for those entries.

```python
from framequery import Session

session = Session("cache", detector=detector, identity=detector.identity())
with session.snapshot(video_path, build=True) as snapshot:
    people = snapshot.query(label="person", min_confidence=0.75)
```

### Importing predictions directly

Use the lower-level catalog to persist a detector's already computed output or to manage a different pipeline contract.

The caller controls identity. Hash the actual source bytes and model weights. Include all output-affecting settings, such as stream, frame coverage, sampling policy, time origin, transforms, model code, runtime versions, class mapping, confidence threshold, numerical precision and backend. A change to any of those settings should produce a new key. The example uses an application-provided pipeline specification and a function that runs the complete pipeline.

```python
from hashlib import sha256
from framequery.catalog import Catalog, pipeline_fingerprint


def load_predictions(video_path, model, weights_sha256, settings, infer_all):
    source = sha256()
    with open(video_path, "rb") as media:
        for chunk in iter(lambda: media.read(1024 * 1024), b""):
            source.update(chunk)
    key = {
        "source_sha256": source.hexdigest(),
        "pipeline_sha256": pipeline_fingerprint(
            model=model, version=weights_sha256, pipeline=settings
        ),
    }
    catalog = Catalog("detections")
    try:
        return catalog.open(**key)
    except FileNotFoundError:
        rows = infer_all(video_path, model, settings)
        return catalog.write(rows, **key)
```

Keep the input immutable between hashing and inference. The catalog accepts explicit digests and cannot verify that the supplied model or media matches them. The fingerprint hashes the model, version and nonempty JSON settings object with sorted keys and compact separators. If a trusted content digest already exists upstream, pass it directly to avoid rereading the source.

```python
with load_predictions(
    video_path, model, weights_sha256, settings, infer_all
) as snapshot:
    hits = snapshot.query(
        frame_range=(0, 240),
        time_range=(1.0, 8.0),
        label="person",
        region=(0, 0, 320, 360),
        min_confidence=0.75,
    )
    counts = snapshot.sql(
        "SELECT label, count(*) AS boxes FROM detections "
        "WHERE confidence >= ? GROUP BY label ORDER BY label",
        [0.75],
    )
```

Both methods return PyArrow tables. `snapshot.table` exposes the validated table directly. `query` combines the supplied filters with AND and preserves input order and duplicate rows. Frame and time ranges include the lower bound and exclude the upper bound. A center on the left or top edge of a region counts. A center on the right or bottom edge falls outside it. Confidence thresholds are inclusive. Class labels compare exactly.

The SQL method registers the loaded Arrow table as `detections` on a per-snapshot DuckDB connection. A query accepts one trusted SELECT and supports bound parameters. Use ORDER BY for a defined order. External access is disabled. Treat SQL as trusted application code and the snapshot as local data. Close the snapshot to release the SQL session or use a context manager. The table stays available. Use separate snapshots for concurrent SQL callers.

## Stored data

Write an iterable of mappings with exactly these fields. A valid example is `{"frame": 20, "timestamp": 1.25, "label": "person", "bbox": [10, 0, 20, 40], "confidence": 0.91}`.

| Field | Arrow type | Meaning |
| --- | --- | --- |
| frame | int64 | Nonnegative frame number |
| timestamp | float64 | Finite presentation time in seconds, consistent within each frame |
| label | string | Nonblank class name |
| bbox | fixed-size list of four float64 values | Finite left, top, right, bottom coordinates with positive area |
| confidence | float64 | Finite probability in [0, 1] |

An empty iterable creates a typed, valid result. Only publish it after successful inference. Partial scans and sampled predictions need their own explicit pipeline identity. A missing key raises `FileNotFoundError`. A damaged entry raises `CorruptSnapshotError`. Repeating an identical write returns the existing snapshot. Conflicting rows or ordering raise `FileExistsError`.

The writer builds one Arrow IPC file inside a private temporary directory under the catalog root. The filename contains its SHA-256 checksum. It flushes and syncs the file, then renames the completed directory into the versioned key location on the same local filesystem. Concurrent writers may duplicate computation but cannot replace an existing complete entry via this API. Each open verifies the checksum, schema, source and pipeline keys, and row semantics. Checksums detect accidental corruption. Writers with filesystem access can replace an entire directory and its checksum. Reads and writes materialize a complete snapshot in memory. Large collections should be partitioned by immutable source or explicitly keyed coverage.

## Measured cost

The benchmark starts with the same 250 dense detections in memory across three clips. It issues 32 seeded filters per clip. All 96 result sets matched a Python reference, including 42 empty answers. Overlapping requests returned 1,236 rows in total. The IPC files occupied 22,102 bytes combined.

| Operation across the three clips | Median wall time |
| --- | ---: |
| Build Arrow tables directly from resident rows | 0.26 ms |
| Publish three fresh snapshots including sync and validated reload | 5.80 ms |
| Reopen and validate all three snapshots | 2.06 ms |
| 96 filters over Python lists | 0.95 ms |
| 96 filters over resident Arrow tables | 17.24 ms |
| 96 filters over loaded snapshots | 18.22 ms |
| 96 individual DuckDB SELECTs over loaded snapshots | 264.79 ms |

The value is avoiding repeated inference across runs. For tiny results already resident in Python, list filtering was fastest. DuckDB gives access to joins and aggregations, and its per-query overhead dominates this small workload. The Python path returns lists of existing row objects, while the Arrow and SQL paths return tables. The measurement includes query dispatch and result construction. It excludes Python conversion of those tables, connection setup, media reads, model execution and source hashing. Publication used a temporary filesystem on a shared CPU host. These are medians of seven rounds after warm-up with a rotating filter order. Timing samples and software versions appear in `evidence/catalog.json`.

From the project root, use the installed package and captured detection rows to repeat the benchmark without model weights or video.

```bash
python -m pytest -q tests/test_catalog.py
python benchmarks/catalog_bench.py --predictions evidence/dense.jsonl > /tmp/catalog-replay.json
```
