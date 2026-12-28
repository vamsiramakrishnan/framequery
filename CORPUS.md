# Select the recordings before decoding

`Corpus` maps a site, time window and optional camera list to immutable source versions. This lookup uses only metadata. Each `Segment` represents one recording, including its source identity and clock position. Clients join business events or telemetry to the same clock before requesting frames.

Install the `sql` extra. The following example uses a temporary local catalog and example references, so it makes no storage requests.

```python
from tempfile import TemporaryDirectory
from framequery.corpus import Corpus, Segment

with TemporaryDirectory() as root:
    catalog = Corpus(root)
    catalog.publish([
        Segment("a-1", "gs://media/a-1.mp4", "101", "hub", "dock", 0, 300_000_000),
        Segment("a-2", "gs://media/a-2.mp4", "102", "hub", "dock", 300_000_000, 600_000_000),
    ])
    clips = catalog.find("hub", 294_000_000, 306_000_000, cameras=["dock"])
    assert [clip.source_id for clip in clips] == ["a-1", "a-2"]
```

Use integer microseconds and half-open intervals. Frame zero maps to the segment start on the chosen global clock. `cameras=None` allows every camera at that site. An empty list selects none. Results are ordered by start time, camera and source ID. The metadata publisher supplies the correct source version. Use a content SHA-256 for local files or the object generation for GCS. Verify that identity before using bytes. Time filtering cannot establish camera calibration, video coverage or the presence of an event.

## Publication and parallel reads

- One publisher transaction streams at most 65,536 rows into each sorting batch. Group imports by site and day to reduce fragmentation. Publish many segments together. Each call produces new immutable Parquet files, with records sorted by camera and start time. Files are partitioned by site and UTC start day when using Unix timestamps.
- A local SQLite manifest owns globally unique source IDs and the actual minimum start and maximum end of each file. Concurrent writes serialize. Duplicate IDs or write failures abort the whole publication. Readers see only committed paths. A process crash between the directory rename and the database commit may leave unreferenced files. Keep the catalog directory trusted and on a filesystem supporting SQLite locking and atomic directory renames.
- `catalog.shards(site, start_us, end_us)` selects candidate files by interval overlap. A recording that starts before midnight can still satisfy a query entirely on the next day. Missing or truncated candidates fail the lookup. Size checks do not detect arbitrary same-size corruption.
- `catalog.find(...)` pushes exact site, time and camera predicates into DuckDB's Parquet scan. Pass `executor=pool` to distribute the selected files across workers. Only paths and filters are sent. Workers need read access to the same absolute Parquet paths and the Python package. For process workers use the spawn start method. The coordinator merges sorted results in memory. Use bounded time windows for large result sets. Pass `max_results=N` to fetch at most N+1 rows per SQL scan and fail the complete request if the combined result exceeds N. This cap limits rows returned to Python. DuckDB may still inspect more metadata to evaluate predicates.

The implementation supports a local manifest with shared read-only Parquet files. Managed cluster coordination, retention, access controls and replication remain deployment concerns. Apply tenant authorization before exposing a catalog to agents. A caller-supplied site filter by itself provides no access control.

## Synthetic catalog benchmark

[Raw measurements](evidence/corpus_scale.json) and [replay script](benchmarks/corpus_scale.py) cover the public publish and lookup methods. The generator creates 6,666,667 five-minute recording references across 10 sites and 1,000 cameras. At 4 Mbps this represents 1,000,000,050,000,000 bytes of media. The measured work is local metadata generation, publication and lookup. No videos were generated or transferred for this benchmark.

On two pinned CPU cores, generating and publishing all references took 37.96 s. Compressed Parquet took 47.78 MB over 341 files and the SQLite manifest took another 99.58 MB. Synthetic IDs and paths are highly regular, so byte counts depend on the naming scheme.

| Request | Candidate files | Returned / expected | First call | Median of next 20 |
|---|---:|---:|---:|---:|
| 12 seconds crossing midnight, three cameras | 2 | 6 / 6 | 33.19 ms | 4.63 ms |
| Same request through a two-process pool | 2 | 6 / 6 | 419.48 ms | 5.33 ms |
| Exactly one five-minute slot, three cameras | 1 | 3 / 3 | 2.82 ms | 3.30 ms |
| Beyond the archive | 0 | 0 / 0 | 0.10 ms | 0.05 ms |

Every repetition checked the ordered source IDs, cameras and start times against the generator's independent slot arithmetic. The two-process run additionally checked complete rows against the serial result and charged worker startup to its first call. The serial midnight case initializes the DuckDB connection, which later serial lookups reuse. Filesystem pages may be warm. The serial scan was faster here. The executor option allows callers to distribute larger requests, with a cost for scheduling and merging.

To repeat on Linux, select two available CPU IDs. The script deletes its temporary catalog after printing JSON.

```bash
taskset -c 6,7 python benchmarks/corpus_scale.py
python -m pytest -q tests/test_corpus.py
```
