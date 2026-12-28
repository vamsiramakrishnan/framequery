# Google Cloud Storage byte ranges

Use `GCSReader` to give TorchCodec a seekable binary cursor. For sparse access, supply a trusted frame mapping prepared for that exact object generation. TorchCodec's default exact mode may scan the entire file to build its own mapping. This transport works directly with a decoder and is separate from the local-path Session index.

```python
from framequery import GCSReader
from torchcodec.decoders import VideoDecoder


def read_frames(uri, generation, frame_mapping, frame_ids, byte_windows):
    with GCSReader(
        uri,
        generation=generation,
        block_size=64 * 1024,
        cache_bytes=24 * 1024**2,
        initial_ranges=byte_windows,
        workers=4,
        read_ahead=0,
    ) as source:
        decoder = VideoDecoder(
            source, custom_frame_mappings=frame_mapping, num_ffmpeg_threads=1
        )
        batch = decoder.get_frames_at(frame_ids)
        return batch, source.stats
```

Pass plain object names as `gs://bucket/key` or percent-encoded HTTPS paths on `storage.googleapis.com`. The client uses anonymous HTTPS by default and rejects redirects, query strings, fragments and other hosts. Signed URLs and user-project billing headers are unsupported. Each decoder needs an independent cursor. The context manager clears the block cache on exit.

## Private objects

Install `python -m pip install '.[gcs,torch]'` and configure [Application Default Credentials](https://cloud.google.com/docs/authentication/application-default-credentials) for the worker. Grant the worker access to the intended objects. Supply a trusted object URI and generation from the ingest manifest. Enforce tenant and object authorization in the application before opening a cursor.

```python
from framequery import GCSReader

def read_private_window(uri, generation, offset, length):
    with GCSReader(uri, generation=generation, credentials="adc") as source:
        source.seek(offset)
        return source.read(length)
```

- `credentials="adc"` opts into [Google Auth discovery](https://google-auth.readthedocs.io/en/latest/reference/google.auth.html#google.auth.default). You can also pass an in-process `google.auth.credentials.Credentials` instance. Both forms require the generation before the first fetch. The reader requests the [storage read-only scope](https://cloud.google.com/storage/docs/oauth-scopes) when credentials require scoping. Existing credentials may have wider privileges.
- The reader uses Google Auth for token refresh. It serializes refresh within the cursor, sends only bearer authorization to the original Storage endpoint, and retries one HTTP 401 per range after replacing the rejected token. A second 401, HTTP 403, stale generation or authentication error aborts the request. Private reads never fall back to anonymous access.
- `packets.reader(ids, credentials="adc")` also works with the packet map below. The reader pins the [object generation](https://cloud.google.com/storage/docs/xml-api/get-object-download) for every request. Store the generation separately from the URI. Request counts include media retries and exclude credential acquisition.

The authenticated path was tested with synthetic credentials and a simulated GCS transport. A generated H.264 fixture exercised mapped decoding. Six requested positions on each of the original forklift and robot clips (`7_te6.mp4`, `episode0.mp4`) matched direct CPU TorchCodec on RGB, timestamps and durations. These two files do not satisfy the packet layout below. Default exact seeking fetched the full objects in this check, 6,273,180 and 6,356,921 bytes respectively in ten range requests each. Run `python tests/test_private_gcs.py footage` after [downloading the pinned files](SELECTIVE.md#reproduce) to reproduce the offline replay. Live private bucket access and IAM policy behavior remain unverified.

## Plan from a trusted local copy

Build a PacketMap once on the ingest host with ffprobe. Use the URI, generation and SHA-256 recorded together when the source was downloaded. The local digest is checked during construction. The caller is responsible for supplying the correct generation binding. At read time the client verifies the pinned server generation, object length and first 64 KiB against the local copy. A sparse read cannot recompute the full remote digest.

```python
from framequery.ranges import PacketMap
from torchcodec.decoders import VideoDecoder

packets = PacketMap.from_local(
    "gbikes_dinosaur.mp4",
    uri="gs://cloud-samples-data/video/gbikes_dinosaur.mp4",
    generation="1551215365254966",
    source_sha256="1edd2dc26a3382c6790927dcb9e2aa19dbaa8716e97983022c61d29f991186f1",
)
ids = [312, 322, 653, 663, 963, 973]
windows = packets.windows(ids)
with packets.reader(ids) as source:
    decoder = VideoDecoder(
        source, custom_frame_mappings=packets.mapping, num_ffmpeg_threads=1
    )
    frames = decoder.get_frames_at(ids)
```

The planner supports front-indexed, unfragmented MP4 with a single H.264 video track, a single media box, zero-based increasing timestamps and no frame reordering. Other tracks such as audio may be present. The reader defaults to 64 KiB blocks and a 24 MiB cache. If the aligned windows exceed the cache budget, split the request or use a full download. Windows are prefetch hints. The decoder can still request additional data when needed.

## Transfer contract

- On an ordinary open, the first block fixes generation, ETag and byte length. An explicit generation pins the very first request. All following requests use the generation query parameter and the observed ETag as an If-Match condition.
- `initial_ranges` accepts (offset, length) pairs with an explicit generation. The reader includes block zero, coalesces adjacent aligned ranges and fetches concurrently. Parallel initial requests all carry the generation and must agree on ETag and size before the cache is populated. Use `reader.prefetch(ranges, workers=4)` after opening to warm additional windows without changing the cursor.
- The default block size is 256 KiB, with up to two extra blocks on an ordinary small read miss. Requests stop at a cached neighbor or EOF. The default 8 MiB LRU bound applies to retained compressed bytes. A prefetch set must fit in the cache after alignment. Temporary response and assembly buffers, Python bookkeeping, decoder state and caller-owned results are additional memory. Use sized reads to bound returned data. Reading to EOF can return the whole object.
- Only exact 206 responses with a consistent Content-Range, Content-Length, strong ETag, generation and identity encoding are accepted. Short chunks are reassembled. A truncated body raises RangeError and preserves the caller's cursor. Prefetch publishes only after all responses succeed. Empty objects are unsupported. The client makes one attempt per range except for the authenticated 401 retry above. A failed network read can be retried at the original cursor position.

## Measured on a public MP4

The [Google camera sample](https://storage.googleapis.com/cloud-samples-data/video/gbikes_dinosaur.mp4) generation 1551215365254966 contains 64,979,698 bytes and 1,282 video frames. The clustered workload asks for 24 distinct frames in three keyframe groups. The uniform workload spreads 24 over the recording. Both issue one batched request to TorchCodec 1.0.0+cpu with one decoding thread. All 144 returned frame positions across six comparisons matched the full-object baseline in RGB bytes and presentation timestamps.

| Range strategy | Distribution | GETs | Body bytes | Range time | Full GET and decode |
| --- | --- | ---: | ---: | ---: | ---: |
| Demand, 2 MiB blocks | Clustered | 6 | 12,582,912 | 23.66 s | 6.08 s |
| Demand, 2 MiB blocks | Uniform | 31 | 64,979,698 | 118.05 s | 8.21 s |
| Prefetch after first block | Clustered | 5 | 4,718,592 | 8.48 s | 5.13 s |
| Prefetch after first block | Uniform | 25 | 24,379,392 | 28.52 s | 6.56 s |
| Prefetch including first block | Clustered | 4 | 4,718,592 | 3.75 s | 5.62 s |
| Prefetch including first block | Uniform | 24 | 24,379,392 | 23.38 s | 7.46 s |

Coalescing the first block with known windows reduced the clustered plan to a single wave of four requests. The uniform plan still needed six waves on this host. In the uniform case a full download finished earlier despite transferring 2.67× as much data. Each comparison is one network observation. The result depends on request latency, bandwidth, server caching and the request distribution.

Each strategy made one fresh full GET and timed both batches separately against its bytes. Full times charge that entire GET to each isolated query. Range times include open, prefetch, transport, decode and range logging. The log records each SHA-256 digest. The live run verified every range against the corresponding full-object bytes. Timings exclude reference checks, model inference and preparing the sidecar. Counts are client response payloads, excluding protocol overhead, sidecar retrieval and any server-side activity. No billing was measured.

The benchmark prepares TorchCodec's 66,303-byte frame mapping from a previously downloaded local copy. The two prefetch variants also use a 33,143-byte JSON representation of packet positions, sizes and keyframe flags. They run with 64 KiB blocks, a 24 MiB cache and four workers. For this front-indexed MP4 with monotonically ordered presentation timestamps and no reordered B-frames, the planner covers the first video packet and each necessary keyframe through the last selected packet, with 64 KiB padding for AVIO reads. The fixture benchmark supplied these windows directly. The library PacketMap implements the same approach for the supported subset above. A missed window falls back to normal on-demand reads.

## Reproduce

From the project root, install the package and its torch and test extras. These commands only inspect recorded evidence and exercise a mock transport, including an optional local FFmpeg and TorchCodec integration test.

```bash
python benchmarks/remote_bench.py --verify
python -m pytest -q tests/test_remote.py tests/test_private_gcs.py
```

The following commands make live anonymous requests. Supply a local copy of the linked sample to create the reusable mapping. Its SHA-256 must match the captured generation. Each command downloads the whole sample for its control in addition to range requests.

```bash
src=/path/to/gbikes_dinosaur.mp4
python benchmarks/remote_bench.py --live "$src"
python benchmarks/remote_bench.py --live "$src" --prefetch --block-size 65536 --cache-bytes 25165824
python benchmarks/remote_bench.py --live "$src" --prefetch --initial --block-size 65536 --cache-bytes 25165824
```
