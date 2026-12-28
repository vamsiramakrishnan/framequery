# Online reads

When callers ask for frames one at a time, keep one VideoReader alive for the video. If the indices are all available at once, prefer a batched read.

```python
from framequery import Session
from framequery.reader import VideoReader

session = Session(".video-cache")
reader = VideoReader("video.mp4", session=session, readers=4, cache_bytes=16 << 20)
rgb = reader[0]
frame = reader.get_frame_at(1)
print(frame.pts_seconds, reader.retained_bytes, reader.hits)
```

The reader uses the session's local index, pixel dimensions, presentation times and device. The first open may build an index. It rejects frame indices outside the zero-based display timeline. It returns a new CHW tensor on every read, so changes to a caller's tensor cannot alter a cached frame. Access is serialized within a reader. A source change requires a new reader. If decoding or validation fails, the reader resets all cached frames and decoder lanes before the next request.

The Rust planner assigns keyframe groups to readers, evicting the least recently used assignment when necessary. It observes the last stride in each group. On backward motion or a reader reassignment, a consistent stride of up to eight frames may trigger up to three additional reads inside the same keyframe group. Set `prefetch=False` to retain on-demand caching without speculation. Set `cache_bytes=0` for reader affinity alone.

The RGB cache stores at most 4,096 distinct frames and never exceeds its configured retained pixel budget. Per-decoder state, the index, transient decode batches of up to four frames, CUDA allocator reservations and caller-owned outputs are separate. Reader instances lazily open up to the specified number of decoders, each with one FFmpeg thread. The default is four readers with 32 MiB of retained RGB. Release the reader when finished.

## Captured CPU runs

| Arrivals | Single reader | Online | Offline batch | Median paired speedup vs single |
| --- | ---: | ---: | ---: | ---: |
| Advancing | 479 ms | 155 ms | 111 ms | 3.08× |
| Rewinding | 557 ms | 337 ms | 98 ms | 1.65× |
| Changing direction | 510 ms | 210 ms | 102 ms | 2.49× |
| Random | 454 ms | 513 ms | 150 ms | 1.01× |

The table reports medians of elapsed time across three clips and, separately, the median of within-clip time ratios. The random case was inconsistent. Each clip has a single pass per mode in fixed order. Each synthetic trace interleaves four regions or uses random indices. The online test starts with an already built index, four possible readers and 16 MiB of retained RGB. Median first-time index construction was 318 ms. The benchmark records setup separately and includes the online reader's lazy decoder opening in elapsed time. Ordinary TorchCodec baseline readers open before timing. Offline receives all indices up front. All 36 observations passed RGB digest and timestamp checks. Small timing differences are inconclusive.

```bash
python benchmarks/online.py --check evidence/online.jsonl
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 6,7 python benchmarks/online.py /path/to/inputs > /tmp/online.jsonl
```
