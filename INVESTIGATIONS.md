# Video investigations with FrameQuery

[Results and raw measurements](evidence/investigations.md) · [Catalog](CORPUS.md) · [Tracks](TRACKS.md) · [Promotion](PROMOTION.md) · [Remote reads](REMOTE.md)

Start with a question whose scope and evidence can be checked. For example, a robot engineer can request every gripper transition in an episode, compare both wrist cameras with the overhead view, and retrieve a full-resolution image at a disputed timestamp. A person reviewing the result can retrieve that source generation and check the RGB hash.

## Run locally

Use the [install instructions](README.md#install) with `.[agent]` and the pinned [footage](benchmarks/footage.json). Publish each immutable recording once. This example expects a fresh catalog and uses the receiving video clock relative to the first frame.

```python
from contextlib import closing
from pathlib import Path
from framequery import Corpus, EvidenceCache, Investigator, Segment, fingerprint

path = Path("footage/warehouse/supply.mp4").resolve()
catalog = Corpus("dock-catalog")
catalog.publish([Segment(
    "receiving-1", str(path), bytes(fingerprint(path)).hex(),
    "warehouse", "dock", 0, 247_780_867, path.stat().st_size,
)])
with closing(EvidenceCache("dock.sqlite")) as cache, Investigator(
    catalog, site="warehouse", cameras=["dock"], cache=cache
) as agent:
    views = agent.at_times([3_003_000], images=True)
    photo = views[0]["dock"][0]
    frame = agent.inspect(0, 4_000_000, {"receiving-1": [90]})["receiving-1"][0]
    assert photo["rgb_sha256"] == frame["rgb_sha256"]
```

To use the same catalog in a local MCP client, launch this command as a stdio subprocess. Repeat `--camera` to extend the allowlist.

```bash
framequery-mcp dock-catalog --site warehouse --camera dock --cache dock.sqlite
```

| Python | MCP | Contract |
|---|---|---|
| `segments` | `recordings` | Discover overlapping source IDs, cameras, intervals and versions. Paths stay on the server. |
| `events` | `events` | With `--events facts.parquet`, select one exact event kind in an interval and join to scoped source versions. |
| `at_times` | `views_at` | Request global microsecond times. Return all covering recordings per camera. An empty list marks a gap. |
| `inspect` | `evidence` | Request zero-based display indices. Keep duplicates. Request [pictures](#pictures-and-errors) with `images=True` or detections with `detect=True` and a configured detector. |
| `nearest` | `nearest_frames` | With `--index-dir root`, rank exact RGB differences for a promoted recording. The requested interval must include the whole recording. |
| `search_tracks`, `related_views` | `search_tracks`, `related_views` | With `--tracks database model_id`, rank a supplied vector or find tentative links. Verify candidates against the original frames. |

All intervals are half-open. The publisher maps each stream's first PTS to its global start. Clock correction, gaps within a recording and sensor calibration require validation at ingest. A time request cites the actual PTS and requested time. It leaves the display index unset. Each RGB digest covers contiguous interleaved 8-bit RGB in row order at the reported resolution. Images are PNG. `--detect` loads SSDLite and may fetch its weights. Only reuse predictions from a deterministic frame-local model whose identity covers all output-affecting settings.

A trusted publisher can write any event type to a Parquet file with string columns `source_id`, `generation` and `kind` plus int64 `time_us`. Anchor a shared event to one permitted recording. After resolving its time, request other cameras with `views_at`. See the [working example](benchmarks/event_replay.py) for deriving and publishing events from raw state vectors. Supplying an event log is optional.

### Pictures and errors

- A reply with pictures holds JSON text, then a caption and an MCP image block for each distinct picture. `image.index` in a row names its picture, counting from 1. Such replies omit `structuredContent`, because some clients show only that field when it is present. Replies without pictures carry the same rows in both places. The Python methods still return `png_base64` in each row.
- `crop` is `[left, top, right, bottom]` in source pixels. `max_side` shrinks the result to fit and never enlarges it. The MCP tools default to 1280 pixels, and 0 requests native pixels. The Python methods default to native pixels. `rgb_sha256`, `width` and `height` always describe the complete source frame, so the hash matches the picture's own pixels only without cropping or shrinking.
- Errors a caller can correct say what to change. The Python methods raise them as `RequestError`, a `ValueError`. The server hides the text of every other failure because it can contain storage paths. A forbidden recording reads the same as a nonexistent one.

## Single files

`LocalVideos` opens ordinary files without a catalog. Times are seconds from the first frame.

```python
from framequery import LocalVideos

with LocalVideos(["recordings"]) as videos:
    info = videos.open("bug.webm")
    wide = videos.look("bug.webm", times_s=[0, info["duration_s"] / 2])
    detail = videos.look("bug.webm", frames=[0], crop=[0, 0, 400, 200])
```

`framequery-mcp` without a catalog serves the same `open`, `overview`, `find_text` and `look`. Repeat `--root` to allow more folders. The default is the working directory. Archive options such as `--site` and `--detect` need a catalog.

- A time selects the frame on screen at that moment. Screen recorders often write nothing while the picture is still, so the last frame holds until the next one. The archive tool `views_at` uses stored durations and can refuse a time in such a stretch.
- MP4, MOV, WebM, MKV, AVI and GIF are recognized by content. Playlists are refused because they can point FFmpeg at other files or addresses. MPEG-TS is refused because TorchCodec failed on our test clip. AVI files with reordered frames (B-frames) are refused because AVI stores no presentation times and the pictures came back shifted. Files with packets that lack timestamps are refused too. Re-encode either kind to MP4. Copying the stream with `-c copy` keeps the wrong times, and FrameQuery cannot detect every such copy. Links that lead outside the allowed folders are refused.
- Opening reads the whole file to hash it and to collect timestamps, so the first call on a long recording takes longer. If a file changes, the next `look` reports it once and the following call reads the new version.
- Each picture's time is checked against the packet index, so a damaged file gives an error when the decoder returns a different frame. Decoders can still conceal damage inside a frame, and those pixels may vary between reads.

### Overviews

`videos.overview("bug.webm")` summarizes a file, or the part from `start_s` to `end_s`, in one call. The range includes the picture shown at `end_s`, and changes are relative to the picture at `start_s`. Consecutive ranges should therefore share an end.

| Field | Meaning |
|---|---|
| `changes` | Up to 20 moments that stand out from the motion around them, with the share of the picture that changed. `until_s` marks the end of a longer change: a flash, an animation, or any movement of up to 3 seconds. A cut inside such a movement has its own entry. The largest are kept, and `changes_omitted` counts the rest. |
| `moving` | Up to 20 stretches of more than 3 seconds in which the picture kept changing, such as camera motion, a playing video or slowly changing light. `moving_omitted` counts the rest. |
| `still` | Up to 20 stretches of at least half a second that keep matching their first frame. Very low frame rates need longer, up to 2 seconds. A shorter range is listed if nothing in it changed. The longest are kept, and `still_omitted` counts the rest. |
| `activity` | For each of 20 equal slices, the largest change from the picture shown as the slice began. `null` means that nothing in the slice was read. |
| `tiles`, `sheet` | Up to 12 pictures by default, and at most 20, chosen to look different from each other and shown in time order. `more_distinct` says whether other distinct pictures were left out. |
| `examined` | How many frames were read, and whether that was every frame. |

`frame` is `null` when two frames share one timestamp, because the decoder cannot tell them apart.

- **Long ranges are sampled.** One call reads up to about five billion pixels, or 2,400 frames at 1080p. A longer range uses up to 240 key frames. Every difference between two sampled pictures is then a change, which lies after `after_s` and by `time_s`. `largest_gap_s` gives the longest unread stretch, and `still` and `moving` are left out. Repeat the call from `after_s` to `time_s` to read every frame. If key frames are too few or end too early, the call reads from the start and returns `stopped_at_s`. Continue from that time.
- **Few key frames make late ranges slow.** A decoder must start at the key frame before the range, and it does so once for the scan and once for the tiles. Those frames are not part of the limit above. Re-encode such a file with regular key frames before repeated use.
- **An empty answer has limits.** When every frame was read, `changes` and `moving` are both empty only if no visible difference was found. Frames are compared as color thumbnails 64 cells on the longer side, so most changes below about 0.4% of the picture do not count, such as a few typed letters, a moving pointer or a small icon. Faint color differences do not count either. Heavy camera noise can add entries of about that size.
- **Gradual changes have rough times.** A fade is listed once it becomes visible, which can be later than its first frame. Slow drift is listed only once enough has built up, and a small one can then look like a single change. In heavily compressed recordings, a cut can be listed a fraction of a second early.
- **Motion can hide a change.** A dialog that appears beside a playing video may only be part of a `moving` stretch. At 3 frames per second or less, so may a cut. Either can still appear in the tiles.
- **A change is not an explanation.** Use `look` at the reported times to see what happened.

On a shared 4-core CPU, overviews of two 10-second 1080p warehouse clips took about 2.5 s each. A synthetic 10-minute 1080p file read by key frames took 2.8 s, and a synthetic 720p file with a single key frame took 17.8 s. These are single runs.

### Text search

`videos.find_text("bug.webm", "cannot read properties")` finds when and where words are on screen. Install the `text` extra, which adds [RapidOCR](https://github.com/RapidAI/RapidOCR) and ONNX Runtime. The recognition models come with the package, and no picture leaves the machine.

| Field | Meaning |
|---|---|
| `matches` | Up to 20 lines in time order, each with the line as read, `start_s`, `end_s`, `seen_s` and `box`. Pass `box` to `look` as `crop`, at `seen_s`, to check a match. `moved` marks a line that scrolled or moved, and its box is the place at `seen_s`. `matches_omitted` counts the rest. It can count one line more than once if the call ran out of time. |
| `also` | In a match, up to 10 other lines read at that place during the match, each with `seen_s`. The words you searched for stayed while the rest changed, as when one error replaces another. `also_omitted` counts the rest. |
| `exact` | False for a line that is only similar. Similar lines are listed when nothing matches exactly, and otherwise counted in `similar`. |
| `complete` | True when all the text found in the range was read, apart from the brief text described below. |
| `unread` | Up to 10 times and boxes that were not read yet. Entries without a box were not looked at. `damaged` marks times that could not be decoded, and repeating the call does not help there. `unread_omitted` counts the rest. |

The query is part of one line. Separate columns, such as table cells, count as separate lines. Case, spacing and the style of quotes and dashes do not matter. Similar lines may have characters that look alike, such as `l` and `I`, and one wrong character in eight for queries of six characters or more.

- **Reading takes time.** One call reads for about 25 seconds, and can take up to 40 on large or slow files. It keeps the result in memory while the file is unchanged. If `complete` is false, a missing match proves nothing: repeat the call to continue, or give `start_s` and `end_s`. Once everything is read, further searches usually take under a second. They take longer when thousands of lines match: in our tests, about 6 seconds for five minutes of a busy log, and 12 to 16 for ten. Text shown longest is read first. Memory use in our tests peaked at about 1 GB for 1080p and 2.4 GB for dense 4K.
- **Brief text can be missed.** The picture is compared every 0.25 seconds, so text shown for less can go unseen. Small areas, such as a line being typed, are read when they rest for two comparisons, or about every 2 seconds. Words that move by themselves are read at every comparison if they are wider than about 48 pixels. Narrower ones are treated like a pointer and can be missed.
- **Scrolling is read in steps.** Two readings up to 2 seconds apart that share three lines, moved by the same distance, cover what scrolled by between them. Each picture in between is checked against them, and areas that differ, such as a status line, are read. Identical lines that move together can be joined or split wrongly.
- **Times describe the matching words.** They are usually exact to the frame, and to 0.25 seconds for scrolling lines. In noisy video they can be a few tenths of a second off. Words that are covered or changed for less than about half a second usually count as still there, also under a pointer that keeps moving. A pointer that rests on the words can split a match in two, because it can look like a changed letter. The time in between is then often in `similar`, and a search of only that time shows what was read. Where lines scroll or move to another place, each has its own times. So do equal words side by side, unless they are so close that they are read as one line. If several lines side by side change length, such as two window titles, they can be read as one line at some moments. A match can then be split or end too early, even if `complete` is true. When a call runs out of time, the times given are the times at which the line was certainly seen.
- **Recognition makes mistakes.** Very small, faint, tilted or decorative text may be read wrongly or not at all, and `complete` does not rule that out. The same goes for tiny changes in such text, such as a comma that becomes a point. It was tested on English screens only.
- **Video inside the picture costs time.** A webcam or a playing video can look like new text at every comparison. If the boxes in `unread` only show such an area, there is no need to continue.

We tried it on 21 parts of eight openly licensed screen recordings from the Internet Archive, from 505×375 to 1920×1080: terminals, editors, browsers, a page that zooms and scrolls, and two with a webcam. At 152 random moments, we read the whole picture separately with the same recognizer and searched for every confident line of at least eight characters. Of 1,987 lines, 1,866 were found exactly at that time and place, 98 as similar lines, and 23 within 2 seconds. Nine of those 23 were in one editor recording, mostly cursor positions that change with every keystroke. None were missed. This checks what the search skips, not how well the recognizer reads. Reading 10 to 60 seconds of these recordings took one to three calls and 7 to 63 s in total on a shared 4-core CPU, over two runs. In one of them, a part that takes 40 s alone was not finished after 78 s beside other work.

### Deployment boundaries

- Keep catalogs, tracks, caches, credentials and index roots under operator control. Use distinct roots and processes for distinct authorization scopes. Treat recordings as immutable, give each version a unique source ID and authorize the caller before starting a server. Recheck access or retire cached results when revoking permissions. A cached remote receipt can be served without contacting storage.
- The operator selects a site and cameras. The agent can read any time in that scope. No client-provided storage URI, SQL or credential is accepted. One request permits 256 overlapping sources and 512 frame positions by default, with at most eight images. Excess results raise an error. These limits do not bound total calls, memory per image, or the work of an individual nearest-neighbor search.
- The SDK checks a local source digest on decoder open and file identity on reuse. Private `gs://` entries need a pinned generation and `--adc` or an SDK credential. The [private transport replay](REMOTE.md#private-objects) used a fake authenticated transport and real MP4 bytes. Both originals required full reads. Live IAM and private network performance remain untested.
- `EvidenceCache` admits on the second observation by default. Cache entry identity includes source and version, local file metadata, time or index addressing, decoder configuration, requested output and detector fingerprint. The default 256 MiB limit applies to payloads. Use one handle per process. `HotIndexPool` has a separate budget. Enabling it charges the triggering request for a synchronous local index build, by default on the third successful inspection of a recording. The benchmark leaves this optional feature off.
- The [scale run](CORPUS.md#synthetic-catalog-benchmark) measured 6,666,667 synthetic references representing 1 PB, with two local workers and shared paths. There was no petabyte media scan, managed distributed scheduler or remote cluster. [Track search](TRACKS.md) scans filtered observations and ranks cosine scores exactly. A high score alone cannot establish that two views show the same physical object.

## What the trials measured

**No 100× result.** The [primary comparison](benchmarks/investigations.py) paired three fresh sessions per backend and workload, alternating order. Each session performed three complete investigations. For each of the 36 executions a client discovered sources, requested evidence, made a decision and retrieved full-resolution images through the official in-process MCP transport. The primary policy was deterministic. The local model experiment below adds a routing decision.

Both backends used CPU TorchCodec in exact mode, two FFmpeg threads per decoder, one Torch thread and sorted unique batches of up to eight. The hand-written control kept persistent decoders, decoded tensors, detections and PNGs in memory without eviction. FrameQuery used its Rust batch planner, a fresh Parquet catalog, bounded readers and SQLite receipts admitted on first use. It decoded one additional warehouse frame or six additional robot frames for the initial image follow-up. The resident control reused its pixels and was faster on warm calls.

Timing starts at input verification and includes model construction, catalog or control preparation, telemetry processing, MCP session initialization and discovery, decoding, inference, frame hashing, serialization, decisions and photo delivery. Weights were on disk. Framework imports, a synthetic detector warmup in the primary test, downloads, teardown, gold scoring and hashing the complete report are outside the timers. Cold means fresh application state with a potentially warm OS cache. Ratios divide summed control wall times by summed FrameQuery wall times. Small differences on this shared CPU are weak evidence of performance differences.

| Workload | Scoring unit | Limits |
|---|---|---|
| [DVIDS receiving](benchmarks/receiving_labels.json) | At least two people in each of 41 fixed samples. A single visual pass labeled 24 positives before running the detector. Both paths use COCO person confidence ≥0.5. | SSDLite found 13/24 positives and made zero false positive calls. One reviewer, sparse coverage and a single video limit generalization. The follow-up returns the sample with the strongest second detection. |
| [Mobile ALOHA cabinet](benchmarks/gripper.py) | Changes to the predicate that both state channels 6 and 13 exceed 0.5. A scalar state machine is checked against a separate NumPy implementation. Eight frames per transition across three cameras give 384 rows and six follow-up pictures. | 16/16 events. This measures telemetry alignment and evidence retrieval. It cannot establish grasp success, slippage or failure recall from pixels. |
| [Event lookup](benchmarks/event_replay.py) | Six overlapping questions about rising and falling edges per episode and across both episodes. Each request looks up events, retrieves views 10 ms into the frame and asks for three pictures. | Two starts per backend in reverse orders. The control uses precomputed in-memory facts and verified 50 Hz arithmetic. FrameQuery writes and queries Parquet and uses presentation intervals. Both return identical views. |

**Second detector.** After observing low SSDLite recall, we repeated the receiving investigation with Faster R-CNN ResNet-50 FPN V2, a 480-pixel short-side target and an 864-pixel long-side cap. The labels and threshold stayed fixed. Both implementations found 23/24 positives with four false positives (23/27 precision), compared with SSDLite's 13/24 and zero false positives. The single pair took 303.31 s for the control and 246.03 s for FrameQuery, including setup and two repeats. Both evaluated the same 41 samples. Control ran first on a shared host. The timing difference is exploratory and the labels come from the same video used to motivate this follow-up.

**Local language model.** [Qwen2.5-0.5B-Instruct](benchmarks/routed.py) chose between two fixed investigation routines. The first two prompts ran whichever routine the model selected. Another six tested routing only. The model preferred A, so the runner scores both option orders and compares the two A-minus-B margins. Accuracy went from 4/8 to 5/8. Both executed prompts routed correctly. There was no label override, free-form planning, visual reasoning by Qwen or final prose generation. The timed runs include checking and loading the local weights once for both executed prompts per backend, in both backend orders. The first backend in each process paid more startup overhead.

**What limits speed.** The control already skips irrelevant frames and caches the expensive work. The Qwen control spent 16.88 of 30.95 seconds loading the model and choosing the routines. Even eliminating all remaining work would cap the speedup at 1.83× with those costs unchanged. A long-lived model changes this bound. On a large archive the useful question is how many cold bytes and model calls can be avoided for a new investigation. A deployment test should measure those counts, p95 time to verified evidence and label recall under a fixed memory budget with representative traces.

## Reproduce

Check the archived measurements with Python 3.10+ and the standard library. The verifier checks completeness, event IDs, decisions, counters, timings and agreement of stored digests. Replaying from media is required to recompute those digests.

```bash
python benchmarks/verify_investigations.py | diff -u evidence/investigations.md -
```

For a fresh run use the [tested CPU stack](README.md#install), Python 3.12, MCP 1.30.0, PyArrow 27.0.0 and DuckDB 2.0.1. The benchmarks used an Intel Xeon Platinum 8573C host. Substitute available CPU IDs. The first two commands download the pinned public videos and telemetry, including the extra wrist views. Torchvision may download pretrained weights on first use.

```bash
python benchmarks/fetch_footage.py footage
python benchmarks/multicam.py footage --fetch-wrists
mkdir -p run
cp evidence/gripper.jsonl run/
taskset -c 0,1 python benchmarks/investigations.py footage --case receiving > run/dock.jsonl &
dock=$!
taskset -c 2,3 python benchmarks/investigations.py footage --case robotics > run/robot.jsonl &
robot=$!
wait "$dock"
wait "$robot"
cat run/dock.jsonl run/robot.jsonl > run/investigations.jsonl
taskset -c 3,4 python benchmarks/event_replay.py footage > run/event_replay.jsonl
taskset -c 0,1 python benchmarks/investigations.py footage --case receiving --trials 1 --rcnn > run/receiving_rcnn.jsonl
```

For the optional local router use an isolated environment with the same packages plus `transformers==4.53.3`. Download only the named files from the pinned [model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775). The runner checks the safetensors hash and loads locally with remote code disabled.

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-0.5B-Instruct",
    revision="7ae557604adf67be50417f59c2c2f167def9a775",
    allow_patterns=["*.json", "merges.txt", "model.safetensors"], local_dir="router")
PY
taskset -c 6,7 python benchmarks/routed.py footage router > run/routed.jsonl
taskset -c 6,7 python benchmarks/routed.py footage router --reverse > run/routed_reverse.jsonl
python benchmarks/verify_investigations.py run
```
