# Agent investigations

Times show cached TorchCodec / FrameQuery. Cold includes setup and the first investigation. Warm pools the next two calls per start. Both are medians. Totals include every start. Higher than 1× favors FrameQuery.

| Case | Starts per backend | Recall | Precision | Cold s | Warm ms | Total s | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Receiving SSDLite | 3 | 13/24 | 13/13 | 6.305 / 5.988 | 8.127 / 24.930 | 18.961 / 18.184 | 1.043× |
| Robotics | 3 | 16/16 | 16/16 | 1.175 / 1.322 | 15.929 / 34.296 | 4.882 / 4.229 | 1.155× |
| Receiving Faster R-CNN | 1 | 23/24 | 23/27 | 303.292 / 245.954 | 8.661 / 37.128 | 303.309 / 246.028 | 1.233× |

Primary MCP workloads took 23.843 / 22.413 s (1.064×). The single-start Faster R-CNN comparison is exploratory and excluded from this total.

[Primary](investigations.jsonl) and [exploratory](receiving_rcnn.jsonl) report digests match between backends within each task and model. Scores count distinct [sample labels](../benchmarks/receiving_labels.json) or [gripper transitions](gripper.jsonl) once, regardless of replay count. Robotics checks telemetry alignment across cameras.

## Overlapping telemetry queries

Six [event queries](event_replay.jsonl) per start, two starts per backend. Both returned matching views for 16/16 transitions. Totals including setup were 1.144 / 1.619 s (0.707×).

## Local Qwen router

Qwen2.5-0.5B-Instruct chose the right tool for 4/8 prompts in the original tool order and 5/8 when scoring both orders. Decisions agreed across all runs. Only the first two prompts executed investigations, with 2/2 correctly routed.

Seconds sum two fresh starts per backend, [cached TorchCodec first](routed.jsonl) then [FrameQuery first](routed_reverse.jsonl).

| Backend | Model load | Route executed prompts | Execute | End to end | Other routes | All timed work |
|---|---:|---:|---:|---:|---:|---:|
| Cached TorchCodec | 10.316 | 6.564 | 14.065 | 30.945 | 14.482 | 45.427 |
| FrameQuery | 12.212 | 7.052 | 11.615 | 30.880 | 14.106 | 44.985 |

The executed prompts including model load gave 1.002×. End-to-end totals exclude the six routing-only prompts.
