# Window optimizer measurements

Ratios divide the faster cached TorchCodec control by FrameQuery. Above 1× favors FrameQuery. We verified answers, returned frame IDs, RGB hashes, timestamps and durations. Warehouse results cover the 16-sample grid per recording. Robot queries cover every telemetry tick.

Times include source verification, decoder and applicable model setup. Tables sum two sweeps in opposite method order. Decoded IDs count materialized frames, excluding internal codec work. The stream control batches sorted misses. The wave control probes one ID per unresolved window.

## Fresh recordings after freezing the optimizer

4 industrial recordings and 6 robot episodes, 12,433 source frames. All methods matched the exhaustive reference on 8 positive and 48 negative warehouse windows, 55 arm transitions at 54 ticks, 7 open-to-close sequences and 104 robot evidence frames.

### Warehouse

| Method | Run 1 s | Run 2 s | Total s | Open + setup s | Decoded IDs | Model inputs | Evidence IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| stream | 8.940 | 8.779 | 17.720 | 0.430 | 128 | 128 | 10 |
| wave | 14.414 | 12.190 | 26.605 | 0.501 | 128 | 128 | 10 |
| framequery | 10.455 | 9.009 | 19.464 | 0.585 | 128 | 128 | 10 |

Fastest cached control / FrameQuery **0.910×**. At the measured FrameQuery setup and open cost, even free query execution would cap this ratio at 30.27×.

### Robot

| Method | Run 1 s | Run 2 s | Total s | Open + setup s | Decoded IDs | Model inputs | Evidence IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| stream | 1.653 | 1.225 | 2.878 | 0.835 | 208 | 0 | 208 |
| framequery | 1.362 | 1.499 | 2.861 | 0.625 | 208 | 0 | 208 |

Fastest cached control / FrameQuery **1.006×**. At the measured FrameQuery setup and open cost, even free query execution would cap this ratio at 4.61×.

Combined with the best complete control per domain, 20.598 s / 22.324 s = **0.923×**.

## Revised scheduling on the original recordings

12 industrial recordings and 18 robot episodes, 38,761 source frames. All methods matched the exhaustive reference on 29 positive and 139 negative warehouse windows, 160 arm transitions at 155 ticks, 22 open-to-close sequences and 304 robot evidence frames.

### Warehouse

| Method | Run 1 s | Run 2 s | Total s | Open + setup s | Decoded IDs | Model inputs | Evidence IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| stream | 37.227 | 38.056 | 75.283 | 1.551 | 384 | 384 | 34 |
| wave | 46.858 | 54.899 | 101.757 | 1.307 | 364 | 364 | 34 |
| framequery | 38.161 | 37.899 | 76.060 | 1.564 | 384 | 384 | 34 |

Fastest cached control / FrameQuery **0.990×**. At the measured FrameQuery setup and open cost, even free query execution would cap this ratio at 48.12×.

### Robot

| Method | Run 1 s | Run 2 s | Total s | Open + setup s | Decoded IDs | Model inputs | Evidence IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| stream | 4.094 | 3.765 | 7.859 | 2.282 | 608 | 0 | 608 |
| framequery | 4.225 | 4.013 | 8.237 | 2.298 | 608 | 0 | 608 |

Fastest cached control / FrameQuery **0.954×**. At the measured FrameQuery setup and open cost, even free query execution would cap this ratio at 3.42×.

Combined with the best complete control per domain, 83.142 s / 84.297 s = **0.986×**.

## Pilot with round-based probes

12 industrial recordings and 18 robot episodes, 38,761 source frames. All methods matched the exhaustive reference on 29 positive and 139 negative warehouse windows, 160 arm transitions at 155 ticks, 22 open-to-close sequences and 304 robot evidence frames.

### Warehouse

| Method | Run 1 s | Run 2 s | Total s | Open + setup s | Decoded IDs | Model inputs | Evidence IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| stream | 37.046 | 64.660 | 101.706 | 3.089 | 384 | 384 | 34 |
| wave | 52.849 | 102.992 | 155.841 | 1.550 | 364 | 364 | 34 |
| framequery | 52.452 | 99.186 | 151.638 | 1.369 | 364 | 364 | 34 |

Fastest cached control / FrameQuery **0.671×**. At the measured FrameQuery setup and open cost, even free query execution would cap this ratio at 74.27×.

### Robot

| Method | Run 1 s | Run 2 s | Total s | Open + setup s | Decoded IDs | Model inputs | Evidence IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| stream | 2.944 | 2.538 | 5.482 | 1.659 | 608 | 0 | 608 |
| framequery | 3.062 | 3.141 | 6.203 | 1.734 | 608 | 0 | 608 |

Fastest cached control / FrameQuery **0.884×**. At the measured FrameQuery setup and open cost, even free query execution would cap this ratio at 3.16×.

Combined with the best complete control per domain, 107.188 s / 157.841 s = **0.679×**.

## Additional model-free warehouse test

Near-white patch coverage. All methods matched the independent NumPy calculation on 156 positive and 12 negative windows. Separate exploratory workload on the same videos.

| Method | Run 1 s | Run 2 s | Total s | Open + setup s | Decoded IDs | Model inputs | Evidence IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| stream | 71.346 | 55.144 | 126.490 | 2.667 | 384 | 0 | 150 |
| wave | 38.817 | 36.869 | 75.686 | 1.236 | 192 | 0 | 150 |
| framequery | 48.567 | 46.891 | 95.458 | 1.122 | 384 | 0 | 150 |

Fastest cached control / FrameQuery **0.793×**. At the measured FrameQuery setup and open cost, even free query execution would cap this ratio at 67.43×.

## Person detection quality at a fixed 0.5 threshold

One blinded visual annotation pass per set by a language-model reviewer, without human adjudication. The center zone is the middle third of the frame width. Detectors see full images. The four-sample window test is the first of three investigations. SSDLite supplied the timed predicate. Faster R-CNN is a separate accuracy check. These estimates do not establish general person recall or task success.

### Fresh recordings, SSDLite

| Target | Units | Found / positive | False alarms / negative | Recall |
|---|---:|---:|---:|---:|
| person | 64 | 2/64 | no negatives | 3.1% |
| person excluding uncertain | 64 | 2/64 | no negatives | 3.1% |
| center | 64 | 0/60 | 0/4 | 0.0% |
| center excluding uncertain | 61 | 0/58 | 0/3 | 0.0% |
| center, four-sample windows | 16 | 0/16 | no negatives | 0.0% |

Correct earliest labeled sample in 0/16 positive four-sample windows.

### Fresh recordings, Faster R-CNN

| Target | Units | Found / positive | False alarms / negative | Recall |
|---|---:|---:|---:|---:|
| person | 64 | 64/64 | no negatives | 100.0% |
| person excluding uncertain | 64 | 64/64 | no negatives | 100.0% |
| center | 64 | 50/60 | 0/4 | 83.3% |
| center excluding uncertain | 61 | 49/58 | 0/3 | 84.5% |
| center, four-sample windows | 16 | 14/16 | no negatives | 87.5% |

Correct earliest labeled sample in 13/16 positive four-sample windows.

### Original recordings, SSDLite

| Target | Units | Found / positive | False alarms / negative | Recall |
|---|---:|---:|---:|---:|
| person | 192 | 24/190 | 0/2 | 12.6% |
| person excluding uncertain | 191 | 24/190 | 0/1 | 12.6% |
| center | 192 | 17/55 | 0/137 | 30.9% |
| center excluding uncertain | 182 | 17/48 | 0/134 | 35.4% |
| center, four-sample windows | 48 | 6/17 | 0/31 | 35.3% |

Correct earliest labeled sample in 4/17 positive four-sample windows.

### Original recordings, Faster R-CNN

| Target | Units | Found / positive | False alarms / negative | Recall |
|---|---:|---:|---:|---:|
| person | 192 | 182/190 | 0/2 | 95.8% |
| person excluding uncertain | 191 | 182/190 | 0/1 | 95.8% |
| center | 192 | 46/55 | 0/137 | 83.6% |
| center excluding uncertain | 182 | 43/48 | 0/134 | 89.6% |
| center, four-sample windows | 48 | 16/17 | 0/31 | 94.1% |

Correct earliest labeled sample in 14/17 positive four-sample windows.

## Can a cheaper detector screen the expensive one?

Offline replay over 48 disjoint windows in the original 12 industrial recordings. Ask whether **any** sample passes Faster R-CNN at 0.5 in the center. This changes the query from earliest to existence. Counts exclude the cost of obtaining the cheaper scores and are not speedups.

| Strategy | Faster R-CNN inputs | Positive windows found |
|---|---:|---:|
| Exhaustive | 192 | 16/16 |
| Chronological until hit | 147 | 16/16 |
| SSDLite priority with fallback | 149 | 16/16 |
| Drop SSDLite scores below 0.5 | 6 | 6/16 |
