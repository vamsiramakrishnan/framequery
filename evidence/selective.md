# Selective decoding on real video

The [protocol](../SELECTIVE.md) defines the two pipelines. Times are elapsed seconds. The resident pipeline builds a full in-memory RGB cache and pyramid. The compact pipeline ingests the recording once, persists its bounds, then reopens them.

| Source | RGB bytes | Sidecar bytes | Array bytes | RGB s | Pyramid build s | Ingest s | Reopen s |
|---|---:|---:|---:|---:|---:|---:|---:|
| warehouse/supply.mp4 | 1,117,820,928 | 12,356,944 | 13,994,640 | 18.3868 | 0.2063 | 25.4636 | 0.0901 |
| robotics/episode0.mp4 | 225,792,000 | 2,496,080 | 2,826,848 | 5.0480 | 0.0372 | 4.8670 | 0.0098 |
| robotics/episode1.mp4 | 225,792,000 | 2,496,080 | 2,826,848 | 3.7806 | 0.0350 | 4.3550 | 0.0110 |
| warehouse/7_te6.mp4 | 45,308,928 | 500,944 | 567,308 | 2.2019 | 0.0082 | 2.2422 | 0.0070 |
| warehouse/3_te1.mp4 | 37,632,000 | 416,080 | 471,272 | 2.0035 | 0.0084 | 2.2921 | 0.0294 |
| warehouse/7_te7.mp4 | 45,007,872 | 497,616 | 563,588 | 2.5978 | 0.0074 | 2.4749 | 0.0078 |
| warehouse/7_te8.mp4 | 38,083,584 | 421,072 | 476,852 | 1.6703 | 0.0057 | 1.8666 | 0.0062 |
| All | 1,735,437,312 | 19,184,816 | 21,727,356 | 35.6888 | 0.3081 | 43.5614 | 0.1612 |

## Query work

Each row includes complete rankings. Reads are display IDs passed to TorchCodec during verification. A decoder can reconstruct additional reference pictures. Repeated reads count again. The last two columns omit setup.

| Source | k | Radius | Queries | Resolved without reads | Reads | Pixel pairs | Resident s | Compact s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| warehouse/supply.mp4 | 1 | 0 | 7,426 | 7,038 | 2,550 | 5,588 | 0.85972 | 18.47484 |
| warehouse/supply.mp4 | 5 | 12 | 384 | 0 | 16,143 | 137,856 | 1.43283 | 52.29093 |
| warehouse/supply.mp4 | 5 | 32 | 24 | 0 | 2,604 | 3,908 | 0.14469 | 13.01197 |
| robotics/episode0.mp4 | 1 | 0 | 1,500 | 1,495 | 25 | 20 | 0.05857 | 0.25030 |
| robotics/episode0.mp4 | 5 | 12 | 384 | 4 | 2,197 | 25,002 | 0.21593 | 9.61130 |
| robotics/episode0.mp4 | 5 | 32 | 24 | 0 | 629 | 927 | 0.04019 | 1.91834 |
| robotics/episode1.mp4 | 1 | 0 | 1,500 | 1,500 | 0 | 0 | 0.06314 | 0.02910 |
| robotics/episode1.mp4 | 5 | 12 | 384 | 10 | 2,024 | 24,756 | 0.53183 | 7.43372 |
| robotics/episode1.mp4 | 5 | 32 | 24 | 0 | 746 | 1,432 | 0.05356 | 2.41244 |
| warehouse/7_te6.mp4 | 1 | 0 | 301 | 285 | 46 | 37 | 0.01129 | 0.61394 |
| warehouse/7_te6.mp4 | 5 | 12 | 301 | 0 | 797 | 21,673 | 0.09495 | 6.51339 |
| warehouse/7_te6.mp4 | 5 | 32 | 24 | 0 | 253 | 953 | 0.02533 | 3.87034 |
| warehouse/3_te1.mp4 | 1 | 0 | 250 | 247 | 15 | 13 | 0.00958 | 0.31919 |
| warehouse/3_te1.mp4 | 5 | 12 | 250 | 0 | 414 | 18,554 | 0.13596 | 4.09484 |
| warehouse/3_te1.mp4 | 5 | 32 | 24 | 0 | 214 | 1,439 | 0.01316 | 3.17467 |
| warehouse/7_te7.mp4 | 1 | 0 | 299 | 226 | 296 | 1,095 | 0.07862 | 3.35845 |
| warehouse/7_te7.mp4 | 5 | 12 | 299 | 0 | 681 | 43,624 | 0.22835 | 6.20515 |
| warehouse/7_te7.mp4 | 5 | 32 | 24 | 0 | 250 | 3,255 | 0.02462 | 3.83808 |
| warehouse/7_te8.mp4 | 1 | 0 | 253 | 253 | 0 | 0 | 0.00612 | 0.00298 |
| warehouse/7_te8.mp4 | 5 | 12 | 253 | 0 | 450 | 15,303 | 0.09195 | 3.93285 |
| warehouse/7_te8.mp4 | 5 | 32 | 24 | 0 | 190 | 1,251 | 0.00927 | 3.00615 |

## From compressed video

Each row charges all setup once across the seven sources. Each query group ran once in the order shown with a shared verification reader per source. Totals use unrounded component times. A ratio above one favors the compact index.

| Job | Queries | Resolved without reads | Reads | Resident s | Compact s | Resident / compact |
|---|---:|---:|---:|---:|---:|---:|
| Top one | 11,529 | 11,044 | 2,932 | 37.084 | 66.771 | 0.555× |
| Top five ±12 | 2,255 | 14 | 22,706 | 38.729 | 133.805 | 0.289× |
| Top five ±32 | 168 | 0 | 4,886 | 36.308 | 74.955 | 0.484× |
| Original suite | 13,784 | 11,058 | 25,638 | 39.816 | 156.854 | 0.254× |
| All | 13,952 | 11,058 | 30,524 | 40.127 | 188.086 | 0.213× |
