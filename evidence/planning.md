# Exact search and camera replay

All times are seconds. See [protocol](../PLANNING.md) for the cache boundary and query definitions.

| Source | RGB cache s | Pivot build s | Pyramid build s | RGB bytes | Extra pyramid bytes | Adjacent top-one wins |
|---|---:|---:|---:|---:|---:|---:|
| warehouse/supply.mp4 | 19.3334 | 3.2593 | 0.0942 | 1,117,820,928 | 13,281,744 | 7,147 / 7,426 |
| robotics/episode0.mp4 | 2.6499 | 0.7070 | 0.0250 | 225,792,000 | 2,682,848 | 1,493 / 1,500 |
| robotics/episode1.mp4 | 2.7882 | 0.7731 | 0.0223 | 225,792,000 | 2,682,848 | 1,491 / 1,500 |
| warehouse/7_te6.mp4 | 2.9309 | 0.1528 | 0.0035 | 45,308,928 | 538,412 | 301 / 301 |
| warehouse/3_te1.mp4 | 3.1348 | 0.0794 | 0.0025 | 37,632,000 | 447,272 | 250 / 250 |
| warehouse/7_te7.mp4 | 2.3586 | 0.0955 | 0.0058 | 45,007,872 | 534,884 | 299 / 299 |
| warehouse/7_te8.mp4 | 2.0837 | 0.0405 | 0.0025 | 38,083,584 | 452,564 | 253 / 253 |

Each row pays the full cost of building each index once per source. The last two columns add the measured RGB preparation time to both sides. Best uses the faster total of scan and pivot for that row. Pixel checks count candidates reaching the exact verifier, including early cutoffs.

| Source | k | Queries | Pixel checks | Scan s | Pivot s | Pyramid s | vs scan | vs pivot | From video vs scan | From video vs best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| supply | 1 | 7,426 | 0.081% | 167.2082 | 13.2900 | 0.8584 | 194.79× | 15.48× | 9.24× | 1.62× |
| supply | 5 | 384 | 3.649% | 20.6774 | 11.7145 | 1.3181 | 15.69× | 8.89× | 1.94× | 1.50× |
| episode0 | 1 | 1,500 | 0.154% | 2.0524 | 0.7800 | 0.2098 | 9.78× | 3.72× | 1.64× | 1.20× |
| episode0 | 5 | 384 | 3.799% | 3.5580 | 1.0022 | 0.2819 | 12.62× | 3.56× | 2.12× | 1.25× |
| episode1 | 1 | 1,500 | 0.160% | 2.1031 | 0.8510 | 0.0672 | 31.28× | 12.66× | 1.71× | 1.27× |
| episode1 | 5 | 384 | 3.930% | 3.3142 | 1.0451 | 0.2683 | 12.35× | 3.89× | 2.00× | 1.25× |
| 7_te6 | 1 | 301 | 1.315% | 0.1561 | 0.1778 | 0.0126 | 12.35× | 14.07× | 1.05× | 1.05× |
| 7_te6 | 5 | 301 | 20.826% | 0.5013 | 0.2680 | 0.4971 | 1.01× | 0.54× | 1.00× | 0.93× |
| 3_te1 | 1 | 250 | 1.961% | 0.0738 | 0.0914 | 0.0086 | 8.61× | 10.66× | 1.02× | 1.02× |
| 3_te1 | 5 | 250 | 31.030% | 0.2790 | 0.2054 | 0.1332 | 2.09× | 1.54× | 1.04× | 1.02× |
| 7_te7 | 1 | 299 | 5.948% | 0.1840 | 0.1895 | 0.0380 | 4.85× | 4.99× | 1.06× | 1.06× |
| 7_te7 | 5 | 299 | 53.559% | 0.5204 | 0.3997 | 0.3588 | 1.45× | 1.11× | 1.06× | 1.02× |
| 7_te8 | 1 | 253 | 1.300% | 0.0822 | 0.0563 | 0.0080 | 10.29× | 7.04× | 1.04× | 1.02× |
| 7_te8 | 5 | 253 | 25.434% | 0.3782 | 0.2047 | 0.1144 | 3.31× | 1.79× | 1.12× | 1.04× |
| All | 1 | 11,529 | 0.100% | 171.8598 | 15.4360 | 1.2026 | 142.91× | 12.84× | 5.68× | 1.39× |
| All | 5 | 2,255 | 5.664% | 29.2287 | 14.8396 | 2.9718 | 9.84× | 4.99× | 1.69× | 1.31× |
| All | Both | 13,784 | 0.469% | 201.0885 | 25.1681 | 4.0187 | 50.04× | 6.26× | 6.01× | 1.54× |

All ranked IDs and integer distances matched. Independent full-frame crops matched on all seven sources. NumPy checked the first 24 queries of each source and k, 336 searches in total.

## Camera replay

Across three fresh sessions of eight deliveries per path, the hand cache took 4.006 s, materialization took 4.217 s (0.95×) and adaptive readers took 4.069 s (0.98×). All 72 deliveries agreed.
