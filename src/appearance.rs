//! Exact nearest-frame lookup in immutable packed RGB. The distance is the sum
//! of absolute channel differences (SAD), with display index breaking ties.
use std::{cmp::Reverse, collections::BinaryHeap, io};

const PIVOTS: usize = 8;
const BLOCKS: usize = 64;

pub struct AppearanceIndex<B> {
    bytes: B,
    stride: usize,
    keys: Vec<[u32; PIVOTS]>,
    parts: Vec<[[u32; PIVOTS]; BLOCKS]>,
}

#[derive(Debug, PartialEq)]
pub struct Matches {
    /// Sorted (distance, display index) pairs.
    pub hits: Vec<(u32, usize)>,
    /// Number of candidates sent to pixel verification.
    pub verified: usize,
}

pub(crate) fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

// Keeping this reduction separate also makes the exact scan a useful control.
#[inline]
fn sad(a: &[u8], b: &[u8]) -> u32 {
    a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y) as u32).sum()
}

#[inline]
fn bound_for(x: &[u32; PIVOTS], y: &[u32; PIVOTS]) -> u32 {
    x.iter().zip(y).map(|(a, b)| a.abs_diff(*b)).max().unwrap()
}

// Both the exhaustive control and the indexed paths use the same cutoff kernel.
// The first 1 KiB is often enough to reject a distant frame.
pub(crate) fn verify(a: &[u8], b: &[u8], limit: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the runtime dispatch establishes AVX2 support.
        return unsafe { avx2_cutoff(a, b, limit) };
    }
    let mut d = 0;
    for (x, y) in a.chunks(1024).zip(b.chunks(1024)) {
        d += sad(x, y);
        if d > limit {
            break;
        }
    }
    d
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_cutoff(a: &[u8], b: &[u8], limit: u32) -> u32 {
    use std::arch::x86_64::*;
    let mut distance = 0;
    for (x, y) in a.chunks(1024).zip(b.chunks(1024)) {
        let mut sum = _mm256_setzero_si256();
        let mut xs = x.chunks_exact(32);
        let mut ys = y.chunks_exact(32);
        for (u, v) in xs.by_ref().zip(ys.by_ref()) {
            // SAFETY: chunks_exact gives each unaligned load all 32 bytes.
            let (u, v) = unsafe {
                (
                    _mm256_loadu_si256(u.as_ptr().cast()),
                    _mm256_loadu_si256(v.as_ptr().cast()),
                )
            };
            sum = _mm256_add_epi64(sum, _mm256_sad_epu8(u, v));
        }
        // Four 64-bit SAD lanes, each holds at most 256 * 255.
        let halves = _mm_add_epi64(
            _mm256_castsi256_si128(sum),
            _mm256_extracti128_si256::<1>(sum),
        );
        distance += (_mm_cvtsi128_si64(halves) + _mm_extract_epi64::<1>(halves)) as u32;
        distance += sad(xs.remainder(), ys.remainder());
        if distance > limit {
            break;
        }
    }
    distance
}

impl<B: AsRef<[u8]>> AppearanceIndex<B> {
    /// Fixed-stride rows from the same projection. B must remain immutable.
    pub fn new(bytes: B, stride: usize) -> io::Result<Self> {
        let data = bytes.as_ref();
        if stride == 0
            || stride > u32::MAX as usize / 255
            || data.is_empty()
            || data.len() % stride != 0
        {
            return Err(invalid("invalid stride or incomplete frame"));
        }
        let n = data.len() / stride;
        let mut keys = vec![[0; PIVOTS]; n];
        let mut parts = vec![[[0; PIVOTS]; BLOCKS]; n];
        for p in 0..PIVOTS {
            let start = (n - 1) * p / (PIVOTS - 1) * stride;
            let pivot = &data[start..start + stride];
            for (i, row) in data.chunks_exact(stride).enumerate() {
                let size = stride.div_ceil(BLOCKS);
                for (j, (x, y)) in row.chunks(size).zip(pivot.chunks(size)).enumerate() {
                    let d = sad(x, y);
                    parts[i][j][p] = d;
                    keys[i][p] += d;
                }
            }
        }
        Ok(Self {
            bytes,
            stride,
            keys,
            parts,
        })
    }

    /// Exclude the query and all frames within 'radius' display positions.
    /// Every lower bound follows from |d(a,p)-d(b,p)| <= d(a,b). A sum
    /// over disjoint blocks is also a lower bound. No floating point or ANN.
    pub fn nearest(&self, query: usize, k: usize, radius: usize) -> io::Result<Matches> {
        self.search(query, k, radius, true)
    }

    /// Unindexed scan on cached pixels, seeded with nearby candidates and early exits.
    pub fn scan(&self, query: usize, k: usize, radius: usize) -> io::Result<Matches> {
        self.search(query, k, radius, false)
    }

    fn search(&self, query: usize, k: usize, radius: usize, indexed: bool) -> io::Result<Matches> {
        if query >= self.keys.len() || k == 0 {
            return Err(invalid("invalid query or k"));
        }
        let row = |i: usize| &self.bytes.as_ref()[i * self.stride..(i + 1) * self.stride];
        let pixels = row(query);
        let mut heap = BinaryHeap::<(u32, usize)>::new();
        let mut verified = 0;
        let mut consider = |i: usize, bound: u32| {
            let worst = if heap.len() < k {
                (u32::MAX, usize::MAX)
            } else {
                heap.peek().copied().unwrap()
            };
            if (bound, i) >= worst {
                return false;
            }
            if indexed && heap.len() == k {
                // A different pivot can give the best bound for each block.
                let mut fine = 0;
                for (a, b) in self.parts[i].iter().zip(&self.parts[query]) {
                    fine += bound_for(a, b);
                    if (fine, i) >= worst {
                        return true;
                    }
                }
            }
            verified += 1;
            let item = (verify(pixels, row(i), worst.0), i);
            if item < worst {
                if heap.len() == k {
                    heap.pop();
                }
                heap.push(item);
            }
            true
        };
        let candidates = (0..self.keys.len()).filter(|i| i.abs_diff(query) > radius);
        if indexed {
            let bounds: Vec<_> = candidates
                .map(|i| {
                    let d = bound_for(&self.keys[i], &self.keys[query]);
                    Reverse((d, i))
                })
                .collect();
            let mut queue = BinaryHeap::from(bounds);
            while let Some(Reverse((d, i))) = queue.pop() {
                if !consider(i, d) {
                    break;
                }
            }
        } else {
            // Give the control a tight starting cutoff on temporally correlated footage.
            let left = query.saturating_sub(radius);
            let right = query
                .saturating_add(radius)
                .saturating_add(1)
                .min(self.keys.len());
            let begin = left.saturating_sub(k);
            let end = right.saturating_add(k).min(self.keys.len());
            for i in (begin..left)
                .rev()
                .chain(right..end)
                .chain(0..begin)
                .chain(end..self.keys.len())
            {
                consider(i, 0);
            }
        }
        Ok(Matches {
            hits: heap.into_sorted_vec(),
            verified,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn agrees_with_independent_exhaustive_ranking() {
        let mut seed = 433_u32;
        for size in [1, 7, 64, 157, 4097, 16384] {
            let mut bytes: Vec<u8> = (0..size * 33)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as u8
                })
                .collect();
            bytes.copy_within(0..size, 11 * size);
            bytes.copy_within(0..size, 14 * size);
            let idx = AppearanceIndex::new(&bytes, size).unwrap();
            for q in [0, 5, 12, 32] {
                for (k, r) in [(1, 0), (3, 1), (9, 12), (80, 0), (5, 33)] {
                    let mut want: Vec<_> = bytes
                        .chunks(size)
                        .enumerate()
                        .filter(|(i, _)| i.abs_diff(q) > r)
                        .map(|(i, row)| {
                            (
                                row.iter()
                                    .enumerate()
                                    .map(|(j, x)| {
                                        (*x as i32 - bytes[q * size + j] as i32).unsigned_abs()
                                    })
                                    .sum::<u32>(),
                                i,
                            )
                        })
                        .collect();
                    want.sort_unstable();
                    want.truncate(k);
                    assert_eq!(idx.nearest(q, k, r).unwrap().hits, want);
                    assert_eq!(idx.scan(q, k, r).unwrap().hits, want);
                }
            }
        }
    }
    #[test]
    fn cutoff_matches_scalar_for_unaligned_rows_and_tails() {
        for n in [1, 7, 31, 32, 63, 254, 1023, 1024, 1025, 4097, 150528] {
            let a = vec![255; n + 1];
            let b = vec![0; n + 3];
            let d = sad(&a[1..], &b[3..]);
            for limit in [0, 254, d - 1, d, d + 1, u32::MAX] {
                let checked = verify(&a[1..], &b[3..], limit);
                if d <= limit {
                    assert_eq!(checked, d);
                } else {
                    assert!(checked > limit);
                }
            }
        }
    }
    #[test]
    fn rejects_bad_input_and_breaks_ties_by_index() {
        assert!(AppearanceIndex::new(vec![1; 4], 0).is_err());
        assert!(AppearanceIndex::new(vec![1; 3], 2).is_err());
        let idx = AppearanceIndex::new(vec![42; 100], 5).unwrap();
        assert_eq!(
            idx.nearest(3, 3, 1).unwrap().hits,
            vec![(0, 0), (0, 1), (0, 5)]
        );
        assert!(idx.nearest(20, 1, 0).is_err());
        assert!(idx.nearest(1, 0, 0).is_err());
    }
}
