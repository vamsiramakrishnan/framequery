//! Exact nearest RGB frames with spatial sums and temporal envelopes.
//! Sums of disjoint pixels give an L1 lower bound by the triangle inequality.
//! Distances to an interval containing every sum in a time group are weaker
//! but can reject the group with one pass. All pruning is integer exact.
use crate::appearance::{invalid, verify, Matches};
use std::{collections::BinaryHeap, io};

const TILE: usize = 8;
const SCALE: usize = 4;
const GROUP: usize = 16;

/// A lower bound for an entire contiguous group at one coarse cell.
#[derive(Clone, Copy)]
struct Range {
    min: u32,
    max: u32,
}

pub struct PyramidIndex<B> {
    bytes: B,
    stride: usize,
    small: Vec<u16>, // 8x8x3x255 fits u16
    large: Vec<u32>,
    spans: Vec<Range>,
    count: usize,
}

impl<B: AsRef<[u8]>> PyramidIndex<B> {
    /// Each row is one packed RGB24 frame. Keep the backing bytes immutable.
    pub fn new(bytes: B, width: usize, height: usize) -> io::Result<Self> {
        let stride = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .filter(|&s| s > 0 && s <= u32::MAX as usize / 255)
            .ok_or_else(|| invalid("invalid RGB frame dimensions"))?;
        let data = bytes.as_ref();
        if data.is_empty() || data.len() % stride != 0 {
            return Err(invalid("incomplete RGB frames"));
        }
        let count = data.len() / stride;
        let nx = width.div_ceil(TILE);
        let ny = height.div_ceil(TILE);
        let cols = nx.div_ceil(SCALE);
        let coarse = cols * ny.div_ceil(SCALE);
        let mut small = vec![0_u16; nx * ny * count];
        let mut large = vec![0_u32; coarse * count];
        let mut spans = vec![
            Range {
                min: u32::MAX,
                max: 0
            };
            coarse * count.div_ceil(GROUP)
        ];
        for (i, frame) in data.chunks_exact(stride).enumerate() {
            let tiles = &mut small[i * nx * ny..(i + 1) * nx * ny];
            for (y, line) in frame.chunks_exact(width * 3).enumerate() {
                let from = y / TILE * nx;
                let mut parts = line.chunks_exact(TILE * 3);
                for (t, part) in tiles[from..from + nx].iter_mut().zip(parts.by_ref()) {
                    *t += part.iter().map(|&n| n as u16).sum::<u16>();
                }
                if !parts.remainder().is_empty() {
                    tiles[from + nx - 1] +=
                        parts.remainder().iter().map(|&n| n as u16).sum::<u16>();
                }
            }
            let blocks = &mut large[i * coarse..(i + 1) * coarse];
            for (y, line) in tiles.chunks_exact(nx).enumerate() {
                for (x, chunk) in line.chunks(SCALE).enumerate() {
                    blocks[y / SCALE * cols + x] += chunk.iter().map(|&n| n as u32).sum::<u32>();
                }
            }
            for (cell, &v) in spans[i / GROUP * coarse..].iter_mut().zip(blocks.iter()) {
                cell.min = cell.min.min(v);
                cell.max = cell.max.max(v);
            }
        }
        Ok(Self {
            bytes,
            stride,
            small,
            large,
            spans,
            count,
        })
    }

    /// Exact bytes used by auxiliary arrays, excluding the existing RGB cache.
    pub fn index_bytes(&self) -> usize {
        self.small.len() * 2 + self.large.len() * 4 + self.spans.len() * 8
    }

    /// Top k at display distance greater than radius. Tie-break on frame ID.
    pub fn nearest(&self, query: usize, k: usize, radius: usize) -> io::Result<Matches> {
        self.search(query, k, radius, true)
    }
    /// Same native scan, seeding and early pixel cutoff, without any index tests.
    pub fn scan(&self, query: usize, k: usize, radius: usize) -> io::Result<Matches> {
        self.search(query, k, radius, false)
    }
    fn search(&self, query: usize, k: usize, radius: usize, indexed: bool) -> io::Result<Matches> {
        if query >= self.count || k == 0 {
            return Err(invalid("invalid query or k"));
        }
        let data = self.bytes.as_ref();
        let frame = |i: usize| &data[i * self.stride..(i + 1) * self.stride];
        let pixels = frame(query);
        let mut hits = BinaryHeap::new();
        let mut verified = 0;
        let mut worst = (u32::MAX, usize::MAX);
        let mut measure = |i: usize, cutoff: &mut (u32, usize)| {
            verified += 1;
            let hit = (verify(pixels, frame(i), cutoff.0), i);
            if hit < *cutoff {
                if hits.len() == k {
                    hits.pop();
                }
                hits.push(hit);
                if hits.len() == k {
                    *cutoff = *hits.peek().unwrap();
                }
            }
        };
        // Bound the search using up to k temporal neighbors on each side.
        let left = query.saturating_sub(radius);
        let right = query
            .saturating_add(radius)
            .saturating_add(1)
            .min(self.count);
        let begin = left.saturating_sub(k);
        let end = right.saturating_add(k).min(self.count);
        for i in (begin..left).rev().chain(right..end) {
            measure(i, &mut worst);
        }
        if !indexed {
            for i in (0..begin).chain(end..self.count) {
                measure(i, &mut worst);
            }
        } else {
            let coarse = self.large.len() / self.count;
            let fine = self.small.len() / self.count;
            let key = |i: usize| &self.large[i * coarse..(i + 1) * coarse];
            let tiles = |i: usize| &self.small[i * fine..(i + 1) * fine];
            let q = key(query);
            let qt = tiles(query);
            for (g, span) in self.spans.chunks_exact(coarse).enumerate() {
                let start = g * GROUP;
                let stop = (start + GROUP).min(self.count);
                if start >= begin && stop <= end {
                    continue;
                }
                // Most frames differ enough to reject a time span after
                // just a few cells. Only one side of the interval contributes.
                let mut d = 0;
                for (&v, s) in q.iter().zip(span) {
                    d += v.saturating_sub(s.max) + s.min.saturating_sub(v);
                    if d >= worst.0 {
                        break;
                    }
                }
                if (d, start) >= worst {
                    continue;
                }
                for i in start..stop {
                    if (begin..end).contains(&i) {
                        continue;
                    }
                    let d: u32 = q.iter().zip(key(i)).map(|(&x, &y)| x.abs_diff(y)).sum();
                    if (d, i) >= worst {
                        continue;
                    }
                    let d: u32 = qt
                        .iter()
                        .zip(tiles(i))
                        .map(|(&x, &y)| x.abs_diff(y) as u32)
                        .sum();
                    if (d, i) < worst {
                        measure(i, &mut worst);
                    }
                }
            }
        }
        Ok(Matches {
            hits: hits.into_sorted_vec(),
            verified,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_with_ties_partial_cells_and_exclusions() {
        let mut seed = 47u32;
        for (w, h) in [(1, 1), (8, 8), (32, 64), (55, 41), (72, 7)] {
            let bytes: Vec<_> = (0..(w * h * 3 * 69))
                .map(|i| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    match i / (w * h * 3) {
                        0..=20 => 0,
                        21..=35 => 255,
                        _ => (seed >> 24) as u8,
                    }
                })
                .collect();
            let index = PyramidIndex::new(&bytes, w, h).unwrap();
            for query in [0, 9, 17, 22, 32, 42, 68] {
                for (k, r) in [(1, 0), (5, 12), (3, 30), (100, 1), (3, usize::MAX)] {
                    let result = index.nearest(query, k, r).unwrap();
                    let control = index.scan(query, k, r).unwrap();
                    assert_eq!(result.hits, control.hits);
                    assert!(result.verified <= control.verified);
                }
            }
        }
        assert!(PyramidIndex::new([0; 3], usize::MAX, 3).is_err());
        assert!(PyramidIndex::new([0; 3], 2, 2).is_err());
    }
}
