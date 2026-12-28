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

fn rgb_stride(width: usize, height: usize) -> io::Result<usize> {
    width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .filter(|&s| s > 0 && s <= u32::MAX as usize / 255)
        .ok_or_else(|| invalid("invalid RGB frame dimensions"))
}

fn tile_sums(data: &[u8], width: usize, height: usize, stride: usize) -> io::Result<Vec<u16>> {
    if data.is_empty() || data.len() % stride != 0 {
        return Err(invalid("incomplete RGB frames"));
    }
    let nx = width.div_ceil(TILE);
    let ny = height.div_ceil(TILE);
    let mut small = vec![0_u16; nx * ny * (data.len() / stride)];
    for (i, frame) in data.chunks_exact(stride).enumerate() {
        let tiles = &mut small[i * nx * ny..(i + 1) * nx * ny];
        for (y, line) in frame.chunks_exact(width * 3).enumerate() {
            let from = y / TILE * nx;
            let mut parts = line.chunks_exact(TILE * 3);
            for (t, part) in tiles[from..from + nx].iter_mut().zip(parts.by_ref()) {
                *t += part.iter().map(|&n| n as u16).sum::<u16>();
            }
            if !parts.remainder().is_empty() {
                tiles[from + nx - 1] += parts.remainder().iter().map(|&n| n as u16).sum::<u16>();
            }
        }
    }
    Ok(small)
}

/// Exact search bounds that retain no pixels. Persist only the fine tile sums.
/// The caller binds these bytes to an immutable video and its crop geometry.
pub struct PyramidBounds {
    small: Vec<u16>, // 8x8x3x255 fits u16
    large: Vec<u32>,
    spans: Vec<Range>,
    count: usize,
}

impl PyramidBounds {
    /// Each input row is packed RGB24. Output is a row-major array of little-endian
    /// u16 tile sums per frame. Encodings of consecutive batches concatenate.
    pub fn encode(pixels: &[u8], width: usize, height: usize) -> io::Result<Vec<u8>> {
        let stride = rgb_stride(width, height)?;
        let small = tile_sums(pixels, width, height, stride)?;
        Ok(small.into_iter().flat_map(u16::to_le_bytes).collect())
    }

    /// Validate the tile sums, including smaller edge cells, before aggregation.
    pub fn new(encoded: &[u8], width: usize, height: usize) -> io::Result<Self> {
        rgb_stride(width, height)?;
        let nx = width.div_ceil(TILE);
        let row = nx * 2;
        let size = row * height.div_ceil(TILE);
        if encoded.is_empty() || encoded.len() % size != 0 {
            return Err(invalid("incomplete tile sums"));
        }
        let mut small = Vec::with_capacity(encoded.len() / 2);
        for frame in encoded.chunks_exact(size) {
            for (y, line) in frame.chunks_exact(row).enumerate() {
                let h = TILE.min(height - y * TILE);
                for (x, cell) in line.chunks_exact(2).enumerate() {
                    let w = TILE.min(width - x * TILE);
                    let sum = u16::from_le_bytes([cell[0], cell[1]]);
                    if sum as usize > w * h * 3 * 255 {
                        return Err(invalid("tile sum exceeds its RGB capacity"));
                    }
                    small.push(sum);
                }
            }
        }
        Ok(Self::from_tiles(small, width, height))
    }

    fn from_tiles(small: Vec<u16>, width: usize, height: usize) -> Self {
        let nx = width.div_ceil(TILE);
        let ny = height.div_ceil(TILE);
        let count = small.len() / (nx * ny);
        let cols = nx.div_ceil(SCALE);
        let coarse = cols * ny.div_ceil(SCALE);
        let mut large = vec![0_u32; coarse * count];
        let mut spans = vec![
            Range {
                min: u32::MAX,
                max: 0
            };
            coarse * count.div_ceil(GROUP)
        ];
        for (i, tiles) in small.chunks_exact(nx * ny).enumerate() {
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

        Self {
            small,
            large,
            spans,
            count,
        }
    }

    /// Number of bytes occupied by the three arrays.
    pub fn index_bytes(&self) -> usize {
        self.small.len() * 2 + self.large.len() * 4 + self.spans.len() * 8
    }

    /// Sorted (lower bound, frame ID) pairs strictly better than the cutoff.
    /// A candidate can only be dropped after the bound or exact pixels prove it.
    pub fn candidates(
        &self,
        query: usize,
        radius: usize,
        mut cutoff: (u32, usize),
    ) -> io::Result<Vec<(u32, usize)>> {
        if query >= self.count {
            return Err(invalid("invalid query"));
        }
        let left = query.saturating_sub(radius);
        let right = query
            .saturating_add(radius)
            .saturating_add(1)
            .min(self.count);
        let mut results = Vec::new();
        self.visit(query, left..right, &mut cutoff, |d, i, _| {
            results.push((d, i))
        });
        results.sort_unstable();
        Ok(results)
    }

    fn check_stride(pixels: &[u8], stride: usize) -> io::Result<()> {
        if stride == 0
            || stride > u32::MAX as usize / 255
            || stride % 3 != 0
            || pixels.len() % stride != 0
        {
            return Err(invalid("invalid query or incomplete RGB frames"));
        }
        Ok(())
    }

    /// For each frame after a prefix, store its exact SAD to each of the
    /// previous 1..=horizon frames in little-endian u32. Zero pads absent rows.
    /// Supply the previous batch's last horizon rows as the skipped prefix.
    pub fn band(pixels: &[u8], stride: usize, horizon: usize, skip: usize) -> io::Result<Vec<u8>> {
        Self::check_stride(pixels, stride)?;
        let count = pixels.len() / stride;
        if count == 0 || horizon > 64 || skip > count {
            return Err(invalid("invalid band or prefix length"));
        }
        let size = (count - skip)
            .checked_mul(horizon * 4)
            .ok_or_else(|| invalid("band too large"))?;
        let mut out = Vec::new();
        out.try_reserve_exact(size)
            .map_err(|_| invalid("band too large"))?;
        let row = |i: usize| &pixels[i * stride..(i + 1) * stride];
        for i in skip..count {
            for offset in 1..=horizon {
                let sad = if i < offset {
                    0
                } else {
                    verify(row(i), row(i - offset), u32::MAX)
                };
                out.extend_from_slice(&sad.to_le_bytes());
            }
        }
        Ok(out)
    }

    /// Full RGB SAD for every packed frame in a verification batch.
    pub fn distances(query: &[u8], pixels: &[u8]) -> io::Result<Vec<u32>> {
        let stride = query.len();
        Self::check_stride(pixels, stride)?;
        Ok(pixels
            .chunks_exact(stride)
            .map(|row| verify(query, row, u32::MAX))
            .collect())
    }

    // A resident index can tighten the cutoff as it checks each surviving row.
    fn visit(
        &self,
        query: usize,
        skip: std::ops::Range<usize>,
        worst: &mut (u32, usize),
        mut visit: impl FnMut(u32, usize, &mut (u32, usize)),
    ) {
        let coarse = self.large.len() / self.count;
        let fine = self.small.len() / self.count;
        let key = |i: usize| &self.large[i * coarse..(i + 1) * coarse];
        let tiles = |i: usize| &self.small[i * fine..(i + 1) * fine];
        let q = key(query);
        let qt = tiles(query);
        for (g, span) in self.spans.chunks_exact(coarse).enumerate() {
            let start = g * GROUP;
            let stop = (start + GROUP).min(self.count);
            if start >= skip.start && stop <= skip.end {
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
            if (d, start) >= *worst {
                continue;
            }
            for i in start..stop {
                if skip.contains(&i) {
                    continue;
                }
                let d: u32 = q.iter().zip(key(i)).map(|(&x, &y)| x.abs_diff(y)).sum();
                if (d, i) >= *worst {
                    continue;
                }
                let d: u32 = qt
                    .iter()
                    .zip(tiles(i))
                    .map(|(&x, &y)| x.abs_diff(y) as u32)
                    .sum();
                if (d, i) < *worst {
                    visit(d, i, worst);
                }
            }
        }
    }
}

pub struct PyramidIndex<B> {
    bytes: B,
    stride: usize,
    bounds: PyramidBounds,
}

impl<B: AsRef<[u8]>> PyramidIndex<B> {
    /// Each row is one packed RGB24 frame. Keep the backing bytes immutable.
    pub fn new(bytes: B, width: usize, height: usize) -> io::Result<Self> {
        let stride = rgb_stride(width, height)?;
        let small = tile_sums(bytes.as_ref(), width, height, stride)?;
        let bounds = PyramidBounds::from_tiles(small, width, height);
        Ok(Self {
            bytes,
            stride,
            bounds,
        })
    }

    /// Exact bytes used by auxiliary arrays, excluding the existing RGB cache.
    pub fn index_bytes(&self) -> usize {
        self.bounds.index_bytes()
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
        if query >= self.bounds.count || k == 0 {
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
            .min(self.bounds.count);
        let begin = left.saturating_sub(k);
        let end = right.saturating_add(k).min(self.bounds.count);
        for i in (begin..left).rev().chain(right..end) {
            measure(i, &mut worst);
        }
        if !indexed {
            for i in (0..begin).chain(end..self.bounds.count) {
                measure(i, &mut worst);
            }
        } else {
            self.bounds
                .visit(query, begin..end, &mut worst, |_, i, cutoff| {
                    measure(i, cutoff)
                });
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
    fn concatenated_batches_match_independent_tile_bounds_and_rgb_distances() {
        let (w, h, n) = (33, 17, 67);
        let stride = w * h * 3;
        // Repeated frames force ties on either side of a group boundary.
        let bytes: Vec<u8> = (0..n * stride)
            .map(|p| ((p % stride) * 13 + (p / stride % 11) * 29) as u8)
            .collect();
        let mut encoded = Vec::new();
        let mut tiles = Vec::new();
        for batch in bytes.chunks(7 * stride) {
            encoded.extend(PyramidBounds::encode(batch, w, h).unwrap());
            for row in batch.chunks_exact(stride) {
                let mut sums = [0u32; 15];
                for (p, value) in row.iter().enumerate() {
                    sums[p / 3 / w / 8 * 5 + (p / 3 % w) / 8] += *value as u32;
                }
                tiles.push(sums);
            }
        }
        let bounds = PyramidBounds::new(&encoded, w, h).unwrap();
        for q in [0, 16, 31, 66] {
            let frame = &bytes[q * stride..(q + 1) * stride];
            let actual = PyramidBounds::distances(frame, &bytes).unwrap();
            let mut all = Vec::new();
            for (i, row) in bytes.chunks_exact(stride).enumerate() {
                let d: u32 = frame
                    .iter()
                    .zip(row)
                    .map(|(a, b)| a.abs_diff(*b) as u32)
                    .sum();
                let bound: u32 = tiles[q]
                    .iter()
                    .zip(tiles[i])
                    .map(|(a, b)| a.abs_diff(b))
                    .sum();
                assert_eq!(actual[i], d);
                assert!(bound <= d);
                all.push((bound, i));
            }
            all.sort_unstable();
            for radius in [0, 4, usize::MAX] {
                for cutoff in [(0, 0), (0, 33), all[38], (u32::MAX, n)] {
                    let want: Vec<_> = all
                        .iter()
                        .copied()
                        .filter(|pair| *pair < cutoff && pair.1.abs_diff(q) > radius)
                        .collect();
                    assert_eq!(bounds.candidates(q, radius, cutoff).unwrap(), want);
                }
            }
        }
        assert!(bounds.candidates(n, 0, (0, 0)).is_err());
    }

    #[test]
    fn rejects_incomplete_rows_and_impossible_edge_sums() {
        let mut encoded = PyramidBounds::encode(&[255; 9 * 9 * 3], 9, 9).unwrap();
        let expected: Vec<_> = [64u16, 8, 8, 1]
            .into_iter()
            .flat_map(|n| (n * 765).to_le_bytes())
            .collect();
        assert_eq!(encoded, expected);
        assert!(PyramidBounds::new(&encoded, 9, 9).is_ok());
        encoded[6..].copy_from_slice(&766u16.to_le_bytes());
        assert!(PyramidBounds::new(&encoded, 9, 9).is_err());
        assert!(PyramidBounds::new(&encoded[..7], 9, 9).is_err());
        assert!(PyramidBounds::new(&[], 9, 9).is_err());
        assert!(PyramidBounds::new(&encoded, usize::MAX, 2).is_err());
        assert!(PyramidBounds::encode(&[1; 7], 2, 1).is_err());
        assert!(PyramidBounds::distances(&[], &[]).is_err());
        assert!(PyramidBounds::distances(&[1; 3], &[0; 5]).is_err());
    }

    #[test]
    fn exact_band_has_prefix_overlap_and_zero_padding() {
        let rgb = [0, 0, 0, 255, 0, 1, 0, 1, 2, 0, 1, 2];
        let expected: Vec<_> = [0u32, 0, 256, 0, 257, 3, 0, 257]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        assert_eq!(PyramidBounds::band(&rgb, 3, 2, 0).unwrap(), expected);
        let mut split = PyramidBounds::band(&rgb[..9], 3, 2, 0).unwrap();
        split.extend(PyramidBounds::band(&rgb[3..], 3, 2, 2).unwrap());
        assert_eq!(split, expected);
        assert!(PyramidBounds::band(&rgb, 3, 0, 0).unwrap().is_empty());
        assert!(PyramidBounds::band(&rgb, 3, 64, 4).unwrap().is_empty());
        for (stride, horizon, skip) in [(0, 2, 0), (4, 2, 0), (9, 2, 0), (3, 65, 0), (3, 2, 5)] {
            assert!(PyramidBounds::band(&rgb, stride, horizon, skip).is_err());
        }
    }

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
