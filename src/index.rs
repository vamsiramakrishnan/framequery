//! Immutable luma indexes. Coordinates are half-open pixel edges. Times are PTS in seconds.
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, Read, Write},
    path::Path,
};
use tempfile::NamedTempFile;

const MAGIC: &[u8; 8] = b"FQLUMA01";
pub type Fingerprint = [u8; 32];
pub type Rect = (u32, u32, u32, u32);

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}
pub fn fingerprint(path: impl AsRef<Path>) -> io::Result<Fingerprint> {
    let mut file = File::open(path)?;
    let mut h = Sha256::new();
    io::copy(&mut file, &mut h)?;
    Ok(h.finalize().into())
}

/// Exact integer ratio of mean absolute luma change. The first frame has no predecessor.
#[derive(Clone, Copy, Debug)]
pub struct Change {
    numerator: u32,
    denominator: u32,
}
impl Change {
    pub fn new(numerator: u32, denominator: u32) -> io::Result<Self> {
        if denominator == 0 || numerator as u64 > 255 * denominator as u64 {
            return Err(invalid("mean change must be between 0 and 255"));
        }
        Ok(Self {
            numerator,
            denominator,
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct Query {
    /// Begin inclusive and end exclusive. Omit to select the whole stream.
    pub time: Option<(f64, f64)>,
    /// Bounds for the change test. Without a change condition no frame is excluded on spatial grounds.
    pub region: Option<Rect>,
    pub change: Option<Change>,
}

#[derive(Clone, Copy, Debug)]
struct Layout {
    w: usize,
    h: usize,
    tw: usize,
    th: usize,
    nx: usize,
    cells: usize,
}
impl Layout {
    fn new(w: u32, h: u32, tw: u32, th: u32) -> io::Result<Self> {
        if w == 0 || h == 0 || tw == 0 || th == 0 || w as u64 * h as u64 > u32::MAX as u64 / 255 {
            return Err(invalid(
                "zero size or image too large for exact 32-bit sums",
            ));
        }
        let (w, h, tw, th) = (w as usize, h as usize, tw as usize, th as usize);
        let nx = w.div_ceil(tw) + 1;
        let cells = nx * (h.div_ceil(th) + 1);
        Ok(Self {
            w,
            h,
            tw,
            th,
            nx,
            cells,
        })
    }
    fn rect(
        &self,
        rect: Option<Rect>,
        align: bool,
    ) -> io::Result<(usize, usize, usize, usize, u64)> {
        let (x, y, r, b) = rect.unwrap_or((0, 0, self.w as u32, self.h as u32));
        let (x, y, r, b) = (x as usize, y as usize, r as usize, b as usize);
        if x >= r || y >= b || r > self.w || b > self.h {
            return Err(invalid("region outside image"));
        }
        if align
            && (x % self.tw != 0
                || y % self.th != 0
                || (r != self.w && r % self.tw != 0)
                || (b != self.h && b % self.th != 0))
        {
            return Err(invalid(
                "change regions must follow tile edges or image boundaries",
            ));
        }
        Ok((
            x / self.tw,
            (y / self.th) * self.nx,
            r.div_ceil(self.tw),
            b.div_ceil(self.th) * self.nx,
            ((r - x) * (b - y)) as u64,
        ))
    }
}

#[derive(Debug)]
pub struct Index {
    source: Fingerprint,
    layout: Layout,
    times: Vec<f64>,
    keys: Vec<bool>,
    sums: Vec<u32>,
}
/// Feed decoded frames in display order. Only the previous luma image is retained.
pub struct Builder {
    index: Index,
    prev: Vec<u8>,
}
impl Builder {
    pub fn new(
        source: Fingerprint,
        width: u32,
        height: u32,
        tile_width: u32,
        tile_height: u32,
    ) -> io::Result<Self> {
        let layout = Layout::new(width, height, tile_width, tile_height)?;
        Ok(Self {
            index: Index {
                source,
                layout,
                times: Vec::new(),
                keys: Vec::new(),
                sums: Vec::new(),
            },
            prev: vec![0; layout.w * layout.h],
        })
    }
    pub fn push(&mut self, pts: f64, key: bool, luma: &[u8], stride: usize) -> io::Result<()> {
        let i = &mut self.index;
        let g = i.layout;
        if !pts.is_finite() || i.times.last().is_some_and(|t| *t >= pts) {
            return Err(invalid(
                "expected strictly increasing finite frame timestamps",
            ));
        }
        if stride < g.w || luma.len() / stride < g.h {
            return Err(invalid("incomplete luma plane"));
        }
        if !i.times.is_empty() {
            let offset = i.sums.len();
            i.sums
                .try_reserve(g.cells)
                .map_err(|_| invalid("index exceeds available memory"))?;
            i.sums.resize(offset + g.cells, 0);
            let tab = &mut i.sums[offset..];
            for y in 0..g.h {
                let base = (y / g.th + 1) * g.nx + 1;
                let row = &luma[y * stride..y * stride + g.w];
                let old = &self.prev[y * g.w..(y + 1) * g.w];
                for (c, (cur, last)) in row.chunks(g.tw).zip(old.chunks(g.tw)).enumerate() {
                    tab[base + c] += cur
                        .iter()
                        .zip(last)
                        .map(|(a, b)| a.abs_diff(*b) as u32)
                        .sum::<u32>();
                }
            }
            for row in (g.nx..g.cells).step_by(g.nx) {
                let mut running = 0;
                for x in 1..g.nx {
                    running += tab[row + x];
                    tab[row + x] = tab[row + x - g.nx] + running;
                }
            }
        }
        for (dst, src) in self
            .prev
            .chunks_exact_mut(g.w)
            .zip(luma.chunks_exact(stride))
        {
            dst.copy_from_slice(&src[..g.w]);
        }
        i.times.push(pts);
        i.keys.push(key);
        Ok(())
    }
    pub fn finish(self) -> io::Result<Index> {
        if self.index.times.is_empty() {
            return Err(invalid("no decoded video frames"));
        }
        Ok(self.index)
    }
}
impl Index {
    pub fn source(&self) -> Fingerprint {
        self.source
    }
    pub fn size(&self) -> (u32, u32) {
        (self.layout.w as u32, self.layout.h as u32)
    }
    pub fn tile(&self) -> (u32, u32) {
        (self.layout.tw as u32, self.layout.th as u32)
    }
    pub fn timestamps(&self) -> &[f64] {
        &self.times
    }
    pub fn keyframes(&self) -> impl Iterator<Item = usize> + '_ {
        self.keys
            .iter()
            .enumerate()
            .filter_map(|(i, k)| k.then_some(i))
    }
    pub fn select(&self, q: &Query) -> io::Result<Vec<usize>> {
        let (start, end) = match q.time {
            None => (0, self.times.len()),
            Some((a, b)) if a.is_finite() && b.is_finite() && a < b => (
                self.times.partition_point(|v| *v < a),
                self.times.partition_point(|v| *v < b),
            ),
            _ => return Err(invalid("time range must be finite and increasing")),
        };
        let (x, y, r, b, area) = self
            .layout
            .rect(if q.change.is_some() { q.region } else { None }, true)?;
        let Some(change) = q.change else {
            return Ok((start..end).collect());
        };
        let limit = area * change.numerator as u64;
        let cells = self.layout.cells;
        let mut out = Vec::new();
        for i in start.max(1)..end {
            let s = &self.sums[(i - 1) * cells..i * cells];
            let value = (s[b + r] as i64 - s[b + x] as i64) - (s[y + r] as i64 - s[y + x] as i64);
            if value < 0 || value as u64 > 255 * area {
                return Err(invalid("corrupt integral image"));
            }
            if value as u64 * change.denominator as u64 >= limit {
                out.push(i)
            }
        }
        Ok(out)
    }
    /// Publish a complete, checksummed little-endian snapshot via a same-directory rename.
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let path = path.as_ref();
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        std::fs::create_dir_all(parent)?;
        let mut tmp = NamedTempFile::new_in(parent)?;
        let mut hash = Sha256::new();
        let mut emit = |buf: &[u8]| -> io::Result<()> {
            hash.update(buf);
            tmp.write_all(buf)
        };
        emit(MAGIC)?;
        emit(&self.source)?;
        for v in [self.layout.w, self.layout.h, self.layout.tw, self.layout.th] {
            emit(&(v as u32).to_le_bytes())?
        }
        emit(&(self.times.len() as u64).to_le_bytes())?;
        let mut buf = Vec::with_capacity(65536);
        for (t, k) in self.times.iter().zip(&self.keys) {
            buf.extend(t.to_le_bytes());
            buf.push(*k as u8);
            if buf.len() >= 65536 {
                emit(&buf)?;
                buf.clear()
            }
        }
        for value in &self.sums {
            buf.extend(value.to_le_bytes());
            if buf.len() >= 65536 {
                emit(&buf)?;
                buf.clear()
            }
        }
        emit(&buf)?;
        tmp.write_all(&hash.finalize())?;
        tmp.as_file().sync_all()?;
        tmp.persist(path).map_err(|e| e.error)?;
        #[cfg(unix)]
        File::open(parent)?.sync_all()?;
        Ok(())
    }
    pub fn load(path: impl AsRef<Path>, expected: Fingerprint) -> io::Result<Self> {
        let mut bytes = Vec::new();
        File::open(path)?.read_to_end(&mut bytes)?;
        if bytes.len() < 96 || bytes.get(..8) != Some(MAGIC) {
            return Err(invalid("invalid or truncated index header"));
        }
        let (body, checksum) = bytes.split_at(bytes.len() - 32);
        if &Sha256::digest(body)[..] != checksum {
            return Err(invalid("index checksum mismatch"));
        }
        if body[8..40] != expected {
            return Err(invalid("source fingerprint changed"));
        }
        let field = |i| u32::from_le_bytes(body[i..i + 4].try_into().unwrap());
        let layout = Layout::new(field(40), field(44), field(48), field(52))?;
        let n = u64::from_le_bytes(body[56..64].try_into().unwrap()) as u128;
        if n == 0 || body.len() as u128 != 64 + 9 * n + 4 * layout.cells as u128 * (n - 1) {
            return Err(invalid("inconsistent index dimensions"));
        }
        let frame_end = 64 + 9 * n as usize;
        let mut keys = Vec::new();
        let mut times = Vec::new();
        for f in body[64..frame_end].chunks_exact(9) {
            let t = f64::from_le_bytes(f[..8].try_into().unwrap());
            if !t.is_finite() || times.last().is_some_and(|v| *v >= t) || f[8] > 1 {
                return Err(invalid("invalid frame metadata"));
            }
            times.push(t);
            keys.push(f[8] != 0);
        }
        let sums = body[frame_end..]
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        Ok(Self {
            source: expected,
            layout,
            times,
            keys,
            sums,
        })
    }
}
