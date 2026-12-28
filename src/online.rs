//! Online per-video routing. Discard the planner and its slots if decoding fails.
use std::io::{self, Error, ErrorKind};

#[derive(Clone, Copy, Default)]
struct Entry {
    id: Option<usize>,
    tick: u64,
}

#[derive(Clone, Copy, Default)]
struct History {
    frame: Option<usize>,
    step: i64,
}

/// A cache hit has no lane. A cache-disabled miss has no destination slots.
pub type Route = (Option<usize>, Vec<usize>, Vec<usize>, usize);

pub struct OnlinePlanner {
    lanes: Vec<Entry>,
    slots: Vec<Entry>,
    history: Vec<History>,
    boundaries: Vec<usize>,
    tick: u64,
    prefetch: bool,
}

fn lru(entries: &[Entry]) -> usize {
    entries
        .iter()
        .enumerate()
        .min_by_key(|(_, e)| e.tick)
        .unwrap()
        .0
}

impl OnlinePlanner {
    pub fn new(
        lanes: usize,
        slots: usize,
        mut keys: Vec<usize>,
        frames: usize,
        prefetch: bool,
    ) -> io::Result<Self> {
        if !(1..=256).contains(&lanes)
            || slots > 4096
            || keys.first() != Some(&0)
            || frames > i32::MAX as usize
            || *keys.last().unwrap() >= frames
            || keys.windows(2).any(|p| p[0] >= p[1])
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "invalid lane count, slot count or keyframe boundaries",
            ));
        }
        let history = vec![History::default(); keys.len()];
        keys.push(frames);
        Ok(Self {
            lanes: vec![Entry::default(); lanes],
            slots: vec![Entry::default(); slots],
            history,
            boundaries: keys,
            tick: 0,
            prefetch,
        })
    }
    pub fn route(&mut self, frame: usize) -> io::Result<Route> {
        if frame >= *self.boundaries.last().unwrap() {
            return Err(Error::new(ErrorKind::InvalidInput, "frame out of range"));
        }
        let group = self.boundaries.partition_point(|&v| v <= frame) - 1;
        let prior = self.history[group];
        let step = frame as i64 - prior.frame.unwrap_or(frame) as i64;
        self.history[group] = History {
            frame: Some(frame),
            step,
        };
        self.tick += 1;
        if let Some(i) = self.slots.iter().position(|s| s.id == Some(frame)) {
            self.slots[i].tick = self.tick;
            return Ok((None, vec![frame], vec![i], 0));
        }
        let resident = self.lanes.iter().position(|l| l.id == Some(group));
        let lane = resident.unwrap_or_else(|| lru(&self.lanes));
        self.lanes[lane] = Entry {
            id: Some(group),
            tick: self.tick,
        };
        let mut ids = vec![frame];
        // Only speculate on a costly seek when a short stride appears consistent.
        if self.prefetch
            && (step < 0 || resident.is_none())
            && (prior.step == 0 || prior.step == step)
            && (1..=8).contains(&step.abs())
        {
            let valid = self.boundaries[group]..self.boundaries[group + 1];
            for k in 1..4.min(self.slots.len()) {
                let candidate = (frame as i64 + step * k as i64) as usize;
                if !valid.contains(&candidate) || self.slots.iter().any(|s| s.id == Some(candidate))
                {
                    break;
                }
                ids.push(candidate);
            }
        }
        let target = if step < 0 {
            ids.reverse();
            ids.len() - 1
        } else {
            0
        };
        let mut slots = Vec::new();
        if !self.slots.is_empty() {
            for &id in &ids {
                let i = lru(&self.slots);
                self.slots[i] = Entry {
                    id: Some(id),
                    tick: self.tick,
                };
                slots.push(i);
            }
        }
        Ok((Some(lane), ids, slots, target))
    }
}

#[cfg(feature = "python")]
mod binding {
    use super::*;
    use pyo3::prelude::*;

    #[pyclass(name = "OnlinePlanner", module = "framequery._native")]
    pub struct PyPlanner(OnlinePlanner);
    #[pymethods]
    impl PyPlanner {
        #[new]
        fn new(
            lanes: usize,
            slots: usize,
            keys: Vec<usize>,
            frames: usize,
            prefetch: bool,
        ) -> PyResult<Self> {
            Ok(Self(OnlinePlanner::new(
                lanes, slots, keys, frames, prefetch,
            )?))
        }
        fn route(&mut self, frame: usize) -> PyResult<Route> {
            Ok(self.0.route(frame)?)
        }
    }
}

#[cfg(feature = "python")]
pub fn register(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    use pyo3::types::PyModuleMethods;
    m.add_class::<binding::PyPlanner>()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checked_routes() {
        for cap in 0..32 {
            let mut p = OnlinePlanner::new(3, cap, vec![0, 20, 40, 60], 80, true).unwrap();
            let mut cache = vec![None; cap];
            for i in 0..3000 {
                let x = (i * 29 + i / 9) % 80;
                let (lane, ids, slots, k) = p.route(x).unwrap();
                assert_eq!(ids[k], x);
                assert!(ids.iter().all(|v| v / 20 == x / 20));
                assert!(ids.windows(2).all(|v| v[0] < v[1]));
                if lane.is_none() {
                    assert_eq!(cache[slots[0]], Some(x))
                } else if cap == 0 {
                    assert!(slots.is_empty())
                } else {
                    assert_eq!(ids.len(), slots.len());
                    for (j, &slot) in slots.iter().enumerate() {
                        assert!(!slots[..j].contains(&slot));
                        cache[slot] = Some(ids[j]);
                    }
                }
            }
        }
    }
    #[test]
    fn reverse_prefetch_and_bounds() {
        let mut p = OnlinePlanner::new(2, 8, vec![0, 20], 40, true).unwrap();
        p.route(30).unwrap();
        assert_eq!(p.route(27).unwrap().1, vec![21, 24, 27]);
        assert_eq!(p.route(21).unwrap().0, None);
        assert!(p.route(40).is_err());
        assert!(OnlinePlanner::new(1, 0, vec![], 0, false).is_err());
    }
}
