use crate::{Index, Query};
use std::collections::BTreeMap;
use std::io::{self, ErrorKind};

/// One list per consumer, pairs of (consumer output position, batch input position).
pub type Routing = Vec<Vec<(usize, usize)>>;
/// Distinct frames to decode in presentation order, with their destinations.
pub type Batch = (Vec<usize>, Routing);

/// Sort and coalesce frame requests, preserving duplicates in the routing table.
/// The frame budget bounds decoded images per step, not consumer output storage.
pub fn plan_batches(requests: &[Vec<usize>], batch_size: usize) -> io::Result<Vec<Batch>> {
    if batch_size == 0 {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "batch size must be positive",
        ));
    }
    let mut union = BTreeMap::new();
    for (consumer, req) in requests.iter().enumerate() {
        for (i, &frame) in req.iter().enumerate() {
            union
                .entry(frame)
                .or_insert_with(Vec::new)
                .push((consumer, i));
        }
    }
    let mut batches: Vec<Batch> = Vec::new();
    for (i, (id, targets)) in union.into_iter().enumerate() {
        if i % batch_size == 0 {
            batches.push((Vec::new(), vec![Vec::new(); requests.len()]));
        }
        let (ids, routing) = batches.last_mut().unwrap();
        for (consumer, pos) in targets {
            routing[consumer].push((pos, ids.len()));
        }
        ids.push(id);
    }
    Ok(batches)
}

/// Physical plans preserve exact semantics. A snapshot is valid only when the
/// caller has verified both the source digest and the detector pipeline identity.
#[derive(Debug, PartialEq)]
pub enum PhysicalPlan {
    /// The requested temporal predicate needs a sidecar before planning can continue.
    NeedIndex,
    /// No temporal predicate. Decode in sequential bounded batches.
    Scan,
    /// No frames survived. Neither a decoder nor a model is necessary.
    Empty,
    /// Run the model only on the specified presentation indices.
    Gather(Vec<usize>),
    /// Filter the complete prediction snapshot. An optional mask applies a luma predicate.
    Snapshot(Option<Vec<usize>>),
}

/// Plan the exact frame-level work. Box-center and label checks happen after inference.
/// Row-local tests on an existing snapshot need no frame lookup.
pub fn plan_query(
    query: &Query,
    index: Option<&Index>,
    has_snapshot: bool,
) -> io::Result<PhysicalPlan> {
    if let Some((a, b)) = query.time {
        if !a.is_finite() || !b.is_finite() || a >= b {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "invalid time window",
            ));
        }
    }
    if query.change.is_none() {
        if has_snapshot {
            return Ok(PhysicalPlan::Snapshot(None));
        }
        if query.time.is_none() {
            return Ok(PhysicalPlan::Scan);
        }
    }
    let Some(index) = index else {
        return Ok(PhysicalPlan::NeedIndex);
    };
    let ids = index.select(query)?;
    Ok(if ids.is_empty() {
        PhysicalPlan::Empty
    } else if has_snapshot {
        PhysicalPlan::Snapshot(Some(ids))
    } else {
        PhysicalPlan::Gather(ids)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        for budget in 1..20 {
            let req = vec![vec![23, 2, 0, 5, 23, 2], vec![], vec![4, 23, 2, 1, 0, 23]];
            let mut out = req.clone();
            for row in &mut out {
                row.fill(usize::MAX);
            }
            let mut decoded = Vec::new();
            for (ids, dispatch) in plan_batches(&req, budget).unwrap() {
                assert!(ids.len() <= budget);
                for (consumer, targets) in dispatch.iter().enumerate() {
                    for &(pos, j) in targets {
                        out[consumer][pos] = ids[j];
                    }
                }
                decoded.extend(ids);
            }
            assert_eq!(req, out);
            assert_eq!(decoded, vec![0, 1, 2, 4, 5, 23]);
        }
        assert!(plan_batches(&[], 0).is_err());
        assert!(plan_batches(&[vec![]], 4).unwrap().is_empty());
    }
}
