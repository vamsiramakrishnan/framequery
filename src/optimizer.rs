//! Schedule one probe per unresolved window before taking the next step.
//! Window membership is exact. A priority may change a witness, never eligibility.
use std::collections::{BTreeMap, HashMap};
use std::io;

/// IDs and the windows that can use each answer, grouped by independent round.
pub type ProbeWaves = Vec<Vec<(usize, Vec<usize>)>>;

/// Without a ranking, preserve chronological order in every window. With a
/// ranking, prefer the highest priority, then the most shared ID, then time.
/// An omitted priority is zero. Each ID appears in exactly one wave.
pub fn probe_waves(
    windows: &[Vec<usize>],
    priorities: Option<&HashMap<usize, f64>>,
) -> io::Result<ProbeWaves> {
    let mut owners: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, window) in windows.iter().enumerate() {
        for &id in window {
            let targets = owners.entry(id).or_default();
            if targets.last() != Some(&i) {
                targets.push(i);
            }
        }
    }
    let mut rows: Vec<_> = owners.into_iter().collect();
    if let Some(rank) = priorities {
        if rank.values().any(|x| !x.is_finite()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "nonfinite priority",
            ));
        }
        let score = |i: &usize| rank.get(i).copied().unwrap_or(0.0);
        rows.sort_unstable_by(|(a, x), (b, y)| {
            score(b)
                .partial_cmp(&score(a))
                .unwrap()
                .then_with(|| y.len().cmp(&x.len()))
                .then_with(|| a.cmp(b))
        });
    }

    let mut next = vec![0; windows.len()];
    let mut waves = ProbeWaves::new();
    for (id, targets) in rows {
        // An overlapping window can delay a probe, never pull it ahead of an
        // earlier candidate in another window.
        let depth = targets.iter().map(|&i| next[i]).max().unwrap();
        if waves.len() == depth {
            waves.push(Vec::new());
        }
        for &i in &targets {
            next[i] = depth + 1;
        }
        waves[depth].push((id, targets));
    }
    for wave in &mut waves {
        wave.sort_unstable_by_key(|x| x.0);
    }
    Ok(waves)
}

/// Match ordered events in display-frame units. Return the lexicographically
/// earliest complete chain per possible start. A greedy earliest partial match
/// can reach a dead end, so link only suffixes known to reach the last stage.
pub fn sequences(stages: &[Vec<usize>], max_gap: usize) -> io::Result<Vec<Vec<usize>>> {
    if stages.is_empty()
        || max_gap == 0
        || stages.iter().any(|s| s.windows(2).any(|w| w[0] >= w[1]))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected increasing distinct frames per stage and a positive gap",
        ));
    }
    let mut suffix: Vec<_> = stages.last().unwrap().iter().map(|&x| (x, 0)).collect();
    let mut links = Vec::new();
    for stage in stages.iter().rev().skip(1) {
        let mut next = Vec::new();
        let mut i = 0;
        for &x in stage {
            while i < suffix.len() && suffix[i].0 <= x {
                i += 1;
            }
            if i < suffix.len() && suffix[i].0 - x <= max_gap {
                next.push((x, i));
            }
        }
        links.push(suffix);
        suffix = next;
    }
    Ok(suffix
        .into_iter()
        .map(|(start, mut i)| {
            let mut chain = vec![start];
            for stage in links.iter().rev() {
                let (id, j) = stage[i];
                chain.push(id);
                i = j;
            }
            chain
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overlap_and_priorities() {
        let windows = [vec![4, 3, 3, 1], vec![3, 6], vec![7, 8], vec![]];
        let waves = probe_waves(&windows, None).unwrap();
        assert_eq!(waves[0], [(1, vec![0]), (7, vec![2])]);
        assert_eq!(waves[1], [(3, vec![0, 1]), (8, vec![2])]);
        assert_eq!(waves[2], [(4, vec![0]), (6, vec![1])]);
        let mut p = HashMap::new();
        assert_eq!(probe_waves(&windows, Some(&p)).unwrap()[0][0].0, 3);
        p.insert(6, 1.0);
        assert_eq!(probe_waves(&windows, Some(&p)).unwrap()[0][0].0, 6);
        p.insert(1, f64::NAN);
        assert!(probe_waves(&windows, Some(&p)).is_err());
    }
    #[test]
    fn avoid_greedy_dead_end() {
        assert_eq!(
            sequences(&[vec![0, 1, 8], vec![1, 4], vec![8]], 4).unwrap(),
            [vec![0, 4, 8], vec![1, 4, 8]]
        );
        assert!(sequences(&[vec![1, 1]], 1).is_err());
        assert!(sequences(&[vec![], vec![1]], 1).unwrap().is_empty());
        assert!(sequences(&[vec![1], vec![1]], 2).unwrap().is_empty());
    }
}
