use framequery::{plan_query, Builder, Change, Index, PhysicalPlan, Query};
use std::fs;

fn tiny() -> Index {
    let mut b = Builder::new([7; 32], 3, 2, 2, 2).unwrap();
    for (i, t) in [0., 0.06, 0.09, 0.21].into_iter().enumerate() {
        b.push(t, i == 0, &[0, 1, 2, 255, i as u8, 1, 2, 255], 4)
            .unwrap();
    }
    b.finish().unwrap()
}

#[test]
fn rejects_invalid_streams() {
    assert!(Builder::new([0; 32], 0, 4, 1, 1).is_err());
    assert!(Builder::new([0; 32], 99999, 99999, 1, 1).is_err());
    assert!(Builder::new([0; 32], 1, 1, 1, 1).unwrap().finish().is_err());
    let mut b = Builder::new([0; 32], 2, 2, 2, 2).unwrap();
    assert!(b.push(0., false, &[1, 2, 3], 2).is_err());
    assert!(b.push(0., false, &[1, 2, 3, 4], 0).is_err());
    assert!(b.push(f64::NAN, false, &[0; 4], 2).is_err());
    b.push(0., true, &[0; 4], 2).unwrap();
    assert!(b.push(0., false, &[0; 4], 2).is_err());
    assert!(b.push(-0.1, false, &[0; 4], 2).is_err());
    assert!(Change::new(256, 1).is_err());
    assert!(Change::new(1, 0).is_err());
}

#[test]
fn exact_rational_bound_and_time() {
    let idx = tiny();
    let mut q = Query {
        time: Some((0.06, 0.21)),
        region: Some((0, 0, 2, 2)),
        change: Some(Change::new(1, 4).unwrap()),
    };
    assert_eq!(idx.select(&q).unwrap(), vec![1, 2]);
    q.change = Some(Change::new(251, 1000).unwrap());
    assert!(idx.select(&q).unwrap().is_empty());
    q.region = Some((0, 0, 1, 1));
    assert!(idx.select(&q).is_err());
    q.change = None;
    assert_eq!(idx.select(&q).unwrap(), vec![1, 2]);
    q.time = Some((0.21, 0.09));
    assert!(idx.select(&q).is_err());
}

#[test]
fn snapshot_restart_integrity() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("subdir/file.fqi");
    let idx = tiny();
    idx.save(&path).unwrap();
    let bytes = fs::read(&path).unwrap();
    let loaded = Index::load(&path, [7; 32]).unwrap();
    assert_eq!(loaded.timestamps(), idx.timestamps());
    assert_eq!(loaded.keyframes().collect::<Vec<_>>(), vec![0]);
    assert_eq!(loaded.size(), (3, 2));
    assert!(Index::load(&path, [9; 32]).is_err());
    for n in 0..bytes.len() {
        fs::write(&path, &bytes[..n]).unwrap();
        assert!(Index::load(&path, [7; 32]).is_err());
    }
    for i in [0, 12, 41, 63, 96, bytes.len() - 1] {
        let mut corrupted = bytes.clone();
        corrupted[i] ^= 1;
        fs::write(&path, &corrupted).unwrap();
        assert!(Index::load(&path, [7; 32]).is_err());
    }
    idx.save(&path).unwrap();
    assert_eq!(fs::read(&path).unwrap(), bytes);
}

#[test]
fn generated_rectangle_equivalence() {
    let mut seed = 918273645u64;
    let mut random = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as usize
    };
    for case in 0..40 {
        let w = 2 + random() % 30;
        let h = 2 + random() % 24;
        let stride = w + case % 5;
        let tx = 1 + random() % 8;
        let ty = 1 + random() % 8;
        let mut builder = Builder::new([1; 32], w as u32, h as u32, tx as u32, ty as u32).unwrap();
        let mut frames = Vec::new();
        for i in 0..9 {
            let f: Vec<u8> = (0..stride * h).map(|_| (random() % 256) as u8).collect();
            builder.push(i as f64 / 29.97, i == 0, &f, stride).unwrap();
            frames.push(f);
        }
        let index = builder.finish().unwrap();
        for _ in 0..40 {
            let x = (random() % w) / tx * tx;
            let y = (random() % h) / ty * ty;
            let r = w.min(x + (1 + random() % 8) * tx);
            let b = h.min(y + (1 + random() % 6) * ty);
            let n = random() % 1021;
            let expected: Vec<_> = (1..frames.len())
                .filter(|&i| {
                    let mut sum = 0;
                    for v in y..b {
                        for u in x..r {
                            sum += frames[i][v * stride + u].abs_diff(frames[i - 1][v * stride + u])
                                as usize;
                        }
                    }
                    sum * 4 >= n * (r - x) * (b - y)
                })
                .collect();
            let q = Query {
                region: Some((x as u32, y as u32, r as u32, b as u32)),
                change: Some(Change::new(n as u32, 4).unwrap()),
                ..Query::default()
            };
            assert_eq!(index.select(&q).unwrap(), expected);
        }
    }
}

#[test]
fn physical_paths() {
    let idx = tiny();
    let mut q = Query::default();
    assert_eq!(plan_query(&q, None, false).unwrap(), PhysicalPlan::Scan);
    q.time = Some((0., 0.1));
    assert_eq!(
        plan_query(&q, None, true).unwrap(),
        PhysicalPlan::Snapshot(None)
    );
    assert_eq!(
        plan_query(&q, None, false).unwrap(),
        PhysicalPlan::NeedIndex
    );
    assert_eq!(
        plan_query(&q, Some(&idx), false).unwrap(),
        PhysicalPlan::Gather(vec![0, 1, 2])
    );
    q.change = Some(Change::new(0, 1).unwrap());
    assert_eq!(plan_query(&q, None, true).unwrap(), PhysicalPlan::NeedIndex);
    assert_eq!(
        plan_query(&q, Some(&idx), true).unwrap(),
        PhysicalPlan::Snapshot(Some(vec![1, 2]))
    );
    q.change = Some(Change::new(100, 1).unwrap());
    assert_eq!(
        plan_query(&q, Some(&idx), true).unwrap(),
        PhysicalPlan::Empty
    );
}
