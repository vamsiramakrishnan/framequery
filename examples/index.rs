//! cargo run --example index --release
//! In a decoder, pass frame PTS, keyframe flag, plane zero and its actual line stride.
use framequery::{plan_query, Builder, Change, PhysicalPlan, Query};
fn main() -> std::io::Result<()> {
    let sample_digest = [42; 32]; // For a file, use framequery::fingerprint(path)?
    let mut stream = Builder::new(sample_digest, 4, 2, 2, 2)?;
    stream.push(0., true, &[16; 8], 4)?;
    stream.push(0.04, false, &[18; 8], 4)?;
    stream.push(0.10, false, &[100; 8], 4)?;
    let index = stream.finish()?;
    let q = Query {
        time: Some((0., 1.)),
        region: Some((0, 0, 2, 2)),
        change: Some(Change::new(8, 1)?),
    };
    let plan = plan_query(&q, Some(&index), false)?;
    assert_eq!(plan, PhysicalPlan::Gather(vec![2]));
    println!("{plan:?}");
    Ok(())
}
