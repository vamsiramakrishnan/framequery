//! Exact frame selection and physical read planning for video analytics.
mod planner;
pub use planner::{plan_batches, plan_query, Batch, PhysicalPlan, Routing};
mod index;
#[cfg(feature = "python")]
mod python;
pub use index::{fingerprint, Builder, Change, Fingerprint, Index, Query, Rect};
pub mod appearance;
pub mod online;
pub mod optimizer;
pub mod pyramid;
