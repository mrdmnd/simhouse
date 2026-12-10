//! Many worlds at once: one seed per task on a rayon pool (simulate, write, snapshot).
//!
//! ```text
//! <out>/
//!   batch.json                         options and one summary per seed
//!   worlds/seed-000003/                private full-history world (see [`crate::store::world`])
//!   snapshots/seed-000003/<as_of>/     agent-safe snapshots (see [`crate::store::snapshot`])
//! ```
//!
//! A single world is one sequential event loop (that is what makes runs prefix-invariant), so the
//! parallelism is across seeds; within a seed, Parquet files are written in parallel on the same
//! pool.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use rayon::prelude::*;
use serde::Serialize;

use crate::error::Result;
use crate::generate::{GenerateOptions, generate};
use crate::io::write_atomic_json;
use crate::store::snapshot::materialize_events;
use crate::store::world::write_world;
use crate::time::Ts;

#[derive(Default)]
pub struct BatchOptions<'a> {
    pub generate: GenerateOptions<'a>,
    /// Times to materialize a snapshot at, for every world.
    pub snapshots: Vec<Ts>,
    pub overwrite: bool,
    /// Worker threads (default: all cores).
    pub jobs: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WorldSummary {
    pub domain: String,
    pub n_tables: usize,
    pub n_events: usize,
    pub world: PathBuf,
    pub snapshots: Vec<PathBuf>,
    pub seconds: f64,
}

/// One seed's outcome: a summary, or the error that stopped it (other seeds still run).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SeedOutcome {
    pub seed: u64,
    #[serde(skip_serializing_if = "Option::is_none", flatten)]
    pub summary: Option<WorldSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[must_use]
pub fn world_dir(out: &Path, seed: u64) -> PathBuf {
    out.join("worlds").join(format!("seed-{seed:06}"))
}

#[must_use]
pub fn snapshot_dir(out: &Path, seed: u64, as_of: Ts) -> PathBuf {
    out.join("snapshots").join(format!("seed-{seed:06}")).join(as_of.to_iso().replace(':', ""))
}

fn run_seed(seed: u64, out: &Path, options: &BatchOptions<'_>) -> Result<WorldSummary> {
    let started = Instant::now();
    let result = generate(seed, &options.generate)?;
    let world = write_world(&result, &world_dir(out, seed), options.overwrite)?;
    let snapshots = options
        .snapshots
        .par_iter()
        .map(|&as_of| {
            let dir = snapshot_dir(out, seed, as_of);
            materialize_events(&result.events, &result.schema, as_of, &dir, options.overwrite)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(WorldSummary {
        domain: result.domain().to_owned(),
        n_tables: result.schema.tables.len(),
        n_events: result.events.len(),
        world: world.path,
        snapshots,
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// Generate, write, and snapshot every seed in parallel; `on_done(finished, outcome)` is called
/// as each seed completes. Writes `<out>/batch.json` and returns the outcomes in seed order.
pub fn generate_many(
    seeds: &[u64],
    out: &Path,
    options: &BatchOptions<'_>,
    on_done: impl Fn(usize, &SeedOutcome) + Sync,
) -> Result<Vec<SeedOutcome>> {
    std::fs::create_dir_all(out)?;
    let mut pool = rayon::ThreadPoolBuilder::new();
    if let Some(jobs) = options.jobs {
        pool = pool.num_threads(jobs);
    }
    let finished = AtomicUsize::new(0);
    let outcomes: Vec<SeedOutcome> = pool.build()?.install(|| {
        seeds
            .par_iter()
            .map(|&seed| {
                let outcome = match run_seed(seed, out, options) {
                    Ok(summary) => SeedOutcome { seed, summary: Some(summary), error: None },
                    Err(e) => SeedOutcome { seed, summary: None, error: Some(e.to_string()) },
                };
                on_done(finished.fetch_add(1, Ordering::Relaxed) + 1, &outcome);
                outcome
            })
            .collect()
    });
    let index = serde_json::json!({
        "n_tables": options.generate.n_tables,
        "names": options.generate.names,
        "narrative": options.generate.narrative_mode,
        "start": options.generate.start,
        "days": options.generate.days,
        "snapshots": options.snapshots,
        "seeds": outcomes,
    });
    write_atomic_json(&out.join("batch.json"), &index)?;
    Ok(outcomes)
}
