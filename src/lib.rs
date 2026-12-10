//! Synthetic relational-database simulator with leak-free point-in-time snapshots.
//!
//! A *world* is a seeded generative process (warehouse schema + causal mechanisms + optional
//! narrative regime shifts) simulated as an append-only event log with two clocks: `occurred_at`
//! (when a change happened, in causal order) and `recorded_at` (when the database learned about
//! it). A snapshot reconstructs the database as it was at any moment, without leaking the future.
//!
//! Layers, each depending only on the ones above it:
//!
//! - [`error`], [`rng`], [`time`], [`io`]: foundations.
//! - [`store`]: what a world *is* — schema, event log, on-disk format, snapshots.
//! - [`causal`]: SCMs, typed readouts, and arrival rates.
//! - [`warehouse`]: what tables, keys, and mechanisms a world has (sampled from a prior).
//! - [`narrative`] (IR) and [`sim`]: what happens over time.
//! - [`llm`], [`naming`], and the narrative planner: LLM-authored names and stories.
//! - [`generate`] / [`batch`]: seed -> world, one or many.
//! - [`evalgen`]: agentic evaluation tasks over generated worlds.

pub mod batch;
pub mod causal;
pub mod error;
pub mod evalgen;
pub mod generate;
pub mod io;
pub mod llm;
pub mod naming;
pub mod narrative;
pub mod rng;
pub mod sim;
pub mod store;
pub mod time;
pub mod warehouse;

pub use error::{Error, Result};
