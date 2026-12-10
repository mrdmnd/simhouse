//! Discrete-event execution of a warehouse spec into an event log.
//!
//! - **Engine (`engine`):** the generic event queue plus in-memory database that logs every
//!   mutation with two clocks.
//! - **Simulator (`simulator`):** inhomogeneous Poisson arrivals, block-structured parent linking
//!   with propensity and level elasticity, entity deactivations/level drift with announcements,
//!   SCD-1/2 dimension updates, activity lifecycle/restatements/deletes, and periodic snapshots.
//! - **Interventions (`interventions`):** narrative execution inside the simulator: dynamic SCM
//!   edge/node shifts, rate multipliers, cohorts & bursts, bulk lifecycle/restatement mutations,
//!   plumbing incidents, and table launch/deprecation/migration schema evolution.

pub mod engine;
mod interventions;
mod simulator;

pub use simulator::{RandomSimulator, simulate_random, simulate_random_with_timeline};
