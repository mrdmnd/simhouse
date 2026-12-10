//! Narrative timelines and LLM-in-the-loop regime shifts for warehouse worlds.
//!
//! Separates **story authoring** (`planner` / explicit timelines), **public-name compilation &
//! validation** (`compile`), and **public rendering** (`render`) from **causal execution** inside
//! [`crate::sim::RandomSimulator`] via a typed [`NarrativeTimeline`] / [`Intervention`] IR (`ir`):
//!
//! - [`NarrativeMode::Off`]: stationary baseline.
//! - [`NarrativeMode::Planned`]: one cached LLM call after schema naming authors 2–3
//!   domain-grounded multi-act arcs, compiled back through a
//!   [`NameMap`](crate::naming::dictionary::NameMap) to internal indices so `neutral` / `named`
//!   renderings execute identical underlying shifts.

mod compile;
mod ir;
mod planner;
mod render;

use std::fmt;

use serde::{Deserialize, Serialize};

pub use compile::compile_timeline_from_public;
pub use ir::{
    BeatKind, Envelope, IngestOp, Intervention, InterventionDomain, JoinOp, LifecycleOp, NarrativeArc,
    NarrativeBeat, NarrativeStats, NarrativeTimeline, SchemaLifecyclePlan, Selector, WarehouseOp, WorldOp,
};
pub use planner::{LlmNarrativePlanner, NarrativePlanner, default_narrative_cache_dir};
pub use render::render_timeline_public;

pub const NARRATIVE_PROMPT_VERSION: u32 = 7;

/// How historical narrative shifts are generated for a random world.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum NarrativeMode {
    /// No narrative shifts (stationary world).
    #[default]
    Off,
    /// Cached LLM planner authoring a full multi-act timeline before simulation.
    Planned,
}

impl NarrativeMode {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            NarrativeMode::Off => "off",
            NarrativeMode::Planned => "planned",
        }
    }
}

impl fmt::Display for NarrativeMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Result of narrative planning.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NarrativeOutcome {
    pub mode: NarrativeMode,
    pub model: String,
    pub timeline: NarrativeTimeline,
    pub attempts: usize,
}
