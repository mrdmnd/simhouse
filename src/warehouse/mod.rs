//! Warehouse structure: what tables, foreign keys, and causal mechanisms a world has.
//!
//! Sampled from a [`prior::WorldPrior`], then calibrated:
//!
//! - **Topology (`graphs`):** a random DAG from one of five graph priors, including hub-and-spoke
//!   `star_snowflake`, plus block-structured parent linking.
//! - **Spec (`spec`, `sample`):** warehouse table roles (`lookup`, `entity`, `bridge`,
//!   `activity`, `event_stream`, `snapshot`, `staging`), real FK shapes (nullable, parallel,
//!   self-referential, 1:1), compact causal SCM features ([`crate::causal::scm`]), independent
//!   noise columns, and schema-evolution candidates.
//! - **Effects (`effects`):** the direct causal effects a spec encodes, which naming and narrative
//!   planning both describe to the LLM.
//!
//! What happens over time is [`crate::sim`]'s job. Internal names are neutral
//! (`entity_2.num_3`, `noise_cat_1`); [`crate::naming`] renames a finished world.

pub mod effects;
pub mod graphs;
pub mod prior;
mod sample;
mod spec;

pub use effects::{Effect, NodeRef, effects};
pub use sample::{sample_random_params, sample_random_spec, sample_random_spec_with_evolution};
pub use spec::{
    ACTIVITY_STATUSES, DISPLAY_NAME_COL, DRIFT, ENTITY_KEY_COL, ENTITY_STATUSES, FAILURE, FeatureSpec,
    HAZARD, IS_CURRENT_COL, LEVEL_COL, LinkCardinality, LinkSpec, NoiseColumnKind, NoiseColumnSpec,
    PROPENSITY, RANDOM_DOMAIN, RANDOM_GENERATOR, RandomParams, RandomWorldSpec, Role, STATUS_COL, ScdType,
    TIME_COL, TableEvolutionHint, TableSpec, UPDATED_AT_COL, VALID_FROM_COL, VALID_TO_COL,
};
