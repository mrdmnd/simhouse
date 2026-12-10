//! Track 2: analytical evaluation tasks compiled from `simhouse` worlds.
//!
//! - `compiler`: deterministic narrative-IR → non-leading business KPI & investigative tasks.
//! - `audit`: Solvability Audit (hinted blind-reproducibility filter).
//! - `solve`: blind SQL solver harness and multi-model difficulty calibration.
//! - `grade`: loose `DataFrame` comparator against `gold_sql` under an [`OutputContract`].
//!
//! This module holds the task and contract types they share.

pub mod audit;
pub mod compiler;
pub mod grade;
pub mod humanize;
pub mod solve;

use serde::{Deserialize, Serialize};

use crate::time::Ts;

/// Semantic column role in an analytical task's [`OutputContract`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnRoleSpec {
    pub role: String,
    pub dtype: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
}

/// Output `DataFrame` contract used by loose `DataFrame` grading.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutputContract {
    pub grain: String,
    pub columns: Vec<ColumnRoleSpec>,
    #[serde(default)]
    pub ordered: bool,
    /// When `ordered` is true, column roles defining the sort key (in priority order).
    /// Consecutive `gold_df` rows that tie on all `order_by_roles` may appear in any order in the
    /// submitted `DataFrame`; non-tied rows must preserve exact order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub order_by_roles: Vec<String>,
    #[serde(default = "default_rtol")]
    pub rtol: f64,
    #[serde(default = "default_atol")]
    pub atol: f64,
    #[serde(default)]
    pub allow_percent_scale: bool,
}

fn default_rtol() -> f64 {
    1e-3
}

fn default_atol() -> f64 {
    1e-6
}

/// High-level style of an analytical task.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStyle {
    /// Multi-row business KPI rollup (monthly series or segment breakdown).
    #[default]
    KpiRollup,
    /// Compact 1-row investigative / hidden-information query (e.g., peak month or top segment)
    /// whose winner flips if the planted trap is missed.
    Investigative,
}

/// One analytical task paired with its validated `gold_sql` query.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnalyticalTaskProposal {
    pub task_id: String,
    #[serde(default)]
    pub task_style: TaskStyle,
    pub snapshot_ids: Vec<String>,
    pub anchor: Ts,
    pub question: String,
    /// Original deterministic specification from the IR compiler prior to LLM humanization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_question: Option<String>,
    pub output_contract: OutputContract,
    pub gold_sql: String,
    pub gold_row_count: usize,
    pub gold_columns: Vec<String>,
    #[serde(default)]
    pub elicited_beat_ids: Vec<String>,
    #[serde(default)]
    pub intervention_types: Vec<String>,
    #[serde(default = "default_trap_count")]
    pub trap_count: usize,
}

fn default_trap_count() -> usize {
    1
}

/// Serialized collection of compiled analytical tasks written to `proposals.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnalyticalProposalOutcome {
    pub model: String,
    pub tasks: Vec<AnalyticalTaskProposal>,
}
