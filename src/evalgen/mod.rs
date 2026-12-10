//! Agentic evaluation task proposal for `simhouse` worlds.
//!
//! Two task tracks share the same exploration [`harness`] (read-only `DuckDB`, Monty sandbox, and
//! tool-calling agent loop):
//!
//! - [`forecast`]: Track 1 — multi-snapshot forecasting tasks (`eligibility_sql` + `label_sql` +
//!   natural language description) following the 3-phase diversity-steered workflow.
//! - [`analytical`]: Track 2 — beat-eliciting open-ended analytical questions paired with a
//!   `gold_sql` query and an [`OutputContract`] whose answer depends on discovering planted
//!   narrative beats.

pub mod analytical;
pub mod forecast;
pub mod harness;

use std::path::PathBuf;

use crate::error::{Error, Result};
use crate::llm::{LLM_MODEL_ENV, OpenRouterChat, default_cache_dir};

pub use analytical::audit::{
    AuditBatchOutcome, AuditConfig, TaskAuditReport, audit_analytical_batch, audit_analytical_task,
};
pub use analytical::compiler::{IrTaskGenConfig, IrTaskGenOutcome, compile_ir_analytical_tasks};
pub use analytical::grade::{CompareResult, compare_dataframes};
pub use analytical::humanize::{HumanizeConfig, humanize_analytical_batch, humanize_analytical_task};
pub use analytical::solve::{
    AnalyticalSolverConfig, DEFAULT_PANEL_MODELS, DifficultyBand, DifficultyBucket, ModelDifficultySummary,
    PANEL_MODELS_ENV, PanelCalibrationConfig, PanelCalibrationOutcome, SolverRolloutResult,
    TaskDifficultyReport, calibrate_analytical_panel, run_blind_sql_solver, run_sql_solver,
    run_sql_solver_traced,
};
pub use analytical::{
    AnalyticalProposalOutcome, AnalyticalTaskProposal, ColumnRoleSpec, OutputContract, TaskStyle,
};
pub use forecast::{
    ForecastProposalOutcome, ForecastProposer, ForecastProposerConfig, ForecastSubtype, ForecastTaskProposal,
};
pub use harness::{
    DuckDbExecutor, MontySandboxConfig, SnapshotMount, SqlExecutor, SqlQueryResult, ToolStatus, TraceEvent,
    TraceSink, beat_dossier_json, discover_snapshots, materialize_snapshot_sequence, run_monty_python,
    schema_brief_json,
};

pub const DEFAULT_EVALGEN_MODEL: &str = "openai/gpt-6.2-sol";
pub const EVALGEN_MODEL_ENV: &str = "SIMHOUSE_EVALGEN_MODEL";
pub const DEFAULT_MAX_SQL_ROWS: usize = 200;
pub const DEFAULT_MAX_SQL_CHARS: usize = 16_000;

/// Resolve the `OpenRouter` model for task proposal: explicit `--llm-model`, then
/// `$SIMHOUSE_EVALGEN_MODEL`, then `$SIMHOUSE_LLM_MODEL`, then [`DEFAULT_EVALGEN_MODEL`]
/// (`openai/gpt-6.2-sol`).
pub fn openrouter_evalgen_chat(model: Option<String>) -> Result<OpenRouterChat> {
    let resolved = model
        .or_else(|| std::env::var(EVALGEN_MODEL_ENV).ok().filter(|m| !m.is_empty()))
        .or_else(|| std::env::var(LLM_MODEL_ENV).ok().filter(|m| !m.is_empty()))
        .unwrap_or_else(|| DEFAULT_EVALGEN_MODEL.to_owned());
    OpenRouterChat::new(Some(resolved))
}

/// Resolve a panel of `OpenRouter` frontier models for analytical difficulty calibration:
/// explicit comma-separated list, then `$SIMHOUSE_PANEL_MODELS`, then [`DEFAULT_PANEL_MODELS`].
pub fn openrouter_panel_chats(models_csv: Option<&str>) -> Result<Vec<OpenRouterChat>> {
    let env_csv = std::env::var(PANEL_MODELS_ENV).ok().filter(|s| !s.is_empty());
    let slugs: Vec<String> = if let Some(csv) = models_csv.or(env_csv.as_deref()) {
        csv.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned).collect()
    } else {
        DEFAULT_PANEL_MODELS.iter().map(|s| (*s).to_owned()).collect()
    };
    if slugs.is_empty() {
        return Err(Error::EvalGen("panel model list must not be empty".to_owned()));
    }
    slugs.into_iter().map(|m| OpenRouterChat::new(Some(m))).collect()
}

/// Default on-disk cache directory for evaluation generation.
#[must_use]
pub fn default_evalgen_cache_dir() -> PathBuf {
    default_cache_dir("evalgen")
}
