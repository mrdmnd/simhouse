//! Track 2 blind SQL solver harness & multi-model frontier difficulty calibration.
//!
//! Runs a panel of distinct frontier models (each across `rollouts_per_model` independent trials)
//! in a clean blind exploration harness (`sql(query)` + `submit_sql(query)`, with zero Beat
//! Dossier or hints) and grades each submitted `DataFrame` against `gold_sql` via
//! [`compare_dataframes`]. The resulting empirical panel pass rate classifies tasks into
//! `too_easy`, `calibrated` (~50% target band), `hard`, or `unsolved`.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};

use crate::error::{Error, Result};
use crate::llm::{ReasoningEffort, ToolChatModel, ToolDef};
use crate::store::world::World;

use super::AnalyticalTaskProposal;
use super::grade::{CompareResult, compare_dataframes};
use crate::evalgen::harness::agent::{AgentLoopOpts, AgentStop, run_warehouse_agent};
use crate::evalgen::harness::{
    SnapshotMount, SqlExecutor, SqlQueryResult, TraceSink, schema_brief_json, truncate_chars,
};
use crate::evalgen::{DEFAULT_MAX_SQL_CHARS, DEFAULT_MAX_SQL_ROWS};

/// Default diverse frontier panel used to estimate analytical task difficulty.
pub const DEFAULT_PANEL_MODELS: &[&str] =
    &["openai/gpt-6.2-sol", "anthropic/claude-sonnet-5.5", "google/gemini-4-hydrogen", "x-ai/grok-4.7"];

pub const PANEL_MODELS_ENV: &str = "SIMHOUSE_PANEL_MODELS";

/// Configuration for the blind SQL analytical solver harness.
#[derive(Clone, Debug)]
pub struct AnalyticalSolverConfig {
    pub max_turns: usize,
    pub max_sql_rows: usize,
    pub max_sql_chars: usize,
    pub max_submit_rows: usize,
    pub reasoning_effort: Option<ReasoningEffort>,
}

impl Default for AnalyticalSolverConfig {
    fn default() -> Self {
        AnalyticalSolverConfig {
            max_turns: 12,
            max_sql_rows: DEFAULT_MAX_SQL_ROWS,
            max_sql_chars: DEFAULT_MAX_SQL_CHARS,
            max_submit_rows: 500,
            reasoning_effort: Some(ReasoningEffort::Medium),
        }
    }
}

/// Single rollout trace and grade for one `(task, model, rollout)` execution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolverRolloutResult {
    pub model: String,
    pub rollout_idx: usize,
    pub passed: bool,
    pub turns: usize,
    pub sql_queries: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub submitted_sql: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Per-model aggregated pass rate on a single analytical task.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelDifficultySummary {
    pub model: String,
    pub passes: usize,
    pub rollouts: usize,
    /// Rollouts excluded from the pass-rate denominator due to upstream `llm_error`.
    #[serde(default)]
    pub llm_errors: usize,
    pub pass_rate: f64,
    pub avg_turns: f64,
    pub avg_sql_queries: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failure_kinds: Vec<String>,
}

/// Calibrated difficulty bucket relative to the target non-trivial frontier band.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DifficultyBucket {
    /// Solved above `max_pass_rate` (default `> 0.99`, i.e. 100% pass) — too easy / trivial.
    TooEasy,
    /// Inside `[min_pass_rate, max_pass_rate]` (default `[0.01, 0.99]`, i.e. `(0%, 100%)`).
    Calibrated,
    /// Solved at least once, but below `min_pass_rate` — hard tier (when using a tighter band).
    Hard,
    /// Solved 0 times across the entire panel — candidate for ambiguity audit or hard-tier review.
    Unsolved,
}

/// Target difficulty band for panel calibration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DifficultyBand {
    pub min_pass_rate: f64,
    pub max_pass_rate: f64,
}

impl Default for DifficultyBand {
    fn default() -> Self {
        DifficultyBand { min_pass_rate: 0.01, max_pass_rate: 0.99 }
    }
}

impl DifficultyBand {
    #[must_use]
    pub fn classify(self, passes: usize, total: usize) -> DifficultyBucket {
        if total == 0 || passes == 0 {
            return DifficultyBucket::Unsolved;
        }
        let rate = passes as f64 / total as f64;
        if rate > self.max_pass_rate {
            DifficultyBucket::TooEasy
        } else if rate >= self.min_pass_rate {
            DifficultyBucket::Calibrated
        } else {
            DifficultyBucket::Hard
        }
    }
}

/// Configuration for [`calibrate_analytical_panel`].
#[derive(Clone, Debug)]
pub struct PanelCalibrationConfig {
    pub rollouts_per_model: usize,
    pub solver: AnalyticalSolverConfig,
    pub band: DifficultyBand,
}

impl Default for PanelCalibrationConfig {
    fn default() -> Self {
        PanelCalibrationConfig {
            rollouts_per_model: 3,
            solver: AnalyticalSolverConfig::default(),
            band: DifficultyBand::default(),
        }
    }
}

/// Aggregated multi-model panel calibration report for one analytical task.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TaskDifficultyReport {
    pub task_id: String,
    pub total_passes: usize,
    /// Valid (non-`llm_error`) rollouts used as the pass-rate denominator.
    pub total_rollouts: usize,
    /// Rollouts excluded due to upstream `llm_error` (e.g. HTTP 404/429).
    #[serde(default)]
    pub total_llm_errors: usize,
    pub aggregate_pass_rate: f64,
    /// `max(model_pass_rate) - min(model_pass_rate)` across models with >= 1 valid rollout.
    pub model_spread: f64,
    pub bucket: DifficultyBucket,
    pub per_model: Vec<ModelDifficultySummary>,
    pub rollouts: Vec<SolverRolloutResult>,
}

/// Full output of calibrating a batch of analytical tasks against a frontier model panel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PanelCalibrationOutcome {
    pub panel_models: Vec<String>,
    pub rollouts_per_model: usize,
    pub band: DifficultyBand,
    pub reports: Vec<TaskDifficultyReport>,
    pub calibrated_tasks: Vec<AnalyticalTaskProposal>,
    pub mean_calibrated_pass_rate: Option<f64>,
}

const SOLVER_SYSTEM: &str = "\
You are a senior data analyst answering an analytical question over a company's data warehouse.

Tools:
- `sql(query)`: execute a single read-only DuckDB query against the current production warehouse \
snapshot (`main` / bare table names, UTC session timezone, plus `timestamps(timestamp)`).
- `submit_sql(query)`: submit your final read-only DuckDB query whose result DataFrame directly \
answers the question and matches the requested output grain and columns.

Important:
- Explore the actual tables, distributions, timestamps, and cross-snapshot changes before \
submitting—do not assume the first table or naive aggregation is complete or clean.
- Time window convention: unless the question specifies a narrower range, cover all available \
history up to the snapshot as-of date in UTC.
- Once `submit_sql(query)` executes cleanly, your submission is final and graded immediately.";

fn submit_sql_tool_def() -> ToolDef {
    ToolDef {
        name: "submit_sql".to_owned(),
        description: "Execute and submit your final read-only DuckDB SELECT/WITH query as the \
            answer DataFrame. If the query fails to execute, you receive the SQL error and may \
            fix and resubmit; once it succeeds, the episode ends."
            .to_owned(),
        parameters: json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Final read-only DuckDB SQL query producing the answer DataFrame."
                }
            },
            "required": ["query"]
        }),
    }
}

/// Run one blind solver rollout of `chat` on `task` and grade its submitted `DataFrame` against
/// `gold_df`. Pass `hint = None` for blind calibration, or `hint = Some(...)` for Solvability Audit
/// hinted blind-reproducibility verification (never include `gold_sql` in `hint`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn run_sql_solver(
    chat: &dyn ToolChatModel,
    schema_brief: &Json,
    snapshots: &[SnapshotMount],
    sql: &dyn SqlExecutor,
    task: &AnalyticalTaskProposal,
    gold_df: &SqlQueryResult,
    config: &AnalyticalSolverConfig,
    rollout_idx: usize,
    hint: Option<&str>,
) -> SolverRolloutResult {
    run_sql_solver_traced(chat, schema_brief, snapshots, sql, task, gold_df, config, rollout_idx, hint, None)
}

/// [`run_sql_solver`] that additionally reports every prompt, assistant turn, and tool result to
/// `trace` as the rollout progresses (used by `simhouse run` and the browser's trace viewer).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn run_sql_solver_traced(
    chat: &dyn ToolChatModel,
    schema_brief: &Json,
    snapshots: &[SnapshotMount],
    sql: &dyn SqlExecutor,
    task: &AnalyticalTaskProposal,
    gold_df: &SqlQueryResult,
    config: &AnalyticalSolverConfig,
    rollout_idx: usize,
    hint: Option<&str>,
    trace: Option<TraceSink<'_>>,
) -> SolverRolloutResult {
    let model = chat.identity();
    let contract_pretty =
        serde_json::to_string_pretty(&task.output_contract).unwrap_or_else(|_| "{}".to_owned());
    let brief_pretty = serde_json::to_string_pretty(schema_brief).unwrap_or_else(|_| "{}".to_owned());
    let hint_block = hint.map_or_else(String::new, |h| {
        format!("\n\nInvestigation notes (domain context already discovered):\n{h}")
    });

    let user_prompt = format!(
        "Question:\n{}\n\nExpected output contract (column names may differ, extra columns \
         are allowed, but grain, column roles, and row ordering rule must match):\n\
         {contract_pretty}{hint_block}\n\nWarehouse & snapshot brief:\n{brief_pretty}",
        task.question
    );
    let stop = run_warehouse_agent(
        chat,
        snapshots,
        sql,
        AgentLoopOpts {
            system_prompt: SOLVER_SYSTEM,
            user_prompt,
            empty_nudge: "Please call `sql(query)` to explore or `submit_sql(query)` to submit your final answer query.",
            submit_tool: submit_sql_tool_def(),
            enable_python: false,
            max_turns: config.max_turns,
            max_sql_rows: config.max_sql_rows,
            max_sql_chars: config.max_sql_chars,
            reasoning_effort: config.reasoning_effort,
            trace,
        },
        |args| {
            let query = args.get("query").and_then(Json::as_str).unwrap_or("").trim().to_owned();
            match sql.execute(snapshots, &query, config.max_submit_rows) {
                Ok(pred_df) => {
                    let cmp: CompareResult = compare_dataframes(&pred_df, gold_df, &task.output_contract);
                    Ok((query, cmp))
                }
                Err(e) => Err(format!(
                    "Submitted SQL failed to execute; fix and call `submit_sql` again:\n{}",
                    truncate_chars(&e.to_string(), config.max_sql_chars)
                )),
            }
        },
    );
    match stop {
        AgentStop::Submitted { value: (query, cmp), turns, sql_queries, .. } => SolverRolloutResult {
            model,
            rollout_idx,
            passed: cmp.matched,
            turns,
            sql_queries,
            submitted_sql: Some(query),
            failure_kind: cmp.failure_kind,
            detail: cmp.detail,
        },
        AgentStop::LlmError { error, turns, sql_queries } => SolverRolloutResult {
            model,
            rollout_idx,
            passed: false,
            turns,
            sql_queries,
            submitted_sql: None,
            failure_kind: Some("llm_error".to_owned()),
            detail: Some(truncate_chars(&error.to_string(), 300)),
        },
        AgentStop::Exhausted { turns, sql_queries } => SolverRolloutResult {
            model,
            rollout_idx,
            passed: false,
            turns,
            sql_queries,
            submitted_sql: None,
            failure_kind: Some("no_sub".to_owned()),
            detail: Some(format!("exhausted {turns} turn(s) without calling submit_sql")),
        },
    }
}

/// Convenience wrapper for blind (unhinted) solver rollouts.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn run_blind_sql_solver(
    chat: &dyn ToolChatModel,
    schema_brief: &Json,
    snapshots: &[SnapshotMount],
    sql: &dyn SqlExecutor,
    task: &AnalyticalTaskProposal,
    gold_df: &SqlQueryResult,
    config: &AnalyticalSolverConfig,
    rollout_idx: usize,
) -> SolverRolloutResult {
    run_sql_solver(chat, schema_brief, snapshots, sql, task, gold_df, config, rollout_idx, None)
}

/// Evaluate a slice of proposed analytical tasks against a panel of frontier models in parallel,
/// estimating each task's difficulty and filtering the calibrated (~50%) subset.
pub fn calibrate_analytical_panel(
    world: &World,
    snapshots: &[SnapshotMount],
    sql: &dyn SqlExecutor,
    tasks: &[AnalyticalTaskProposal],
    panel: &[&dyn ToolChatModel],
    config: &PanelCalibrationConfig,
) -> Result<PanelCalibrationOutcome> {
    if panel.is_empty() {
        return Err(Error::EvalGen("frontier calibration panel must contain at least one model".to_owned()));
    }
    let rollouts_per_model = config.rollouts_per_model.max(1);
    let solver_config = &config.solver;
    let band = config.band;
    let brief = schema_brief_json(world, snapshots);

    // Pre-compute gold DataFrames once per task.
    let gold_dfs: Vec<SqlQueryResult> = tasks
        .iter()
        .map(|t| {
            sql.execute(snapshots, &t.gold_sql, solver_config.max_submit_rows).map_err(|e| {
                Error::EvalGen(format!("gold_sql for '{}' failed during calibration: {e}", t.task_id))
            })
        })
        .collect::<Result<_>>()?;

    // Flatten `(task_idx, model_idx, rollout_idx)` jobs and run them in parallel across the panel.
    let jobs: Vec<(usize, usize, usize)> = (0..tasks.len())
        .flat_map(|ti| {
            (0..panel.len()).flat_map(move |mi| (0..rollouts_per_model).map(move |ri| (ti, mi, ri)))
        })
        .collect();

    let raw_results: Vec<((usize, usize, usize), SolverRolloutResult)> = jobs
        .into_par_iter()
        .map(|(ti, mi, ri)| {
            let res = run_blind_sql_solver(
                panel[mi],
                &brief,
                snapshots,
                sql,
                &tasks[ti],
                &gold_dfs[ti],
                solver_config,
                ri,
            );
            ((ti, mi, ri), res)
        })
        .collect();

    let mut per_task_rollouts: Vec<Vec<Vec<SolverRolloutResult>>> =
        vec![vec![Vec::with_capacity(rollouts_per_model); panel.len()]; tasks.len()];
    for ((ti, mi, _), res) in raw_results {
        per_task_rollouts[ti][mi].push(res);
    }

    let mut reports = Vec::with_capacity(tasks.len());
    let mut calibrated_tasks = Vec::new();
    let mut calibrated_rates = Vec::new();

    for (ti, task) in tasks.iter().enumerate() {
        let mut per_model = Vec::with_capacity(panel.len());
        let mut all_rollouts = Vec::with_capacity(panel.len() * rollouts_per_model);
        let mut total_passes = 0usize;
        let mut total_valid = 0usize;
        let mut total_llm_errors = 0usize;
        let mut min_rate = f64::INFINITY;
        let mut max_rate = f64::NEG_INFINITY;

        for (mi, model_rollouts) in per_task_rollouts[ti].iter_mut().enumerate() {
            model_rollouts.sort_by_key(|r| r.rollout_idx);
            let llm_errors =
                model_rollouts.iter().filter(|r| r.failure_kind.as_deref() == Some("llm_error")).count();
            let valid: Vec<&SolverRolloutResult> =
                model_rollouts.iter().filter(|r| r.failure_kind.as_deref() != Some("llm_error")).collect();
            let n_valid = valid.len();
            let passes = valid.iter().filter(|r| r.passed).count();
            let pass_rate = if n_valid > 0 { passes as f64 / n_valid as f64 } else { 0.0 };
            let avg_turns = if n_valid > 0 {
                valid.iter().map(|r| r.turns).sum::<usize>() as f64 / n_valid as f64
            } else {
                0.0
            };
            let avg_sql = if n_valid > 0 {
                valid.iter().map(|r| r.sql_queries).sum::<usize>() as f64 / n_valid as f64
            } else {
                0.0
            };
            let failure_kinds: Vec<String> =
                model_rollouts.iter().filter_map(|r| r.failure_kind.clone()).collect();

            total_passes += passes;
            total_valid += n_valid;
            total_llm_errors += llm_errors;
            if n_valid > 0 {
                min_rate = min_rate.min(pass_rate);
                max_rate = max_rate.max(pass_rate);
            }

            per_model.push(ModelDifficultySummary {
                model: panel[mi].identity(),
                passes,
                rollouts: n_valid,
                llm_errors,
                pass_rate,
                avg_turns,
                avg_sql_queries: avg_sql,
                failure_kinds,
            });
            all_rollouts.extend(model_rollouts.iter().cloned());
        }

        let aggregate_pass_rate =
            if total_valid > 0 { total_passes as f64 / total_valid as f64 } else { 0.0 };
        let model_spread =
            if min_rate.is_finite() && max_rate.is_finite() { (max_rate - min_rate).max(0.0) } else { 0.0 };
        let bucket = band.classify(total_passes, total_valid);
        if bucket == DifficultyBucket::Calibrated {
            calibrated_tasks.push(task.clone());
            calibrated_rates.push(aggregate_pass_rate);
        }

        reports.push(TaskDifficultyReport {
            task_id: task.task_id.clone(),
            total_passes,
            total_rollouts: total_valid,
            total_llm_errors,
            aggregate_pass_rate,
            model_spread,
            bucket,
            per_model,
            rollouts: all_rollouts,
        });
    }

    let mean_calibrated_pass_rate = if calibrated_rates.is_empty() {
        None
    } else {
        Some(calibrated_rates.iter().sum::<f64>() / calibrated_rates.len() as f64)
    };

    Ok(PanelCalibrationOutcome {
        panel_models: panel.iter().map(|m| m.identity()).collect(),
        rollouts_per_model,
        band,
        reports,
        calibrated_tasks,
        mean_calibrated_pass_rate,
    })
}
