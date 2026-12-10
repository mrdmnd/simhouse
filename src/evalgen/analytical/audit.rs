//! Track 2 Solvability Audit: hinted blind-reproducibility filter.
//!
//! Separates "hard to discover" from "ambiguous or broken to specify":
//! 1. Runs a **Hinted Verifier** (`run_sql_solver` with high-level factual notes about the
//!    elicited beat(s), never `gold_sql`) for `verifier_trials` independent rollouts.
//! 2. If all trials match `gold_df`, the task passes Solvability Audit as-is.
//! 3. Otherwise, the task is **rejected** without rewriting the question (never spoiling the
//!    hidden discovery by paraphrasing `gold_sql`).

use std::fmt::Write as _;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};

use crate::error::{Error, Result};
use crate::llm::ToolChatModel;
use crate::store::world::World;

use super::AnalyticalTaskProposal;
use super::solve::{AnalyticalSolverConfig, SolverRolloutResult, run_sql_solver};
use crate::evalgen::harness::{SnapshotMount, SqlExecutor, beat_dossier_json, schema_brief_json};

/// Configuration for Solvability Audit hinted blind-reproducibility verification.
#[derive(Clone, Debug)]
pub struct AuditConfig {
    pub verifier_trials: usize,
    pub solver: AnalyticalSolverConfig,
}

impl Default for AuditConfig {
    fn default() -> Self {
        AuditConfig { verifier_trials: 2, solver: AnalyticalSolverConfig::default() }
    }
}

/// Solvability Audit report for one analytical task.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TaskAuditReport {
    pub task_id: String,
    pub passed: bool,
    pub verifier_passes: usize,
    pub verifier_trials: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    pub final_task: AnalyticalTaskProposal,
}

/// Solvability Audit outcome across a batch of analytical tasks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuditBatchOutcome {
    pub verifier_model: String,
    pub reports: Vec<TaskAuditReport>,
    pub passed_tasks: Vec<AnalyticalTaskProposal>,
}

fn build_beat_hint(world: &World, task: &AnalyticalTaskProposal) -> String {
    let Some(dossier) = beat_dossier_json(world, task.anchor) else {
        return "No planted narrative beats; focus on careful schema, join, and cross-snapshot checks."
            .to_owned();
    };
    let Some(beats) = dossier.get("beats").and_then(Json::as_array) else {
        return "No planted narrative beats.".to_owned();
    };

    let mut out = String::new();
    let matched: Vec<&Json> = beats
        .iter()
        .filter(|b| {
            task.elicited_beat_ids.is_empty()
                || b.get("id")
                    .and_then(Json::as_str)
                    .is_some_and(|id| task.elicited_beat_ids.iter().any(|e| e == id))
        })
        .collect();

    for beat in matched {
        let day = beat.get("day").and_then(Json::as_f64).unwrap_or(0.0);
        let occurred = beat.get("occurred_at").and_then(Json::as_str).unwrap_or("?");
        let title = beat.get("title").and_then(Json::as_str).unwrap_or("?");
        let desc = beat.get("description").and_then(Json::as_str).unwrap_or("");
        let _ = writeln!(out, "- Day {day:.1} ({occurred}) {title}: {desc}");
        if let Some(ivs) = beat.get("interventions").and_then(Json::as_array) {
            for iv in ivs {
                let kind = iv.get("type").and_then(Json::as_str).unwrap_or("?");
                let tbl =
                    iv.get("table").or_else(|| iv.get("from_table")).and_then(Json::as_str).unwrap_or("?");
                let _ = writeln!(out, "  * intervention={kind} table={tbl}");
            }
        }
    }

    if out.is_empty() {
        "Carefully inspect the current warehouse (`main`) for schema migrations/overlaps, \
         unit-scaling or null-spike incidents, SCD2 history, or localized activity bursts."
            .to_owned()
    } else {
        out
    }
}

/// Audit one analytical task with Solvability Audit (hinted blind-reproducibility pass/reject).
pub fn audit_analytical_task(
    world: &World,
    snapshots: &[SnapshotMount],
    sql: &dyn SqlExecutor,
    task: &AnalyticalTaskProposal,
    verifier: &dyn ToolChatModel,
    config: &AuditConfig,
) -> Result<TaskAuditReport> {
    let brief = schema_brief_json(world, snapshots);
    let gold_df = sql
        .execute(snapshots, &task.gold_sql, config.solver.max_submit_rows)
        .map_err(|e| Error::EvalGen(format!("gold_sql for '{}' failed in audit: {e}", task.task_id)))?;
    let hint = build_beat_hint(world, task);
    let trials = config.verifier_trials.max(1);

    let results: Vec<SolverRolloutResult> = (0..trials)
        .into_par_iter()
        .map(|trial_idx| {
            run_sql_solver(
                verifier,
                &brief,
                snapshots,
                sql,
                task,
                &gold_df,
                &config.solver,
                trial_idx,
                Some(&hint),
            )
        })
        .collect();
    let passes = results.iter().filter(|r| r.passed).count();
    let passed = passes == trials;
    let notes = if passed {
        vec![format!("passed {passes}/{trials} hinted blind-repro trials")]
    } else {
        let first_fail = results.iter().find(|r| !r.passed);
        let fail_kind = first_fail.and_then(|r| r.failure_kind.as_deref()).unwrap_or("unknown");
        let fail_detail = first_fail.and_then(|r| r.detail.as_deref()).unwrap_or("no detail");
        vec![format!("rejected {passes}/{trials} passed (first failure: {fail_kind} — {fail_detail})")]
    };

    Ok(TaskAuditReport {
        task_id: task.task_id.clone(),
        passed,
        verifier_passes: passes,
        verifier_trials: trials,
        notes,
        final_task: task.clone(),
    })
}

/// Run Solvability Audit across a slice of proposed analytical tasks in parallel.
pub fn audit_analytical_batch(
    world: &World,
    snapshots: &[SnapshotMount],
    sql: &dyn SqlExecutor,
    tasks: &[AnalyticalTaskProposal],
    verifier: &dyn ToolChatModel,
    config: &AuditConfig,
) -> Result<AuditBatchOutcome> {
    let reports: Vec<TaskAuditReport> = tasks
        .par_iter()
        .map(|task| audit_analytical_task(world, snapshots, sql, task, verifier, config))
        .collect::<Result<Vec<_>>>()?;
    let passed_tasks: Vec<AnalyticalTaskProposal> =
        reports.iter().filter(|r| r.passed).map(|r| r.final_task.clone()).collect();
    Ok(AuditBatchOutcome { verifier_model: verifier.identity(), reports, passed_tasks })
}

/// Helper to build a JSON-friendly summary of a batch audit.
#[must_use]
pub fn audit_summary_json(outcome: &AuditBatchOutcome) -> Json {
    json!({
        "verifier_model": outcome.verifier_model,
        "total": outcome.reports.len(),
        "passed": outcome.passed_tasks.len(),
    })
}
