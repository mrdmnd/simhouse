//! Evaluation commands: `evalgen`, `run`.

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use clap::Args;

use serde_json::{Value as Json, json};

use simhouse::evalgen::{
    AnalyticalProposalOutcome, AnalyticalSolverConfig, AnalyticalTaskProposal, AuditBatchOutcome,
    AuditConfig, DifficultyBand, DuckDbExecutor, ForecastProposer, ForecastProposerConfig, HumanizeConfig,
    IrTaskGenConfig, PanelCalibrationConfig, SnapshotMount, SqlExecutor, TraceEvent, audit_analytical_batch,
    calibrate_analytical_panel, compile_ir_analytical_tasks, default_evalgen_cache_dir, discover_snapshots,
    humanize_analytical_batch, materialize_snapshot_sequence, openrouter_evalgen_chat,
    openrouter_panel_chats, run_sql_solver_traced, schema_brief_json,
};
use simhouse::io::write_atomic_json;
use simhouse::llm::{ReasoningEffort, ToolChatModel, has_api_key};
use simhouse::store::world::World;
use simhouse::time::Ts;
use simhouse::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum TrackKind {
    Forecast,
    /// Deterministic Narrative-IR silent-trap analytical tasks (followed by audit & calibration).
    Analytical,
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, clap::ValueEnum)]
enum EvalStage {
    /// Stop after proposing tasks (0 LLM calls for analytical).
    Propose,
    /// Stop after Solvability Audit (analytical only).
    Audit,
    /// Run full pipeline through multi-model panel calibration (default).
    Calibrate,
}

fn open_world_with_snapshots(path: &Path) -> Result<(World, Vec<SnapshotMount>)> {
    let world = World::open(path)?;
    let mounts = discover_snapshots(path)?;
    if mounts.is_empty() {
        return Err(Error::EvalGen(format!(
            "no snapshots found under {}; run `simhouse evalgen` first",
            path.join("snapshots").display()
        )));
    }
    Ok((world, mounts))
}

#[derive(Args)]
pub(super) struct EvalgenArgs {
    /// Path to a generated world directory.
    world: PathBuf,
    /// Which evaluation track(s) to generate.
    #[arg(long, value_enum, default_value_t = TrackKind::Both)]
    kind: TrackKind,
    /// Last analytical pipeline stage to execute (`propose`, `audit`, or `calibrate`).
    #[arg(long, value_enum, default_value_t = EvalStage::Calibrate)]
    until: EvalStage,
    /// Target number of tasks per track.
    #[arg(long, default_value_t = 5)]
    count: usize,
    /// Number of snapshots to materialize if none exist under `<world>/snapshots` (default: 1 anchor snapshot).
    #[arg(long, default_value_t = 1)]
    snapshots: usize,
    /// Fraction of the world's timeline at which to place the anchor snapshot (`0.0..=1.0`).
    #[arg(long, default_value_t = 0.75)]
    anchor_frac: f64,
    /// Default forecast horizon in days (Track 1).
    #[arg(long, default_value_t = 30.0)]
    horizon_days: f64,
    /// `OpenRouter` model slug for forecast proposer & Solvability Audit verifier
    /// (default: `$SIMHOUSE_EVALGEN_MODEL`, `$SIMHOUSE_LLM_MODEL`, or `openai/gpt-6.2-sol`).
    #[arg(long)]
    llm_model: Option<String>,
    /// Comma-separated `OpenRouter` frontier model slugs for panel calibration
    /// (default: `$SIMHOUSE_PANEL_MODELS` or
    /// `openai/gpt-6.2-sol,anthropic/claude-sonnet-5.5,google/gemini-4-hydrogen,x-ai/grok-4.7`).
    #[arg(long)]
    panel_models: Option<String>,
    /// Independent hinted verifier trials per task in Solvability Audit.
    #[arg(long, default_value_t = 2)]
    trials: usize,
    /// Independent blind solver rollouts per model per task in panel calibration.
    #[arg(long, default_value_t = 3)]
    rollouts: usize,
    /// Maximum tool-calling turns per solver/verifier rollout.
    #[arg(long, default_value_t = 12)]
    max_turns: usize,
    /// Reasoning effort sent to `OpenRouter` (default: `medium`).
    #[arg(long, value_enum, default_value_t = ReasoningEffort::Medium)]
    reasoning: ReasoningEffort,
    /// Minimum aggregate panel pass rate for the calibrated band (default: 0.01 for `(0%, 100%)`).
    #[arg(long, default_value_t = 0.01)]
    min_pass_rate: f64,
    /// Maximum aggregate panel pass rate for the calibrated band (default: 0.99 for `(0%, 100%)`).
    #[arg(long, default_value_t = 0.99)]
    max_pass_rate: f64,
    /// Output directory (default: `<world>/evals`).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Skip LLM question humanization and keep raw canonical compiler wording (analytical track).
    #[arg(long)]
    no_humanize: bool,
    /// Overwrite existing snapshots and re-run stages even if their output files already exist.
    #[arg(long)]
    overwrite: bool,
}

pub(super) fn cmd_evalgen(args: &EvalgenArgs) -> Result<()> {
    let world = World::open(&args.world)?;
    let mut mounts = discover_snapshots(&args.world)?;
    if mounts.is_empty() || args.overwrite {
        let total_days = world.end().days_since(world.start()).max(1.0);
        let anchor_day = (total_days * args.anchor_frac.clamp(0.1, 1.0)).max(1.0);
        let n_snaps = args.snapshots.max(1);
        let times: Vec<Ts> = (1..=n_snaps)
            .map(|i| world.start().plus_days(anchor_day * (i as f64) / (n_snaps as f64)))
            .collect();
        mounts =
            materialize_snapshot_sequence(&world, &times, &args.world.join("snapshots"), args.overwrite)?;
    }

    let out_root = args.out.clone().unwrap_or_else(|| args.world.join("evals"));
    let sql = DuckDbExecutor::default();
    let effort = Some(args.reasoning);

    if matches!(args.kind, TrackKind::Forecast | TrackKind::Both) {
        let path = out_root.join("forecast").join("proposals.json");
        if path.is_file() && !args.overwrite {
            println!("Reusing existing forecast proposals -> {}", path.display());
        } else {
            let chat = openrouter_evalgen_chat(args.llm_model.clone())?;
            let proposer = ForecastProposer::new(
                chat,
                ForecastProposerConfig {
                    target_tasks: args.count,
                    default_horizon_days: args.horizon_days,
                    reasoning_effort: effort,
                    cache_dir: Some(default_evalgen_cache_dir()),
                    ..ForecastProposerConfig::default()
                },
            );
            let outcome = proposer.propose(&world, &mounts, &sql)?;
            write_atomic_json(&path, &outcome)?;
            println!(
                "Proposed {} forecast task(s) with {} in {} turn(s) ({} SQL queries) -> {}",
                outcome.tasks.len(),
                outcome.model,
                outcome.turns,
                outcome.sql_queries_executed,
                path.display()
            );
        }
    }

    if matches!(args.kind, TrackKind::Analytical | TrackKind::Both) {
        run_analytical_pipeline(&world, &mounts, &sql, &out_root.join("analytical"), args)?;
    }

    Ok(())
}

fn run_analytical_pipeline(
    world: &World,
    mounts: &[SnapshotMount],
    sql: &DuckDbExecutor,
    analytical_dir: &Path,
    args: &EvalgenArgs,
) -> Result<()> {
    let effort = Some(args.reasoning);

    // Stage 1: Deterministic IR proposal (0 LLM calls).
    let proposals_path = analytical_dir.join("proposals.json");
    let proposals: AnalyticalProposalOutcome = if proposals_path.is_file() && !args.overwrite {
        let loaded: AnalyticalProposalOutcome = serde_json::from_str(&fs::read_to_string(&proposals_path)?)?;
        println!(
            "Reusing {} proposed analytical task(s) from {}",
            loaded.tasks.len(),
            proposals_path.display()
        );
        loaded
    } else {
        let ir = compile_ir_analytical_tasks(
            world,
            mounts,
            sql,
            &IrTaskGenConfig { max_tasks: args.count, ..IrTaskGenConfig::default() },
        )?;
        let (tasks, model_label) = if !args.no_humanize && !ir.tasks.is_empty() && has_api_key() {
            let chat = openrouter_evalgen_chat(args.llm_model.clone())?;
            let hcfg = HumanizeConfig {
                cache_dir: Some(default_evalgen_cache_dir()),
                ..HumanizeConfig::default()
            };
            let humanized = humanize_analytical_batch(&world.manifest.domain, &ir.tasks, &chat, &hcfg)?;
            let label = format!("deterministic|narrative_ir+humanize({})", chat.identity());
            (humanized, label)
        } else {
            (ir.tasks, "deterministic|narrative_ir".to_owned())
        };
        let outcome = AnalyticalProposalOutcome { model: model_label.clone(), tasks };
        write_atomic_json(&proposals_path, &outcome)?;
        println!(
            "Compiled {} IR analytical task(s) ({model_label}) -> {}",
            outcome.tasks.len(),
            proposals_path.display()
        );
        for reason in &ir.skipped_reasons {
            println!("  [skipped] {reason}");
        }
        outcome
    };

    if args.until < EvalStage::Audit || proposals.tasks.is_empty() {
        return Ok(());
    }

    // Stage 2: Solvability Audit (hinted blind-reproducibility filter).
    let audited_path = analytical_dir.join("audited.json");
    let audited: AuditBatchOutcome = if audited_path.is_file() && !args.overwrite {
        let loaded: AuditBatchOutcome = serde_json::from_str(&fs::read_to_string(&audited_path)?)?;
        println!(
            "Reusing {} audited analytical task(s) from {}",
            loaded.passed_tasks.len(),
            audited_path.display()
        );
        loaded
    } else {
        let chat = openrouter_evalgen_chat(args.llm_model.clone())?;
        let cfg = AuditConfig {
            verifier_trials: args.trials,
            solver: AnalyticalSolverConfig {
                max_turns: args.max_turns,
                reasoning_effort: effort,
                ..AnalyticalSolverConfig::default()
            },
        };
        let outcome = audit_analytical_batch(world, mounts, sql, &proposals.tasks, &chat, &cfg)?;
        write_atomic_json(&audited_path, &outcome)?;
        println!(
            "Audited {} analytical task(s) -> {} passed Solvability Audit ({})",
            outcome.reports.len(),
            outcome.passed_tasks.len(),
            audited_path.display()
        );
        for rep in &outcome.reports {
            println!(
                "  {:<8} {:>2}/{:<2} [{}]",
                rep.task_id,
                rep.verifier_passes,
                rep.verifier_trials,
                if rep.passed { "PASS" } else { "REJECT" }
            );
        }
        outcome
    };

    if args.until < EvalStage::Calibrate || audited.passed_tasks.is_empty() {
        return Ok(());
    }

    // Stage 3: Multi-model frontier panel calibration.
    let calibrated_path = analytical_dir.join("calibrated.json");
    if calibrated_path.is_file() && !args.overwrite {
        println!("Reusing existing calibrated analytical tasks -> {}", calibrated_path.display());
        return Ok(());
    }

    let chats = openrouter_panel_chats(args.panel_models.as_deref())?;
    let panel_refs: Vec<&dyn ToolChatModel> = chats.iter().map(|c| c as &dyn ToolChatModel).collect();
    let solver_cfg = AnalyticalSolverConfig {
        max_turns: args.max_turns,
        reasoning_effort: effort,
        ..AnalyticalSolverConfig::default()
    };
    let band = DifficultyBand { min_pass_rate: args.min_pass_rate, max_pass_rate: args.max_pass_rate };
    let cal_cfg = PanelCalibrationConfig { rollouts_per_model: args.rollouts, solver: solver_cfg, band };

    let outcome =
        calibrate_analytical_panel(world, mounts, sql, &audited.passed_tasks, &panel_refs, &cal_cfg)?;
    write_atomic_json(&calibrated_path, &outcome)?;

    println!(
        "Calibrated {} task(s) across {} model(s) x {} rollout(s) -> {} in [{:.0}%, {:.0}%] band ({})",
        outcome.reports.len(),
        outcome.panel_models.len(),
        outcome.rollouts_per_model,
        outcome.calibrated_tasks.len(),
        band.min_pass_rate * 100.0,
        band.max_pass_rate * 100.0,
        calibrated_path.display()
    );
    for rep in &outcome.reports {
        let err_suffix = if rep.total_llm_errors > 0 {
            format!(" ({} llm_err excluded)", rep.total_llm_errors)
        } else {
            String::new()
        };
        println!(
            "  {:<8} {:>2}/{:<2} ({:>5.1}%) spread={:.0}% [{:?}]{err_suffix}",
            rep.task_id,
            rep.total_passes,
            rep.total_rollouts,
            rep.aggregate_pass_rate * 100.0,
            rep.model_spread * 100.0,
            rep.bucket
        );
    }
    Ok(())
}

#[derive(Args)]
pub(super) struct RunArgs {
    /// Path to a generated world directory.
    world: PathBuf,
    /// Analytical task id to run (resolved from `evals/analytical/{audited,proposals}.json`).
    #[arg(long, conflicts_with = "task_file", required_unless_present = "task_file")]
    task: Option<String>,
    /// Path to a JSON file holding a single analytical task to run instead of `--task`.
    #[arg(long)]
    task_file: Option<PathBuf>,
    /// `OpenRouter` model slug for the solver (default: `$SIMHOUSE_EVALGEN_MODEL`,
    /// `$SIMHOUSE_LLM_MODEL`, or `openai/gpt-6.2-sol`).
    #[arg(long)]
    llm_model: Option<String>,
    /// Maximum tool-calling turns for the rollout.
    #[arg(long, default_value_t = 12)]
    max_turns: usize,
    /// Reasoning effort sent to `OpenRouter` (default: `medium`).
    #[arg(long, value_enum, default_value_t = ReasoningEffort::Medium)]
    reasoning: ReasoningEffort,
}

/// Resolve the analytical task to run: an explicit file, else the audited (refined) version of
/// `task_id`, else its proposal.
fn load_analytical_task(world: &Path, task_id: &str) -> Result<AnalyticalTaskProposal> {
    let dir = world.join("evals").join("analytical");
    let audited_path = dir.join("audited.json");
    if audited_path.is_file() {
        let audited: AuditBatchOutcome = serde_json::from_str(&fs::read_to_string(&audited_path)?)?;
        if let Some(report) = audited.reports.into_iter().find(|r| r.task_id == task_id) {
            return Ok(report.final_task);
        }
    }
    let proposals_path = dir.join("proposals.json");
    if proposals_path.is_file() {
        let proposals: AnalyticalProposalOutcome =
            serde_json::from_str(&fs::read_to_string(&proposals_path)?)?;
        if let Some(task) = proposals.tasks.into_iter().find(|t| t.task_id == task_id) {
            return Ok(task);
        }
    }
    Err(Error::EvalGen(format!("analytical task '{task_id}' not found under {}", dir.display())))
}

/// Emit one JSON object per line on stdout, flushed immediately so a parent process can stream it.
fn emit_json_line(value: &Json) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{value}");
    let _ = out.flush();
}

/// Run one blind solver rollout of a single analytical task and stream a JSONL transcript:
/// a `start` event, the harness [`TraceEvent`]s (`prompt`, `assistant`, `tool_result`, ...), then
/// a final `result` event carrying the grade plus gold and submitted `DataFrame` previews.
pub(super) fn cmd_run(args: &RunArgs) -> Result<()> {
    let (world, mounts) = open_world_with_snapshots(&args.world)?;
    let task: AnalyticalTaskProposal = match (&args.task_file, &args.task) {
        (Some(path), _) => serde_json::from_str(&fs::read_to_string(path)?)?,
        (None, Some(id)) => load_analytical_task(&args.world, id)?,
        (None, None) => return Err(Error::EvalGen("pass --task <id> or --task-file <path>".to_owned())),
    };

    let chat = openrouter_evalgen_chat(args.llm_model.clone())?;
    let sql = DuckDbExecutor::default();
    let config = AnalyticalSolverConfig {
        max_turns: args.max_turns,
        reasoning_effort: Some(args.reasoning),
        ..AnalyticalSolverConfig::default()
    };
    let gold_df = sql
        .execute(&mounts, &task.gold_sql, config.max_submit_rows)
        .map_err(|e| Error::EvalGen(format!("gold_sql for '{}' failed: {e}", task.task_id)))?;
    let brief = schema_brief_json(&world, &mounts);

    let model = chat.identity();
    emit_json_line(&json!({
        "type": "start",
        "task_id": task.task_id,
        "model": model,
        "max_turns": args.max_turns,
        "reasoning": args.reasoning.as_str(),
        "question": task.question,
    }));

    let started = std::time::Instant::now();
    let sink = |event: &TraceEvent| {
        if let Ok(value) = serde_json::to_value(event) {
            emit_json_line(&value);
        }
    };
    let rollout =
        run_sql_solver_traced(&chat, &brief, &mounts, &sql, &task, &gold_df, &config, 0, None, Some(&sink));
    let submitted_df = rollout
        .submitted_sql
        .as_deref()
        .and_then(|query| sql.execute(&mounts, query, config.max_submit_rows).ok());

    emit_json_line(&json!({
        "type": "result",
        "task_id": task.task_id,
        "model": rollout.model,
        "passed": rollout.passed,
        "turns": rollout.turns,
        "sql_queries": rollout.sql_queries,
        "failure_kind": rollout.failure_kind,
        "detail": rollout.detail,
        "submitted_sql": rollout.submitted_sql,
        "gold": gold_df,
        "submitted": submitted_df,
        "elapsed_ms": u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
    }));
    Ok(())
}
