//! Track 2: analytical solver panel calibration and Solvability Audit.

use std::cell::RefCell;

use serde_json::json;

use simhouse::evalgen::{
    AnalyticalSolverConfig, AnalyticalTaskProposal, AuditConfig, ColumnRoleSpec, DifficultyBucket,
    OutputContract, PanelCalibrationConfig, SqlExecutor, TaskStyle, ToolStatus, TraceEvent,
    audit_analytical_task, calibrate_analytical_panel, run_sql_solver_traced,
};
use simhouse::llm::{ChatMessage, ReasoningEffort, ToolCall, ToolChatModel, ToolChatResponse, ToolDef};
use simhouse::{Error, Result};

use super::{MockSql, ScriptedChat, make_test_world};

struct PanelStubModel {
    name: String,
    /// Task IDs this model solves correctly; all others submit a wrong query.
    solves: Vec<String>,
}

impl ToolChatModel for PanelStubModel {
    fn identity(&self) -> String {
        self.name.clone()
    }

    fn complete_tools(
        &self,
        messages: &[ChatMessage],
        _tools: &[ToolDef],
        _effort: Option<ReasoningEffort>,
    ) -> Result<ToolChatResponse> {
        let user_prompt = messages
            .iter()
            .find_map(|m| match m {
                ChatMessage::User(s) => Some(s.as_str()),
                _ => None,
            })
            .unwrap_or("");
        let should_solve = self.solves.iter().any(|tag| user_prompt.contains(tag));
        let query = if should_solve {
            "SELECT segment, COUNT(*) AS cnt FROM main.t GROUP BY 1"
        } else {
            "SELECT 1 AS wrong_col"
        };
        Ok(ToolChatResponse {
            content: None,
            reasoning: None,
            reasoning_tokens: None,
            tool_calls: vec![ToolCall {
                id: "sub_1".to_owned(),
                name: "submit_sql".to_owned(),
                arguments: json!({"query": query}),
            }],
        })
    }
}

#[test]
fn multi_model_panel_classifies_too_easy_calibrated_and_unsolved() {
    let (world, mounts) = make_test_world("evalgen_panel");
    let anchor = mounts.last().expect("anchor").as_of;
    let contract = OutputContract {
        grain: "one row per segment".to_owned(),
        columns: vec![
            ColumnRoleSpec {
                role: "segment".to_owned(),
                dtype: "string".to_owned(),
                description: String::new(),
            },
            ColumnRoleSpec { role: "cnt".to_owned(), dtype: "int".to_owned(), description: String::new() },
        ],
        ordered: false,
        order_by_roles: Vec::new(),
        rtol: 1e-3,
        atol: 1e-6,
        allow_percent_scale: false,
    };

    let make_task = |id: &str, tag: &str| AnalyticalTaskProposal {
        task_id: id.to_owned(),
        task_style: TaskStyle::KpiRollup,
        snapshot_ids: vec!["snap_01".to_owned(), "snap_02".to_owned(), "snap_03".to_owned()],
        anchor,
        question: format!("Analytical task [{tag}]: count rows by segment."),
        canonical_question: None,
        output_contract: contract.clone(),
        gold_sql: "SELECT segment, COUNT(*) AS cnt FROM main.t GROUP BY 1".to_owned(),
        gold_row_count: 2,
        gold_columns: vec!["segment".to_owned(), "cnt".to_owned()],
        elicited_beat_ids: vec!["beat_1".to_owned()],
        intervention_types: vec!["migrate_table".to_owned()],
        trap_count: 2,
    };

    let tasks = vec![
        make_task("an_easy", "TAG_EASY"),
        make_task("an_mid", "TAG_MID"),
        make_task("an_hard", "TAG_ZERO"),
    ];

    // 3-model panel x 2 rollouts = 6 rollouts per task:
    // - an_easy: 3/3 models solve -> 6/6 (100%) -> TooEasy
    // - an_mid:  2/3 models solve -> 4/6 (66.7%, spread 100%) -> Calibrated
    // - an_hard: 0/3 models solve -> 0/6 (0%) -> Unsolved
    let m1 = PanelStubModel {
        name: "frontier|model_a".to_owned(),
        solves: vec!["TAG_EASY".to_owned(), "TAG_MID".to_owned()],
    };
    let m2 = PanelStubModel {
        name: "frontier|model_b".to_owned(),
        solves: vec!["TAG_EASY".to_owned(), "TAG_MID".to_owned()],
    };
    let m3 = PanelStubModel { name: "frontier|model_c".to_owned(), solves: vec!["TAG_EASY".to_owned()] };
    let panel: Vec<&dyn ToolChatModel> = vec![&m1, &m2, &m3];

    let outcome = calibrate_analytical_panel(
        &world,
        &mounts,
        &MockSql,
        &tasks,
        &panel,
        &PanelCalibrationConfig::default(),
    )
    .expect("panel calibration");

    assert_eq!(outcome.reports.len(), 3);
    assert_eq!(outcome.reports[0].bucket, DifficultyBucket::TooEasy);
    assert_eq!(outcome.reports[0].total_passes, 9);
    assert_eq!(outcome.reports[1].bucket, DifficultyBucket::Calibrated);
    assert_eq!(outcome.reports[1].total_passes, 6);
    assert!((outcome.reports[1].model_spread - 1.0).abs() < 1e-9);
    assert_eq!(outcome.reports[2].bucket, DifficultyBucket::Unsolved);
    assert_eq!(outcome.reports[2].total_passes, 0);

    assert_eq!(outcome.calibrated_tasks.len(), 1);
    assert_eq!(outcome.calibrated_tasks[0].task_id, "an_mid");
}

struct FailingModel;

impl ToolChatModel for FailingModel {
    fn identity(&self) -> String {
        "frontier|dead_404".to_owned()
    }

    fn complete_tools(
        &self,
        _messages: &[ChatMessage],
        _tools: &[ToolDef],
        _effort: Option<ReasoningEffort>,
    ) -> Result<ToolChatResponse> {
        Err(Error::Llm("HTTP 404 Not Found".to_owned()))
    }
}

#[test]
fn panel_calibration_excludes_llm_errors_from_denominator() {
    let (world, mounts) = make_test_world("evalgen_panel_err");
    let anchor = mounts.last().expect("anchor").as_of;
    let task = AnalyticalTaskProposal {
        task_id: "an_001".to_owned(),
        task_style: TaskStyle::KpiRollup,
        snapshot_ids: vec!["snap_01".to_owned(), "snap_02".to_owned(), "snap_03".to_owned()],
        anchor,
        question: "TAG_SOLVE: count rows by segment.".to_owned(),
        canonical_question: None,
        output_contract: OutputContract {
            grain: "one row per segment".to_owned(),
            columns: vec![
                ColumnRoleSpec {
                    role: "segment".to_owned(),
                    dtype: "string".to_owned(),
                    description: String::new(),
                },
                ColumnRoleSpec {
                    role: "cnt".to_owned(),
                    dtype: "int".to_owned(),
                    description: String::new(),
                },
            ],
            ordered: false,
            order_by_roles: Vec::new(),
            rtol: 1e-3,
            atol: 1e-6,
            allow_percent_scale: false,
        },
        gold_sql: "SELECT segment, COUNT(*) AS cnt FROM main.t GROUP BY 1".to_owned(),
        gold_row_count: 2,
        gold_columns: vec!["segment".to_owned(), "cnt".to_owned()],
        elicited_beat_ids: Vec::new(),
        intervention_types: Vec::new(),
        trap_count: 1,
    };

    let live = PanelStubModel { name: "frontier|live".to_owned(), solves: vec!["TAG_SOLVE".to_owned()] };
    let dead = FailingModel;
    let panel: Vec<&dyn ToolChatModel> = vec![&live, &dead];

    let outcome = calibrate_analytical_panel(
        &world,
        &mounts,
        &MockSql,
        &[task],
        &panel,
        &PanelCalibrationConfig::default(),
    )
    .expect("calibrate");

    // 3 valid rollouts (all pass) + 3 llm_error rollouts excluded -> 3/3 = 100% TooEasy!
    assert_eq!(outcome.reports[0].total_passes, 3);
    assert_eq!(outcome.reports[0].total_rollouts, 3);
    assert_eq!(outcome.reports[0].total_llm_errors, 3);
    assert!((outcome.reports[0].aggregate_pass_rate - 1.0).abs() < 1e-9);
    assert_eq!(outcome.reports[0].bucket, DifficultyBucket::TooEasy);
}

#[test]
fn solvability_audit_passes_reproducible_and_rejects_ambiguous_tasks() {
    let (world, mounts) = make_test_world("evalgen_audit");
    let anchor = mounts.last().expect("anchor").as_of;
    let make_task = |task_id: &str, question: &str| AnalyticalTaskProposal {
        task_id: task_id.to_owned(),
        task_style: simhouse::evalgen::TaskStyle::KpiRollup,
        snapshot_ids: vec!["snap_01".to_owned(), "snap_02".to_owned(), "snap_03".to_owned()],
        anchor,
        question: question.to_owned(),
        canonical_question: None,
        output_contract: OutputContract {
            grain: "one row per segment".to_owned(),
            columns: vec![
                ColumnRoleSpec {
                    role: "segment".to_owned(),
                    dtype: "string".to_owned(),
                    description: String::new(),
                },
                ColumnRoleSpec {
                    role: "cnt".to_owned(),
                    dtype: "int".to_owned(),
                    description: String::new(),
                },
            ],
            ordered: false,
            order_by_roles: Vec::new(),
            rtol: 1e-3,
            atol: 1e-6,
            allow_percent_scale: false,
        },
        gold_sql: "SELECT segment, COUNT(*) AS cnt FROM main.t GROUP BY 1".to_owned(),
        gold_row_count: 2,
        gold_columns: vec!["segment".to_owned(), "cnt".to_owned()],
        elicited_beat_ids: Vec::new(),
        intervention_types: Vec::new(),
        trap_count: 1,
    };

    let verifier = PanelStubModel { name: "stub|verifier".to_owned(), solves: vec!["TAG_CLEAR".to_owned()] };

    let clear = make_task("an_clear", "TAG_CLEAR: Count rows by segment.");
    let clear_report =
        audit_analytical_task(&world, &mounts, &MockSql, &clear, &verifier, &AuditConfig::default())
            .expect("audit clear");
    assert!(clear_report.passed);
    assert_eq!(clear_report.verifier_passes, 2);

    let ambig = make_task("an_ambig", "Count rows by segment (ambiguous labels).");
    let ambig_report =
        audit_analytical_task(&world, &mounts, &MockSql, &ambig, &verifier, &AuditConfig::default())
            .expect("audit ambig");
    assert!(!ambig_report.passed);
    assert_eq!(ambig_report.verifier_passes, 0);
    assert_eq!(ambig_report.final_task.question, ambig.question);
}

fn segment_count_task(anchor: simhouse::time::Ts) -> AnalyticalTaskProposal {
    let column = |role: &str, dtype: &str| ColumnRoleSpec {
        role: role.to_owned(),
        dtype: dtype.to_owned(),
        description: String::new(),
    };
    AnalyticalTaskProposal {
        task_id: "an_trace".to_owned(),
        task_style: TaskStyle::KpiRollup,
        snapshot_ids: vec!["snap_01".to_owned()],
        anchor,
        question: "Count rows by segment.".to_owned(),
        canonical_question: None,
        output_contract: OutputContract {
            grain: "one row per segment".to_owned(),
            columns: vec![column("segment", "string"), column("cnt", "int")],
            ordered: false,
            order_by_roles: Vec::new(),
            rtol: 1e-3,
            atol: 1e-6,
            allow_percent_scale: false,
        },
        gold_sql: "SELECT segment, COUNT(*) AS cnt FROM main.t GROUP BY 1".to_owned(),
        gold_row_count: 2,
        gold_columns: vec!["segment".to_owned(), "cnt".to_owned()],
        elicited_beat_ids: Vec::new(),
        intervention_types: Vec::new(),
        trap_count: 1,
    }
}

#[test]
fn traced_solver_reports_prompt_turns_and_tool_results_in_order() {
    let (world, mounts) = make_test_world("evalgen_trace");
    let anchor = mounts.last().expect("anchor").as_of;
    let task = segment_count_task(anchor);
    let gold_df = MockSql.execute(&mounts, &task.gold_sql, 100).expect("gold");
    let query = "SELECT segment, COUNT(*) AS cnt FROM main.t GROUP BY 1";
    let call = |id: &str, name: &str| ToolCall {
        id: id.to_owned(),
        name: name.to_owned(),
        arguments: json!({"query": query}),
    };
    let chat = ScriptedChat::new(vec![
        ToolChatResponse {
            content: Some("Checking the table first.".to_owned()),
            reasoning: Some("Inspect main.t before submitting.".to_owned()),
            reasoning_tokens: Some(42),
            tool_calls: vec![call("c1", "sql")],
        },
        ToolChatResponse {
            content: None,
            reasoning: None,
            reasoning_tokens: None,
            tool_calls: vec![call("c2", "submit_sql")],
        },
    ]);

    let events = RefCell::new(Vec::<TraceEvent>::new());
    let sink = |event: &TraceEvent| events.borrow_mut().push(event.clone());
    let rollout = run_sql_solver_traced(
        &chat,
        &json!({}),
        &mounts,
        &MockSql,
        &task,
        &gold_df,
        &AnalyticalSolverConfig::default(),
        0,
        None,
        Some(&sink),
    );
    let _ = &world;

    assert!(rollout.passed, "{rollout:?}");
    assert_eq!((rollout.turns, rollout.sql_queries), (2, 1));

    let events = events.into_inner();
    let [
        TraceEvent::Prompt { tools, user, .. },
        TraceEvent::Assistant {
            turn: 1,
            content: Some(text),
            reasoning: Some(cot),
            reasoning_tokens: Some(42),
            tool_calls: first_calls,
            ..
        },
        TraceEvent::ToolResult { turn: 1, name: first_name, status: ToolStatus::Ok, content: table, .. },
        TraceEvent::Assistant { turn: 2, reasoning: None, tool_calls: second_calls, .. },
        TraceEvent::ToolResult { turn: 2, name: second_name, status: ToolStatus::Submitted, .. },
    ] = events.as_slice()
    else {
        panic!("unexpected event sequence: {events:#?}");
    };
    assert_eq!(tools, &["sql", "submit_sql"]);
    assert!(user.contains("Count rows by segment."));
    assert_eq!(text, "Checking the table first.");
    assert_eq!(cot, "Inspect main.t before submitting.");
    assert_eq!((first_calls.len(), second_calls.len()), (1, 1));
    assert_eq!((first_name.as_str(), second_name.as_str()), ("sql", "submit_sql"));
    assert!(table.contains("enterprise"), "{table}");
}

#[test]
fn traced_solver_reports_llm_failure_as_final_event() {
    let (_world, mounts) = make_test_world("evalgen_trace_err");
    let anchor = mounts.last().expect("anchor").as_of;
    let task = segment_count_task(anchor);
    let gold_df = MockSql.execute(&mounts, &task.gold_sql, 100).expect("gold");

    let events = RefCell::new(Vec::<TraceEvent>::new());
    let sink = |event: &TraceEvent| events.borrow_mut().push(event.clone());
    let rollout = run_sql_solver_traced(
        &FailingModel,
        &json!({}),
        &mounts,
        &MockSql,
        &task,
        &gold_df,
        &AnalyticalSolverConfig::default(),
        0,
        None,
        Some(&sink),
    );

    assert!(!rollout.passed);
    assert_eq!(rollout.failure_kind.as_deref(), Some("llm_error"));
    let events = events.into_inner();
    assert!(matches!(events.first(), Some(TraceEvent::Prompt { .. })));
    assert!(matches!(events.last(), Some(TraceEvent::LlmError { turn: 1, .. })), "{events:#?}");
}

#[test]
fn ir_compiler_emits_world_ops_and_composed_multitrap_tasks() {
    use simhouse::evalgen::{
        DuckDbExecutor, IrTaskGenConfig, compile_ir_analytical_tasks, materialize_snapshot_sequence,
    };
    use simhouse::generate::{GenerateOptions, generate};
    use simhouse::narrative::{
        BeatKind, Envelope, IngestOp, Intervention, JoinOp, NarrativeBeat, NarrativeTimeline, Selector,
        WarehouseOp, WorldOp,
    };
    use simhouse::store::schema::ColumnType;
    use simhouse::store::world::write_world;
    use std::collections::{BTreeMap, BTreeSet};

    let base_dir = std::env::temp_dir().join(format!("simhouse_ir_world_ops_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base_dir);
    std::fs::create_dir_all(&base_dir).expect("mkdir");

    let probe_opts = GenerateOptions { days: 180.0, n_tables: Some(8), ..GenerateOptions::default() };
    let (seed, probe) = (1u64..30)
        .find_map(|s| {
            let p = generate(s, &probe_opts).ok()?;
            let refs: BTreeSet<&str> = p
                .schema
                .tables
                .iter()
                .flat_map(|t| t.foreign_keys.iter().map(|f| f.references.as_str()))
                .collect();
            let has_leaf = p.schema.tables.iter().any(|t| {
                !refs.contains(t.name.as_str())
                    && !t.foreign_keys.is_empty()
                    && !t.name.starts_with("entity_")
                    && t.columns.iter().any(|c| {
                        c.dtype == ColumnType::Float
                            && !t.is_structural_or_key(&c.name)
                            && !c.name.starts_with("noise_")
                    })
            });
            has_leaf.then_some((s, p))
        })
        .expect("seed with leaf float event table");
    let schema = &probe.schema;

    let referenced: BTreeSet<&str> = schema
        .tables
        .iter()
        .flat_map(|t| t.foreign_keys.iter().map(|f| f.references.as_str()))
        .collect();
    let event_tbl = schema
        .tables
        .iter()
        .find(|t| {
            !referenced.contains(t.name.as_str())
                && !t.foreign_keys.is_empty()
                && !t.name.starts_with("entity_")
                && t.columns.iter().any(|c| {
                    c.dtype == ColumnType::Float
                        && !t.is_structural_or_key(&c.name)
                        && !c.name.starts_with("noise_")
                })
        })
        .expect("leaf event table");
    let num_col = event_tbl
        .columns
        .iter()
        .find(|c| {
            c.dtype == ColumnType::Float
                && !event_tbl.is_structural_or_key(&c.name)
                && !c.name.starts_with("noise_")
        })
        .expect("float feature col")
        .name
        .clone();
    let sentinel_col = event_tbl
        .columns
        .iter()
        .find(|c| {
            !event_tbl.is_structural_or_key(&c.name)
                && (c.name.starts_with("amt_") || c.name.starts_with("cnt_"))
        })
        .map(|c| c.name.clone());
    let fk = event_tbl
        .foreign_keys
        .iter()
        .find(|f| {
            schema
                .tables
                .iter()
                .find(|p| p.name == f.references)
                .is_some_and(|p| p.columns.iter().any(|c| c.name == "status"))
        })
        .unwrap_or(&event_tbl.foreign_keys[0])
        .clone();
    let parent_has_status = schema
        .tables
        .iter()
        .find(|p| p.name == fk.references)
        .is_some_and(|p| p.columns.iter().any(|c| c.name == "status"));
    let parent_name = fk.references.clone();
    let cascade_target = schema
        .tables
        .iter()
        .find(|t| {
            t.name != event_tbl.name
                && !t.name.starts_with("entity_")
                && (t.foreign_keys.iter().any(|f| f.references == event_tbl.name)
                    || t.foreign_keys.iter().any(|f| f.references == parent_name))
        })
        .map_or_else(|| event_tbl.name.clone(), |t| t.name.clone());

    let beat = |id: &str, day: f64, title: &str, interventions: Vec<Intervention>| NarrativeBeat {
        id: id.to_owned(),
        arc_id: String::new(),
        day,
        title: title.to_owned(),
        description: title.to_owned(),
        kind: BeatKind::Incident,
        interventions,
    };

    let mut beats = vec![
        // Composed warehouse traps on `event_tbl`: DuplicateRow + ScaleValue (x100) + SentinelNull.
        beat(
            "b_dup",
            30.0,
            "Duplicate ingestion",
            vec![Intervention::Warehouse(WarehouseOp::IngestIncident {
                table: event_tbl.name.clone(),
                duration_days: Some(25.0),
                op: IngestOp::DuplicateRow { rate: 0.35 },
            })],
        ),
        beat(
            "b_scale",
            45.0,
            "Cents scaling bug",
            vec![Intervention::Warehouse(WarehouseOp::IngestIncident {
                table: event_tbl.name.clone(),
                duration_days: Some(20.0),
                op: IngestOp::ScaleValue { column: num_col.clone(), multiplier: 100.0 },
            })],
        ),
        // WorldOps: ShiftWorldFactor, ScaleRate, CausalTrigger, SpawnCohort + CohortActivity, ShiftNode.
        beat(
            "b_macro",
            75.0,
            "Macro demand boom",
            vec![Intervention::World(WorldOp::ShiftWorldFactor {
                factor: "macro_demand".to_owned(),
                delta_z: 1.2,
                envelope: Envelope::Step,
            })],
        ),
        beat(
            "b_rate",
            90.0,
            "Volume surge",
            vec![Intervention::World(WorldOp::ScaleRate {
                table: event_tbl.name.clone(),
                multiplier: 2.5,
                envelope: Envelope::Step,
            })],
        ),
        beat(
            "b_cascade",
            20.0,
            "Cross-table cascade",
            vec![Intervention::World(WorldOp::CausalTrigger {
                source_table: event_tbl.name.clone(),
                when: Selector::Global,
                target_table: cascade_target.clone(),
                prob: 0.65,
                delay_days: 2.0,
                node_offsets: BTreeMap::new(),
                envelope: Envelope::Step,
            })],
        ),
        beat(
            "b_cohort",
            110.0,
            "Burst cohort",
            vec![
                Intervention::World(WorldOp::SpawnCohort {
                    table: parent_name.clone(),
                    cohort_id: "burst_ring".to_owned(),
                    count: 2,
                    spread_days: 0.5,
                    pin_block: None,
                    node_offsets: BTreeMap::new(),
                    category_overrides: BTreeMap::new(),
                }),
                Intervention::World(WorldOp::CohortActivity {
                    table: event_tbl.name.clone(),
                    source_cohort: "burst_ring".to_owned(),
                    target_cohort: None,
                    extra_rows_per_day: 6.0,
                    duration_days: 15.0,
                    node_offsets: BTreeMap::new(),
                }),
            ],
        ),
        beat(
            "b_shift_node",
            100.0,
            "Feature regime shift",
            vec![Intervention::World(WorldOp::ShiftNode {
                table: event_tbl.name.clone(),
                node: num_col.clone(),
                selector: Selector::Global,
                delta_z: 1.5,
                envelope: Envelope::Step,
            })],
        ),
    ];
    if let Some(scol) = sentinel_col {
        beats.push(beat(
            "b_sentinel",
            55.0,
            "Sentinel null glitch",
            vec![Intervention::Warehouse(WarehouseOp::IngestIncident {
                table: event_tbl.name.clone(),
                duration_days: Some(30.0),
                op: IngestOp::SentinelNull {
                    column: scol,
                    sentinel_value: -999.0,
                    prob: 0.25,
                },
            })],
        ));
    }
    if parent_has_status {
        beats.push(beat(
            "b_inactive_parent",
            60.0,
            "Inactive parent ghost rows",
            vec![Intervention::Warehouse(WarehouseOp::JoinIncident {
                child_table: event_tbl.name.clone(),
                fk_column: fk.column.clone(),
                duration_days: Some(25.0),
                op: JoinOp::InactiveParentActivity { rate: 0.4 },
            })],
        ));
    }
    let timeline = NarrativeTimeline { arcs: Vec::new(), beats };

    let world_dir = base_dir.join("world");
    let opts = GenerateOptions {
        days: 180.0,
        n_tables: Some(8),
        narrative_timeline: Some(timeline),
        ..GenerateOptions::default()
    };
    let sim = generate(seed, &opts).expect("generate world with narrative");
    let loaded = write_world(&sim, &world_dir, true).expect("write world");
    let mounts = materialize_snapshot_sequence(&loaded, &[loaded.end()], &world_dir, true)
        .expect("materialize snapshot");

    let sql = DuckDbExecutor::default();
    let outcome = compile_ir_analytical_tasks(
        &loaded,
        &mounts,
        &sql,
        &IrTaskGenConfig { max_tasks: 40, ..IrTaskGenConfig::default() },
    )
    .expect("compile IR tasks");

    let _ = std::fs::remove_dir_all(&base_dir);

    assert!(!outcome.tasks.is_empty(), "expected tasks, skipped: {:?}", outcome.skipped_reasons);

    let all_iv_types: BTreeSet<&str> = outcome
        .tasks
        .iter()
        .flat_map(|t| t.intervention_types.iter().map(String::as_str))
        .collect();

    // Verify composed multi-trap realism (trap_count >= 2 on tasks).
    assert!(
        outcome.tasks.iter().any(|t| t.trap_count >= 2),
        "expected composed multi-trap task with trap_count >= 2, got: {:#?}",
        outcome.tasks
    );

    // Verify WorldOps are actually compiled and verified in DuckDB!
    let world_ops_seen: Vec<&str> = [
        "shift_world_factor",
        "scale_rate",
        "causal_trigger",
        "cohort_activity",
        "shift_node",
    ]
    .into_iter()
    .filter(|k| all_iv_types.contains(k))
    .collect();
    assert!(
        world_ops_seen.len() >= 3,
        "expected >= 3 distinct WorldOp analytical tasks, got {world_ops_seen:?}; all={all_iv_types:?}; skipped={:?}",
        outcome.skipped_reasons
    );
}
