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
            tool_calls: vec![call("c1", "sql")],
        },
        ToolChatResponse { content: None, tool_calls: vec![call("c2", "submit_sql")] },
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
        TraceEvent::Assistant { turn: 1, content: Some(text), tool_calls: first_calls, .. },
        TraceEvent::ToolResult { turn: 1, name: first_name, status: ToolStatus::Ok, content: table, .. },
        TraceEvent::Assistant { turn: 2, tool_calls: second_calls, .. },
        TraceEvent::ToolResult { turn: 2, name: second_name, status: ToolStatus::Submitted, .. },
    ] = events.as_slice()
    else {
        panic!("unexpected event sequence: {events:#?}");
    };
    assert_eq!(tools, &["sql", "submit_sql"]);
    assert!(user.contains("Count rows by segment."));
    assert_eq!(text, "Checking the table first.");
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
