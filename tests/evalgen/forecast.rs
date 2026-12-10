//! Track 1: forecast task proposal.

use serde_json::json;

use simhouse::evalgen::{
    ForecastProposer, ForecastProposerConfig, ForecastSubtype, discover_snapshots, schema_brief_json,
};
use simhouse::llm::{ToolCall, ToolChatResponse};

use super::{MockSql, ScriptedChat, make_test_world};

#[test]
fn forecast_proposer_explores_recovers_from_validation_error_and_submits() {
    let (world, mounts) = make_test_world("evalgen_forecast");
    let discovered = discover_snapshots(&world.path).expect("discover snapshots");
    assert_eq!(discovered.len(), 3);
    assert_eq!(discovered[0].snap_id, "snap_01");
    assert_eq!(discovered[2].snap_id, "snap_03");

    let entity_table = world.schema.tables[0].name.clone();
    let entity_col = world.schema.tables[0].pkey.clone();

    let brief = schema_brief_json(&world, &mounts);
    assert!(brief["as_of"].is_string());
    assert!(brief.get("snapshots").is_none());

    let chat = ScriptedChat::new(vec![
        // Turn 1: explore via SQL.
        ToolChatResponse {
            content: None,
            reasoning: None,
            reasoning_tokens: None,
            tool_calls: vec![ToolCall {
                id: "call_1".to_owned(),
                name: "sql".to_owned(),
                arguments: json!({"query": "SELECT * FROM _snapshots"}),
            }],
        },
        // Turn 2: submit with `scheduled_status` (forbidden anchor-time feature) to test feedback.
        ToolChatResponse {
            content: None,
            reasoning: None,
            reasoning_tokens: None,
            tool_calls: vec![ToolCall {
                id: "call_2".to_owned(),
                name: "submit_tasks".to_owned(),
                arguments: json!({
                    "tasks": [{
                        "name": "bad-scheduled-task",
                        "description": "Predict scheduled cancellation.",
                        "subtype": "binary",
                        "label_family": "churn",
                        "entity_table": entity_table,
                        "entity_col": entity_col,
                        "target_col": "active_next_14d",
                        "horizon_days": 14.0,
                        "sql": format!(
                            "SELECT t.timestamp AS date, e.{entity_col}, \
                             CAST(e.scheduled_status IS NOT NULL AS BIGINT) AS active_next_14d \
                             FROM timestamps t CROSS JOIN {entity_table} e \
                             WHERE e.created_at <= t.timestamp + INTERVAL '{{timedelta}}'"
                        )
                    }]
                }),
            }],
        },
        // Turn 3: fixed anchor-parameterized SQL template.
        ToolChatResponse {
            content: None,
            reasoning: None,
            reasoning_tokens: None,
            tool_calls: vec![ToolCall {
                id: "call_3".to_owned(),
                name: "submit_tasks".to_owned(),
                arguments: json!({
                    "tasks": [{
                        "name": "entity-activity-14d",
                        "description": "Whether an active entity has any event in the next 14 days.",
                        "subtype": "binary",
                        "label_family": "churn",
                        "entity_table": entity_table,
                        "entity_col": entity_col,
                        "target_col": "active_next_14d",
                        "horizon_days": 14.0,
                        "sql": format!(
                            "WITH eligible AS (\
                               SELECT DISTINCT t.timestamp AS ts, e.{entity_col} AS e \
                               FROM timestamps t CROSS JOIN {entity_table} e\
                             ) \
                             SELECT el.ts AS date, el.e AS {entity_col}, 1 AS active_next_14d \
                             FROM eligible el \
                             WHERE el.ts <= el.ts + INTERVAL '{{timedelta}}'"
                        ),
                        "tags": ["snapshot_sequence"]
                    }]
                }),
            }],
        },
    ]);

    let proposer = ForecastProposer::new(
        chat,
        ForecastProposerConfig {
            target_tasks: 1,
            min_validated_rows: 10,
            ..ForecastProposerConfig::default()
        },
    );
    let outcome = proposer.propose(&world, &mounts, &MockSql).expect("forecast propose");
    assert_eq!(outcome.turns, 3);
    assert_eq!(outcome.sql_queries_executed, 1);
    assert_eq!(outcome.tasks.len(), 1);
    assert_eq!(outcome.tasks[0].name, "entity-activity-14d");
    assert_eq!(outcome.tasks[0].kind, "forecast");
    assert_eq!(outcome.tasks[0].task_type, "binary_classification");
    assert_eq!(outcome.tasks[0].subtype, ForecastSubtype::Binary);
    assert_eq!(outcome.tasks[0].timedelta, "14 days 00:00:00");
    assert_eq!(outcome.tasks[0].validated_rows, 25);
    assert!(outcome.tasks[0].sql.contains("{timedelta}"));
}

#[test]
fn forecast_rejects_template_already_solved_by_last_value_persistence() {
    let (world, mounts) = make_test_world("evalgen_forecast_baseline");
    let entity_table = world.schema.tables[0].name.clone();
    let entity_col = world.schema.tables[0].pkey.clone();
    // The `marker` comment is how the mock decides which baseline statistics to return.
    let template = |marker: &str| {
        format!(
            "WITH eligible AS (\
               SELECT DISTINCT t.timestamp AS ts, e.{entity_col} AS e \
               FROM timestamps t CROSS JOIN {entity_table} e\
             ) \
             SELECT el.ts AS date, el.e AS {entity_col}, 1 AS active_next_14d \
             FROM eligible el \
             WHERE el.ts <= el.ts + INTERVAL '{{timedelta}}' /* {marker} */"
        )
    };
    let submit = |name: &str, sql: String| ToolCall {
        id: format!("call_{name}"),
        name: "submit_tasks".to_owned(),
        arguments: json!({
            "tasks": [{
                "name": name,
                "description": "Whether an active entity has any event in the next 14 days.",
                "subtype": "binary",
                "label_family": "churn",
                "entity_table": entity_table,
                "entity_col": entity_col,
                "target_col": "active_next_14d",
                "horizon_days": 14.0,
                "sql": sql,
            }]
        }),
    };
    let chat = ScriptedChat::new(vec![
        // Turn 1: solved by persistence (mock reports zero persistence error) -> rejected.
        ToolChatResponse {
            content: None,
            reasoning: None,
            reasoning_tokens: None,
            tool_calls: vec![submit("persistence-solves-it", template("EASY_BASELINE"))],
        },
        // Turn 2: not solved by persistence -> accepted.
        ToolChatResponse {
            content: None,
            reasoning: None,
            reasoning_tokens: None,
            tool_calls: vec![submit("entity-activity-14d", template("HARD_BASELINE"))],
        },
    ]);

    let proposer = ForecastProposer::new(
        chat,
        ForecastProposerConfig {
            target_tasks: 1,
            min_validated_rows: 10,
            ..ForecastProposerConfig::default()
        },
    );
    let outcome = proposer.propose(&world, &mounts, &MockSql).expect("forecast propose");
    assert_eq!(outcome.turns, 2);
    assert_eq!(outcome.tasks.len(), 1);
    assert_eq!(outcome.tasks[0].name, "entity-activity-14d");
    let scores = outcome.tasks[0].baselines.expect("baseline scores recorded");
    assert_eq!(scores.n_pairs, 100);
    assert!((scores.persistence_error - 0.4).abs() < 1e-12);
    assert!((scores.climatology_error - 0.25).abs() < 1e-12);
}
