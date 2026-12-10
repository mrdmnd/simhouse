//! Evaluation-generation tests: shared fixtures and harness tests here, one module per track.

mod analytical;
mod forecast;

use std::collections::VecDeque;
use std::sync::Mutex;

use serde_json::{Value as Json, json};

use simhouse::evalgen::{
    DEFAULT_EVALGEN_MODEL, DuckDbExecutor, ForecastProposerConfig, SnapshotMount, SqlExecutor,
    SqlQueryResult, materialize_snapshot_sequence,
};
use simhouse::generate::{GenerateOptions, default_start, generate};
use simhouse::llm::{ChatMessage, ReasoningEffort, ToolChatModel, ToolChatResponse, ToolDef};
use simhouse::store::world::{World, write_world};
use simhouse::{Error, Result};

struct ScriptedChat {
    turns: Mutex<VecDeque<ToolChatResponse>>,
}

impl ScriptedChat {
    fn new(turns: Vec<ToolChatResponse>) -> Self {
        ScriptedChat { turns: Mutex::new(turns.into()) }
    }
}

impl ToolChatModel for ScriptedChat {
    fn identity(&self) -> String {
        "scripted|test".to_owned()
    }

    fn complete_tools(
        &self,
        _messages: &[ChatMessage],
        _tools: &[ToolDef],
        _effort: Option<ReasoningEffort>,
    ) -> Result<ToolChatResponse> {
        let mut guard = self.turns.lock().expect("lock poisoned");
        guard.pop_front().ok_or_else(|| Error::Llm("scripted chat ran out of responses".to_owned()))
    }
}

struct MockSql;

impl SqlExecutor for MockSql {
    fn execute(&self, _snapshots: &[SnapshotMount], query: &str, _max_rows: usize) -> Result<SqlQueryResult> {
        if query.contains("BROKEN_SQL") {
            return Err(Error::EvalGen("SQL error: syntax error near BROKEN_SQL".to_owned()));
        }
        if query.contains("simhouse_baseline_probe") {
            // Templates tagged `EASY_BASELINE` are solved by last-value persistence.
            let persistence_error = if query.contains("EASY_BASELINE") { 0.0 } else { 0.4 };
            return Ok(SqlQueryResult {
                columns: [
                    "n_pairs",
                    "mean_y",
                    "sd_y",
                    "mean_abs_y",
                    "persistence_error",
                    "climatology_error",
                ]
                .map(str::to_owned)
                .to_vec(),
                rows: vec![vec![
                    json!(100),
                    json!(0.5),
                    json!(0.5),
                    json!(0.5),
                    json!(persistence_error),
                    json!(0.25),
                ]],
                truncated: false,
                total_rows: 1,
            });
        }
        if query.contains("SELECT segment, COUNT(*)") {
            return Ok(SqlQueryResult {
                columns: vec!["segment".to_owned(), "cnt".to_owned()],
                rows: vec![vec![json!("enterprise"), json!(42)], vec![json!("smb"), json!(108)]],
                truncated: false,
                total_rows: 2,
            });
        }
        if query.contains("AS active_next_14d") {
            let rows: Vec<Vec<Json>> =
                (1..=25).map(|i| vec![json!("2024-02-01T00:00:00+00:00"), json!(i), json!(i % 2)]).collect();
            // Extract `el.e AS <col>` if present so column name validation matches.
            let entity_col = query
                .split("el.e AS ")
                .nth(1)
                .and_then(|s| s.split([',', ' ']).next())
                .unwrap_or("entity_id")
                .to_owned();
            return Ok(SqlQueryResult {
                columns: vec!["date".to_owned(), entity_col, "active_next_14d".to_owned()],
                rows,
                truncated: false,
                total_rows: 25,
            });
        }
        // Default: return 25 distinct entity IDs for exploration queries.
        let rows: Vec<Vec<Json>> = (1..=25).map(|i| vec![json!(i)]).collect();
        Ok(SqlQueryResult { columns: vec!["id".to_owned()], rows, truncated: false, total_rows: 25 })
    }
}

fn make_test_world(name: &str) -> (World, Vec<SnapshotMount>) {
    let base = option_env!("CARGO_TARGET_TMPDIR")
        .map_or_else(std::env::temp_dir, std::path::PathBuf::from)
        .join("simhouse-tests")
        .join(name);
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("create test dir");

    let start = default_start();
    let sim =
        generate(7, &GenerateOptions { n_tables: Some(4), days: 60.0, start, ..GenerateOptions::default() })
            .expect("generate world");
    let world_dir = base.join("world");
    let world = write_world(&sim, &world_dir, true).expect("write world");

    let times = vec![start.plus_days(15.0), start.plus_days(30.0), start.plus_days(45.0)];
    let mounts = materialize_snapshot_sequence(&world, &times, &world_dir.join("snapshots"), true)
        .expect("materialize snapshots");
    (world, mounts)
}

#[test]
fn evalgen_defaults_to_frontier_model_and_medium_reasoning() {
    assert_eq!(DEFAULT_EVALGEN_MODEL, "openai/gpt-6.2-sol");
    assert_eq!(ForecastProposerConfig::default().reasoning_effort, Some(ReasoningEffort::Medium));
}

#[test]
fn duckdb_executor_mounts_single_latest_snapshot_in_utc() {
    let (world, mounts) = make_test_world("evalgen_duckdb");
    let exec = DuckDbExecutor::default();
    let table = &world.schema.tables[0].name;

    let res = exec
        .execute(
            &mounts,
            &format!(
                "SELECT current_setting('TimeZone') AS tz, \
                        (SELECT COUNT(*) FROM \"{table}\") AS anchor_rows, \
                        (SELECT COUNT(*) FROM timestamps) AS ts_rows"
            ),
            20,
        )
        .expect("execute duckdb query");
    assert_eq!(res.columns, vec!["tz", "anchor_rows", "ts_rows"]);
    assert_eq!(res.total_rows, 1);
    assert_eq!(res.rows[0][0], json!("UTC"));
    assert_eq!(res.rows[0][2], json!(1));

    let anchor = mounts.last().expect("mounts").as_of;
    let typed = exec
        .execute(
            &mounts,
            "SELECT timestamp AS tz_ts, CAST(timestamp AS TIMESTAMP) AS naive_ts, CAST(timestamp AS DATE) AS d, \
                    CAST(1.25 AS DECIMAL(5, 2)) AS dec, (SELECT SUM(x) FROM range(4) t(x)) AS huge \
             FROM timestamps",
            5,
        )
        .expect("typed query");
    let iso = anchor.to_iso();
    assert_eq!(typed.rows[0][0], json!(iso));
    assert_eq!(typed.rows[0][1], json!(iso.trim_end_matches("+00:00")));
    assert_eq!(typed.rows[0][2], json!(&iso[..10]));
    assert_eq!(typed.rows[0][3], json!(1.25));
    assert_eq!(typed.rows[0][4], json!(6));

    let truncated = exec.execute(&mounts, "SELECT * FROM range(10)", 3).expect("range query");
    assert!(truncated.truncated);
    assert_eq!((truncated.rows.len(), truncated.total_rows), (3, 10));

    // Historical snapshots and `_snapshots` must NOT be exposed to the agent.
    assert!(
        exec.execute(&mounts, &format!("SELECT * FROM snap_01.\"{table}\""), 5).is_err(),
        "older snap_01 schema should not be mounted"
    );
    assert!(
        exec.execute(&mounts, "SELECT * FROM _snapshots", 5).is_err(),
        "_snapshots table should not be mounted"
    );

    // Read-only guard rejects DDL/DML.
    let err = exec.execute(&mounts, "CREATE TABLE evil (x INT)", 10).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("Only SELECT") || msg.contains("read-only"), "unexpected error: {msg}");

    // External filesystem access and configuration changes are locked off.
    let cfg = exec
        .execute(
            &mounts,
            "SELECT current_setting('enable_external_access') AS ext, \
                    current_setting('lock_configuration') AS locked",
            5,
        )
        .expect("check lockdown settings");
    assert_eq!(cfg.rows[0][0], json!(false));
    assert_eq!(cfg.rows[0][1], json!(true));

    let history_parquet = world.history_path(table).expect("history path");
    let manifest_json = world.path.join("manifest.json");
    let snap01_parquet = mounts[0].dir.join(format!("{table}.parquet"));
    let world_glob = world.path.join("**/*");
    for forbidden in [
        format!("SELECT * FROM read_parquet('{}')", history_parquet.display()),
        format!("SELECT * FROM read_parquet('{}')", snap01_parquet.display()),
        format!("SELECT * FROM read_json_auto('{}')", manifest_json.display()),
        format!("SELECT * FROM read_text('{}')", manifest_json.display()),
        format!("SELECT * FROM glob('{}')", world_glob.display()),
        "SET enable_external_access = true".to_owned(),
    ] {
        assert!(
            exec.execute(&mounts, &forbidden, 5).is_err(),
            "expected locked-down DuckDbExecutor to reject: {forbidden}"
        );
    }

    // Sandboxed Monty Python VM exposes `query(sql)`, `tables`, and `anchor` with zero host OS access.
    let py_out = simhouse::evalgen::run_monty_python(
        &mounts,
        &exec,
        &format!(
            "rows = query('SELECT COUNT(*) AS n FROM \"{table}\"')\n\
             tz = query(\"SELECT current_setting('TimeZone') AS tz\")[0]['tz']\n\
             print('OK', tz, len(tables), rows[0]['n'])"
        ),
        &simhouse::evalgen::MontySandboxConfig::default(),
    );
    assert!(py_out.starts_with("OK UTC "), "unexpected monty sandbox output: {py_out}");

    // Exceptions are captured cleanly as text output without crashing the host.
    let err_out = simhouse::evalgen::run_monty_python(
        &mounts,
        &exec,
        "raise ValueError('boom_sandbox')",
        &simhouse::evalgen::MontySandboxConfig::default(),
    );
    assert!(err_out.contains("ValueError: boom_sandbox"), "unexpected error output: {err_out}");
}
