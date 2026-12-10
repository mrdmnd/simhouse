//! Native Rust Pydantic Monty sandbox for proposer exploratory Python execution.
//!
//! Runs LLM-authored Python snippets inside `monty`'s pure-Rust bytecode VM with:
//! - **Zero ambient host access**: no filesystem, no network, no `os.environ`, no arbitrary C
//!   extensions. Any `OsCall` is immediately rejected.
//! - **Explicit capability**: only `query(sql, max_rows=200) -> list[dict]`, `tables: list[str]`,
//!   and `anchor: str` are exposed, with `query` delegating to our read-only [`SqlExecutor`].
//! - **Strict resource limits**: bounded pure-Python execution time, recursion depth, print
//!   collection buffer, and maximum `query()` calls per invocation.

use std::time::Duration;

use monty::{MontyRun, RunProgress};
use monty_types::{
    CompileOptions, ExcType, ExtFunctionResult, MontyException, MontyObject, NameLookupResult, PrintWriter,
    ResourceLimits, ResourceTracker,
};
use serde_json::Value as Json;

use super::{SnapshotMount, SqlExecutor, truncate_chars};

/// Execution limits for one [`run_monty_python`] invocation.
#[derive(Clone, Debug)]
pub struct MontySandboxConfig {
    pub max_duration: Duration,
    pub max_recursion_depth: usize,
    pub max_sql_calls: usize,
    pub default_sql_rows: usize,
    pub max_sql_rows: usize,
    pub max_output_chars: usize,
}

impl Default for MontySandboxConfig {
    fn default() -> Self {
        MontySandboxConfig {
            max_duration: Duration::from_secs(10),
            max_recursion_depth: 64,
            max_sql_calls: 32,
            default_sql_rows: 200,
            max_sql_rows: 1000,
            max_output_chars: 6000,
        }
    }
}

/// Execute `code` inside an isolated Pydantic Monty VM with only `query(sql)`, `tables`, and
/// `anchor` exposed.
///
/// Always returns a formatted, truncated tool output string (stdout, final expression value, or
/// Python traceback) so proposer loops never crash on bad LLM code.
#[must_use]
pub fn run_monty_python(
    snapshots: &[SnapshotMount],
    sql: &dyn SqlExecutor,
    code: &str,
    config: &MontySandboxConfig,
) -> String {
    if code.trim().is_empty() {
        return "(empty python code)".to_owned();
    }

    let (tables, anchor) = latest_snapshot_metadata(snapshots);
    let input_names = vec!["query".to_owned(), "tables".to_owned(), "anchor".to_owned()];

    let runner = match MontyRun::new(code.to_owned(), "sandbox.py", input_names, CompileOptions::default()) {
        Ok(r) => r,
        Err(exc) => return truncate_chars(&exc.to_string(), config.max_output_chars),
    };

    let inputs = vec![
        MontyObject::function("query".to_owned(), None),
        MontyObject::list(tables.into_iter().map(MontyObject::string)),
        MontyObject::string(anchor),
    ];
    let limits = ResourceLimits {
        max_feed_duration: Some(config.max_duration),
        max_recursion_depth: config.max_recursion_depth,
        ..ResourceLimits::default()
    };

    let mut stdout = String::new();
    let mut progress =
        match runner.start(inputs, ResourceTracker::new(limits), PrintWriter::collect_string(&mut stdout)) {
            Ok(p) => p,
            Err(exc) => return format_sandbox_error(&stdout, &exc, config.max_output_chars),
        };

    let mut sql_calls = 0usize;

    loop {
        match progress {
            RunProgress::Complete(val) => {
                let text = if stdout.trim().is_empty() {
                    if val == MontyObject::none() {
                        "(no output; call print(...) to inspect results)".to_owned()
                    } else {
                        val.py_repr()
                    }
                } else {
                    stdout.trim().to_owned()
                };
                return truncate_chars(&text, config.max_output_chars);
            }
            RunProgress::FunctionCall(call) => {
                sql_calls += 1;
                if sql_calls > config.max_sql_calls {
                    let exc = MontyException::new(
                        ExcType::RuntimeError,
                        Some(format!(
                            "sandbox exceeded maximum {} query() calls per python invocation",
                            config.max_sql_calls
                        )),
                    );
                    let res = call.abort(exc, PrintWriter::collect_string(&mut stdout));
                    return match res {
                        Ok(_) => truncate_chars(&stdout, config.max_output_chars),
                        Err(e) => format_sandbox_error(&stdout, &e, config.max_output_chars),
                    };
                }

                let ext_result = if call.function_name == "query" {
                    handle_query_call(&call.args, snapshots, sql, config)
                } else {
                    ExtFunctionResult::Error(MontyException::new(
                        ExcType::NameError,
                        Some(format!("unknown host function '{}'", call.function_name)),
                    ))
                };

                progress = match call.resume(ext_result, PrintWriter::collect_string(&mut stdout)) {
                    Ok(p) => p,
                    Err(exc) => return format_sandbox_error(&stdout, &exc, config.max_output_chars),
                };
            }
            RunProgress::OsCall(call) => {
                let denied = call.function_call.no_handler_result();
                progress = match call.resume(denied, PrintWriter::collect_string(&mut stdout)) {
                    Ok(p) => p,
                    Err(exc) => return format_sandbox_error(&stdout, &exc, config.max_output_chars),
                };
            }
            RunProgress::NameLookup(lookup) => {
                progress = match lookup
                    .resume(NameLookupResult::Undefined, PrintWriter::collect_string(&mut stdout))
                {
                    Ok(p) => p,
                    Err(exc) => return format_sandbox_error(&stdout, &exc, config.max_output_chars),
                };
            }
            RunProgress::ResolveFutures(rf) => {
                let exc = MontyException::new(
                    ExcType::RuntimeError,
                    Some("async host futures are not supported in sandbox".to_owned()),
                );
                let _ = rf;
                return format_sandbox_error(&stdout, &exc, config.max_output_chars);
            }
        }
    }
}

fn handle_query_call(
    args: &monty_types::CallArgs,
    snapshots: &[SnapshotMount],
    sql: &dyn SqlExecutor,
    config: &MontySandboxConfig,
) -> ExtFunctionResult {
    let sql_arg = args.arg(0).or_else(|| args.kwarg("sql"));
    let Some(sql_text) = sql_arg.as_ref().and_then(monty_types::ObjectRef::as_str) else {
        return ExtFunctionResult::Error(MontyException::new(
            ExcType::TypeError,
            Some("query(sql, max_rows=200) expects a SQL string as its first argument".to_owned()),
        ));
    };

    let requested_rows = args
        .arg(1)
        .or_else(|| args.kwarg("max_rows"))
        .and_then(|v| v.as_int())
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(config.default_sql_rows);
    let max_rows = requested_rows.clamp(1, config.max_sql_rows);

    match sql.execute(snapshots, sql_text, max_rows) {
        Ok(res) => {
            let py_rows: Vec<MontyObject> = res
                .rows
                .iter()
                .map(|row| {
                    let pairs = res
                        .columns
                        .iter()
                        .zip(row.iter())
                        .map(|(col, cell)| (MontyObject::string(col.clone()), json_to_monty(cell)));
                    MontyObject::dict(pairs)
                })
                .collect();
            ExtFunctionResult::Return(MontyObject::list(py_rows))
        }
        Err(e) => ExtFunctionResult::Error(MontyException::new(
            ExcType::RuntimeError,
            Some(format!("SQL error: {e}")),
        )),
    }
}

fn json_to_monty(v: &Json) -> MontyObject {
    match v {
        Json::Null => MontyObject::none(),
        Json::Bool(b) => MontyObject::bool(*b),
        Json::Number(n) => {
            if let Some(i) = n.as_i64() {
                MontyObject::int(i)
            } else if let Some(f) = n.as_f64() {
                MontyObject::float(f)
            } else {
                MontyObject::string(n.to_string())
            }
        }
        Json::String(s) => MontyObject::string(s.clone()),
        Json::Array(arr) => MontyObject::list(arr.iter().map(json_to_monty)),
        Json::Object(map) => {
            MontyObject::dict(map.iter().map(|(k, val)| (MontyObject::string(k.clone()), json_to_monty(val))))
        }
    }
}

fn latest_snapshot_metadata(snapshots: &[SnapshotMount]) -> (Vec<String>, String) {
    let Some(latest) = snapshots.last() else {
        return (Vec::new(), String::new());
    };
    let mut tables = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&latest.dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("parquet")
                && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
            {
                tables.push(stem.to_owned());
            }
        }
    }
    tables.sort();
    (tables, latest.as_of.to_iso())
}

fn format_sandbox_error(stdout: &str, exc: &MontyException, max_chars: usize) -> String {
    let combined =
        if stdout.trim().is_empty() { exc.to_string() } else { format!("{}\n\n{exc}", stdout.trim()) };
    truncate_chars(&combined, max_chars)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::Duration;

    use serde_json::json;

    use super::{MontySandboxConfig, run_monty_python};
    use crate::error::Result;
    use crate::evalgen::{SnapshotMount, SqlExecutor, SqlQueryResult};
    use crate::time::Ts;

    struct StubSql;

    impl SqlExecutor for StubSql {
        fn execute(
            &self,
            _snapshots: &[SnapshotMount],
            query: &str,
            _max_rows: usize,
        ) -> Result<SqlQueryResult> {
            if query.contains("bad_sql") {
                return Err(crate::error::Error::EvalGen("syntax error".to_owned()));
            }
            Ok(SqlQueryResult {
                columns: vec!["k".to_owned(), "v".to_owned()],
                rows: vec![vec![json!("a"), json!(10)], vec![json!("b"), json!(25)]],
                truncated: false,
                total_rows: 2,
            })
        }
    }

    fn dummy_mounts() -> Vec<SnapshotMount> {
        vec![SnapshotMount {
            snap_id: "snap_01".to_owned(),
            as_of: Ts::parse("2024-05-01T00:00:00Z").expect("ts"),
            dir: PathBuf::from("/nonexistent"),
        }]
    }

    #[test]
    fn monty_runs_query_and_pure_python_analytics() {
        let out = run_monty_python(
            &dummy_mounts(),
            &StubSql,
            "rows = query('SELECT k, v FROM t')\nprint(anchor, sum(r['v'] for r in rows))",
            &MontySandboxConfig::default(),
        );
        assert_eq!(out, "2024-05-01T00:00:00+00:00 35");
    }

    #[test]
    fn monty_blocks_filesystem_and_env_access() {
        let out = run_monty_python(
            &dummy_mounts(),
            &StubSql,
            "import os\nprint(os.environ)",
            &MontySandboxConfig::default(),
        );
        assert!(
            out.contains("Error") || out.contains("Permission") || out.contains("NotImplemented"),
            "expected sandbox denial, got: {out}"
        );
    }

    #[test]
    fn monty_enforces_time_limit_and_max_sql_calls() {
        let fast_cfg = MontySandboxConfig {
            max_duration: Duration::from_millis(50),
            max_sql_calls: 2,
            ..MontySandboxConfig::default()
        };
        let spin = run_monty_python(&dummy_mounts(), &StubSql, "while True: pass", &fast_cfg);
        assert!(spin.contains("time limit"), "expected timeout error, got: {spin}");

        let spam = run_monty_python(
            &dummy_mounts(),
            &StubSql,
            "for i in range(5):\n    query('SELECT 1')",
            &fast_cfg,
        );
        assert!(spam.contains("maximum 2 query() calls"), "expected query cap error, got: {spam}");
    }
}
