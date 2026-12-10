//! Read-only SQL over the latest snapshot: the [`SqlExecutor`] trait and its in-process `DuckDB`
//! implementation.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use serde_json::Value as Json;

use crate::error::{Error, Result};
use crate::time::Ts;

use super::SnapshotMount;

/// Result of executing a single read-only SQL query against mounted snapshots.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SqlQueryResult {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Json>>,
    pub truncated: bool,
    pub total_rows: usize,
}

impl SqlQueryResult {
    /// Render a compact ASCII table suitable for tool output in an LLM conversation.
    #[must_use]
    pub fn render_table(&self, max_chars: usize) -> String {
        if self.columns.is_empty() {
            return "(no columns returned)".to_owned();
        }
        let mut out = String::new();
        out.push_str(&self.columns.join(" | "));
        out.push('\n');
        let sep: Vec<String> = self.columns.iter().map(|c| "-".repeat(c.len().max(3))).collect();
        out.push_str(&sep.join("-+-"));
        for row in &self.rows {
            out.push('\n');
            let cells: Vec<String> = row.iter().map(format_cell).collect();
            out.push_str(&cells.join(" | "));
        }
        if self.truncated {
            let _ = write!(
                out,
                "\n... (showing {} of {} rows; aggregate or add LIMIT)",
                self.rows.len(),
                self.total_rows
            );
        } else if self.rows.is_empty() {
            out.push_str("\n(0 rows)");
        }
        truncate_chars(&out, max_chars)
    }
}

fn format_cell(v: &Json) -> String {
    match v {
        Json::Null => "NULL".to_owned(),
        Json::String(s) => s.clone(),
        other => other.to_string(),
    }
}

pub(crate) fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let keep = max_chars.saturating_sub(24);
    let prefix: String = text.chars().take(keep).collect();
    format!("{prefix}\n... [truncated]")
}

/// Read-only SQL (and optional Python sandbox) executor against the current warehouse snapshot.
///
/// Implementations mount the latest `SnapshotMount` into `main` (bare table names, `UTC` session
/// timezone) and expose `timestamps(timestamp)` (containing the anchor `as_of`).
pub trait SqlExecutor: Send + Sync {
    fn execute(&self, snapshots: &[SnapshotMount], query: &str, max_rows: usize) -> Result<SqlQueryResult>;
}

pub(crate) fn quote_ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

fn quote_literal(text: &str) -> String {
    format!("'{}'", text.replace('\'', "''"))
}

fn sql_error(err: impl std::fmt::Display) -> Error {
    Error::EvalGen(format!("SQL error: {err}"))
}

/// Read-only in-process `DuckDB` [`SqlExecutor`]. The connection (with snapshot tables
/// materialized in memory and external access locked off) is reused until the latest snapshot
/// changes.
#[derive(Default)]
pub struct DuckDbExecutor {
    mounted: Mutex<Option<(SnapshotKey, duckdb::Connection)>>,
}

type SnapshotKey = Option<(PathBuf, Ts)>;

impl std::fmt::Debug for DuckDbExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DuckDbExecutor").finish_non_exhaustive()
    }
}

impl SqlExecutor for DuckDbExecutor {
    fn execute(&self, snapshots: &[SnapshotMount], query: &str, max_rows: usize) -> Result<SqlQueryResult> {
        let query = query.trim();
        if query.is_empty() {
            return Err(sql_error("query is empty"));
        }
        let latest = snapshots.last();
        let key = latest.map(|s| (s.dir.clone(), s.as_of));
        let mut guard = self.mounted.lock().map_err(|_| sql_error("DuckDB connection mutex poisoned"))?;
        if guard.as_ref().is_none_or(|(mounted_key, _)| *mounted_key != key) {
            *guard = Some((key, mount_latest_snapshot(latest)?));
        }
        let (_, conn) = guard.as_ref().expect("mounted");
        ensure_read_only(conn, query)?;
        run_query(conn, query, max_rows).map_err(sql_error)
    }
}

/// Fresh in-memory connection with `latest`'s parquet tables materialized into `main` plus
/// `timestamps(timestamp)` holding its `as_of`, then locked down with `enable_external_access =
/// false` and `lock_configuration = true` so agent SQL cannot read outside the mounted snapshot.
fn mount_latest_snapshot(latest: Option<&SnapshotMount>) -> Result<duckdb::Connection> {
    let conn = duckdb::Connection::open_in_memory().map_err(sql_error)?;
    let mut ddl = "SET TimeZone = 'UTC';\n".to_owned();
    if let Some(latest) = latest {
        let mut parquet: Vec<PathBuf> = fs::read_dir(&latest.dir)?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|ext| ext == "parquet"))
            .collect();
        parquet.sort();
        for path in &parquet {
            let stem = path.file_stem().unwrap_or_default().to_string_lossy();
            let _ = writeln!(
                ddl,
                "CREATE TABLE main.{} AS SELECT * FROM read_parquet({});",
                quote_ident(&stem),
                quote_literal(&path.to_string_lossy())
            );
        }
        let _ = writeln!(
            ddl,
            "CREATE VIEW main.timestamps AS SELECT CAST({} AS TIMESTAMPTZ) AS timestamp;",
            quote_literal(&latest.as_of.to_iso())
        );
    }
    ddl.push_str("SET enable_external_access = false;\n");
    ddl.push_str("SET lock_configuration = true;\n");
    conn.execute_batch(&ddl).map_err(sql_error)?;
    Ok(conn)
}

/// Reject anything but a single read-only statement, using `DuckDB`'s own parser.
fn ensure_read_only(conn: &duckdb::Connection, query: &str) -> Result<()> {
    let raw: String =
        conn.query_row("SELECT json_serialize_sql(?)", [query], |row| row.get(0)).map_err(sql_error)?;
    let payload: Json = serde_json::from_str(&raw)?;
    if payload.get("error").and_then(Json::as_bool).unwrap_or(false) {
        let message = payload.get("error_message").and_then(Json::as_str).unwrap_or("unknown error");
        return Err(sql_error(format!("SQL parse error: {message}")));
    }
    let statements = payload.get("statements").and_then(Json::as_array).map_or(&[][..], Vec::as_slice);
    let [statement] = statements else {
        return Err(sql_error(format!("expected exactly one SQL statement, got {}", statements.len())));
    };
    let node_type = statement.pointer("/node/type").and_then(Json::as_str).unwrap_or_default();
    if matches!(node_type, "SELECT_NODE" | "SET_OPERATION_NODE" | "CTE_NODE" | "EXPLAIN_NODE") {
        return Ok(());
    }
    let first_keyword = query
        .trim_start_matches(|c: char| c == '(' || c.is_whitespace())
        .split_whitespace()
        .next()
        .unwrap_or_default()
        .to_ascii_uppercase();
    if matches!(
        first_keyword.as_str(),
        "SELECT" | "WITH" | "DESCRIBE" | "SUMMARIZE" | "SHOW" | "FROM" | "VALUES"
    ) {
        return Ok(());
    }
    let got = if node_type.is_empty() { first_keyword.as_str() } else { node_type };
    Err(sql_error(format!("read-only SELECT/WITH/DESCRIBE/SUMMARIZE required, got {got}")))
}

fn run_query(conn: &duckdb::Connection, query: &str, max_rows: usize) -> duckdb::Result<SqlQueryResult> {
    let mut stmt = conn.prepare(query)?;
    let mut rows = stmt.query([])?;
    let (columns, tz_aware): (Vec<String>, Vec<bool>) = {
        let executed = rows.as_ref().expect("executed statement");
        let names = executed.column_names();
        let tz = (0..names.len())
            .map(|i| matches!(executed.column_type(i), arrow_schema::DataType::Timestamp(_, Some(_))))
            .collect();
        (names, tz)
    };
    let mut out = Vec::new();
    let mut total_rows = 0;
    while let Some(row) = rows.next()? {
        total_rows += 1;
        if out.len() < max_rows {
            let cells = tz_aware
                .iter()
                .enumerate()
                .map(|(i, &tz)| row.get::<_, duckdb::types::Value>(i).map(|v| duck_value_to_json(v, tz)))
                .collect::<duckdb::Result<Vec<Json>>>()?;
            out.push(cells);
        }
    }
    Ok(SqlQueryResult { columns, rows: out, truncated: total_rows > max_rows, total_rows })
}

/// JSON form of a `DuckDB` value: decimals become floats and temporal values ISO-8601 strings
/// (`+00:00` suffix for `TIMESTAMPTZ`, since the session timezone is `UTC`).
fn duck_value_to_json(value: duckdb::types::Value, tz_aware: bool) -> Json {
    use duckdb::types::Value as V;
    match value {
        V::Null => Json::Null,
        V::Boolean(b) => b.into(),
        V::TinyInt(i) => i.into(),
        V::SmallInt(i) => i.into(),
        V::Int(i) => i.into(),
        V::BigInt(i) => i.into(),
        V::UTinyInt(i) => i.into(),
        V::USmallInt(i) => i.into(),
        V::UInt(i) => i.into(),
        V::UBigInt(i) => i.into(),
        V::HugeInt(i) => i64::try_from(i).map_or_else(|_| Json::from(i as f64), Json::from),
        V::UHugeInt(i) => u64::try_from(i).map_or_else(|_| Json::from(i as f64), Json::from),
        V::Float(f) => f64::from(f).into(),
        V::Double(f) => f.into(),
        V::Decimal(d) => {
            format!("{}e-{}", d.value(), d.scale()).parse::<f64>().map_or(Json::Null, Json::from)
        }
        V::Timestamp(unit, t) => {
            chrono::DateTime::from_timestamp_micros(unit.to_micros(t)).map_or(Json::Null, |dt| {
                let fraction = if dt.timestamp_subsec_micros() == 0 { "" } else { "%.6f" };
                let offset = if tz_aware { "+00:00" } else { "" };
                Json::String(format!("{}{offset}", dt.format(&format!("%Y-%m-%dT%H:%M:%S{fraction}"))))
            })
        }
        V::Date32(days) => chrono::DateTime::from_timestamp(i64::from(days) * 86_400, 0)
            .map_or(Json::Null, |dt| Json::String(dt.format("%Y-%m-%d").to_string())),
        V::Time64(unit, t) => chrono::DateTime::from_timestamp_micros(unit.to_micros(t))
            .map_or(Json::Null, |dt| Json::String(dt.format("%H:%M:%S%.f").to_string())),
        V::Interval { months, days, nanos } => {
            Json::String(format!("{months} months {days} days {}us", nanos / 1000))
        }
        V::Text(s) | V::Enum(s) => Json::String(s),
        V::Blob(b) | V::Geometry(b) => Json::String(String::from_utf8_lossy(&b).into_owned()),
        V::List(items) | V::Array(items) => {
            Json::Array(items.into_iter().map(|v| duck_value_to_json(v, false)).collect())
        }
        V::Struct(fields) => Json::Object(
            fields.iter().map(|(k, v)| (k.clone(), duck_value_to_json(v.clone(), false))).collect(),
        ),
        V::Map(entries) => Json::Object(
            entries
                .iter()
                .map(|(k, v)| {
                    (format_cell(&duck_value_to_json(k.clone(), false)), duck_value_to_json(v.clone(), false))
                })
                .collect(),
        ),
        V::Union(inner) => duck_value_to_json(*inner, tz_aware),
        other => Json::String(format!("{other:?}")),
    }
}
