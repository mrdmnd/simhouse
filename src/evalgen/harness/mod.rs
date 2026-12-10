//! The exploration harness shared by both evaluation tracks: snapshot mounts, read-only `DuckDB`
//! SQL, the Monty Python sandbox, schema/beat briefings, and the tool-calling agent loop.

pub(crate) mod agent;
pub mod brief;
pub mod sandbox;
pub mod snapshots;
pub mod sql;
pub mod trace;

pub use brief::{beat_dossier_json, schema_brief_json};
pub use sandbox::{MontySandboxConfig, run_monty_python};
pub use snapshots::{SnapshotMount, discover_snapshots, materialize_snapshot_sequence};
pub use sql::{DuckDbExecutor, SqlExecutor, SqlQueryResult};
pub(crate) use sql::{quote_ident, truncate_chars};
pub use trace::{ToolStatus, TraceEvent, TraceSink};
