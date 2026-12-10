//! Point-in-time snapshots of a world.
//!
//! A snapshot as of `as_of` is what the database contained at that moment: every event with
//! `recorded_at <= as_of`, applied in occurrence order (last write wins; a delete removes the
//! row). Because each row's events are recorded in the order they occurred, every row in a
//! snapshot is a true past state of that row, and nothing that occurred after `as_of` is visible.
//!
//! Known future changes need no special handling: an announcement is an ordinary event that
//! fills a column's `scheduled_*` / `*_effective_at` companions, so it appears in the snapshot
//! like any other value.
//!
//! Entry points:
//!
//! - [`replay`]: snapshot rows in memory.
//! - [`materialize_snapshot`] / [`materialize_events`]: write the snapshot as fresh Parquet files
//!   (safe for agents).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use arrow_array::RecordBatch;
use rayon::prelude::*;

use crate::error::Result;
use crate::io::prepare_output;
use crate::store::columnar::{ColumnSpec, TableWriter, read_rows, rows_to_record_batch};
use crate::store::event::{Event, Op};
use crate::store::schema::{Schema, Table, Value};
use crate::store::world::World;
use crate::time::Ts;

/// Rows of one table, each aligned with the table's columns.
pub type Rows = Vec<Vec<Value>>;

/// Snapshot rows per table (schema order) by ascending primary key, borrowed from `events`.
/// Tables that do not exist at `as_of` (not yet created or already dropped) produce empty rows.
fn current_rows<'a>(events: &'a [Event], schema: &Schema, as_of: Ts) -> Vec<Vec<&'a [Value]>> {
    let n_tables = schema.tables.len();
    let exists: Vec<bool> = schema.tables.iter().map(|t| t.exists_at(as_of)).collect();
    let mut state: Vec<BTreeMap<i64, &'a [Value]>> = vec![BTreeMap::new(); n_tables];
    for event in events.iter().filter(|e| e.recorded_at <= as_of) {
        if !exists[event.table] {
            continue;
        }
        if event.op == Op::Delete {
            state[event.table].remove(&event.row_id);
        } else {
            state[event.table].insert(event.row_id, &event.row);
        }
    }
    state.into_iter().map(|rows| rows.into_values().collect()).collect()
}

/// Snapshot rows per table (schema order), sorted by primary key. `events` must be in
/// `event_id` (occurrence) order, as produced by the engine and [`World::read_events`].
#[must_use]
pub fn replay(events: &[Event], schema: &Schema, as_of: Ts) -> Vec<Rows> {
    current_rows(events, schema, as_of)
        .into_iter()
        .map(|rows| rows.into_iter().map(<[Value]>::to_vec).collect())
        .collect()
}

/// Snapshot all visible tables at `as_of` as in-memory Arrow [`RecordBatch`]es.
///
/// Tables not yet launched or already dropped by `as_of` are omitted, and no event metadata or
/// post-`as_of` writes are included.
pub fn snapshot_batches(events: &[Event], schema: &Schema, as_of: Ts) -> Result<Vec<(String, RecordBatch)>> {
    let replayed = replay(events, schema, as_of);
    schema
        .tables
        .iter()
        .zip(&replayed)
        .filter(|(table, _)| table.exists_at(as_of))
        .map(|(table, rows)| {
            let batch = rows_to_record_batch(&snapshot_columns(table), rows)?;
            Ok((table.name.clone(), batch))
        })
        .collect()
}

fn snapshot_columns(table: &Table) -> Vec<ColumnSpec> {
    table.columns.iter().map(|c| (c.name.clone(), c.dtype)).collect()
}

/// Rows of a materialized snapshot file.
pub fn read_parquet_rows(path: &Path, table: &Table) -> Result<Rows> {
    read_rows(path, &snapshot_columns(table))
}

/// Write the snapshot of `world` as standalone Parquet files plus `schema.json` and
/// `snapshot.json`. See [`materialize_events`].
pub fn materialize_snapshot(world: &World, as_of: Ts, out: &Path, overwrite: bool) -> Result<PathBuf> {
    let events = world.read_events()?;
    materialize_events(&events, &world.schema, as_of, out, overwrite)
}

/// Write the snapshot of an event log (in `event_id` order) as standalone Parquet files plus
/// `schema.json` and `snapshot.json`.
///
/// The output contains no event metadata, no latents, no tables created after or dropped by
/// `as_of`, and nothing recorded after `as_of`, so it is safe to mount in an agent sandbox.
pub fn materialize_events(
    events: &[Event],
    schema: &Schema,
    as_of: Ts,
    out: &Path,
    overwrite: bool,
) -> Result<PathBuf> {
    let tmp = prepare_output(out, overwrite)?;
    let current = current_rows(events, schema, as_of);
    let visible_schema = schema.at(as_of);
    schema.tables.par_iter().zip(&current).filter(|(table, _)| table.exists_at(as_of)).try_for_each(
        |(table, rows)| {
            let path = tmp.join(format!("{}.parquet", table.name));
            let mut writer = TableWriter::create(&path, &snapshot_columns(table))?;
            for row in rows {
                writer.push(row.iter())?;
            }
            writer.finish()
        },
    )?;
    fs::write(tmp.join("schema.json"), visible_schema.to_json())?;
    let meta = serde_json::json!({"as_of": as_of.to_iso()});
    fs::write(tmp.join("snapshot.json"), serde_json::to_string_pretty(&meta)?)?;
    fs::rename(&tmp, out)?;
    Ok(out.to_owned())
}
