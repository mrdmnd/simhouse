//! On-disk world format: the private, full-history store a simulation run produces.
//!
//! ```text
//! <world>/
//!   manifest.json             format version, generator + its config, seed, horizon
//!   schema.json               public data dictionary
//!   history/<table>.parquet   one row per event (full row version) + `_event_id`, `_occurred_at`,
//!                             `_recorded_at`, `_op`; sorted by `_event_id` (= occurrence order)
//!   events.parquet            global event index (no payloads)
//!   latents/<name>.parquet    hidden generative parameters (never exposed to agents)
//! ```
//!
//! The world directory contains the future. Agents must only ever see materialized snapshots
//! ([`crate::store::snapshot::materialize_snapshot`]), never these files: even Parquet footer statistics
//! (min/max timestamps, row counts) would leak post-anchor information.

use std::fs;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result, invalid};
use crate::io::prepare_output;
use crate::store::columnar::{ColumnSpec, TableWriter, read_rows, write_rows};
use crate::store::event::{Event, Op};
use crate::store::result::SimulationResult;
use crate::store::schema::{ColumnType, Schema, Table, Value};
use crate::time::Ts;

pub const FORMAT_VERSION: u32 = 6;
pub const META_COLUMNS: [&str; 4] = ["_event_id", "_occurred_at", "_recorded_at", "_op"];
const META_TYPES: [ColumnType; 4] =
    [ColumnType::Int, ColumnType::Timestamp, ColumnType::Timestamp, ColumnType::String];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub format_version: u32,
    pub generator: String,
    pub seed: u64,
    pub domain: String,
    pub start: Ts,
    pub end: Ts,
    pub n_events: usize,
    pub config: serde_json::Value,
}

#[derive(Clone, Debug, PartialEq)]
pub struct World {
    pub path: PathBuf,
    pub schema: Schema,
    pub manifest: Manifest,
}

impl World {
    pub fn open(path: &Path) -> Result<World> {
        let manifest: Manifest = serde_json::from_str(&fs::read_to_string(path.join("manifest.json"))?)?;
        if manifest.format_version != FORMAT_VERSION {
            return invalid(format!(
                "Unsupported world format {} at {} (expected {FORMAT_VERSION})",
                manifest.format_version,
                path.display()
            ));
        }
        let schema = Schema::from_json(&fs::read_to_string(path.join("schema.json"))?)?;
        Ok(World { path: path.to_owned(), schema, manifest })
    }

    #[must_use]
    pub fn start(&self) -> Ts {
        self.manifest.start
    }

    #[must_use]
    pub fn end(&self) -> Ts {
        self.manifest.end
    }

    pub fn history_path(&self, table: &str) -> Result<PathBuf> {
        self.schema.table(table)?;
        Ok(self.path.join("history").join(format!("{table}.parquet")))
    }

    /// Reconstruct the full event log from per-table history files, in `event_id` order.
    pub fn read_events(&self) -> Result<Vec<Event>> {
        let per_table: Vec<Vec<Event>> = self
            .schema
            .tables
            .par_iter()
            .enumerate()
            .map(|(index, table)| {
                let pkey = table.pkey_index();
                read_rows(&self.history_path(&table.name)?, &history_columns(table))?
                    .into_iter()
                    .map(|mut rec| {
                        let row = rec.split_off(META_COLUMNS.len());
                        let bad =
                            |what: &str| Error::Invalid(format!("bad {what} in {} history", table.name));
                        let ts = |v: &Value| v.as_ts().ok_or_else(|| bad("timestamp"));
                        Ok(Event {
                            event_id: rec[0].as_i64().ok_or_else(|| bad("event id"))? as u64,
                            occurred_at: ts(&rec[1])?,
                            recorded_at: ts(&rec[2])?,
                            op: Op::parse(rec[3].as_str().unwrap_or_default())?,
                            table: index,
                            row_id: row[pkey].as_i64().ok_or_else(|| bad("row id"))?,
                            row,
                        })
                    })
                    .collect()
            })
            .collect::<Result<_>>()?;
        let mut events: Vec<Event> = per_table.into_iter().flatten().collect();
        events.sort_unstable_by_key(|e| e.event_id);
        Ok(events)
    }
}

fn meta_columns() -> Vec<ColumnSpec> {
    META_COLUMNS.iter().zip(META_TYPES).map(|(n, t)| ((*n).to_owned(), t)).collect()
}

fn history_columns(table: &Table) -> Vec<ColumnSpec> {
    let mut columns = meta_columns();
    columns.extend(table.columns.iter().map(|c| (c.name.clone(), c.dtype)));
    columns
}

/// The [`META_COLUMNS`] cells of an event.
fn meta_cells(e: &Event) -> [Value; 4] {
    [
        Value::Int(e.event_id as i64),
        Value::Ts(e.occurred_at),
        Value::Ts(e.recorded_at),
        Value::from(e.op.as_str()),
    ]
}

fn infer_type<'a>(mut values: impl Iterator<Item = &'a Value>) -> ColumnType {
    match values.find(|v| **v != Value::Null) {
        Some(Value::Int(_)) => ColumnType::Int,
        Some(Value::Bool(_)) => ColumnType::Bool,
        Some(Value::Ts(_)) => ColumnType::Timestamp,
        Some(Value::Str(_)) => ColumnType::String,
        Some(Value::Float(_) | Value::Null) | None => ColumnType::Float,
    }
}

fn write_history(path: &Path, table: &Table, events: &[&Event]) -> Result<()> {
    let mut writer = TableWriter::create(path, &history_columns(table))?;
    for e in events {
        writer.push(meta_cells(e).iter().chain(&e.row))?;
    }
    writer.finish()
}

/// `events.parquet`: the metadata of every event plus `_table` and `_row_id`.
fn write_index(path: &Path, result: &SimulationResult) -> Result<()> {
    let mut columns = meta_columns();
    columns.push(("_table".into(), ColumnType::String));
    columns.push(("_row_id".into(), ColumnType::Int));
    let names: Vec<Value> = result.schema.tables.iter().map(|t| Value::from(t.name.as_str())).collect();
    let mut writer = TableWriter::create(path, &columns)?;
    for e in &result.events {
        writer.push(meta_cells(e).iter().chain([&names[e.table], &Value::Int(e.row_id)]))?;
    }
    writer.finish()
}

/// Persist a simulation run atomically (written to a temp dir, then renamed into place).
pub fn write_world(result: &SimulationResult, path: &Path, overwrite: bool) -> Result<World> {
    let tmp = prepare_output(path, overwrite)?;
    fs::create_dir_all(tmp.join("history"))?;
    fs::create_dir_all(tmp.join("latents"))?;

    let schema = &result.schema;
    let mut by_table: Vec<Vec<&Event>> = vec![Vec::new(); schema.tables.len()];
    for event in &result.events {
        by_table[event.table].push(event);
    }
    let (history, rest) = rayon::join(
        || {
            schema.tables.par_iter().zip(&by_table).try_for_each(|(table, events)| {
                write_history(&tmp.join("history").join(format!("{}.parquet", table.name)), table, events)
            })
        },
        || {
            rayon::join(
                || write_index(&tmp.join("events.parquet"), result),
                || {
                    result.latents.0.par_iter().filter(|(_, l)| !l.rows.is_empty()).try_for_each(
                        |(name, latent)| {
                            let columns: Vec<ColumnSpec> = latent
                                .columns
                                .iter()
                                .enumerate()
                                .map(|(i, c)| (c.clone(), infer_type(latent.rows.iter().map(|r| &r[i]))))
                                .collect();
                            write_rows(
                                &tmp.join("latents").join(format!("{name}.parquet")),
                                &columns,
                                &latent.rows,
                            )
                        },
                    )
                },
            )
        },
    );
    history?;
    rest.0?;
    rest.1?;

    let manifest = Manifest {
        format_version: FORMAT_VERSION,
        generator: result.generator.clone(),
        seed: result.seed,
        domain: result.domain().to_owned(),
        start: result.start,
        end: result.end,
        n_events: result.events.len(),
        config: result.config.clone(),
    };
    fs::write(tmp.join("manifest.json"), serde_json::to_string_pretty(&manifest)?)?;
    fs::write(tmp.join("schema.json"), schema.to_json())?;
    fs::rename(&tmp, path)?;
    World::open(path)
}
