//! PyO3 native extension (`simhouse._simhouse`) exposing `World`, `Snapshot`, and `generate`.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_ipc::writer::StreamWriter;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde_json::json;

use simhouse::generate::{GenerateOptions, default_start, generate as rust_generate};
use simhouse::store::event::{Event, Op};
use simhouse::store::result::{Latents, SimulationResult};
use simhouse::store::schema::Schema;
use simhouse::store::snapshot::{materialize_events, snapshot_batches};
use simhouse::store::world::{World as DiskWorld, write_world};
use simhouse::time::Ts;

fn to_py_err(err: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn batch_to_ipc(batch: &RecordBatch) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let mut writer = StreamWriter::try_new(&mut buf, batch.schema().as_ref()).map_err(|e| e.to_string())?;
    writer.write(batch).map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())?;
    Ok(buf)
}

struct WorldData {
    generator: String,
    seed: u64,
    domain: String,
    start: Ts,
    end: Ts,
    schema: Schema,
    events: Vec<Event>,
    config: serde_json::Value,
    latents: Latents,
}

#[pyclass(name = "World")]
struct PyWorld {
    inner: Arc<WorldData>,
}

#[pyclass(name = "Snapshot")]
struct PySnapshot {
    world: Arc<WorldData>,
    as_of: Ts,
    visible_schema: Schema,
    batches: Vec<(String, RecordBatch)>,
}

impl PyWorld {
    fn snapshot_at_ts(&self, py: Python<'_>, as_of: Ts) -> PyResult<PySnapshot> {
        let world = Arc::clone(&self.inner);
        let (visible_schema, batches) = py
            .detach(|| {
                let visible_schema = world.schema.at(as_of);
                let batches = snapshot_batches(&world.events, &world.schema, as_of)?;
                Ok::<_, simhouse::Error>((visible_schema, batches))
            })
            .map_err(to_py_err)?;
        Ok(PySnapshot { world, as_of, visible_schema, batches })
    }
}

#[pymethods]
impl PyWorld {
    #[staticmethod]
    fn open(py: Python<'_>, path: &str) -> PyResult<Self> {
        let path_owned = path.to_owned();
        let data = py
            .detach(|| {
                let disk = DiskWorld::open(Path::new(&path_owned))?;
                let events = disk.read_events()?;
                Ok::<_, simhouse::Error>(WorldData {
                    generator: disk.manifest.generator,
                    seed: disk.manifest.seed,
                    domain: disk.manifest.domain,
                    start: disk.manifest.start,
                    end: disk.manifest.end,
                    schema: disk.schema,
                    events,
                    config: disk.manifest.config,
                    latents: Latents::default(),
                })
            })
            .map_err(to_py_err)?;
        Ok(PyWorld { inner: Arc::new(data) })
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }

    #[getter]
    fn domain(&self) -> &str {
        &self.inner.domain
    }

    #[getter]
    fn start_iso(&self) -> String {
        self.inner.start.to_iso()
    }

    #[getter]
    fn end_iso(&self) -> String {
        self.inner.end.to_iso()
    }

    #[getter]
    fn days(&self) -> f64 {
        self.inner.end.days_since(self.inner.start)
    }

    #[getter]
    fn n_events(&self) -> usize {
        self.inner.events.len()
    }

    fn table_names(&self) -> Vec<String> {
        self.inner.schema.tables.iter().map(|t| t.name.clone()).collect()
    }

    fn schema_json(&self) -> String {
        self.inner.schema.to_json()
    }

    fn config_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.config).map_err(to_py_err)
    }

    #[pyo3(signature = (path, overwrite = false))]
    fn save(&self, py: Python<'_>, path: &str, overwrite: bool) -> PyResult<()> {
        let path_owned = path.to_owned();
        let data = Arc::clone(&self.inner);
        py.detach(|| {
            let result = SimulationResult {
                generator: data.generator.clone(),
                seed: data.seed,
                start: data.start,
                end: data.end,
                schema: data.schema.clone(),
                events: data.events.clone(),
                config: data.config.clone(),
                latents: data.latents.clone(),
            };
            write_world(&result, Path::new(&path_owned), overwrite).map(|_| ())
        })
        .map_err(to_py_err)
    }

    fn snapshot_at_iso(&self, py: Python<'_>, as_of_iso: &str) -> PyResult<PySnapshot> {
        let ts = Ts::parse(as_of_iso).map_err(to_py_err)?;
        self.snapshot_at_ts(py, ts)
    }

    fn snapshot_at_day(&self, py: Python<'_>, day: f64) -> PyResult<PySnapshot> {
        if !day.is_finite() || day < 0.0 {
            return Err(PyValueError::new_err("day must be a non-negative finite number"));
        }
        let ts = self.inner.start.plus_days(day);
        self.snapshot_at_ts(py, ts)
    }

    fn snapshot_at_frac(&self, py: Python<'_>, frac: f64) -> PyResult<PySnapshot> {
        if !frac.is_finite() || !(0.0..=1.0).contains(&frac) {
            return Err(PyValueError::new_err("frac must be in [0.0, 1.0]"));
        }
        let total = self.inner.end.days_since(self.inner.start);
        let ts = self.inner.start.plus_days(total * frac);
        self.snapshot_at_ts(py, ts)
    }

    /// Summarize row & schema changes recorded in `(from_iso, to_iso]`.
    fn diff_json(&self, from_iso: &str, to_iso: &str) -> PyResult<String> {
        let from_ts = Ts::parse(from_iso).map_err(to_py_err)?;
        let to_ts = Ts::parse(to_iso).map_err(to_py_err)?;
        if to_ts < from_ts {
            return Err(PyValueError::new_err("to_iso must be >= from_iso"));
        }

        let mut per_table: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
        for ev in &self.inner.events {
            if ev.recorded_at > from_ts && ev.recorded_at <= to_ts {
                let name = &self.inner.schema.tables[ev.table].name;
                let entry = per_table.entry(name.clone()).or_insert((0, 0, 0));
                match ev.op {
                    Op::Insert => entry.0 += 1,
                    Op::Update => entry.1 += 1,
                    Op::Delete => entry.2 += 1,
                }
            }
        }

        let mut launched = Vec::new();
        let mut deprecated = Vec::new();
        let mut dropped = Vec::new();
        for t in &self.inner.schema.tables {
            if t.created_at.is_some_and(|c| c > from_ts && c <= to_ts) {
                launched.push(t.name.clone());
            }
            if t.deprecated_at.is_some_and(|d| d > from_ts && d <= to_ts) {
                deprecated.push(t.name.clone());
            }
            if t.dropped_at.is_some_and(|d| d > from_ts && d <= to_ts) {
                dropped.push(t.name.clone());
            }
        }

        let tables_json: Vec<serde_json::Value> = per_table
            .into_iter()
            .map(|(table, (inserts, updates, deletes))| {
                json!({
                    "table": table,
                    "inserts": inserts,
                    "updates": updates,
                    "deletes": deletes,
                    "net_rows": inserts as i64 - deletes as i64,
                })
            })
            .collect();

        let from_day = from_ts.days_since(self.inner.start);
        let to_day = to_ts.days_since(self.inner.start);
        let beats: Vec<serde_json::Value> = self
            .inner
            .config
            .get("narrative")
            .and_then(|n| n.get("beats"))
            .and_then(serde_json::Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter(|b| {
                        b.get("day")
                            .and_then(serde_json::Value::as_f64)
                            .is_some_and(|d| d > from_day && d <= to_day)
                    })
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();

        let payload = json!({
            "from_as_of": from_ts.to_iso(),
            "to_as_of": to_ts.to_iso(),
            "tables": tables_json,
            "launched_tables": launched,
            "deprecated_tables": deprecated,
            "dropped_tables": dropped,
            "beats": beats,
        });
        serde_json::to_string(&payload).map_err(to_py_err)
    }
}

#[pymethods]
impl PySnapshot {
    #[getter]
    fn as_of_iso(&self) -> String {
        self.as_of.to_iso()
    }

    fn schema_json(&self) -> String {
        self.visible_schema.to_json()
    }

    fn table_names(&self) -> Vec<String> {
        self.batches.iter().map(|(name, _)| name.clone()).collect()
    }

    fn table_ipc<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyBytes>> {
        let Some((_, batch)) = self.batches.iter().find(|(n, _)| n == name) else {
            return Err(PyValueError::new_err(format!("Table '{name}' does not exist in snapshot")));
        };
        let bytes = batch_to_ipc(batch).map_err(to_py_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (path, overwrite = false))]
    fn materialize(&self, py: Python<'_>, path: &str, overwrite: bool) -> PyResult<()> {
        let path_owned = path.to_owned();
        let world = Arc::clone(&self.world);
        let as_of = self.as_of;
        py.detach(|| {
            materialize_events(&world.events, &world.schema, as_of, Path::new(&path_owned), overwrite)
                .map(|_| ())
        })
        .map_err(to_py_err)
    }
}

/// Generate a synthetic relational warehouse world in memory.
#[pyfunction]
#[pyo3(signature = (seed = 1, tables = None, days = 180.0, start = None))]
fn generate(
    py: Python<'_>,
    seed: u64,
    tables: Option<usize>,
    days: f64,
    start: Option<&str>,
) -> PyResult<PyWorld> {
    let start_ts = match start {
        Some(iso) => Ts::parse(iso).map_err(to_py_err)?,
        None => default_start(),
    };
    let result = py
        .detach(|| {
            let opts =
                GenerateOptions { n_tables: tables, start: start_ts, days, ..GenerateOptions::default() };
            rust_generate(seed, &opts)
        })
        .map_err(to_py_err)?;

    Ok(PyWorld {
        inner: Arc::new(WorldData {
            generator: result.generator,
            seed: result.seed,
            domain: result.schema.domain.clone(),
            start: result.start,
            end: result.end,
            schema: result.schema,
            events: result.events,
            config: result.config,
            latents: result.latents,
        }),
    })
}

#[pymodule]
fn _simhouse(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyWorld>()?;
    m.add_class::<PySnapshot>()?;
    m.add_function(wrap_pyfunction!(generate, m)?)?;
    Ok(())
}
