use std::collections::BTreeMap;

use crate::store::event::Event;
use crate::store::schema::{Schema, Value};
use crate::time::Ts;

/// Hidden generative parameters of one kind of row (never exposed to agents).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LatentTable {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Value>>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Latents(pub BTreeMap<String, LatentTable>);

impl Latents {
    /// Append a row; the first row of `name` fixes its columns.
    pub fn add(&mut self, name: &str, columns: &[impl AsRef<str>], values: Vec<Value>) {
        let table = self.0.entry(name.to_owned()).or_insert_with(|| LatentTable {
            columns: columns.iter().map(|c| c.as_ref().to_owned()).collect(),
            rows: Vec::new(),
        });
        debug_assert!(table.columns.iter().map(String::as_str).eq(columns.iter().map(AsRef::as_ref)));
        table.rows.push(values);
    }
}

impl LatentTable {
    /// Position of a column.
    #[must_use]
    pub fn index(&self, column: &str) -> Option<usize> {
        self.columns.iter().position(|c| c == column)
    }
}

/// One simulated world: public schema, full event history, and generator metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct SimulationResult {
    pub generator: String,
    pub schema: Schema,
    pub config: serde_json::Value,
    pub seed: u64,
    pub start: Ts,
    pub end: Ts,
    pub events: Vec<Event>,
    pub latents: Latents,
}

impl SimulationResult {
    #[must_use]
    pub fn domain(&self) -> &str {
        &self.schema.domain
    }
}
