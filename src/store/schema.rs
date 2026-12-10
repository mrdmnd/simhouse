//! Public relational schema: tables, typed columns, primary keys, and foreign keys.
//!
//! This is the data dictionary an agent sees. It deliberately contains nothing about the
//! generating process (latent parameters, dynamics, table roles).

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{Result, invalid};
use crate::time::Ts;

pub const META_PREFIX: &str = "_";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ColumnType {
    Int,
    Float,
    String,
    Bool,
    Timestamp,
}

/// One cell.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
    Ts(Ts),
}

impl Value {
    /// Numeric value of an `Int` or `Float` cell.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(x) => Some(*x as f64),
            Value::Float(x) => Some(*x),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(x) => Some(*x),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_ts(&self) -> Option<Ts> {
        match self {
            Value::Ts(t) => Some(*t),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    /// Whether the cell may be stored in a column of `dtype` (`Null` fits every type).
    #[must_use]
    pub fn fits(&self, dtype: ColumnType) -> bool {
        matches!(
            (self, dtype),
            (Value::Null, _)
                | (Value::Int(_), ColumnType::Int)
                | (Value::Float(_), ColumnType::Float)
                | (Value::Str(_), ColumnType::String)
                | (Value::Bool(_), ColumnType::Bool)
                | (Value::Ts(_), ColumnType::Timestamp)
        )
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Null => f.write_str("NULL"),
            Value::Int(x) => write!(f, "{x}"),
            Value::Float(x) => write!(f, "{x}"),
            Value::Str(s) => f.write_str(s),
            Value::Bool(b) => write!(f, "{b}"),
            Value::Ts(t) => write!(f, "{t}"),
        }
    }
}

impl From<&str> for Value {
    fn from(s: &str) -> Value {
        Value::Str(s.to_owned())
    }
}

impl From<String> for Value {
    fn from(s: String) -> Value {
        Value::Str(s)
    }
}

impl From<i64> for Value {
    fn from(x: i64) -> Value {
        Value::Int(x)
    }
}

impl From<f64> for Value {
    fn from(x: f64) -> Value {
        Value::Float(x)
    }
}

impl From<bool> for Value {
    fn from(b: bool) -> Value {
        Value::Bool(b)
    }
}

impl From<Ts> for Value {
    fn from(t: Ts) -> Value {
        Value::Ts(t)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Column {
    pub name: String,
    pub dtype: ColumnType,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub mutable: bool,
    #[serde(default)]
    pub nullable: bool,
}

impl Column {
    #[must_use]
    pub fn new(name: impl Into<String>, dtype: ColumnType, description: impl Into<String>) -> Self {
        Column { name: name.into(), dtype, description: description.into(), mutable: false, nullable: false }
    }

    #[must_use]
    pub fn mutable(mut self) -> Self {
        self.mutable = true;
        self
    }

    /// This column followed by its announcement companions: `scheduled_<name>` (the announced
    /// value) and `<name>_effective_at` (when it takes effect), both NULL while nothing is pending.
    #[must_use]
    pub fn with_announcements(self) -> [Column; 3] {
        let scheduled = Column {
            name: scheduled_name(&self.name),
            dtype: self.dtype,
            description: format!("Announced future value of {}, if any.", self.name),
            mutable: true,
            nullable: true,
        };
        let effective = Column {
            name: effective_name(&self.name),
            dtype: ColumnType::Timestamp,
            description: format!("When the announced {} takes effect, if any.", self.name),
            mutable: true,
            nullable: true,
        };
        [self, scheduled, effective]
    }
}

/// Name of the column holding the announced future value of `column`.
#[must_use]
pub fn scheduled_name(column: &str) -> String {
    format!("scheduled_{column}")
}

/// Name of the column holding when the announced value of `column` takes effect.
#[must_use]
pub fn effective_name(column: &str) -> String {
    format!("{column}_effective_at")
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForeignKey {
    pub column: String,
    pub references: String,
}

/// Lifecycle stage of a [`Table`] at a point in time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TableLifecycle {
    /// Reserved for a future `created_at` launch; omitted from snapshots.
    NotYetLaunched,
    /// Live table accepting new inserts, snapshots, and updates.
    #[default]
    Active,
    /// Frozen/deprecated table: no new arrivals, existing rows remain readable.
    Deprecated,
    /// Dropped table: excluded from subsequent snapshots and events.
    Dropped,
}

impl TableLifecycle {
    #[must_use]
    pub fn accepts_new_rows(self) -> bool {
        self == TableLifecycle::Active
    }

    #[must_use]
    pub fn is_present(self) -> bool {
        matches!(self, TableLifecycle::Active | TableLifecycle::Deprecated)
    }
}

/// One table. `pkey` is an INT column whose value is the simulator's row id.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Table {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub pkey: String,
    pub time_col: Option<String>,
    pub columns: Vec<Column>,
    #[serde(default)]
    pub foreign_keys: Vec<ForeignKey>,
    /// Timestamp when this table was introduced (`None` = existed at simulation start).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<Ts>,
    /// Timestamp when new writes to this table were frozen (`None` = never deprecated).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deprecated_at: Option<Ts>,
    /// Timestamp when this table was dropped from the database (`None` = never dropped).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dropped_at: Option<Ts>,
}

impl Table {
    /// Lifecycle state of this table at `as_of`.
    #[must_use]
    pub fn lifecycle_at(&self, as_of: Ts) -> TableLifecycle {
        if self.created_at.is_some_and(|t| as_of < t) {
            TableLifecycle::NotYetLaunched
        } else if self.dropped_at.is_some_and(|t| as_of >= t) {
            TableLifecycle::Dropped
        } else if self.deprecated_at.is_some_and(|t| as_of >= t) {
            TableLifecycle::Deprecated
        } else {
            TableLifecycle::Active
        }
    }

    /// Whether this table exists in the database at `as_of`.
    #[must_use]
    pub fn exists_at(&self, as_of: Ts) -> bool {
        self.lifecycle_at(as_of).is_present()
    }

    #[must_use]
    pub fn is_foreign_key(&self, col_name: &str) -> bool {
        self.foreign_keys.iter().any(|fk| fk.column == col_name)
    }

    /// Whether `col_name` is a `scheduled_<base>` or `<base>_effective_at` announcement companion.
    #[must_use]
    pub fn is_companion(&self, col_name: &str) -> bool {
        (0..self.columns.len()).any(|i| {
            self.announcement_indices(i)
                .is_some_and(|(s, e)| self.columns[s].name == col_name || self.columns[e].name == col_name)
        })
    }

    /// Whether `col_name` is a key, timestamp/SCD metadata, or announcement companion column.
    #[must_use]
    pub fn is_structural_or_key(&self, col_name: &str) -> bool {
        col_name == self.pkey
            || self.time_col.as_deref() == Some(col_name)
            || self.is_foreign_key(col_name)
            || self.is_companion(col_name)
            || matches!(col_name, "entity_key" | "valid_from" | "valid_to" | "is_current" | "updated_at")
    }

    pub fn validate(&self) -> Result<()> {
        let mut seen = std::collections::HashSet::new();
        for c in &self.columns {
            if !seen.insert(c.name.as_str()) {
                return invalid(format!("Table {} has duplicate column {}", self.name, c.name));
            }
            if c.name.starts_with(META_PREFIX) {
                return invalid(format!(
                    "Column {}.{} uses reserved prefix {META_PREFIX:?}",
                    self.name, c.name
                ));
            }
        }
        let pk = self.column(&self.pkey)?;
        if pk.dtype != ColumnType::Int || pk.mutable || pk.nullable {
            return invalid(format!(
                "Primary key {}.{} must be a non-null, immutable INT",
                self.name, self.pkey
            ));
        }
        for fk in &self.foreign_keys {
            if self.column(&fk.column)?.mutable {
                return invalid(format!("Foreign key {}.{} must be immutable", self.name, fk.column));
            }
        }
        if let Some(time_col) = &self.time_col {
            let tc = self.column(time_col)?;
            if tc.dtype != ColumnType::Timestamp || tc.mutable {
                return invalid(format!(
                    "Time column {}.{time_col} must be an immutable TIMESTAMP",
                    self.name
                ));
            }
        }
        if let (Some(c), Some(d)) = (self.created_at, self.deprecated_at)
            && d < c
        {
            return invalid(format!("Table {} deprecated_at ({d}) precedes created_at ({c})", self.name));
        }
        if let (Some(c), Some(r)) = (self.created_at, self.dropped_at)
            && r < c
        {
            return invalid(format!("Table {} dropped_at ({r}) precedes created_at ({c})", self.name));
        }
        if let (Some(d), Some(r)) = (self.deprecated_at, self.dropped_at)
            && r < d
        {
            return invalid(format!("Table {} dropped_at ({r}) precedes deprecated_at ({d})", self.name));
        }
        Ok(())
    }

    pub fn column(&self, name: &str) -> Result<&Column> {
        self.columns
            .iter()
            .find(|c| c.name == name)
            .map_or_else(|| invalid(format!("Table {} has no column {name}", self.name)), Ok)
    }

    /// Position of column `name` in every row of this table.
    pub fn index(&self, name: &str) -> Result<usize> {
        self.columns
            .iter()
            .position(|c| c.name == name)
            .map_or_else(|| invalid(format!("Table {} has no column {name}", self.name)), Ok)
    }

    #[must_use]
    pub fn pkey_index(&self) -> usize {
        self.index(&self.pkey).expect("validated primary key")
    }

    #[must_use]
    pub fn time_index(&self) -> Option<usize> {
        self.time_col.as_deref().map(|c| self.index(c).expect("validated time column"))
    }

    /// Positions of the (`scheduled_*`, `*_effective_at`) companions of column `col`, if present.
    #[must_use]
    pub fn announcement_indices(&self, col: usize) -> Option<(usize, usize)> {
        let name = &self.columns.get(col)?.name;
        Some((self.index(&scheduled_name(name)).ok()?, self.index(&effective_name(name)).ok()?))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Schema {
    pub domain: String,
    pub tables: Vec<Table>,
}

impl Schema {
    pub fn new(domain: impl Into<String>, tables: Vec<Table>) -> Result<Schema> {
        let schema = Schema { domain: domain.into(), tables };
        schema.validate()?;
        Ok(schema)
    }

    pub fn validate(&self) -> Result<()> {
        let mut seen = std::collections::HashSet::new();
        for table in &self.tables {
            table.validate()?;
            if !seen.insert(table.name.as_str()) {
                return invalid(format!("Schema has duplicate table {}", table.name));
            }
        }
        for table in &self.tables {
            for fk in &table.foreign_keys {
                if !self.tables.iter().any(|t| t.name == fk.references) {
                    return invalid(format!(
                        "Foreign key {}.{} references unknown table {}",
                        table.name, fk.column, fk.references
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn table(&self, name: &str) -> Result<&Table> {
        self.tables
            .iter()
            .find(|t| t.name == name)
            .map_or_else(|| invalid(format!("Schema has no table {name}")), Ok)
    }

    pub fn table_index(&self, name: &str) -> Result<usize> {
        self.tables
            .iter()
            .position(|t| t.name == name)
            .map_or_else(|| invalid(format!("Schema has no table {name}")), Ok)
    }

    /// Point-in-time view of the schema as of `as_of`, containing only tables that exist at
    /// `as_of` and stripping any future lifecycle timestamps (`deprecated_at > as_of`, `dropped_at`)
    /// so materialized snapshots never leak future schema changes.
    #[must_use]
    pub fn at(&self, as_of: Ts) -> Schema {
        let visible_names: std::collections::HashSet<&str> =
            self.tables.iter().filter(|t| t.exists_at(as_of)).map(|t| t.name.as_str()).collect();
        let tables = self
            .tables
            .iter()
            .filter(|t| t.exists_at(as_of))
            .map(|t| Table {
                name: t.name.clone(),
                description: t.description.clone(),
                pkey: t.pkey.clone(),
                time_col: t.time_col.clone(),
                columns: t.columns.clone(),
                foreign_keys: t
                    .foreign_keys
                    .iter()
                    .filter(|fk| visible_names.contains(fk.references.as_str()))
                    .cloned()
                    .collect(),
                created_at: t.created_at.filter(|&c| c <= as_of),
                deprecated_at: t.deprecated_at.filter(|&d| d <= as_of),
                dropped_at: None,
            })
            .collect();
        Schema { domain: self.domain.clone(), tables }
    }

    #[must_use]
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("schema serializes")
    }

    pub fn from_json(text: &str) -> Result<Schema> {
        let schema: Schema = serde_json::from_str(text)?;
        schema.validate()?;
        Ok(schema)
    }
}
