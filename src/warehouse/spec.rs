//! Warehouse world specification types, schema rendering, calibration, and column/scope queries.

use std::collections::{HashMap, HashSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::causal::rates::TemporalPattern;
use crate::causal::readout::{FeatureKind, Readout};
use crate::causal::scm::{NodeRole, SELF, Source, TIME, TableScm, WORLD, WORLD_FACTORS};
use crate::error::{Result, invalid};
use crate::rng::Rng;
use crate::store::schema::{Column, ColumnType, ForeignKey, Schema, Table, Value};
use crate::time::{DAYS_PER_YEAR, Ts};
use crate::warehouse::graphs::GraphPrior;
use crate::warehouse::prior::{WidthByRole, WidthPrior};

pub const RANDOM_GENERATOR: &str = "random";
pub const RANDOM_DOMAIN: &str = "random";
pub const TIME_COL: &str = "created_at";
pub const UPDATED_AT_COL: &str = "updated_at";
pub const ENTITY_KEY_COL: &str = "entity_key";
pub const VALID_FROM_COL: &str = "valid_from";
pub const VALID_TO_COL: &str = "valid_to";
pub const IS_CURRENT_COL: &str = "is_current";
pub const DISPLAY_NAME_COL: &str = "display_name";
pub const STATUS_COL: &str = "status";
pub const LEVEL_COL: &str = "level";
pub const ENTITY_STATUSES: [&str; 2] = ["active", "inactive"];
pub const ACTIVITY_STATUSES: [&str; 3] = ["pending", "done", "failed"];

pub const PROPENSITY: &str = "@propensity";
pub const HAZARD: &str = "@hazard";
pub const DRIFT: &str = "@drift";
pub const FAILURE: &str = "@failure";

/// Warehouse table role governing lifecycle, arrival mechanics, FK connectivity, and width prior.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// Static reference / dimension lookup table populated at bootstrap (`rows_per_day == 0`).
    Lookup,
    /// Core business entity / slowly-changing dimension with optional status and level drift.
    Entity,
    /// Many-to-many association / junction table referencing `>= 2` parent entities.
    Bridge,
    /// Transactional / operational fact table with optional lifecycle, restatements, and deletes.
    Activity,
    /// High-volume append-only telemetry / event stream (no status lifecycle or restatements).
    EventStream,
    /// Periodic point-in-time state snapshot table over one parent entity.
    Snapshot,
    /// Unreferenced / isolated staging, raw, or archive clutter table (0 FKs).
    Staging,
}

impl Role {
    pub const ALL: [Role; 7] = [
        Role::Lookup,
        Role::Entity,
        Role::Bridge,
        Role::Activity,
        Role::EventStream,
        Role::Snapshot,
        Role::Staging,
    ];

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Role::Lookup => "lookup",
            Role::Entity => "entity",
            Role::Bridge => "bridge",
            Role::Activity => "activity",
            Role::EventStream => "event_stream",
            Role::Snapshot => "snapshot",
            Role::Staging => "staging",
        }
    }

    /// Whether tables of this role serve as primary FK parents in the schema core.
    #[must_use]
    pub fn is_parent_role(self) -> bool {
        matches!(self, Role::Lookup | Role::Entity)
    }

    /// Role-conditioned width distribution from a [`WidthByRole`] prior.
    #[must_use]
    pub fn width_prior(self, widths: &WidthByRole) -> &WidthPrior {
        match self {
            Role::Lookup => &widths.lookup,
            Role::Entity => &widths.entity,
            Role::Bridge => &widths.bridge,
            Role::Activity => &widths.activity,
            Role::EventStream => &widths.event_stream,
            Role::Snapshot => &widths.snapshot,
            Role::Staging => &widths.staging,
        }
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Slowly-changing dimension behavior for [`Role::Entity`] tables.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScdType {
    /// No periodic attribute updates beyond lifecycle status / level drift.
    #[default]
    None,
    /// SCD Type 1: periodic in-place updates on mutable attributes plus an `updated_at` timestamp.
    Type1,
    /// SCD Type 2: versioned rows with natural `entity_key`, `valid_from`, `valid_to`, and
    /// `is_current`; updates close the prior version and insert a new current version row.
    Type2,
}

impl ScdType {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            ScdType::None => "none",
            ScdType::Type1 => "type1",
            ScdType::Type2 => "type2",
        }
    }
}

/// Cardinality of a foreign-key link from child to parent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkCardinality {
    /// Standard many-to-one foreign key (many child rows may reference the same parent row).
    #[default]
    ManyToOne,
    /// 1:1 extension / sidecar foreign key (each parent row is referenced at most once).
    OneToOne,
}

/// Kind of an independent (non-causal) noise or plumbing column that brings tables to realistic
/// warehouse width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoiseColumnKind {
    Numeric,
    Amount,
    Count,
    Category,
    Code,
    Flag,
    Timestamp,
}

impl From<FeatureKind> for NoiseColumnKind {
    fn from(kind: FeatureKind) -> Self {
        match kind {
            FeatureKind::Numeric => NoiseColumnKind::Numeric,
            FeatureKind::Amount => NoiseColumnKind::Amount,
            FeatureKind::Count => NoiseColumnKind::Count,
            FeatureKind::Category => NoiseColumnKind::Category,
            FeatureKind::Flag => NoiseColumnKind::Flag,
        }
    }
}

impl NoiseColumnKind {
    pub const ALL: [NoiseColumnKind; 7] = [
        NoiseColumnKind::Numeric,
        NoiseColumnKind::Amount,
        NoiseColumnKind::Count,
        NoiseColumnKind::Category,
        NoiseColumnKind::Code,
        NoiseColumnKind::Flag,
        NoiseColumnKind::Timestamp,
    ];

    /// Matching causal [`FeatureKind`], or `None` for noise-only kinds (`Code`, `Timestamp`).
    #[must_use]
    pub fn as_feature_kind(self) -> Option<FeatureKind> {
        match self {
            NoiseColumnKind::Numeric => Some(FeatureKind::Numeric),
            NoiseColumnKind::Amount => Some(FeatureKind::Amount),
            NoiseColumnKind::Count => Some(FeatureKind::Count),
            NoiseColumnKind::Category => Some(FeatureKind::Category),
            NoiseColumnKind::Flag => Some(FeatureKind::Flag),
            NoiseColumnKind::Code | NoiseColumnKind::Timestamp => None,
        }
    }

    #[must_use]
    pub fn dtype(self) -> ColumnType {
        match self {
            NoiseColumnKind::Code => ColumnType::String,
            NoiseColumnKind::Timestamp => ColumnType::Timestamp,
            _ => self.as_feature_kind().expect("feature-backed noise kind").dtype(),
        }
    }

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            NoiseColumnKind::Code => "code",
            NoiseColumnKind::Timestamp => "timestamp",
            _ => self.as_feature_kind().expect("feature-backed noise kind").as_str(),
        }
    }

    #[must_use]
    pub fn prefix(self) -> &'static str {
        match self {
            NoiseColumnKind::Code => "code",
            NoiseColumnKind::Timestamp => "ts",
            _ => self.as_feature_kind().expect("feature-backed noise kind").prefix(),
        }
    }

    #[must_use]
    pub fn description(self) -> &'static str {
        match self {
            NoiseColumnKind::Numeric => "independent numeric attribute",
            NoiseColumnKind::Amount => "independent positive amount",
            NoiseColumnKind::Count => "independent non-negative count",
            NoiseColumnKind::Category => "independent categorical attribute",
            NoiseColumnKind::Code => "high-cardinality string attribute or code",
            NoiseColumnKind::Flag => "independent boolean flag",
            NoiseColumnKind::Timestamp => "auxiliary timestamp",
        }
    }
}

/// An independent (non-causal) column attached to a table for realistic warehouse width, type mix,
/// auxiliary timestamps, and missingness.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NoiseColumnSpec {
    pub name: String,
    pub kind: NoiseColumnKind,
    #[serde(default)]
    pub null_prob: f64,
    #[serde(default)]
    pub cardinality: usize,
    pub readout: Readout,
    #[serde(default)]
    pub time_offset_mean_days: f64,
}

impl NoiseColumnSpec {
    #[must_use]
    pub fn column(&self) -> Column {
        let mut col = Column::new(&self.name, self.kind.dtype(), self.kind.description());
        col.nullable = self.null_prob > 0.0;
        col
    }

    /// Sample one power-law-skewed code bucket (`1..=cardinality`) as `"code_NNNN"`.
    pub(crate) fn sample_code_index(cardinality: usize, rng: &mut Rng) -> usize {
        let pool = cardinality.max(1);
        ((rng.random().powi(2) * pool as f64) as usize).min(pool - 1)
    }

    #[must_use]
    pub(crate) fn format_code(zero_based_idx: usize) -> String {
        format!("code_{:04}", zero_based_idx + 1)
    }

    pub fn value(&self, rng: &mut Rng, now: Ts) -> Value {
        if self.null_prob > 0.0 && rng.random() < self.null_prob {
            return Value::Null;
        }
        match self.kind {
            NoiseColumnKind::Code => {
                Value::Str(Self::format_code(Self::sample_code_index(self.cardinality, rng)))
            }
            NoiseColumnKind::Timestamp => {
                let lag_days = rng.exponential(self.time_offset_mean_days.max(0.01));
                Value::Ts(now.plus_days(-lag_days))
            }
            _ => {
                let z = rng.standard_normal();
                self.readout.value(rng, z)
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RandomParams {
    pub deactivations_per_year: f64,
    pub deactivation_notice_prob: f64,
    pub deactivation_notice_mean_days: f64,
    pub failure_hazard_boost: f64,
    pub level_changes_per_year: f64,
    pub level_volatility: f64,
    pub level_announce_prob: f64,
    pub level_notice_mean_days: f64,
    /// Mean SCD attribute updates per entity per year (for `ScdType::Type1` / `ScdType::Type2`).
    #[serde(default = "default_dim_updates_per_year")]
    pub dim_updates_per_year: f64,
    /// Probability an SCD dimension update mutates a causal feature (vs. a noise attribute).
    #[serde(default = "default_dim_causal_update_prob")]
    pub dim_causal_update_prob: f64,
    pub resolve_mean_days: f64,
    pub base_failure_prob: f64,
    pub hard_delete_prob: f64,
    pub restate_prob: f64,
    pub restate_delay_mean_days: f64,
    pub late_record_prob: f64,
    pub late_record_mean_days: f64,
}

fn default_dim_updates_per_year() -> f64 {
    2.5
}
fn default_dim_causal_update_prob() -> f64 {
    0.55
}

impl Default for RandomParams {
    fn default() -> Self {
        RandomParams {
            deactivations_per_year: 0.8,
            deactivation_notice_prob: 0.3,
            deactivation_notice_mean_days: 21.0,
            failure_hazard_boost: 0.3,
            level_changes_per_year: 4.0,
            level_volatility: 0.1,
            level_announce_prob: 0.3,
            level_notice_mean_days: 14.0,
            dim_updates_per_year: default_dim_updates_per_year(),
            dim_causal_update_prob: default_dim_causal_update_prob(),
            resolve_mean_days: 2.0,
            base_failure_prob: 0.08,
            hard_delete_prob: 0.3,
            restate_prob: 0.04,
            restate_delay_mean_days: 10.0,
            late_record_prob: 0.1,
            late_record_mean_days: 3.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeatureSpec {
    pub name: String,
    pub kind: FeatureKind,
    pub n_categories: usize,
    pub readout: Readout,
    /// Per-row `NULL` probability (`0.0` = non-nullable).
    #[serde(default)]
    pub null_prob: f64,
}

impl FeatureSpec {
    #[must_use]
    pub fn column(&self) -> Column {
        let description = match self.kind {
            FeatureKind::Numeric => "numeric attribute",
            FeatureKind::Amount => "positive amount",
            FeatureKind::Count => "non-negative count",
            FeatureKind::Category => "ordinal category (A lowest)",
            FeatureKind::Flag => "boolean flag",
        };
        let mut col = Column::new(&self.name, self.kind.dtype(), description);
        col.nullable = self.null_prob > 0.0;
        col
    }
}

/// One foreign key. Block maps translate the anchor's block (the new row's own block for the
/// first key, the first parent's block for the rest) into a target block in the parent's layout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinkSpec {
    pub parent: String,
    /// Concrete FK column name (defaults to `<parent>_id` when empty).
    #[serde(default)]
    pub column: String,
    /// Scope name inside [`TableScm`] `Source`s (defaults to `parent` when empty).
    #[serde(default)]
    pub alias: String,
    #[serde(default)]
    pub cardinality: LinkCardinality,
    /// Per-row `NULL` probability for nullable foreign keys (`0.0` = NOT NULL).
    #[serde(default)]
    pub null_prob: f64,
    /// Whether this link references an earlier row of the same table (hierarchy / parent FK).
    #[serde(default)]
    pub self_ref: bool,
    pub stay_top: f64,
    pub stay_sub: f64,
    pub propensity_power: f64,
    pub elasticity: f64,
    pub top_map: Vec<usize>,
    pub sub_map: Vec<usize>,
}

impl LinkSpec {
    #[must_use]
    pub fn column_name(&self) -> String {
        if self.column.is_empty() { TableSpec::fk(&self.parent) } else { self.column.clone() }
    }

    #[must_use]
    pub fn scope_name(&self) -> &str {
        if self.alias.is_empty() { self.parent.as_str() } else { self.alias.as_str() }
    }

    /// Human-readable FK column description referencing `parent_table`.
    #[must_use]
    pub fn describe_fk(&self, parent_table: &str) -> String {
        let mut desc = format!("references {parent_table}.{}", TableSpec::fk(parent_table));
        if self.self_ref {
            desc.push_str(" (self-referential hierarchy)");
        } else if self.cardinality == LinkCardinality::OneToOne {
            desc.push_str(" (1:1)");
        }
        if self.null_prob > 0.0 {
            desc.push_str(" (nullable)");
        }
        desc
    }
}

/// Optional schema-evolution role assigned to a candidate table in narrative worlds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TableEvolutionHint {
    /// Standalone new feature/product/telemetry table kept dormant until its `LaunchTable` beat.
    LaunchCandidate,
    /// Next-generation successor table replacing `replaces` via `MigrateTable`.
    SuccessorOf { replaces: String },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TableSpec {
    pub name: String,
    pub role: Role,
    pub links: Vec<LinkSpec>,
    pub features: Vec<FeatureSpec>,
    /// Independent noise / auxiliary columns bringing the table to realistic warehouse width.
    #[serde(default)]
    pub noise_columns: Vec<NoiseColumnSpec>,
    pub hidden: Vec<String>,
    pub initial_rows: usize,
    pub rows_per_day: f64,
    /// For [`Role::Snapshot`] tables: periodic cadence in days between snapshots.
    #[serde(default)]
    pub snapshot_cadence_days: Option<f64>,
    /// For [`Role::Snapshot`] tables: fraction of live parent rows sampled per snapshot tick.
    #[serde(default)]
    pub snapshot_sample_frac: f64,
    pub rate_pattern: TemporalPattern,
    pub time_patterns: Vec<TemporalPattern>,
    /// Whether the table carries a human-readable `display_name` column (`Lookup` and `Entity`
    /// tables under realistic warehouse priors).
    #[serde(default)]
    pub has_display_name: bool,
    /// Slowly-changing dimension behavior (`Type1` in-place updates or `Type2` versioned rows).
    #[serde(default)]
    pub scd_type: ScdType,
    pub has_status: bool,
    pub level_readout: Option<Readout>,
    pub top_weights: Vec<f64>,
    pub sub_weights: Vec<f64>,
    pub scm: TableScm,
    /// Optional schema-evolution lineage hint for narrative-planned worlds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evolution_hint: Option<TableEvolutionHint>,
}

impl TableSpec {
    #[must_use]
    pub fn pkey(&self) -> String {
        format!("{}_id", self.name)
    }

    #[must_use]
    pub fn fk(parent: &str) -> String {
        format!("{parent}_id")
    }

    #[must_use]
    pub fn has_level(&self) -> bool {
        self.level_readout.is_some()
    }

    /// Name of the table's immutable creation/validity timestamp column (`valid_from` for SCD-2,
    /// `created_at` otherwise).
    #[must_use]
    pub fn time_col_name(&self) -> &'static str {
        if self.scd_type == ScdType::Type2 { VALID_FROM_COL } else { TIME_COL }
    }

    /// Structural column names reserved by this table (excluding primary/foreign keys and
    /// `display_name`).
    #[must_use]
    pub fn reserved_structural_columns(&self) -> Vec<&'static str> {
        let mut out = vec![self.time_col_name()];
        if self.has_status {
            out.push(STATUS_COL);
        }
        match self.scd_type {
            ScdType::None => {}
            ScdType::Type1 => out.push(UPDATED_AT_COL),
            ScdType::Type2 => out.extend([ENTITY_KEY_COL, VALID_TO_COL, IS_CURRENT_COL]),
        }
        out
    }

    #[must_use]
    pub fn statuses(&self) -> &'static [&'static str] {
        match (self.has_status, self.role) {
            (true, Role::Entity | Role::Bridge) => &ENTITY_STATUSES,
            (true, Role::Activity) => &ACTIVITY_STATUSES,
            _ => &[],
        }
    }

    /// Internal ids of the causal columns a naming covers: features, then `level` if present.
    #[must_use]
    pub fn named_columns(&self) -> Vec<String> {
        let mut out: Vec<String> = self.features.iter().map(|f| f.name.clone()).collect();
        if self.has_level() {
            out.push(LEVEL_COL.to_owned());
        }
        out
    }

    #[must_use]
    pub fn link_by_scope(&self, scope: &str) -> Option<&LinkSpec> {
        self.links.iter().find(|l| l.scope_name() == scope)
    }

    /// Unified descriptor lookup across causal features, independent noise columns, and built-in
    /// data columns (`level`, `status`, `display_name`).
    fn data_col_info(&self, internal_col: &str) -> Option<(NoiseColumnKind, bool, bool, i32)> {
        if let Some(f) = self.features.iter().find(|f| f.name == internal_col) {
            return Some((f.kind.into(), true, f.null_prob > 0.0, f.readout.digits));
        }
        if let Some(nc) = self.noise_columns.iter().find(|nc| nc.name == internal_col) {
            return Some((nc.kind, false, nc.null_prob > 0.0, nc.readout.digits));
        }
        match internal_col {
            LEVEL_COL if self.has_level() => Some((
                NoiseColumnKind::Amount,
                true,
                false,
                self.level_readout.as_ref().map_or(2, |r| r.digits),
            )),
            STATUS_COL if self.has_status => Some((NoiseColumnKind::Category, false, false, 0)),
            DISPLAY_NAME_COL if self.has_display_name => Some((NoiseColumnKind::Code, false, false, 0)),
            _ => None,
        }
    }

    #[must_use]
    pub fn is_categorical(&self, internal_col: &str) -> bool {
        self.data_col_info(internal_col).is_some_and(|(k, ..)| k == NoiseColumnKind::Category)
    }

    #[must_use]
    pub fn is_nullable_data_col(&self, internal_col: &str) -> bool {
        self.data_col_info(internal_col).is_some_and(|(_, _, nullable, _)| nullable)
    }

    #[must_use]
    pub fn is_numeric_feature(&self, internal_col: &str) -> bool {
        internal_col != LEVEL_COL
            && self.data_col_info(internal_col).is_some_and(|(k, causal, ..)| {
                causal && matches!(k, NoiseColumnKind::Numeric | NoiseColumnKind::Amount)
            })
    }

    #[must_use]
    pub fn is_numeric_data_col(&self, internal_col: &str) -> bool {
        internal_col != LEVEL_COL
            && self
                .data_col_info(internal_col)
                .is_some_and(|(k, ..)| matches!(k, NoiseColumnKind::Numeric | NoiseColumnKind::Amount))
    }

    /// True iff the column is guaranteed non-negative (`Amount`, `Count`, or entity `level`).
    #[must_use]
    pub fn is_non_negative_numeric_col(&self, internal_col: &str) -> bool {
        self.data_col_info(internal_col)
            .is_some_and(|(k, ..)| matches!(k, NoiseColumnKind::Amount | NoiseColumnKind::Count))
    }

    #[must_use]
    pub fn is_aux_timestamp_col(&self, internal_col: &str) -> bool {
        self.data_col_info(internal_col).is_some_and(|(k, ..)| k == NoiseColumnKind::Timestamp)
    }

    #[must_use]
    pub fn is_string_name_col(&self, internal_col: &str) -> bool {
        self.data_col_info(internal_col).is_some_and(|(k, ..)| k == NoiseColumnKind::Code)
    }

    #[must_use]
    pub fn column_digits(&self, internal_col: &str) -> i32 {
        self.data_col_info(internal_col).map_or(2, |(.., digits)| digits)
    }

    #[must_use]
    pub fn table(&self) -> Table {
        let time_col = self.time_col_name();
        let mut columns = vec![Column::new(self.pkey(), ColumnType::Int, "primary key")];
        match self.scd_type {
            ScdType::None => {
                columns.push(Column::new(TIME_COL, ColumnType::Timestamp, "creation time"));
            }
            ScdType::Type1 => {
                columns.push(Column::new(TIME_COL, ColumnType::Timestamp, "creation time"));
                columns
                    .push(Column::new(UPDATED_AT_COL, ColumnType::Timestamp, "last update time").mutable());
            }
            ScdType::Type2 => {
                columns.push(Column::new(
                    ENTITY_KEY_COL,
                    ColumnType::Int,
                    "stable natural entity key shared across versions",
                ));
                columns.push(Column::new(
                    VALID_FROM_COL,
                    ColumnType::Timestamp,
                    "version effective start time",
                ));
                let mut valid_to = Column::new(
                    VALID_TO_COL,
                    ColumnType::Timestamp,
                    "version effective end time (NULL if current)",
                )
                .mutable();
                valid_to.nullable = true;
                columns.push(valid_to);
                columns.push(
                    Column::new(
                        IS_CURRENT_COL,
                        ColumnType::Bool,
                        "whether this row is the active current version",
                    )
                    .mutable(),
                );
            }
        }
        if self.has_display_name {
            columns.push(Column::new(DISPLAY_NAME_COL, ColumnType::String, "human-readable name or label"));
        }
        for link in &self.links {
            let mut col = Column::new(link.column_name(), ColumnType::Int, link.describe_fk(&link.parent));
            col.nullable = link.null_prob > 0.0;
            columns.push(col);
        }
        let scd1_mutable = self.scd_type == ScdType::Type1;
        columns.extend(
            self.features
                .iter()
                .map(FeatureSpec::column)
                .chain(self.noise_columns.iter().map(NoiseColumnSpec::column))
                .map(|mut col| {
                    col.mutable |= scd1_mutable;
                    col
                }),
        );
        if self.has_status {
            let description = format!("one of {}", self.statuses().join(", "));
            let status = Column::new(STATUS_COL, ColumnType::String, description).mutable();
            match self.role {
                Role::Entity => columns.extend(status.with_announcements()),
                Role::Activity | Role::Bridge => columns.push(status),
                _ => {}
            }
        }
        if self.has_level() {
            columns.extend(
                Column::new(LEVEL_COL, ColumnType::Float, "current level").mutable().with_announcements(),
            );
        }
        Table {
            name: self.name.clone(),
            description: format!("{} table", self.role),
            pkey: self.pkey(),
            time_col: Some(time_col.to_owned()),
            columns,
            foreign_keys: self
                .links
                .iter()
                .map(|l| ForeignKey { column: l.column_name(), references: l.parent.clone() })
                .collect(),
            created_at: None,
            deprecated_at: None,
            dropped_at: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RandomWorldSpec {
    pub graph_prior: GraphPrior,
    pub tables: Vec<TableSpec>,
    pub params: RandomParams,
    #[serde(default)]
    pub calibrated: bool,
}

impl RandomWorldSpec {
    pub fn schema(&self) -> Result<Schema> {
        Schema::new(RANDOM_DOMAIN, self.tables.iter().map(TableSpec::table).collect())
    }

    pub fn table(&self, name: &str) -> Result<&TableSpec> {
        self.tables.iter().find(|t| t.name == name).map_or_else(|| invalid(format!("No table {name}")), Ok)
    }

    pub fn table_index(&self, name: &str) -> Result<usize> {
        self.tables
            .iter()
            .position(|t| t.name == name)
            .map_or_else(|| invalid(format!("No table {name}")), Ok)
    }

    /// Resolve a causal `scope` (`"self"`, a parent table name, or a parallel-FK alias) on `table`
    /// to its backing [`TableSpec`].
    #[must_use]
    pub fn scope_table<'a>(&'a self, table: &'a TableSpec, scope: &str) -> Option<&'a TableSpec> {
        if scope == SELF {
            return Some(table);
        }
        let parent_name = table.link_by_scope(scope).map_or(scope, |l| l.parent.as_str());
        self.tables.iter().find(|t| t.name == parent_name)
    }

    /// Resolve a scope identifier (table name or parallel-FK alias) anywhere in the spec to its
    /// backing internal table name.
    #[must_use]
    pub fn resolve_scope_table_name<'a>(&'a self, scope: &'a str) -> &'a str {
        if self.tables.iter().any(|t| t.name == scope) {
            return scope;
        }
        self.tables
            .iter()
            .flat_map(|t| &t.links)
            .find(|l| l.scope_name() == scope)
            .map_or(scope, |l| l.parent.as_str())
    }

    /// Find the owning table (`table` itself or one of its direct FK parents) of a categorical
    /// column `internal_col`.
    #[must_use]
    pub fn category_owner<'a>(&'a self, table: &'a TableSpec, internal_col: &str) -> Option<&'a TableSpec> {
        if table.is_categorical(internal_col) {
            return Some(table);
        }
        table.links.iter().find_map(|link| {
            let parent = self.tables.iter().find(|pt| pt.name == link.parent)?;
            parent.is_categorical(internal_col).then_some(parent)
        })
    }

    /// Internal names of all tables referenced by at least one non-self FK.
    #[must_use]
    pub fn referenced_tables(&self) -> HashSet<&str> {
        self.tables
            .iter()
            .flat_map(|t| t.links.iter().filter(|l| !l.self_ref).map(|l| l.parent.as_str()))
            .collect()
    }

    /// The spec with `table` swapped in by name (marked uncalibrated).
    #[must_use]
    pub fn replace_table(&self, table: &TableSpec) -> RandomWorldSpec {
        let tables = self
            .tables
            .iter()
            .map(|t| if t.name == table.name { table.clone() } else { t.clone() })
            .collect();
        RandomWorldSpec { tables, calibrated: false, ..self.clone() }
    }

    /// Fit node standardization and readout cut points through the whole schema, in order.
    pub fn calibrate(&self, rng: &mut Rng, n: usize) -> Result<RandomWorldSpec> {
        let mut samples: HashMap<&str, Vec<(String, Vec<f64>)>> = HashMap::new();
        let mut tables = Vec::with_capacity(self.tables.len());
        let std_normal_samples: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
        for table in &self.tables {
            let mut external: HashMap<String, Vec<f64>> = HashMap::new();
            let days: Vec<f64> = (0..n).map(|_| rng.uniform(0.0, DAYS_PER_YEAR)).collect();
            for (k, pattern) in table.time_patterns.iter().enumerate() {
                let key = Source::new(TIME, format!("t{k}")).key();
                external.insert(key, days.iter().map(|d| pattern.value(*d)).collect());
            }
            for &factor in &WORLD_FACTORS {
                let key = Source::new(WORLD, factor).key();
                external.insert(key, vec![0.0; n]);
            }
            for link in &table.links {
                if link.self_ref {
                    continue;
                }
                let index: Vec<usize> = (0..n).map(|_| rng.below(n)).collect();
                let present: Vec<bool> =
                    (0..n).map(|_| link.null_prob <= 0.0 || rng.random() >= link.null_prob).collect();
                let Some(parent_samples) = samples.get(link.parent.as_str()) else {
                    return invalid(format!("Table {} precedes its parent {}", table.name, link.parent));
                };
                let scope = link.scope_name();
                for (node, values) in parent_samples {
                    let key = Source::new(scope, node).key();
                    external.insert(
                        key,
                        index
                            .iter()
                            .zip(&present)
                            .map(|(&i, &ok)| if ok { values[i] } else { 0.0 })
                            .collect(),
                    );
                }
            }
            let (scm, values) = table.scm.calibrate(rng, &external, n);
            let by_name = |name: &str| &values[scm.index(name).expect("feature node exists")];
            let features = table
                .features
                .iter()
                .map(|f| FeatureSpec { readout: f.readout.calibrated(by_name(&f.name)), ..f.clone() })
                .collect();
            let noise_columns = table
                .noise_columns
                .iter()
                .map(|nc| NoiseColumnSpec {
                    readout: nc.readout.calibrated(&std_normal_samples),
                    ..nc.clone()
                })
                .collect();
            samples.insert(
                &table.name,
                scm.nodes
                    .iter()
                    .zip(&values)
                    .filter(|(node, _)| node.role != NodeRole::Behavior)
                    .map(|(node, v)| (node.name.clone(), v.clone()))
                    .collect(),
            );
            tables.push(TableSpec { features, noise_columns, scm, ..table.clone() });
        }
        Ok(RandomWorldSpec { tables, calibrated: true, ..self.clone() })
    }
}
