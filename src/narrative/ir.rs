//! The typed narrative IR executed by [`crate::sim`]: beats, interventions, selectors, and
//! envelopes, all in internal table/column/node IDs.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Narrative role of a beat, useful for episode anchor selection and browser annotations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BeatKind {
    /// Early observable footprint before a major event (e.g. fraud ring infiltration).
    Foreshadowing,
    /// Acute shock, crackdown, or inflection point.
    #[default]
    Crisis,
    /// Deliberate platform/business policy or causal regime change.
    Intervention,
    /// Persistent post-crisis structural shift.
    Aftermath,
    /// Operational / data-plumbing incident (late recording, null spike, unit bug).
    Incident,
}

impl BeatKind {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            BeatKind::Foreshadowing => "foreshadowing",
            BeatKind::Crisis => "crisis",
            BeatKind::Intervention => "intervention",
            BeatKind::Aftermath => "aftermath",
            BeatKind::Incident => "incident",
        }
    }
}

/// Temporal activation profile of an intervention, measured in `elapsed_days = now - beat.day`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Envelope {
    /// Activates immediately at `beat.day` and remains active forever.
    #[default]
    Step,
    /// Active for `[beat.day, beat.day + duration_days]`, then reverts cleanly to baseline.
    Window { duration_days: f64 },
    /// Ramps linearly from `0 -> 1` over `ramp_days`, then stays at `1.0` (permanently or until
    /// `duration_days` after `beat.day`).
    Ramp {
        ramp_days: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration_days: Option<f64>,
    },
}

impl Envelope {
    /// Activation strength in `[0.0, 1.0]` at `elapsed_days = current_day - beat_day`.
    #[must_use]
    pub fn weight(&self, elapsed_days: f64) -> f64 {
        if elapsed_days < 0.0 {
            return 0.0;
        }
        match *self {
            Envelope::Step => 1.0,
            Envelope::Window { duration_days } => {
                if duration_days > 0.0 && elapsed_days <= duration_days {
                    1.0
                } else {
                    0.0
                }
            }
            Envelope::Ramp { ramp_days, duration_days } => {
                if let Some(dur) = duration_days
                    && elapsed_days > dur
                {
                    return 0.0;
                }
                if ramp_days <= 0.0 { 1.0 } else { (elapsed_days / ramp_days).clamp(0.0, 1.0) }
            }
        }
    }

    /// Exact upper bound on [`Self::weight`] over `[start_elapsed, end_elapsed]`.
    #[must_use]
    pub fn max_over(&self, start_elapsed: f64, end_elapsed: f64) -> f64 {
        let lo = start_elapsed.min(end_elapsed);
        let hi = start_elapsed.max(end_elapsed);
        if hi < 0.0 {
            return 0.0;
        }
        match *self {
            Envelope::Step => 1.0,
            Envelope::Window { duration_days } => {
                if duration_days > 0.0 && lo <= duration_days {
                    1.0
                } else {
                    0.0
                }
            }
            Envelope::Ramp { ramp_days, duration_days } => {
                let effective_hi = match duration_days {
                    Some(dur) => {
                        if lo > dur {
                            return 0.0;
                        }
                        hi.min(dur)
                    }
                    None => hi,
                };
                if effective_hi < 0.0 {
                    return 0.0;
                }
                if ramp_days <= 0.0 { 1.0 } else { (effective_hi / ramp_days).clamp(0.0, 1.0) }
            }
        }
    }

    pub(super) fn clamped(&self) -> Envelope {
        match *self {
            Envelope::Step => Envelope::Step,
            Envelope::Window { duration_days } => {
                Envelope::Window { duration_days: duration_days.clamp(1.0, 365.0) }
            }
            Envelope::Ramp { ramp_days, duration_days } => Envelope::Ramp {
                ramp_days: ramp_days.clamp(1.0, 180.0),
                duration_days: duration_days.map(|d| d.clamp(1.0, 365.0)),
            },
        }
    }
}

/// Which rows or entities an intervention targets.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Selector {
    /// Every row in the target table.
    #[default]
    Global,
    /// Rows belonging to a specific `(top_block, optional sub_block)` cluster in `BlockPool`.
    Block {
        top_block: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sub_block: Option<usize>,
    },
    /// Rows in a named narrative cohort (or child rows referencing a member of that cohort).
    Cohort { cohort_id: String },
    /// Entities whose standardized `level` latent is above/below `z_cutoff`.
    LevelQuantile { above: bool, z_cutoff: f64 },
    /// Rows whose categorical feature/noise column matches `label` (or a parent row matching it).
    Category { column: String, label: String },
}

/// Bulk mutation operation executed by [`Intervention::MassLifecycle`] over existing rows/entities.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum LifecycleOp {
    /// Immediately deactivate matching live entities (`status -> "inactive"`).
    Deactivate,
    /// Announce deactivation `notice_days` ahead of time (`scheduled_status` / `status_effective_at`).
    AnnounceDeactivate { notice_days: f64 },
    /// Multiply `level` of matching live entities by `factor` (optionally announced ahead).
    ShiftLevel {
        factor: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        announce_days: Option<f64>,
    },
    /// Retroactively correct recent rows (e.g. chargebacks/restatements over the last `lookback_days`).
    RestateRecent {
        lookback_days: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        column: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        factor: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        new_status: Option<String>,
        #[serde(default)]
        spread_days: f64,
    },
    /// Bulk SCD-2 dimension re-segmentation triggering multiple version rows per matching entity.
    ChurnDim {
        #[serde(default = "two_usize")]
        updates_per_entity: usize,
        duration_days: f64,
    },
    /// Bulk backfill overwriting `updated_at` (SCD-1) or an auxiliary timestamp column on historical
    /// rows within `lookback_days` with the beat's timestamp.
    BackfillTimestamp { column: String, lookback_days: f64 },
}

/// Optional synthetic name prefix applied to spawned cohort entities (e.g. QA/load-test leaks).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamePrefix {
    pub column: String,
    pub prefix: String,
}

/// Row-level ingest / ETL mutation applied by [`Intervention::IngestIncident`] to newly arriving
/// rows during `[beat.day, beat.day + duration_days)` (or `[beat.day, ∞)` when `duration_days` is
/// `None`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum IngestOp {
    /// Add exponential recording lag (`recorded_at - occurred_at`).
    ExtraLag { mean_days: f64 },
    /// Randomly null out a nullable data column or nullable foreign-key column.
    NullSpike {
        column: String,
        #[serde(default = "half_f64", deserialize_with = "deserialize_null_half")]
        prob: f64,
    },
    /// Multiply a numeric column by `multiplier` (canonical unit bug like `100.0`, or `-1.0` for
    /// a billing/ETL sign-flip bug).
    ScaleValue { column: String, multiplier: f64 },
    /// Write a canonical negative sentinel (`-1`, `-999`) instead of SQL `NULL`.
    SentinelNull {
        column: String,
        sentinel_value: f64,
        #[serde(default = "half_f64", deserialize_with = "deserialize_null_half")]
        prob: f64,
    },
    /// Shift an auxiliary timestamp column by an integer hour offset.
    TzOffset { column: String, offset_hours: f64 },
    /// Rename a categorical label (typically open-ended with `duration_days: null`).
    RenameCategory { column: String, old_label: String, new_label: String },
    /// Retry storm / webhook replay inserting exact duplicate payload rows (fresh PK) on a leaf table.
    DuplicateRow {
        #[serde(default = "half_f64", deserialize_with = "deserialize_null_half")]
        rate: f64,
    },
    /// Refund / credit-memo burst inserting paired negative adjustment rows (fresh PK, negated
    /// `amount_col`, optional `reversal_status`) on a leaf table.
    ReversalRow {
        amount_col: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reversal_status: Option<String>,
        #[serde(default = "quarter_f64", deserialize_with = "deserialize_null_quarter")]
        rate: f64,
    },
}

/// Normalized schema-lifecycle transitions implied by one [`Intervention`] at `beat_day`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SchemaLifecyclePlan<'a> {
    /// Table that stays dormant until `beat_day` and launches then.
    pub launch: Option<&'a str>,
    /// Table that freezes writes at `day` (`(internal_table, freeze_day)`).
    pub deprecate: Option<(&'a str, f64)>,
    /// Table that drops from the schema at `day` (`(internal_table, drop_day)`).
    pub drop: Option<(&'a str, f64)>,
}

/// One typed causal, structural, or operational mutation inside a [`NarrativeBeat`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Intervention {
    /// Shift an existing `TableScm` edge weight (or add a new causal edge) for matching rows.
    ShiftEdge {
        table: String,
        target_node: String,
        source_scope: String,
        source_node: String,
        #[serde(default)]
        selector: Selector,
        delta_weight: f64,
        #[serde(default)]
        envelope: Envelope,
    },
    /// Add a standardized latent offset `delta_z` to a feature, `level`, or behavior node
    /// (`@propensity`, `@hazard`, `@drift`, `@failure`) for matching rows/entities.
    ShiftNode {
        table: String,
        node: String,
        #[serde(default)]
        selector: Selector,
        delta_z: f64,
        #[serde(default)]
        envelope: Envelope,
    },
    /// Multiply a table's inhomogeneous Poisson arrival rate over `envelope`.
    ScaleRate {
        table: String,
        multiplier: f64,
        #[serde(default)]
        envelope: Envelope,
    },
    /// Spawn a cohort of tagged entities pinned to a tight block cluster with custom signatures
    /// (and optional `name_prefix` for QA / load-test account leaks).
    SpawnCohort {
        cohort_id: String,
        table: String,
        count: usize,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "deserialize_pin_block"
        )]
        pin_block: Option<(usize, usize)>,
        #[serde(
            default,
            skip_serializing_if = "BTreeMap::is_empty",
            deserialize_with = "deserialize_null_default"
        )]
        node_offsets: BTreeMap<String, f64>,
        #[serde(
            default,
            skip_serializing_if = "BTreeMap::is_empty",
            deserialize_with = "deserialize_null_default"
        )]
        category_overrides: BTreeMap<String, String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name_prefix: Option<NamePrefix>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        spread_days: f64,
    },
    /// Emit a dedicated burst of child activity/event rows wired to `source_cohort` (and optional
    /// `target_cohort` for colluding bipartite rings).
    CohortActivity {
        table: String,
        source_cohort: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_cohort: Option<String>,
        extra_rows_per_day: f64,
        duration_days: f64,
        #[serde(
            default,
            skip_serializing_if = "BTreeMap::is_empty",
            deserialize_with = "deserialize_null_default"
        )]
        node_offsets: BTreeMap<String, f64>,
    },
    /// Trigger bulk mutations on existing rows/entities (deactivations, level shocks, restatements,
    /// SCD-2 churn bursts, or timestamp backfills).
    MassLifecycle {
        table: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        selector: Selector,
        action: LifecycleOp,
        #[serde(default = "one_f64", deserialize_with = "deserialize_null_one")]
        fraction: f64,
    },
    /// Apply an operational / ETL data-quality mutation to newly arriving rows over a window
    /// (`duration_days: Some(d)`) or permanently from this beat onward (`duration_days: None`).
    IngestIncident {
        table: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration_days: Option<f64>,
        op: IngestOp,
    },
    /// Introduce a new table at this beat's timestamp (dormant beforehand).
    LaunchTable {
        table: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        seed_rows: Option<usize>,
    },
    /// Freeze new writes/arrivals to a table at this beat's timestamp, optionally dropping it.
    DeprecateTable {
        table: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        drop: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        drop_after_days: Option<f64>,
    },
    /// Compound schema migration: cut over from `from_table` to a dormant `to_table` with optional
    /// dual-write overlap and drop.
    MigrateTable {
        from_table: String,
        to_table: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        overlap_days: f64,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        drop_old: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        drop_after_days: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        seed_rows: Option<usize>,
    },
}

impl Intervention {
    /// Decompose any schema-evolution intervention into unified launch/deprecate/drop transitions.
    #[must_use]
    pub fn schema_lifecycle(&self, beat_day: f64) -> SchemaLifecyclePlan<'_> {
        match self {
            Intervention::LaunchTable { table, .. } => {
                SchemaLifecyclePlan { launch: Some(table.as_str()), deprecate: None, drop: None }
            }
            Intervention::DeprecateTable { table, drop, drop_after_days } => SchemaLifecyclePlan {
                launch: None,
                deprecate: Some((table.as_str(), beat_day)),
                drop: drop.then(|| (table.as_str(), beat_day + drop_after_days.unwrap_or(0.0))),
            },
            Intervention::MigrateTable {
                from_table,
                to_table,
                overlap_days,
                drop_old,
                drop_after_days,
                ..
            } => {
                let freeze_at = beat_day + overlap_days;
                SchemaLifecyclePlan {
                    launch: Some(to_table.as_str()),
                    deprecate: Some((from_table.as_str(), freeze_at)),
                    drop: drop_old.then(|| (from_table.as_str(), freeze_at + drop_after_days.unwrap_or(0.0))),
                }
            }
            _ => SchemaLifecyclePlan::default(),
        }
    }

    /// Target table for non-schema-evolution interventions.
    #[must_use]
    pub fn non_schema_target(&self) -> Option<&str> {
        match self {
            Intervention::ShiftEdge { table, .. }
            | Intervention::ShiftNode { table, .. }
            | Intervention::ScaleRate { table, .. }
            | Intervention::SpawnCohort { table, .. }
            | Intervention::CohortActivity { table, .. }
            | Intervention::MassLifecycle { table, .. }
            | Intervention::IngestIncident { table, .. } => Some(table.as_str()),
            Intervention::LaunchTable { .. }
            | Intervention::DeprecateTable { .. }
            | Intervention::MigrateTable { .. } => None,
        }
    }
}

fn one_f64() -> f64 {
    1.0
}

fn half_f64() -> f64 {
    0.5
}

fn quarter_f64() -> f64 {
    0.25
}

fn two_usize() -> usize {
    2
}

fn deserialize_null_default<'de, D, T>(de: D) -> std::result::Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(de)?.unwrap_or_default())
}

fn deserialize_null_one<'de, D>(de: D) -> std::result::Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<f64>::deserialize(de)?.unwrap_or(1.0))
}

fn deserialize_null_half<'de, D>(de: D) -> std::result::Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<f64>::deserialize(de)?.unwrap_or(0.5))
}

fn deserialize_null_quarter<'de, D>(de: D) -> std::result::Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<f64>::deserialize(de)?.unwrap_or(0.25))
}

fn deserialize_pin_block<'de, D>(de: D) -> std::result::Result<Option<(usize, usize)>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<(usize, Option<usize>)>::deserialize(de)?;
    Ok(opt.map(|(top, sub)| (top, sub.unwrap_or(0))))
}

/// High-level story arc grouping related multi-act beats.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NarrativeArc {
    pub id: String,
    pub title: String,
    pub theme: String,
    pub summary: String,
}

/// One timestamped historical beat in a world's narrative timeline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NarrativeBeat {
    pub id: String,
    pub arc_id: String,
    pub day: f64,
    pub title: String,
    pub description: String,
    #[serde(default)]
    pub kind: BeatKind,
    pub interventions: Vec<Intervention>,
}

/// A complete compiled narrative timeline (internal table/column/node IDs).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NarrativeTimeline {
    #[serde(default)]
    pub arcs: Vec<NarrativeArc>,
    #[serde(default)]
    pub beats: Vec<NarrativeBeat>,
}

impl NarrativeTimeline {
    pub fn sort(&mut self) {
        self.beats.sort_by(|a, b| a.day.total_cmp(&b.day).then_with(|| a.id.cmp(&b.id)));
    }
}

/// Runtime execution statistics recorded alongside the world manifest.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NarrativeStats {
    pub beats_fired: usize,
    pub cohort_rows_spawned: usize,
    pub burst_rows_emitted: usize,
    pub lifecycle_mutations: usize,
    pub corrections_applied: usize,
    #[serde(default)]
    pub tables_launched: usize,
    #[serde(default)]
    pub tables_deprecated: usize,
    #[serde(default)]
    pub tables_dropped: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn envelope_weights_and_bounds() {
        let step = Envelope::Step;
        assert_eq!(step.weight(-0.1), 0.0);
        assert_eq!(step.weight(0.0), 1.0);
        assert_eq!(step.max_over(-5.0, -1.0), 0.0);
        assert_eq!(step.max_over(-5.0, 2.0), 1.0);

        let win = Envelope::Window { duration_days: 10.0 };
        assert_eq!(win.weight(5.0), 1.0);
        assert_eq!(win.weight(10.5), 0.0);
        assert_eq!(win.max_over(11.0, 20.0), 0.0);
        assert_eq!(win.max_over(8.0, 20.0), 1.0);

        let ramp = Envelope::Ramp { ramp_days: 10.0, duration_days: Some(20.0) };
        assert!((ramp.weight(5.0) - 0.5).abs() < 1e-9);
        assert_eq!(ramp.weight(15.0), 1.0);
        assert_eq!(ramp.weight(25.0), 0.0);
        assert!((ramp.max_over(0.0, 5.0) - 0.5).abs() < 1e-9);
        assert_eq!(ramp.max_over(5.0, 25.0), 1.0);
        assert_eq!(ramp.max_over(21.0, 30.0), 0.0);
    }
}
