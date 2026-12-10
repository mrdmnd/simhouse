//! Rendering compiled internal-ID timelines under public names (for manifests and briefs).

use std::collections::BTreeMap;

use serde_json::Value as Json;

use crate::causal::scm::SELF;
use crate::naming::dictionary::NameMap;
use crate::warehouse::{RandomWorldSpec, STATUS_COL};

use super::{IngestOp, Intervention, LifecycleOp, NamePrefix, NarrativeBeat, NarrativeTimeline, Selector};

impl Selector {
    fn to_public(&self, internal_t: &str, spec: &RandomWorldSpec, names: &NameMap) -> Selector {
        match self {
            Selector::Category { column, label } => {
                let owner_t = spec
                    .table(internal_t)
                    .ok()
                    .and_then(|t| spec.category_owner(t, column))
                    .map_or(internal_t, |t| t.name.as_str());
                Selector::Category {
                    column: names.column_name(owner_t, column).to_owned(),
                    label: names.value_name(owner_t, column, label).to_owned(),
                }
            }
            other => other.clone(),
        }
    }
}

impl LifecycleOp {
    fn to_public(&self, internal_t: &str, names: &NameMap) -> LifecycleOp {
        match self {
            LifecycleOp::RestateRecent { lookback_days, column, factor, new_status, spread_days } => {
                LifecycleOp::RestateRecent {
                    lookback_days: *lookback_days,
                    column: column.as_deref().map(|c| names.column_name(internal_t, c).to_owned()),
                    factor: *factor,
                    new_status: new_status
                        .as_deref()
                        .map(|s| names.value_name(internal_t, STATUS_COL, s).to_owned()),
                    spread_days: *spread_days,
                }
            }
            LifecycleOp::BackfillTimestamp { column, lookback_days } => LifecycleOp::BackfillTimestamp {
                column: names.column_name(internal_t, column).to_owned(),
                lookback_days: *lookback_days,
            },
            other => other.clone(),
        }
    }
}

impl IngestOp {
    fn to_public(&self, internal_t: &str, names: &NameMap) -> IngestOp {
        let col = |c: &str| names.column_name(internal_t, c).to_owned();
        let val = |c: &str, v: &str| names.value_name(internal_t, c, v).to_owned();
        match self {
            IngestOp::ExtraLag { mean_days } => IngestOp::ExtraLag { mean_days: *mean_days },
            IngestOp::NullSpike { column, prob } => IngestOp::NullSpike { column: col(column), prob: *prob },
            IngestOp::ScaleValue { column, multiplier } => {
                IngestOp::ScaleValue { column: col(column), multiplier: *multiplier }
            }
            IngestOp::SentinelNull { column, sentinel_value, prob } => {
                IngestOp::SentinelNull { column: col(column), sentinel_value: *sentinel_value, prob: *prob }
            }
            IngestOp::TzOffset { column, offset_hours } => {
                IngestOp::TzOffset { column: col(column), offset_hours: *offset_hours }
            }
            IngestOp::RenameCategory { column, old_label, new_label } => IngestOp::RenameCategory {
                column: col(column),
                old_label: val(column, old_label),
                new_label: new_label.clone(),
            },
            IngestOp::DuplicateRow { rate } => IngestOp::DuplicateRow { rate: *rate },
            IngestOp::ReversalRow { amount_col, reversal_status, rate } => IngestOp::ReversalRow {
                amount_col: col(amount_col),
                reversal_status: reversal_status.as_deref().map(|s| val(STATUS_COL, s)),
                rate: *rate,
            },
        }
    }
}

impl Intervention {
    fn to_public(&self, spec: &RandomWorldSpec, names: &NameMap) -> Intervention {
        let tbl = |t: &str| names.table_name(t).to_owned();
        let col = |t: &str, c: &str| names.column_name(t, c).to_owned();
        let val = |t: &str, c: &str, v: &str| names.value_name(t, c, v).to_owned();
        let offsets = |t: &str, m: &BTreeMap<String, f64>| m.iter().map(|(k, &v)| (col(t, k), v)).collect();

        match self {
            Intervention::ShiftEdge {
                table,
                target_node,
                source_scope,
                source_node,
                selector,
                delta_weight,
                envelope,
            } => {
                let src_t = spec
                    .table(table)
                    .ok()
                    .and_then(|t| spec.scope_table(t, source_scope))
                    .map_or(source_scope.as_str(), |st| st.name.as_str());
                let scope_pub = if source_scope == SELF { SELF.to_owned() } else { tbl(src_t) };
                Intervention::ShiftEdge {
                    table: tbl(table),
                    target_node: col(table, target_node),
                    source_scope: scope_pub,
                    source_node: col(src_t, source_node),
                    selector: selector.to_public(table, spec, names),
                    delta_weight: *delta_weight,
                    envelope: envelope.clone(),
                }
            }
            Intervention::ShiftNode { table, node, selector, delta_z, envelope } => Intervention::ShiftNode {
                table: tbl(table),
                node: col(table, node),
                selector: selector.to_public(table, spec, names),
                delta_z: *delta_z,
                envelope: envelope.clone(),
            },
            Intervention::ScaleRate { table, multiplier, envelope } => Intervention::ScaleRate {
                table: tbl(table),
                multiplier: *multiplier,
                envelope: envelope.clone(),
            },
            Intervention::SpawnCohort {
                cohort_id,
                table,
                count,
                pin_block,
                node_offsets,
                category_overrides,
                name_prefix,
                spread_days,
            } => Intervention::SpawnCohort {
                cohort_id: cohort_id.clone(),
                table: tbl(table),
                count: *count,
                pin_block: *pin_block,
                node_offsets: offsets(table, node_offsets),
                category_overrides: category_overrides
                    .iter()
                    .map(|(k, v)| (col(table, k), val(table, k, v)))
                    .collect(),
                name_prefix: name_prefix
                    .as_ref()
                    .map(|np| NamePrefix { column: col(table, &np.column), prefix: np.prefix.clone() }),
                spread_days: *spread_days,
            },
            Intervention::CohortActivity {
                table,
                source_cohort,
                target_cohort,
                extra_rows_per_day,
                duration_days,
                node_offsets,
            } => Intervention::CohortActivity {
                table: tbl(table),
                source_cohort: source_cohort.clone(),
                target_cohort: target_cohort.clone(),
                extra_rows_per_day: *extra_rows_per_day,
                duration_days: *duration_days,
                node_offsets: offsets(table, node_offsets),
            },
            Intervention::MassLifecycle { table, selector, action, fraction } => {
                Intervention::MassLifecycle {
                    table: tbl(table),
                    selector: selector.to_public(table, spec, names),
                    action: action.to_public(table, names),
                    fraction: *fraction,
                }
            }
            Intervention::IngestIncident { table, duration_days, op } => Intervention::IngestIncident {
                table: tbl(table),
                duration_days: *duration_days,
                op: op.to_public(table, names),
            },
            Intervention::LaunchTable { table, seed_rows } => {
                Intervention::LaunchTable { table: tbl(table), seed_rows: *seed_rows }
            }
            Intervention::DeprecateTable { table, drop, drop_after_days } => Intervention::DeprecateTable {
                table: tbl(table),
                drop: *drop,
                drop_after_days: *drop_after_days,
            },
            Intervention::MigrateTable {
                from_table,
                to_table,
                overlap_days,
                drop_old,
                drop_after_days,
                seed_rows,
            } => Intervention::MigrateTable {
                from_table: tbl(from_table),
                to_table: tbl(to_table),
                overlap_days: *overlap_days,
                drop_old: *drop_old,
                drop_after_days: *drop_after_days,
                seed_rows: *seed_rows,
            },
        }
    }
}

impl NarrativeTimeline {
    /// Translate internal table/column/value IDs into their public names under `names`.
    #[must_use]
    pub fn to_public(&self, spec: &RandomWorldSpec, names: &NameMap) -> NarrativeTimeline {
        NarrativeTimeline {
            arcs: self.arcs.clone(),
            beats: self
                .beats
                .iter()
                .map(|b| NarrativeBeat {
                    interventions: b.interventions.iter().map(|iv| iv.to_public(spec, names)).collect(),
                    ..b.clone()
                })
                .collect(),
        }
    }
}

/// Render a compiled internal-ID timeline into public-named JSON for manifest output.
#[must_use]
pub fn render_timeline_public(timeline: &NarrativeTimeline, spec: &RandomWorldSpec, names: &NameMap) -> Json {
    serde_json::to_value(timeline.to_public(spec, names)).expect("NarrativeTimeline serializes")
}
