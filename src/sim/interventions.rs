//! Narrative execution inside [`RandomSimulator`], split into:
//! - **World DGP modifiers** ([`WorldTableState`]): dynamic SCM shifts, rate scaling, cohorts &
//!   activity bursts, bulk domain lifecycle/restatements, and refund/reversal bursts.
//! - **Warehouse management pipeline** ([`WarehouseTableState`]): ETL/ingestion incidents, SCD-2
//!   dimension churn, timestamp backfills, QA test-account leaks, and schema evolution.

use std::collections::{HashMap, HashSet};

use crate::causal::readout::round_to;
use crate::causal::scm::Source;
use crate::error::{Result, invalid};
use crate::narrative::{
    Envelope, IngestOp, Intervention, JoinOp, LifecycleOp, NarrativeBeat, NarrativeStats,
    NarrativeTimeline, Selector, WarehouseOp, WorldOp,
};
use crate::store::schema::{ColumnType, Table, TableLifecycle, Value};
use crate::time::{Span, Ts};
use crate::warehouse::Role;
use crate::warehouse::graphs::BlockPath;

use super::simulator::{Action, RandomSimulator, RowOverrides};

#[derive(Clone, Debug)]
pub(super) struct ActiveEdgeShift {
    pub(super) start_day: f64,
    pub(super) target_node_idx: usize,
    pub(super) source: Source,
    pub(super) selector: Selector,
    pub(super) delta_weight: f64,
    pub(super) envelope: Envelope,
}

#[derive(Clone, Debug)]
pub(super) struct ActiveNodeShift {
    pub(super) start_day: f64,
    pub(super) node_idx: usize,
    pub(super) node_name: String,
    pub(super) selector: Selector,
    pub(super) delta_z: f64,
    pub(super) envelope: Envelope,
}

#[derive(Clone, Debug)]
pub(super) struct ActiveRateScale {
    pub(super) start_day: f64,
    pub(super) multiplier: f64,
    pub(super) envelope: Envelope,
}

#[derive(Clone, Debug)]
pub(super) struct ActiveLinkShift {
    pub(super) start_day: f64,
    pub(super) link_idx: usize,
    pub(super) delta_stay_top: f64,
    pub(super) delta_stay_sub: f64,
    pub(super) envelope: Envelope,
}

#[derive(Clone, Debug)]
pub(super) struct ActiveWorldFactorShift {
    pub(super) start_day: f64,
    pub(super) factor: String,
    pub(super) delta_z: f64,
    pub(super) envelope: Envelope,
}

#[derive(Clone, Debug)]
pub(super) struct ActiveCausalTrigger {
    pub(super) start_day: f64,
    pub(super) beat_idx: usize,
    pub(super) intervention_idx: usize,
    pub(super) target_table: usize,
    pub(super) when: Selector,
    pub(super) prob: f64,
    pub(super) delay_days: f64,
    pub(super) envelope: Envelope,
}

/// Warehouse rule attaching arriving child rows to inactive parent entities.
#[derive(Clone, Debug)]
pub(super) struct InactiveParentRule {
    pub(super) link_idx: usize,
    pub(super) rate: f64,
}

/// Warehouse rule mirroring newly inserted `to_table` rows into `from_table` during a migration overlap.
#[derive(Clone, Debug)]
pub(super) struct DualWriteMirror {
    pub(super) from_table: usize,
    pub(super) rate: f64,
}

/// Time-bounded (`[start_day, end_day)`) or open-ended (`[start_day, ∞)`) modifier.
#[derive(Clone, Debug)]
pub(super) struct Windowed<T> {
    pub(super) start_day: f64,
    pub(super) end_day: Option<f64>,
    pub(super) inner: T,
}

impl<T> Windowed<T> {
    fn new(start_day: f64, duration_days: Option<f64>, inner: T) -> Self {
        Windowed { start_day, end_day: duration_days.map(|d| start_day + d), inner }
    }

    fn contains_half_open(&self, days: f64) -> bool {
        days >= self.start_day && self.end_day.is_none_or(|end| days < end)
    }

    fn contains_closed(&self, days: f64) -> bool {
        days >= self.start_day && self.end_day.is_none_or(|end| days <= end)
    }
}

/// Domain-level refund / credit-memo reversal burst rule.
#[derive(Clone, Debug)]
pub(super) struct ReversalRule {
    pub(super) amount_col_idx: usize,
    pub(super) status_col_idx: Option<usize>,
    pub(super) reversal_status: Option<String>,
    pub(super) rate: f64,
}

/// Row-level warehouse / ETL data-quality mutation inside a [`Windowed`] span.
#[derive(Clone, Debug)]
pub(super) enum RowIncident {
    ExtraLag { mean_days: f64 },
    Duplicate { rate: f64 },
    NullSpike { col_idx: usize, prob: f64 },
    ScaleValue { col_idx: usize, digits: i32, mult: f64 },
    SentinelNull { col_idx: usize, sentinel: f64, prob: f64 },
    TzOffset { col_idx: usize, offset_days: f64 },
    CatRename { col_idx: usize, old_label: String, new_label: String },
    OrphanFk { col_idx: usize, rate: f64 },
}

#[derive(Clone, Debug)]
pub(super) struct CohortRecord {
    pub(super) table: usize,
    pub(super) pin_block: BlockPath,
    /// `entity_key`s of cohort members (stable across SCD-2 versions).
    pub(super) entity_keys: Vec<i64>,
}

/// Outside-world DGP modifiers active on one table.
#[derive(Clone, Debug, Default)]
pub(super) struct WorldTableState {
    /// `entity_key -> set of cohort_ids` for live entity selector matching.
    pub(super) entity_cohorts: HashMap<i64, HashSet<String>>,
    /// `row_id -> set of cohort_ids` for child/activity selector matching.
    pub(super) row_cohorts: HashMap<i64, HashSet<String>>,
    pub(super) edge_shifts: Vec<ActiveEdgeShift>,
    pub(super) node_shifts: Vec<ActiveNodeShift>,
    pub(super) rate_scales: Vec<ActiveRateScale>,
    pub(super) link_shifts: Vec<ActiveLinkShift>,
    pub(super) triggers: Vec<ActiveCausalTrigger>,
    pub(super) reversals: Vec<Windowed<ReversalRule>>,
    /// Retired/inactive entity `row_id`s on this table (for `InactiveParentActivity`).
    pub(super) inactive_entities: Vec<i64>,
}

/// Warehouse management / ETL pipeline modifiers active on one table.
#[derive(Clone, Debug, Default)]
pub(super) struct WarehouseTableState {
    pub(super) incidents: Vec<Windowed<RowIncident>>,
    pub(super) inactive_parent_links: Vec<Windowed<InactiveParentRule>>,
    pub(super) dual_writes: Vec<Windowed<DualWriteMirror>>,
}

/// Per-table narrative runtime state (`[table]`), demarcated into world vs. warehouse state.
#[derive(Clone, Debug, Default)]
pub(super) struct TableNarrative {
    pub(super) world: WorldTableState,
    pub(super) warehouse: WarehouseTableState,
}

/// Consolidated runtime narrative state owned by [`RandomSimulator`].
pub(super) struct NarrativeState {
    pub(super) beats: Vec<NarrativeBeat>,
    pub(super) cohorts: HashMap<String, CohortRecord>,
    pub(super) world_factor_shifts: Vec<ActiveWorldFactorShift>,
    pub(super) tables: Vec<TableNarrative>,
    pub(super) test_account_seq: HashMap<(usize, usize), usize>,
    pub(super) stats: NarrativeStats,
}

impl NarrativeState {
    pub(super) fn new(n_tables: usize) -> Self {
        NarrativeState {
            beats: Vec::new(),
            cohorts: HashMap::new(),
            world_factor_shifts: Vec::new(),
            tables: vec![TableNarrative::default(); n_tables],
            test_account_seq: HashMap::new(),
            stats: NarrativeStats::default(),
        }
    }
}

/// Shared row/entity context for evaluating a [`Selector`] at insert time or on stored rows.
pub(super) struct EntitySelectorCtx<'a> {
    pub(super) bp: Option<BlockPath>,
    pub(super) fallback_bp: Option<BlockPath>,
    pub(super) cohorts: Option<&'a HashSet<String>>,
    pub(super) level_z: Option<f64>,
    pub(super) row_cells: Option<&'a [Value]>,
    pub(super) schema_t: &'a Table,
}

impl EntitySelectorCtx<'_> {
    pub(super) fn matches_with(&self, selector: &Selector, cat_matches: impl Fn(&str, &str) -> bool) -> bool {
        match selector {
            Selector::Global => true,
            Selector::Block { top_block, sub_block } => {
                let check = |bp: BlockPath| bp.0 == *top_block && sub_block.is_none_or(|want| bp.1 == want);
                self.bp.is_some_and(check) || self.fallback_bp.is_some_and(check)
            }
            Selector::Cohort { cohort_id } => self.cohorts.is_some_and(|set| set.contains(cohort_id)),
            Selector::LevelQuantile { above, z_cutoff } => {
                self.level_z.is_some_and(|z| if *above { z >= *z_cutoff } else { z <= *z_cutoff })
            }
            Selector::Category { column, label } => cat_matches(column, label),
        }
    }

    pub(super) fn matches(&self, selector: &Selector) -> bool {
        self.matches_with(selector, |column, label| {
            let Ok(ci) = self.schema_t.index(column) else { return false };
            self.row_cells.and_then(|r| r.get(ci)).and_then(Value::as_str) == Some(label)
        })
    }
}

/// Sum active narrative node-shift offsets for `node_name` matching `ctx` at `days`.
pub(super) fn eval_entity_behavior_shift(
    shifts: &[ActiveNodeShift],
    days: f64,
    node_name: &str,
    ctx: &EntitySelectorCtx<'_>,
) -> f64 {
    let mut total = 0.0;
    for sh in shifts {
        if sh.node_name != node_name {
            continue;
        }
        let w = sh.envelope.weight(days - sh.start_day);
        if w > 0.0 && ctx.matches(&sh.selector) {
            total += sh.delta_z * w;
        }
    }
    total
}

impl RandomSimulator {
    /// Schedule all beats from a compiled [`NarrativeTimeline`] before stepping.
    pub fn load_timeline(&mut self, timeline: &NarrativeTimeline) -> Result<()> {
        for beat in &timeline.beats {
            self.schedule_beat(beat.clone())?;
        }
        Ok(())
    }

    /// Schedule one compiled [`NarrativeBeat`] (either upfront or reactively at a checkpoint).
    pub fn schedule_beat(&mut self, beat: NarrativeBeat) -> Result<()> {
        let at = self.start.plus_days(beat.day);
        if at < self.engine.now() {
            return invalid(format!(
                "Cannot schedule narrative beat '{}' at day {} before current time",
                beat.id, beat.day
            ));
        }
        let mut rate_tables = Vec::new();
        for iv in &beat.interventions {
            match iv {
                Intervention::World(WorldOp::ScaleRate { table, multiplier, envelope }) => {
                    if let Ok(t) = self.spec.table_index(table) {
                        self.narrative.tables[t].world.rate_scales.push(ActiveRateScale {
                            start_day: beat.day,
                            multiplier: *multiplier,
                            envelope: envelope.clone(),
                        });
                        rate_tables.push(t);
                    }
                }
                Intervention::World(WorldOp::ShiftWorldFactor { factor, delta_z, envelope })
                    if factor == "macro_demand" =>
                {
                    let mult = (0.35 * delta_z).exp().clamp(0.2, 5.0);
                    for t in 0..self.spec.tables.len() {
                        if self.spec.tables[t].rows_per_day > 0.0 {
                            self.narrative.tables[t].world.rate_scales.push(ActiveRateScale {
                                start_day: beat.day,
                                multiplier: mult,
                                envelope: envelope.clone(),
                            });
                            rate_tables.push(t);
                        }
                    }
                }
                Intervention::Warehouse(WarehouseOp::LaunchTable { table, .. }) => {
                    self.mark_dormant(table, at, "LaunchTable")?;
                }
                Intervention::Warehouse(WarehouseOp::MigrateTable {
                    from_table,
                    to_table,
                    overlap_days,
                    ..
                }) => {
                    self.mark_dormant(to_table, at, "MigrateTable target")?;
                    if *overlap_days > 0.0
                        && let Ok(from_t) = self.spec.table_index(from_table)
                        && self.spec.tables[from_t].rows_per_day > 0.0
                    {
                        self.narrative.tables[from_t].world.rate_scales.push(ActiveRateScale {
                            start_day: beat.day,
                            multiplier: 0.35,
                            envelope: Envelope::Ramp {
                                ramp_days: *overlap_days,
                                duration_days: Some(*overlap_days),
                            },
                        });
                        rate_tables.push(from_t);
                    }
                }
                _ => {}
            }
        }
        let beat_idx = self.narrative.beats.len();
        self.narrative.beats.push(beat);
        self.engine.schedule(at, Action::NarrativeBeat(beat_idx))?;
        if self.bootstrapped {
            for t in rate_tables {
                if self.table_lifecycle[t].accepts_new_rows() && self.spec.tables[t].rows_per_day > 0.0 {
                    self.rate_epoch[t] += 1;
                    self.schedule_arrival(t)?;
                }
            }
        }
        Ok(())
    }

    fn mark_dormant(&mut self, table: &str, created_at: Ts, kind: &str) -> Result<()> {
        let t = self.spec.table_index(table)?;
        if self.bootstrapped && self.table_lifecycle[t] != TableLifecycle::NotYetLaunched {
            return invalid(format!("Cannot schedule {kind} for already-active table '{table}'"));
        }
        self.table_lifecycle[t] = TableLifecycle::NotYetLaunched;
        self.engine.set_table_created_at(t, created_at);
        Ok(())
    }

    pub(super) fn beat_ids(&self, beat_idx: usize) -> (String, String) {
        let beat = &self.narrative.beats[beat_idx];
        (beat.id.clone(), beat.arc_id.clone())
    }

    pub(super) fn plumbing_extra_lag(&mut self, t: usize) -> Span {
        let incidents = &self.narrative.tables[t].warehouse.incidents;
        if incidents.is_empty() {
            return Span::ZERO;
        }
        let days = self.engine.now().days_since(self.start);
        let mut total = 0.0;
        for inc in incidents {
            if inc.contains_closed(days)
                && let RowIncident::ExtraLag { mean_days } = inc.inner
            {
                total += self.narrative_rng.exponential(mean_days);
            }
        }
        if total > 0.0 { Span::days(total) } else { Span::ZERO }
    }

    pub(super) fn should_duplicate_row(&mut self, t: usize, days: f64) -> bool {
        if self.is_referenced[t] {
            return false;
        }
        for inc in &self.narrative.tables[t].warehouse.incidents {
            if inc.contains_half_open(days)
                && let RowIncident::Duplicate { rate } = inc.inner
                && self.narrative_rng.random() < rate
            {
                return true;
            }
        }
        false
    }

    pub(super) fn maybe_reversal_row(&mut self, t: usize, days: f64, row: &[Value]) -> Option<Vec<Value>> {
        if self.is_referenced[t] {
            return None;
        }
        let mut matched: Option<(usize, Option<usize>, Option<String>)> = None;
        for rev in &self.narrative.tables[t].world.reversals {
            if rev.contains_half_open(days) && self.narrative_rng.random() < rev.inner.rate {
                matched = Some((
                    rev.inner.amount_col_idx,
                    rev.inner.status_col_idx,
                    rev.inner.reversal_status.clone(),
                ));
                break;
            }
        }
        let (amount_col_idx, status_col_idx, reversal_status) = matched?;
        let mut rev = row.to_vec();
        match rev[amount_col_idx] {
            Value::Float(v) if v > 0.0 => rev[amount_col_idx] = Value::Float(-v),
            Value::Int(v) if v > 0 => rev[amount_col_idx] = Value::Int(-v),
            _ => return None,
        }
        if let (Some(sc), Some(st)) = (status_col_idx, reversal_status) {
            rev[sc] = Value::Str(st);
        }
        Some(rev)
    }

    pub(super) fn apply_plumbing_to_row(&mut self, t: usize, days: f64, row: &mut [Value]) {
        for inc in &self.narrative.tables[t].warehouse.incidents {
            if !inc.contains_half_open(days) {
                continue;
            }
            match &inc.inner {
                RowIncident::ExtraLag { .. } | RowIncident::Duplicate { .. } => {}
                &RowIncident::NullSpike { col_idx, prob } => {
                    if prob > 0.0 && self.narrative_rng.random() < prob {
                        row[col_idx] = Value::Null;
                    }
                }
                &RowIncident::ScaleValue { col_idx, digits, mult } => match row[col_idx] {
                    Value::Float(v) if mult > 0.0 || v > 0.0 => {
                        row[col_idx] = Value::Float(round_to(v * mult, digits));
                    }
                    Value::Int(v) if mult > 0.0 || v > 0 => {
                        row[col_idx] = Value::Int((v as f64 * mult).round() as i64);
                    }
                    _ => {}
                },
                &RowIncident::SentinelNull { col_idx, sentinel, prob } => {
                    if self.narrative_rng.random() < prob {
                        match row[col_idx] {
                            Value::Float(_) | Value::Null => {
                                let dtype = self.engine.schema().tables[t].columns[col_idx].dtype;
                                row[col_idx] = if dtype == ColumnType::Int {
                                    Value::Int(sentinel.round() as i64)
                                } else {
                                    Value::Float(sentinel)
                                };
                            }
                            Value::Int(_) => row[col_idx] = Value::Int(sentinel.round() as i64),
                            _ => {}
                        }
                    }
                }
                &RowIncident::TzOffset { col_idx, offset_days } => {
                    if let Value::Ts(ts) = row[col_idx] {
                        row[col_idx] = Value::Ts(ts.plus_days(offset_days));
                    }
                }
                RowIncident::CatRename { col_idx, old_label, new_label } => {
                    if let Value::Str(ref s) = row[*col_idx]
                        && s == old_label
                    {
                        row[*col_idx] = Value::Str(new_label.clone());
                    }
                }
                &RowIncident::OrphanFk { col_idx, rate } => {
                    if rate > 0.0 && self.narrative_rng.random() < rate {
                        row[col_idx] = Value::Int(-1);
                    }
                }
            }
        }
    }

    pub(super) fn effective_link_homophily(
        &self,
        t: usize,
        link_idx: usize,
        base_top: f64,
        base_sub: f64,
        days: f64,
    ) -> (f64, f64) {
        let shifts = &self.narrative.tables[t].world.link_shifts;
        if shifts.is_empty() {
            return (base_top, base_sub);
        }
        let (mut dt, mut ds) = (0.0, 0.0);
        for sh in shifts {
            if sh.link_idx != link_idx {
                continue;
            }
            let w = sh.envelope.weight(days - sh.start_day);
            if w > 0.0 {
                dt += sh.delta_stay_top * w;
                ds += sh.delta_stay_sub * w;
            }
        }
        ((base_top + dt).clamp(0.0, 1.0), (base_sub + ds).clamp(0.0, 1.0))
    }

    pub(super) fn maybe_pick_inactive_parent(
        &mut self,
        child_t: usize,
        link_idx: usize,
        parent_t: usize,
        days: f64,
    ) -> Option<i64> {
        let mut fired = false;
        for rule in &self.narrative.tables[child_t].warehouse.inactive_parent_links {
            if rule.inner.link_idx == link_idx
                && rule.contains_half_open(days)
                && self.narrative_rng.random() < rule.inner.rate
            {
                fired = true;
                break;
            }
        }
        if !fired {
            return None;
        }
        let candidates: Vec<i64> = self.narrative.tables[parent_t]
            .world
            .inactive_entities
            .iter()
            .copied()
            .filter(|&rid| self.engine.get(parent_t, rid).is_some() && self.entities[parent_t].contains_key(&rid))
            .collect();
        (!candidates.is_empty()).then(|| *self.narrative_rng.pick(&candidates))
    }

    pub(super) fn maybe_dual_write_mirror(
        &mut self,
        to_t: usize,
        days: f64,
        to_row: &[Value],
        to_parents: &[Option<(usize, i64)>],
        lag: Span,
    ) -> Result<()> {
        if self.narrative.tables[to_t].warehouse.dual_writes.is_empty() {
            return Ok(());
        }
        let mut targets: Vec<usize> = Vec::new();
        for dw in &self.narrative.tables[to_t].warehouse.dual_writes {
            if dw.contains_half_open(days) && self.narrative_rng.random() < dw.inner.rate {
                targets.push(dw.inner.from_table);
            }
        }
        let now = self.engine.now();
        for from_t in targets {
            if !self.table_lifecycle[from_t].accepts_new_rows() {
                continue;
            }
            let from_schema = self.engine.schema().tables[from_t].clone();
            let to_schema = self.engine.schema().tables[to_t].clone();
            let from_layout = self.layouts[from_t].clone();
            let mut row = vec![Value::Null; from_schema.columns.len()];
            row[from_layout.time] = Value::Ts(now);
            if let Some(col) = from_layout.updated_at {
                row[col] = Value::Ts(now);
            }
            if let Some(col) = from_layout.status {
                row[col] = Value::from(self.spec.tables[from_t].statuses()[0]);
            }
            // Match shared parent FKs from `to_parents`, or pick a parent for any unshared FK.
            let mut forced: Vec<(usize, usize, i64)> = Vec::new();
            for (li, &p) in from_layout.parents.iter().enumerate() {
                if let Some(&(_, prow)) = to_parents.iter().flatten().find(|&&(tp, _)| tp == p) {
                    forced.push((li, p, prow));
                }
            }
            let home = self.sample_block(from_t);
            let Some(from_parents) = self.pick_parents(from_t, home, &forced) else {
                continue;
            };
            for (&fk_col, parent) in from_layout.fks.iter().zip(&from_parents) {
                row[fk_col] = parent.map_or(Value::Null, |(_, prow)| Value::Int(prow));
            }
            // Copy compatible non-PK/non-time/non-FK columns from `to_row`, otherwise populate defaults.
            let to_time_idx = to_schema.time_index();
            for (ci, col) in from_schema.columns.iter().enumerate() {
                if ci == from_schema.pkey_index()
                    || ci == from_layout.time
                    || from_layout.fks.contains(&ci)
                    || row[ci] != Value::Null
                {
                    continue;
                }
                if let Ok(tci) = to_schema.index(&col.name)
                    && Some(tci) != to_time_idx
                    && to_schema.columns[tci].dtype == col.dtype
                    && (to_row[tci] != Value::Null || col.nullable)
                {
                    row[ci] = to_row[tci].clone();
                    continue;
                }
                if !col.nullable {
                    row[ci] = match col.dtype {
                        ColumnType::Int => Value::Int(0),
                        ColumnType::Float => Value::Float(0.0),
                        ColumnType::String => Value::Str("migrated".to_owned()),
                        ColumnType::Bool => Value::Bool(false),
                        ColumnType::Timestamp => Value::Ts(now),
                    };
                }
            }
            let _ = self.engine.insert(from_t, row, lag)?;
        }
        Ok(())
    }

    fn entity_selector_ctx(&self, t: usize, row_id: i64, entity_key: i64) -> EntitySelectorCtx<'_> {
        EntitySelectorCtx {
            bp: self.paths[t].get(&row_id).copied(),
            fallback_bp: None,
            cohorts: self.narrative.tables[t].world.entity_cohorts.get(&entity_key),
            level_z: self.layouts[t]
                .level_node
                .and_then(|li| self.entities[t].get(&row_id).map(|e| e.values[li])),
            row_cells: self.engine.get(t, row_id),
            schema_t: &self.engine.schema().tables[t],
        }
    }

    pub(super) fn active_entity_behavior_shift(
        &self,
        t: usize,
        row_id: i64,
        entity_key: i64,
        node_name: &str,
    ) -> f64 {
        let shifts = &self.narrative.tables[t].world.node_shifts;
        if shifts.is_empty() {
            return 0.0;
        }
        let days = self.engine.now().days_since(self.start);
        let ctx = self.entity_selector_ctx(t, row_id, entity_key);
        eval_entity_behavior_shift(shifts, days, node_name, &ctx)
    }

    fn schedule_spread_spawns(
        &mut self,
        now: Ts,
        count: usize,
        spread_days: f64,
        beat_idx: usize,
        intervention_idx: usize,
    ) -> Result<()> {
        for k in 0..count {
            let offset = if spread_days > 0.0 && count > 1 {
                spread_days * (k as f64 / (count - 1) as f64)
            } else {
                0.0
            };
            self.engine
                .schedule(now.plus_days(offset), Action::CohortSpawn { beat_idx, intervention_idx })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn register_and_schedule_cohort(
        &mut self,
        cohort_id: &str,
        table: &str,
        count: usize,
        pin_block: Option<(usize, usize)>,
        spread_days: f64,
        now: Ts,
        beat_idx: usize,
        iv_idx: usize,
    ) -> Result<()> {
        let Ok(t) = self.spec.table_index(table) else { return Ok(()) };
        let n_top = self.spec.tables[t].top_weights.len().max(1);
        let n_sub = self.spec.tables[t].sub_weights.len().max(1);
        let chosen_block = pin_block.map_or_else(
            || (self.narrative_rng.below(n_top), self.narrative_rng.below(n_sub)),
            |(tb, sb)| (tb % n_top, sb % n_sub),
        );
        self.narrative.cohorts.entry(cohort_id.to_owned()).or_insert_with(|| CohortRecord {
            table: t,
            pin_block: chosen_block,
            entity_keys: Vec::new(),
        });
        self.schedule_spread_spawns(now, count, spread_days, beat_idx, iv_idx)
    }

    pub(super) fn on_narrative_beat(&mut self, beat_idx: usize) -> Result<()> {
        let beat = self.narrative.beats[beat_idx].clone();
        let now = self.engine.now();
        self.narrative.stats.beats_fired += 1;
        self.latents.add(
            "_narrative_beats",
            &["beat_id", "arc_id", "kind", "occurred_at", "day", "title", "description"],
            vec![
                Value::Str(beat.id.clone()),
                Value::Str(beat.arc_id.clone()),
                Value::Str(beat.kind.as_str().to_owned()),
                Value::Ts(now),
                Value::Float(beat.day),
                Value::Str(beat.title.clone()),
                Value::Str(beat.description.clone()),
            ],
        );

        for (iv_idx, iv) in beat.interventions.iter().enumerate() {
            match iv {
                Intervention::World(op) => self.apply_world_op(op, &beat, now, beat_idx, iv_idx)?,
                Intervention::Warehouse(op) => self.apply_warehouse_op(op, &beat, now, beat_idx, iv_idx)?,
            }
        }
        Ok(())
    }

    fn apply_world_op(
        &mut self,
        op: &WorldOp,
        beat: &NarrativeBeat,
        now: Ts,
        beat_idx: usize,
        iv_idx: usize,
    ) -> Result<()> {
        match op {
            WorldOp::ShiftEdge {
                table,
                target_node,
                source_scope,
                source_node,
                selector,
                delta_weight,
                envelope,
            } => {
                let Ok(t) = self.spec.table_index(table) else { return Ok(()) };
                let Some(&target_node_idx) = self.layouts[t].nodes.get(target_node) else { return Ok(()) };
                self.narrative.tables[t].world.edge_shifts.push(ActiveEdgeShift {
                    start_day: beat.day,
                    target_node_idx,
                    source: Source::new(source_scope.clone(), source_node.clone()),
                    selector: selector.clone(),
                    delta_weight: *delta_weight,
                    envelope: envelope.clone(),
                });
            }
            WorldOp::ShiftNode { table, node, selector, delta_z, envelope } => {
                let Ok(t) = self.spec.table_index(table) else { return Ok(()) };
                let Some(&node_idx) = self.layouts[t].nodes.get(node) else { return Ok(()) };
                self.narrative.tables[t].world.node_shifts.push(ActiveNodeShift {
                    start_day: beat.day,
                    node_idx,
                    node_name: node.clone(),
                    selector: selector.clone(),
                    delta_z: *delta_z,
                    envelope: envelope.clone(),
                });
            }
            WorldOp::ScaleRate { .. } => {}
            WorldOp::SpawnCohort { cohort_id, table, count, pin_block, spread_days, .. } => {
                self.register_and_schedule_cohort(
                    cohort_id,
                    table,
                    *count,
                    *pin_block,
                    *spread_days,
                    now,
                    beat_idx,
                    iv_idx,
                )?;
            }
            WorldOp::CohortActivity { extra_rows_per_day, duration_days, .. } => {
                let end_at = now.plus_days(*duration_days);
                let first_delay = self.narrative_rng.exponential(1.0 / extra_rows_per_day.max(0.05));
                let first_at = now.plus_days(first_delay.min(*duration_days * 0.5));
                if first_at <= end_at {
                    self.engine.schedule(
                        first_at,
                        Action::CohortBurst { beat_idx, intervention_idx: iv_idx, end_at },
                    )?;
                }
            }
            WorldOp::MassLifecycle { table, selector, action, fraction } => {
                self.on_mass_lifecycle(table, selector, action, *fraction)?;
            }
            WorldOp::ReversalBurst { table, duration_days, amount_col, reversal_status, rate } => {
                let Ok(t) = self.spec.table_index(table) else { return Ok(()) };
                if let Ok(amount_col_idx) = self.engine.schema().tables[t].index(amount_col) {
                    let rule = ReversalRule {
                        amount_col_idx,
                        status_col_idx: self.layouts[t].status,
                        reversal_status: reversal_status.clone(),
                        rate: *rate,
                    };
                    self.narrative.tables[t]
                        .world
                        .reversals
                        .push(Windowed::new(beat.day, Some(*duration_days), rule));
                }
            }
            WorldOp::PerturbEntities { table, selector, node_offsets, fraction } => {
                let Ok(t) = self.spec.table_index(table) else { return Ok(()) };
                if !self.table_lifecycle[t].is_present() {
                    return Ok(());
                }
                let resolved: Vec<(usize, f64)> = node_offsets
                    .iter()
                    .filter_map(|(name, &delta)| self.layouts[t].nodes.get(name).map(|&idx| (idx, delta)))
                    .collect();
                if resolved.is_empty() {
                    return Ok(());
                }
                for row_id in self.matching_live_entities(t, selector) {
                    if *fraction < 1.0 && self.narrative_rng.random() >= *fraction {
                        continue;
                    }
                    if let Some(state) = self.entities[t].get_mut(&row_id) {
                        for &(idx, delta) in &resolved {
                            state.values[idx] += delta;
                        }
                        state.recompute_behaviors(&self.layouts[t], &self.spec.params);
                        self.narrative.stats.lifecycle_mutations += 1;
                    }
                }
            }
            WorldOp::ShiftLinking { child_table, fk_column, delta_stay_top, delta_stay_sub, envelope } => {
                let Ok(t) = self.spec.table_index(child_table) else { return Ok(()) };
                if let Some(link_idx) =
                    self.spec.tables[t].links.iter().position(|l| l.column_name() == *fk_column)
                {
                    self.narrative.tables[t].world.link_shifts.push(ActiveLinkShift {
                        start_day: beat.day,
                        link_idx,
                        delta_stay_top: *delta_stay_top,
                        delta_stay_sub: *delta_stay_sub,
                        envelope: envelope.clone(),
                    });
                }
            }
            WorldOp::ShiftWorldFactor { factor, delta_z, envelope } => {
                self.narrative.world_factor_shifts.push(ActiveWorldFactorShift {
                    start_day: beat.day,
                    factor: factor.clone(),
                    delta_z: *delta_z,
                    envelope: envelope.clone(),
                });
            }
            WorldOp::CausalTrigger { source_table, when, target_table, prob, delay_days, envelope, .. } => {
                let Ok(src_t) = self.spec.table_index(source_table) else { return Ok(()) };
                let Ok(tgt_t) = self.spec.table_index(target_table) else { return Ok(()) };
                self.narrative.tables[src_t].world.triggers.push(ActiveCausalTrigger {
                    start_day: beat.day,
                    beat_idx,
                    intervention_idx: iv_idx,
                    target_table: tgt_t,
                    when: when.clone(),
                    prob: *prob,
                    delay_days: *delay_days,
                    envelope: envelope.clone(),
                });
            }
        }
        Ok(())
    }

    fn apply_warehouse_op(
        &mut self,
        op: &WarehouseOp,
        beat: &NarrativeBeat,
        now: Ts,
        beat_idx: usize,
        iv_idx: usize,
    ) -> Result<()> {
        match op {
            WarehouseOp::IngestIncident { table, duration_days, op } => {
                let Ok(t) = self.spec.table_index(table) else { return Ok(()) };
                let schema_t = &self.engine.schema().tables[t];
                let incident = match op {
                    IngestOp::ExtraLag { mean_days } => Some(RowIncident::ExtraLag { mean_days: *mean_days }),
                    IngestOp::NullSpike { column, prob } => schema_t
                        .index(column)
                        .ok()
                        .map(|col_idx| RowIncident::NullSpike { col_idx, prob: *prob }),
                    IngestOp::ScaleValue { column, multiplier } => {
                        schema_t.index(column).ok().map(|col_idx| RowIncident::ScaleValue {
                            col_idx,
                            digits: self.spec.tables[t].column_digits(column),
                            mult: *multiplier,
                        })
                    }
                    IngestOp::SentinelNull { column, sentinel_value, prob } => {
                        schema_t.index(column).ok().map(|col_idx| RowIncident::SentinelNull {
                            col_idx,
                            sentinel: *sentinel_value,
                            prob: *prob,
                        })
                    }
                    IngestOp::TzOffset { column, offset_hours } => {
                        schema_t.index(column).ok().map(|col_idx| RowIncident::TzOffset {
                            col_idx,
                            offset_days: *offset_hours / 24.0,
                        })
                    }
                    IngestOp::RenameCategory { column, old_label, new_label } => {
                        schema_t.index(column).ok().map(|col_idx| RowIncident::CatRename {
                            col_idx,
                            old_label: old_label.clone(),
                            new_label: new_label.clone(),
                        })
                    }
                    IngestOp::DuplicateRow { rate } => Some(RowIncident::Duplicate { rate: *rate }),
                };
                if let Some(inc) = incident {
                    self.narrative.tables[t]
                        .warehouse
                        .incidents
                        .push(Windowed::new(beat.day, *duration_days, inc));
                }
            }
            WarehouseOp::ChurnDim { table, selector, updates_per_entity, duration_days, fraction } => {
                self.on_churn_dim(table, selector, *updates_per_entity, *duration_days, *fraction)?;
            }
            WarehouseOp::BackfillTimestamp { table, column, lookback_days, fraction } => {
                self.on_backfill_timestamp(table, column, *lookback_days, *fraction)?;
            }
            WarehouseOp::LeakTestAccounts { cohort_id, table, count, pin_block, spread_days, .. } => {
                self.register_and_schedule_cohort(
                    cohort_id,
                    table,
                    *count,
                    *pin_block,
                    *spread_days,
                    now,
                    beat_idx,
                    iv_idx,
                )?;
            }
            WarehouseOp::JoinIncident { child_table, fk_column, duration_days, op } => {
                let Ok(child_t) = self.spec.table_index(child_table) else { return Ok(()) };
                let Some(link_idx) =
                    self.spec.tables[child_t].links.iter().position(|l| l.column_name() == *fk_column)
                else {
                    return Ok(());
                };
                match op {
                    JoinOp::OrphanFk { rate } => {
                        if let Ok(col_idx) = self.engine.schema().tables[child_t].index(fk_column) {
                            self.narrative.tables[child_t].warehouse.incidents.push(Windowed::new(
                                beat.day,
                                *duration_days,
                                RowIncident::OrphanFk { col_idx, rate: *rate },
                            ));
                        }
                    }
                    JoinOp::HardDeleteParent { selector, fraction } => {
                        let parent_t = self.layouts[child_t].parents[link_idx];
                        if !self.table_lifecycle[parent_t].is_present() {
                            return Ok(());
                        }
                        let matched = self.matching_live_entities(parent_t, selector);
                        for row_id in matched {
                            if self.pools[parent_t].len() <= 1 {
                                break;
                            }
                            if *fraction < 1.0 && self.narrative_rng.random() >= *fraction {
                                continue;
                            }
                            if self.pools[parent_t].contains(row_id) {
                                self.pools[parent_t].remove(row_id)?;
                            }
                            self.entities[parent_t].remove(&row_id);
                            self.engine.delete(parent_t, row_id, Span::ZERO)?;
                            self.narrative.stats.lifecycle_mutations += 1;
                        }
                    }
                    JoinOp::InactiveParentActivity { rate } => {
                        self.narrative.tables[child_t]
                            .warehouse
                            .inactive_parent_links
                            .push(Windowed::new(
                                beat.day,
                                *duration_days,
                                InactiveParentRule { link_idx, rate: *rate },
                            ));
                    }
                }
            }
            WarehouseOp::LaunchTable { table, seed_rows } => {
                if let Ok(t) = self.spec.table_index(table) {
                    self.launch_table(t, *seed_rows, &beat.id, &beat.arc_id)?;
                }
            }
            WarehouseOp::DeprecateTable { table, drop, drop_after_days } => {
                if let Ok(t) = self.spec.table_index(table) {
                    self.schedule_deprecate_and_drop(
                        t,
                        0.0,
                        *drop,
                        *drop_after_days,
                        beat_idx,
                        &beat.id,
                        &beat.arc_id,
                    )?;
                }
            }
            WarehouseOp::MigrateTable {
                from_table,
                to_table,
                overlap_days,
                dual_write_dup_rate,
                drop_old,
                drop_after_days,
                seed_rows,
            } => {
                if let Ok(to_t) = self.spec.table_index(to_table) {
                    if *overlap_days > 0.0
                        && *dual_write_dup_rate > 0.0
                        && let Ok(from_t) = self.spec.table_index(from_table)
                    {
                        self.narrative.tables[to_t].warehouse.dual_writes.push(Windowed::new(
                            beat.day,
                            Some(*overlap_days),
                            DualWriteMirror { from_table: from_t, rate: *dual_write_dup_rate },
                        ));
                    }
                    self.launch_table(to_t, *seed_rows, &beat.id, &beat.arc_id)?;
                }
                if let Ok(from_t) = self.spec.table_index(from_table) {
                    self.schedule_deprecate_and_drop(
                        from_t,
                        *overlap_days,
                        *drop_old,
                        *drop_after_days,
                        beat_idx,
                        &beat.id,
                        &beat.arc_id,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn schedule_deprecate_and_drop(
        &mut self,
        t: usize,
        freeze_delay_days: f64,
        drop: bool,
        drop_after_days: Option<f64>,
        beat_idx: usize,
        beat_id: &str,
        arc_id: &str,
    ) -> Result<()> {
        let now = self.engine.now();
        let freeze_at = now.plus_days(freeze_delay_days);
        if freeze_delay_days > 0.0 {
            self.engine.schedule(freeze_at, Action::FreezeTable { table: t, beat_idx })?;
        } else {
            self.freeze_table(t, beat_id, arc_id);
        }
        if drop {
            let drop_at = freeze_at.plus_days(drop_after_days.unwrap_or(0.0));
            if drop_at > now {
                self.engine.schedule(drop_at, Action::DropTable { table: t, beat_idx })?;
            } else {
                self.drop_table_now(t, beat_id, arc_id);
            }
        }
        Ok(())
    }

    fn record_schema_event(&mut self, event: &str, t: usize, beat_id: &str, arc_id: &str, now: Ts) {
        self.latents.add(
            "_narrative_schema_events",
            &["event", "table", "beat_id", "arc_id", "occurred_at", "day"],
            vec![
                Value::Str(event.to_owned()),
                Value::Str(self.spec.tables[t].name.clone()),
                Value::Str(beat_id.to_owned()),
                Value::Str(arc_id.to_owned()),
                Value::Ts(now),
                Value::Float(now.days_since(self.start)),
            ],
        );
    }

    fn launch_table(
        &mut self,
        t: usize,
        seed_rows: Option<usize>,
        beat_id: &str,
        arc_id: &str,
    ) -> Result<()> {
        if self.table_lifecycle[t] != TableLifecycle::NotYetLaunched {
            return Ok(());
        }
        let now = self.engine.now();
        self.table_lifecycle[t] = TableLifecycle::Active;
        self.engine.set_table_created_at(t, now);
        self.narrative.stats.tables_launched += 1;
        self.record_schema_event("launch_table", t, beat_id, arc_id, now);

        if self.spec.tables[t].role == Role::Snapshot {
            if let Some(n) = seed_rows {
                for _ in 0..n {
                    self.create(t, Span::ZERO)?;
                }
                if let Some(cadence) = self.spec.tables[t].snapshot_cadence_days
                    && cadence > 0.0
                {
                    self.engine.schedule(now.plus_days(cadence), Action::SnapshotTick(t))?;
                }
            } else {
                self.on_snapshot_tick(t)?;
            }
        } else {
            let n = seed_rows.unwrap_or(self.spec.tables[t].initial_rows);
            for _ in 0..n {
                self.create(t, Span::ZERO)?;
            }
            if self.spec.tables[t].rows_per_day > 0.0 {
                self.rate_epoch[t] += 1;
                self.schedule_arrival(t)?;
            }
        }
        Ok(())
    }

    pub(super) fn freeze_table(&mut self, t: usize, beat_id: &str, arc_id: &str) {
        if matches!(self.table_lifecycle[t], TableLifecycle::Deprecated | TableLifecycle::Dropped) {
            return;
        }
        let now = self.engine.now();
        self.table_lifecycle[t] = TableLifecycle::Deprecated;
        self.rate_epoch[t] += 1;
        self.engine.set_table_deprecated_at(t, now);
        self.narrative.stats.tables_deprecated += 1;
        self.record_schema_event("deprecate_table", t, beat_id, arc_id, now);
    }

    pub(super) fn drop_table_now(&mut self, t: usize, beat_id: &str, arc_id: &str) {
        if self.table_lifecycle[t] == TableLifecycle::Dropped {
            return;
        }
        let now = self.engine.now();
        self.table_lifecycle[t] = TableLifecycle::Dropped;
        self.rate_epoch[t] += 1;
        self.engine.drop_table(t, now);
        self.narrative.stats.tables_dropped += 1;
        self.record_schema_event("drop_table", t, beat_id, arc_id, now);
    }

    pub(super) fn on_cohort_spawn(&mut self, beat_idx: usize, intervention_idx: usize) -> Result<()> {
        let (cohort_id, table, node_offsets, mut category_overrides, name_prefix) =
            match self.narrative.beats[beat_idx].interventions[intervention_idx].clone() {
                Intervention::World(WorldOp::SpawnCohort {
                    cohort_id,
                    table,
                    node_offsets,
                    category_overrides,
                    ..
                }) => (cohort_id, table, node_offsets, category_overrides, None),
                Intervention::Warehouse(WarehouseOp::LeakTestAccounts {
                    cohort_id,
                    table,
                    column,
                    prefix,
                    node_offsets,
                    category_overrides,
                    ..
                }) => (cohort_id, table, node_offsets, category_overrides, Some((column, prefix))),
                _ => return Ok(()),
            };
        let Ok(t) = self.spec.table_index(&table) else { return Ok(()) };
        if !self.table_lifecycle[t].accepts_new_rows() {
            return Ok(());
        }
        if let Some((column, prefix)) = name_prefix {
            let seq = {
                let entry = self.narrative.test_account_seq.entry((beat_idx, intervention_idx)).or_insert(0);
                *entry += 1;
                *entry
            };
            category_overrides.insert(column, format!("{prefix}_{seq:03}"));
        }
        let pin_block = self.narrative.cohorts.get(&cohort_id).map_or((0, 0), |rec| rec.pin_block);
        let Some(parents) = self.pick_parents(t, pin_block, &[]) else {
            return Ok(());
        };
        let overrides = RowOverrides {
            node_offsets: (!node_offsets.is_empty()).then_some(&node_offsets),
            category_overrides: (!category_overrides.is_empty()).then_some(&category_overrides),
            cohort_id: Some(&cohort_id),
            allow_triggers: true,
        };
        let lag = self.plumbing_extra_lag(t);
        if let Some(row_id) = self.insert_row_with_parents(t, pin_block, &parents, lag, &overrides)? {
            let ek = self.entity_key_of(t, row_id);
            if let Some(rec) = self.narrative.cohorts.get_mut(&cohort_id) {
                rec.entity_keys.push(ek);
            }
            self.narrative.stats.cohort_rows_spawned += 1;
            self.latents.add(
                "_narrative_cohorts",
                &["cohort_id", "table", "row_id", "entity_key", "occurred_at"],
                vec![
                    Value::Str(cohort_id),
                    Value::Str(table),
                    Value::Int(row_id),
                    Value::Int(ek),
                    Value::Ts(self.engine.now()),
                ],
            );
        }
        Ok(())
    }

    pub(super) fn on_cohort_burst(
        &mut self,
        beat_idx: usize,
        intervention_idx: usize,
        end_at: Ts,
    ) -> Result<()> {
        let Intervention::World(WorldOp::CohortActivity {
            table,
            source_cohort,
            target_cohort,
            extra_rows_per_day,
            node_offsets,
            ..
        }) = self.narrative.beats[beat_idx].interventions[intervention_idx].clone()
        else {
            return Ok(());
        };
        let Ok(t) = self.spec.table_index(&table) else { return Ok(()) };
        if !self.table_lifecycle[t].accepts_new_rows() {
            return Ok(());
        }

        let pick_cohort_member = |sim: &mut Self, cid: &str| -> Option<(usize, i64)> {
            let rec = sim.narrative.cohorts.get(cid)?;
            let ct = rec.table;
            let live: Vec<i64> = rec
                .entity_keys
                .iter()
                .map(|&ek| sim.current_row_id(ct, ek))
                .filter(|&rid| sim.pools[ct].contains(rid))
                .collect();
            (!live.is_empty()).then(|| (ct, *sim.narrative_rng.pick(&live)))
        };

        let mut forced: Vec<(usize, usize, i64)> = Vec::new();
        let mut home_block: Option<BlockPath> = None;

        if let Some((ct, crow)) = pick_cohort_member(self, &source_cohort)
            && let Some(link_idx) = self.layouts[t].parents.iter().position(|&p| p == ct)
        {
            forced.push((link_idx, ct, crow));
            home_block = self.paths[ct].get(&crow).copied();
        }
        if let Some(ref tc) = target_cohort
            && let Some((ct, crow)) = pick_cohort_member(self, tc)
            && let Some(link_idx) = self.layouts[t]
                .parents
                .iter()
                .enumerate()
                .position(|(idx, &p)| p == ct && !forced.iter().any(|&(li, _, _)| li == idx))
        {
            forced.push((link_idx, ct, crow));
            if home_block.is_none() {
                home_block = self.paths[ct].get(&crow).copied();
            }
        }

        if !forced.is_empty() {
            let home = home_block.unwrap_or((0, 0));
            if let Some(parents) = self.pick_parents(t, home, &forced) {
                let lag = self.arrival_lag(t);
                let overrides = RowOverrides {
                    node_offsets: (!node_offsets.is_empty()).then_some(&node_offsets),
                    category_overrides: None,
                    cohort_id: Some(&source_cohort),
                    allow_triggers: true,
                };
                if self.insert_row_with_parents(t, home, &parents, lag, &overrides)?.is_some() {
                    self.narrative.stats.burst_rows_emitted += 1;
                }
            }
        }

        let next =
            self.engine.now().plus_days(self.narrative_rng.exponential(1.0 / extra_rows_per_day.max(0.05)));
        if next <= end_at {
            self.engine.schedule(next, Action::CohortBurst { beat_idx, intervention_idx, end_at })?;
        }
        Ok(())
    }

    fn on_mass_lifecycle(
        &mut self,
        table: &str,
        selector: &Selector,
        action: &LifecycleOp,
        fraction: f64,
    ) -> Result<()> {
        let Ok(t) = self.spec.table_index(table) else { return Ok(()) };
        if !self.table_lifecycle[t].is_present() {
            return Ok(());
        }
        let now = self.engine.now();

        match action {
            LifecycleOp::Deactivate | LifecycleOp::AnnounceDeactivate { .. } => {
                if self.layouts[t].status.is_none() {
                    return Ok(());
                }
                let effective = match action {
                    LifecycleOp::AnnounceDeactivate { notice_days } => Some(now.plus_days(*notice_days)),
                    _ => None,
                };
                for row_id in self.matching_live_entities(t, selector) {
                    if fraction < 1.0 && self.narrative_rng.random() >= fraction {
                        continue;
                    }
                    if self.entities[t].get(&row_id).is_none_or(|s| s.deactivating) {
                        continue;
                    }
                    let entity_key = self.entity_key_of(t, row_id);
                    self.apply_deactivation(t, row_id, entity_key, effective)?;
                    self.narrative.stats.lifecycle_mutations += 1;
                }
            }
            LifecycleOp::ShiftLevel { factor, announce_days } => {
                if self.layouts[t].level.is_none() {
                    return Ok(());
                }
                let effective = announce_days.map(|days| now.plus_days(days));
                for row_id in self.matching_live_entities(t, selector) {
                    if fraction < 1.0 && self.narrative_rng.random() >= fraction {
                        continue;
                    }
                    let Some(current) = self.level(t, row_id) else { continue };
                    let new_level = round_to(current * factor, 2).max(0.01);
                    self.apply_level_update(t, row_id, new_level, effective)?;
                    self.narrative.stats.lifecycle_mutations += 1;
                }
            }
            LifecycleOp::RestateRecent { lookback_days, column, factor, new_status, spread_days } => {
                let cutoff = now.plus_days(-*lookback_days);
                let time_col = self.layouts[t].time;
                let col_idx = column.as_deref().and_then(|c| self.engine.schema().tables[t].index(c).ok());
                let status_idx = new_status
                    .as_deref()
                    .and_then(|s| self.spec.tables[t].statuses().iter().position(|&cand| cand == s));
                let schema_t = self.engine.schema().tables[t].clone();

                let mut matching_rows: Vec<i64> = Vec::new();
                for (row_id, row) in self.engine.rows(t) {
                    let Value::Ts(created) = row[time_col] else { continue };
                    if created < cutoff {
                        continue;
                    }
                    let ctx = EntitySelectorCtx {
                        bp: self.paths[t].get(&row_id).copied(),
                        fallback_bp: None,
                        cohorts: self.narrative.tables[t].world.row_cohorts.get(&row_id),
                        level_z: self.layouts[t]
                            .level_node
                            .and_then(|li| self.entities[t].get(&row_id).map(|e| e.values[li])),
                        row_cells: Some(row),
                        schema_t: &schema_t,
                    };
                    let matched = ctx.matches_with(selector, |col_name, label| {
                        if let Ok(ci) = schema_t.index(col_name) {
                            return row.get(ci).and_then(Value::as_str) == Some(label);
                        }
                        self.layouts[t].fks.iter().zip(&self.layouts[t].parents).any(|(&fk_col, &p)| {
                            row.get(fk_col)
                                .and_then(Value::as_i64)
                                .and_then(|prow| {
                                    let ci = self.engine.schema().tables[p].index(col_name).ok()?;
                                    Some(self.engine.get(p, prow)?.get(ci)?.as_str() == Some(label))
                                })
                                .unwrap_or(false)
                        })
                    });
                    if matched {
                        matching_rows.push(row_id);
                    }
                }
                for row_id in matching_rows {
                    if fraction < 1.0 && self.narrative_rng.random() >= fraction {
                        continue;
                    }
                    let offset =
                        if *spread_days > 0.0 { self.narrative_rng.uniform(0.0, *spread_days) } else { 0.0 };
                    self.engine.schedule(
                        now.plus_days(offset),
                        Action::NarrativeCorrect {
                            table: t,
                            row_id,
                            col: col_idx,
                            factor: *factor,
                            new_status: status_idx,
                        },
                    )?;
                }
            }
        }
        Ok(())
    }

    fn on_churn_dim(
        &mut self,
        table: &str,
        selector: &Selector,
        updates_per_entity: usize,
        duration_days: f64,
        fraction: f64,
    ) -> Result<()> {
        let Ok(t) = self.spec.table_index(table) else { return Ok(()) };
        if !self.table_lifecycle[t].is_present() {
            return Ok(());
        }
        let now = self.engine.now();
        let matched = self.matching_live_entities(t, selector);
        let n_updates = updates_per_entity.max(1);
        for row_id in matched {
            if fraction < 1.0 && self.narrative_rng.random() >= fraction {
                continue;
            }
            let entity_key = self.entity_key_of(t, row_id);
            for k in 0..n_updates {
                let frac = (k as f64 + 0.5) / (n_updates as f64);
                let jitter = self.narrative_rng.uniform(0.0, 0.25 / (n_updates as f64));
                let at = now.plus_days((duration_days * (frac + jitter)).min(duration_days));
                self.engine.schedule(at, Action::DimUpdate(t, entity_key))?;
            }
        }
        Ok(())
    }

    fn on_backfill_timestamp(
        &mut self,
        table: &str,
        column: &str,
        lookback_days: f64,
        fraction: f64,
    ) -> Result<()> {
        let Ok(t) = self.spec.table_index(table) else { return Ok(()) };
        if !self.table_lifecycle[t].is_present() {
            return Ok(());
        }
        let Ok(col_idx) = self.engine.schema().tables[t].index(column) else {
            return Ok(());
        };
        let now = self.engine.now();
        let cutoff = now.plus_days(-lookback_days);
        let time_col = self.layouts[t].time;
        let target_rows: Vec<i64> = self
            .engine
            .rows(t)
            .filter_map(|(rid, row)| match row[time_col] {
                Value::Ts(ts) if ts >= cutoff && ts <= now => Some(rid),
                _ => None,
            })
            .collect();
        for rid in target_rows {
            if fraction < 1.0 && self.narrative_rng.random() >= fraction {
                continue;
            }
            self.engine.correct(t, rid, &[(col_idx, Value::Ts(now))], Span::ZERO)?;
            self.narrative.stats.corrections_applied += 1;
        }
        Ok(())
    }

    fn matching_live_entities(&self, t: usize, selector: &Selector) -> Vec<i64> {
        let mut ids: Vec<i64> = self.pools[t].ids().to_vec();
        ids.sort_unstable();
        ids.into_iter()
            .filter(|&row_id| {
                let ek = self.entity_key_of(t, row_id);
                self.entity_selector_ctx(t, row_id, ek).matches(selector)
            })
            .collect()
    }

    pub(super) fn maybe_fire_causal_triggers(
        &mut self,
        src_t: usize,
        src_row_id: i64,
        days: f64,
        src_parents: &[Option<(usize, i64)>],
    ) -> Result<()> {
        if self.narrative.tables[src_t].world.triggers.is_empty() {
            return Ok(());
        }
        let triggers = self.narrative.tables[src_t].world.triggers.clone();
        let Some(row_cells) = self.engine.get(src_t, src_row_id).map(<[Value]>::to_vec) else {
            return Ok(());
        };
        let schema_t = self.engine.schema().tables[src_t].clone();
        let bp = self.paths[src_t].get(&src_row_id).copied();
        let cohorts = self.narrative.tables[src_t].world.row_cohorts.get(&src_row_id).cloned();
        let level_z = self.layouts[src_t]
            .level_node
            .and_then(|li| self.entities[src_t].get(&src_row_id).map(|e| e.values[li]));
        let now = self.engine.now();

        for tr in triggers {
            let w = tr.envelope.weight(days - tr.start_day);
            if w <= 0.0 || !self.table_lifecycle[tr.target_table].accepts_new_rows() {
                continue;
            }
            let ctx = EntitySelectorCtx {
                bp,
                fallback_bp: None,
                cohorts: cohorts.as_ref(),
                level_z,
                row_cells: Some(&row_cells),
                schema_t: &schema_t,
            };
            let matched = ctx.matches_with(&tr.when, |col_name, label| {
                if let Ok(ci) = schema_t.index(col_name) {
                    return row_cells.get(ci).and_then(Value::as_str) == Some(label);
                }
                src_parents.iter().flatten().any(|&(p, prow)| {
                    self.engine.schema().tables[p]
                        .index(col_name)
                        .ok()
                        .and_then(|ci| self.engine.get(p, prow).map(|r| r[ci].as_str() == Some(label)))
                        .unwrap_or(false)
                })
            });
            if !matched || self.narrative_rng.random() >= (tr.prob * w).min(1.0) {
                continue;
            }
            let mut forced_parents: Vec<(usize, usize, i64)> = Vec::new();
            for (li, &p) in self.layouts[tr.target_table].parents.iter().enumerate() {
                if p == src_t {
                    forced_parents.push((li, src_t, src_row_id));
                } else if let Some(&(_, prow)) = src_parents.iter().flatten().find(|&&(sp, _)| sp == p) {
                    forced_parents.push((li, p, prow));
                }
            }
            if forced_parents.is_empty() {
                continue;
            }
            let delay = self.narrative_rng.exponential(tr.delay_days);
            self.engine.schedule(
                now.plus_days(delay),
                Action::CausalCascade {
                    target_table: tr.target_table,
                    forced_parents,
                    beat_idx: tr.beat_idx,
                    intervention_idx: tr.intervention_idx,
                },
            )?;
        }
        Ok(())
    }

    pub(super) fn on_causal_cascade(
        &mut self,
        target_table: usize,
        forced_parents: Vec<(usize, usize, i64)>,
        beat_idx: usize,
        intervention_idx: usize,
    ) -> Result<()> {
        if !self.table_lifecycle[target_table].accepts_new_rows() {
            return Ok(());
        }
        let Intervention::World(WorldOp::CausalTrigger { node_offsets, .. }) =
            self.narrative.beats[beat_idx].interventions[intervention_idx].clone()
        else {
            return Ok(());
        };
        let valid_forced: Vec<(usize, usize, i64)> = forced_parents
            .into_iter()
            .filter(|&(_, p, prow)| self.engine.get(p, prow).is_some())
            .collect();
        if valid_forced.is_empty() {
            return Ok(());
        }
        let home = valid_forced
            .iter()
            .find_map(|&(_, p, prow)| self.paths[p].get(&prow).copied())
            .unwrap_or_else(|| self.sample_block(target_table));
        let Some(parents) = self.pick_parents(target_table, home, &valid_forced) else {
            return Ok(());
        };
        let lag = self.arrival_lag(target_table);
        let overrides = RowOverrides {
            node_offsets: (!node_offsets.is_empty()).then_some(&node_offsets),
            category_overrides: None,
            cohort_id: None,
            allow_triggers: false,
        };
        if self.insert_row_with_parents(target_table, home, &parents, lag, &overrides)?.is_some() {
            self.narrative.stats.burst_rows_emitted += 1;
        }
        Ok(())
    }

    pub(super) fn on_narrative_correct(
        &mut self,
        t: usize,
        row_id: i64,
        col: Option<usize>,
        factor: Option<f64>,
        new_status: Option<usize>,
    ) -> Result<()> {
        let Some(row) = self.engine.get(t, row_id).map(<[Value]>::to_vec) else {
            return Ok(());
        };
        let mut changes: Vec<(usize, Value)> = Vec::new();
        if let (Some(c), Some(f)) = (col, factor)
            && let Some(v) = row[c].as_f64()
        {
            let col_name = &self.engine.schema().tables[t].columns[c].name;
            let digits = self.spec.tables[t].column_digits(col_name);
            changes.push((c, Value::Float(round_to((v * f).max(0.0), digits))));
        }
        if let (Some(st_idx), Some(st_col)) = (new_status, self.layouts[t].status)
            && let Some(&label) = self.spec.tables[t].statuses().get(st_idx)
        {
            changes.push((st_col, Value::from(label)));
        }
        if !changes.is_empty() {
            let lag = self.plumbing_extra_lag(t);
            self.engine.correct(t, row_id, &changes, lag)?;
            self.narrative.stats.corrections_applied += 1;
        }
        Ok(())
    }
}
