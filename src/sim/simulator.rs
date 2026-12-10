//! Core discrete-event simulator for random warehouse worlds.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::causal::rates::next_arrival;
use crate::causal::readout::{FeatureKind, category_label, logit, round_to, sigmoid};
use crate::causal::scm::{NodeRole, SELF, Source, TIME, WORLD};
use crate::error::{Result, invalid};
use crate::narrative::{NarrativeStats, NarrativeTimeline, Selector};
use crate::rng::{Rng, Stream};
use crate::sim::engine::Engine;
use crate::store::result::{Latents, SimulationResult};
use crate::store::schema::{ColumnType, Table, TableLifecycle, Value};
use crate::time::{DAYS_PER_YEAR, Span, Ts};
use crate::warehouse::graphs::{BlockPath, BlockPool};

use super::interventions::{EntitySelectorCtx, NarrativeState, eval_entity_behavior_shift};
use crate::warehouse::{
    DISPLAY_NAME_COL, DRIFT, ENTITY_KEY_COL, FAILURE, FeatureSpec, HAZARD, IS_CURRENT_COL, LEVEL_COL,
    LinkCardinality, NoiseColumnKind, NoiseColumnSpec, PROPENSITY, RANDOM_GENERATOR, RandomParams,
    RandomWorldSpec, Role, STATUS_COL, ScdType, TableSpec, UPDATED_AT_COL, VALID_TO_COL,
};

pub(super) const CHECK_INTERVAL_DAYS: f64 = 7.0;
const LINK_ATTEMPTS: usize = 32;

#[derive(Clone, Debug)]
pub(super) enum Action {
    Bootstrap,
    Arrival {
        table: usize,
        epoch: u64,
    },
    SnapshotTick(usize),
    Resolve {
        table: usize,
        row_id: i64,
        failure: f64,
        parent: Option<(usize, i64)>,
    },
    HazardCheck(usize, i64),
    Retire(usize, i64),
    LevelChange(usize, i64),
    DimUpdate(usize, i64),
    Restate(usize, i64, usize),
    Delete(usize, i64),
    NarrativeBeat(usize),
    CohortSpawn {
        beat_idx: usize,
        intervention_idx: usize,
    },
    CohortBurst {
        beat_idx: usize,
        intervention_idx: usize,
        end_at: Ts,
    },
    CausalCascade {
        target_table: usize,
        forced_parents: Vec<(usize, usize, i64)>,
        beat_idx: usize,
        intervention_idx: usize,
    },
    NarrativeCorrect {
        table: usize,
        row_id: i64,
        col: Option<usize>,
        factor: Option<f64>,
        new_status: Option<usize>,
    },
    FreezeTable {
        table: usize,
        beat_idx: usize,
    },
    DropTable {
        table: usize,
        beat_idx: usize,
    },
}

pub(super) struct RowOverrides<'a> {
    pub(super) node_offsets: Option<&'a BTreeMap<String, f64>>,
    pub(super) category_overrides: Option<&'a BTreeMap<String, String>>,
    pub(super) cohort_id: Option<&'a str>,
    pub(super) allow_triggers: bool,
}

impl Default for RowOverrides<'_> {
    fn default() -> Self {
        RowOverrides { node_offsets: None, category_overrides: None, cohort_id: None, allow_triggers: true }
    }
}

/// Resolved column positions and causal-node indices of one table.
#[derive(Clone, Debug)]
pub(super) struct Layout {
    pub(super) time: usize,
    pub(super) updated_at: Option<usize>,
    pub(super) entity_key: Option<usize>,
    pub(super) valid_to: Option<usize>,
    pub(super) is_current: Option<usize>,
    pub(super) display_name: Option<usize>,
    pub(super) fks: Vec<usize>,
    pub(super) features: Vec<usize>,
    pub(super) noise: Vec<usize>,
    pub(super) status: Option<usize>,
    pub(super) status_ann: Option<(usize, usize)>,
    pub(super) level: Option<usize>,
    pub(super) level_ann: Option<(usize, usize)>,
    pub(super) parents: Vec<usize>,
    pub(super) nodes: HashMap<String, usize>,
    pub(super) level_node: Option<usize>,
    pub(super) propensity: Option<usize>,
    pub(super) hazard: Option<usize>,
    pub(super) drift: Option<usize>,
    pub(super) failure: Option<usize>,
    pub(super) latent_columns: Vec<String>,
}

impl Layout {
    fn new(spec: &RandomWorldSpec, table: &TableSpec, schema: &Table, is_referenced: bool) -> Result<Layout> {
        let node = |name: &str| table.scm.index(name);
        let mut latent_columns = vec![table.pkey()];
        latent_columns.extend(table.scm.nodes.iter().map(|n| n.name.clone()));
        if is_referenced || table.role == Role::Entity {
            latent_columns.extend(["top_block", "sub_block", "propensity", "hazard"].map(str::to_owned));
        }
        let status = table.has_status.then(|| schema.index(STATUS_COL)).transpose()?;
        let status_ann = status.and_then(|c| schema.announcement_indices(c));
        let level = table.has_level().then(|| schema.index(LEVEL_COL)).transpose()?;
        let level_ann = level.and_then(|c| schema.announcement_indices(c));
        let is_scd1 = table.scd_type == ScdType::Type1;
        let is_scd2 = table.scd_type == ScdType::Type2;
        Ok(Layout {
            time: schema.index(table.time_col_name())?,
            updated_at: is_scd1.then(|| schema.index(UPDATED_AT_COL)).transpose()?,
            entity_key: is_scd2.then(|| schema.index(ENTITY_KEY_COL)).transpose()?,
            valid_to: is_scd2.then(|| schema.index(VALID_TO_COL)).transpose()?,
            is_current: is_scd2.then(|| schema.index(IS_CURRENT_COL)).transpose()?,
            display_name: table.has_display_name.then(|| schema.index(DISPLAY_NAME_COL)).transpose()?,
            fks: table.links.iter().map(|l| schema.index(&l.column_name())).collect::<Result<_>>()?,
            features: table.features.iter().map(|f| schema.index(&f.name)).collect::<Result<_>>()?,
            noise: table.noise_columns.iter().map(|nc| schema.index(&nc.name)).collect::<Result<_>>()?,
            status,
            status_ann,
            level,
            level_ann,
            parents: table.links.iter().map(|l| spec.table_index(&l.parent)).collect::<Result<_>>()?,
            nodes: table.scm.nodes.iter().enumerate().map(|(i, n)| (n.name.clone(), i)).collect(),
            level_node: node(LEVEL_COL),
            propensity: node(PROPENSITY),
            hazard: node(HAZARD),
            drift: node(DRIFT),
            failure: node(FAILURE),
            latent_columns,
        })
    }
}

#[derive(Clone, Debug)]
pub(super) struct EntityRow {
    pub(super) values: Vec<f64>,
    pub(super) propensity: f64,
    pub(super) hazard: f64,
    pub(super) drift: f64,
    pub(super) base_level: Option<f64>,
    pub(super) failures: u32,
    pub(super) deactivating: bool,
}

impl EntityRow {
    fn from_values(
        values: Vec<f64>,
        layout: &Layout,
        params: &RandomParams,
        base_level: Option<f64>,
    ) -> Self {
        let mut row = EntityRow {
            values,
            propensity: 1.0,
            hazard: params.deactivations_per_year,
            drift: 0.0,
            base_level,
            failures: 0,
            deactivating: false,
        };
        row.recompute_behaviors(layout, params);
        row
    }

    pub(super) fn recompute_behaviors(&mut self, layout: &Layout, params: &RandomParams) {
        self.propensity = sigmoid(0.5 + 1.5 * layout.propensity.map_or(0.0, |i| self.values[i])).max(0.05);
        self.hazard =
            params.deactivations_per_year * (0.8 * layout.hazard.map_or(0.0, |i| self.values[i])).exp();
        self.drift = 0.05 * layout.drift.map_or(0.0, |i| self.values[i]);
    }
}

pub struct RandomSimulator {
    pub(super) spec: RandomWorldSpec,
    config: serde_json::Value,
    seed: u64,
    pub(super) start: Ts,
    pub(super) engine: Engine<Action>,
    pub(super) rng: Rng,
    pub(super) narrative_rng: Rng,
    pub(super) bootstrapped: bool,
    pub(super) latents: Latents,
    pub(super) layouts: Vec<Layout>,
    pub(super) is_referenced: Vec<bool>,
    pub(super) pools: Vec<BlockPool>,
    pub(super) paths: Vec<HashMap<i64, BlockPath>>,
    pub(super) entities: Vec<HashMap<i64, EntityRow>>,
    /// Claimed parent entity keys for `LinkCardinality::OneToOne` links: `[table][link_idx]`.
    claimed_one_to_one: Vec<Vec<HashSet<i64>>>,
    /// Next natural `entity_key` for `ScdType::Type2` tables.
    next_entity_key: Vec<i64>,
    /// For `ScdType::Type2` tables: natural `entity_key` -> current surrogate `row_id`.
    current_version: Vec<HashMap<i64, i64>>,
    /// For `ScdType::Type2` tables: surrogate `row_id` -> natural `entity_key`.
    pub(super) row_to_key: Vec<HashMap<i64, i64>>,
    /// Per-table epoch counter so dynamic `ScaleRate` beats supersede stale scheduled arrivals.
    pub(super) rate_epoch: Vec<u64>,
    /// Per-table schema lifecycle state (`Dormant` / `Active` / `Frozen` / `Dropped`).
    pub(super) table_lifecycle: Vec<TableLifecycle>,
    /// Narrative beats, cohorts, active modifiers, and runtime stats.
    pub(super) narrative: NarrativeState,
}

impl RandomSimulator {
    pub fn new(
        spec: RandomWorldSpec,
        seed: u64,
        start: Ts,
        config: Option<serde_json::Value>,
    ) -> Result<Self> {
        if !spec.calibrated {
            return invalid("Calibrate the spec before simulating it");
        }
        let schema = spec.schema()?;
        let n = spec.tables.len();
        let mut is_referenced = vec![false; n];
        for t in &spec.tables {
            for l in &t.links {
                is_referenced[spec.table_index(&l.parent)?] = true;
            }
        }
        let layouts = spec
            .tables
            .iter()
            .zip(&schema.tables)
            .enumerate()
            .map(|(i, (t, s))| Layout::new(&spec, t, s, is_referenced[i]))
            .collect::<Result<Vec<_>>>()?;
        let config = config.unwrap_or_else(|| serde_json::json!({ "spec": spec }));
        let pools =
            spec.tables.iter().map(|t| BlockPool::new(t.top_weights.len(), t.sub_weights.len())).collect();
        let claimed_one_to_one =
            spec.tables.iter().map(|t| t.links.iter().map(|_| HashSet::new()).collect()).collect();
        let mut engine = Engine::new(schema, start);
        engine.schedule(start, Action::Bootstrap)?;
        Ok(RandomSimulator {
            spec,
            config,
            seed,
            start,
            engine,
            rng: Rng::new(seed, Stream::Events),
            narrative_rng: Rng::new(seed, Stream::Narrative),
            bootstrapped: false,
            latents: Latents::default(),
            layouts,
            is_referenced,
            pools,
            paths: vec![HashMap::new(); n],
            entities: vec![HashMap::new(); n],
            claimed_one_to_one,
            next_entity_key: vec![1; n],
            current_version: vec![HashMap::new(); n],
            row_to_key: vec![HashMap::new(); n],
            rate_epoch: vec![0; n],
            table_lifecycle: vec![TableLifecycle::Active; n],
            narrative: NarrativeState::new(n),
        })
    }

    /// Advance the discrete-event engine through all actions due at or before `until`.
    pub fn step_until(&mut self, until: Ts) -> Result<()> {
        if until < self.start {
            return invalid("until must not precede start");
        }
        while let Some(action) = self.engine.pop_due(until) {
            self.handle(action)?;
        }
        Ok(())
    }

    /// Finalize the simulation and return the immutable [`SimulationResult`].
    pub fn finish(self, end: Ts) -> Result<SimulationResult> {
        if end < self.start {
            return invalid("end must not precede start");
        }
        let (schema, events) = self.engine.into_parts();
        Ok(SimulationResult {
            generator: RANDOM_GENERATOR.to_owned(),
            schema,
            config: self.config,
            seed: self.seed,
            start: self.start,
            end,
            events,
            latents: self.latents,
        })
    }

    /// Replace or update the metadata config JSON attached to the final [`SimulationResult`].
    pub fn set_config(&mut self, config: serde_json::Value) {
        self.config = config;
    }

    /// Runtime execution statistics for narrative beats fired so far.
    #[must_use]
    pub fn narrative_stats(&self) -> &NarrativeStats {
        &self.narrative.stats
    }

    pub fn run(mut self, end: Ts) -> Result<SimulationResult> {
        self.step_until(end)?;
        self.finish(end)
    }

    fn handle(&mut self, action: Action) -> Result<()> {
        match action {
            Action::Bootstrap => {
                self.bootstrapped = true;
                for t in 0..self.spec.tables.len() {
                    if self.table_lifecycle[t] == TableLifecycle::NotYetLaunched {
                        continue;
                    }
                    for _ in 0..self.spec.tables[t].initial_rows {
                        self.create(t, Span::ZERO)?;
                    }
                }
                for t in 0..self.spec.tables.len() {
                    if !self.table_lifecycle[t].accepts_new_rows() {
                        continue;
                    }
                    if self.spec.tables[t].role == Role::Snapshot {
                        if let Some(cadence) = self.spec.tables[t].snapshot_cadence_days
                            && cadence > 0.0
                        {
                            self.engine.schedule(self.start.plus_days(cadence), Action::SnapshotTick(t))?;
                        }
                    } else if self.spec.tables[t].rows_per_day > 0.0 {
                        self.schedule_arrival(t)?;
                    }
                }
                Ok(())
            }
            Action::Arrival { table: t, epoch } => {
                if epoch != self.rate_epoch[t] || !self.table_lifecycle[t].accepts_new_rows() {
                    return Ok(());
                }
                let lag = self.arrival_lag(t);
                self.create(t, lag)?;
                self.schedule_arrival(t)
            }
            Action::SnapshotTick(t) => {
                if !self.table_lifecycle[t].accepts_new_rows() {
                    return Ok(());
                }
                self.on_snapshot_tick(t)
            }
            Action::Resolve { table: t, .. }
            | Action::HazardCheck(t, _)
            | Action::Retire(t, _)
            | Action::LevelChange(t, _)
            | Action::DimUpdate(t, _)
            | Action::Restate(t, _, _)
            | Action::Delete(t, _)
            | Action::NarrativeCorrect { table: t, .. }
                if !self.table_lifecycle[t].is_present() =>
            {
                Ok(())
            }
            Action::Resolve { table, row_id, failure, parent } => {
                self.on_resolve(table, row_id, failure, parent)
            }
            Action::HazardCheck(t, entity_key) => self.on_hazard_check(t, entity_key),
            Action::Retire(t, entity_key) => {
                let row_id = self.current_row_id(t, entity_key);
                if self.pools[t].contains(row_id) {
                    self.pools[t].remove(row_id)?;
                }
                self.narrative.tables[t].world.inactive_entities.push(row_id);
                Ok(())
            }
            Action::LevelChange(t, entity_key) => self.on_level_change(t, entity_key),
            Action::DimUpdate(t, entity_key) => self.on_dim_update(t, entity_key),
            Action::Restate(t, row_id, feature) => self.on_restate(t, row_id, feature),
            Action::Delete(t, row_id) => self.engine.delete(t, row_id, Span::ZERO),
            Action::NarrativeBeat(beat_idx) => self.on_narrative_beat(beat_idx),
            Action::CohortSpawn { beat_idx, intervention_idx } => {
                self.on_cohort_spawn(beat_idx, intervention_idx)
            }
            Action::CohortBurst { beat_idx, intervention_idx, end_at } => {
                self.on_cohort_burst(beat_idx, intervention_idx, end_at)
            }
            Action::CausalCascade { target_table, forced_parents, beat_idx, intervention_idx } => {
                self.on_causal_cascade(target_table, forced_parents, beat_idx, intervention_idx)
            }
            Action::NarrativeCorrect { table, row_id, col, factor, new_status } => {
                self.on_narrative_correct(table, row_id, col, factor, new_status)
            }
            Action::FreezeTable { table, beat_idx } => {
                let (beat_id, arc_id) = self.beat_ids(beat_idx);
                self.freeze_table(table, &beat_id, &arc_id);
                Ok(())
            }
            Action::DropTable { table, beat_idx } => {
                let (beat_id, arc_id) = self.beat_ids(beat_idx);
                self.drop_table_now(table, &beat_id, &arc_id);
                Ok(())
            }
        }
    }

    // ---- helpers ------------------------------------------------------------------------------

    pub(super) fn current_row_id(&self, t: usize, entity_key: i64) -> i64 {
        self.current_version[t].get(&entity_key).copied().unwrap_or(entity_key)
    }

    pub(super) fn entity_key_of(&self, t: usize, row_id: i64) -> i64 {
        self.row_to_key[t].get(&row_id).copied().unwrap_or(row_id)
    }

    fn delay(&mut self, mean_days: f64) -> Ts {
        self.engine.now().plus_days(self.rng.exponential(mean_days))
    }

    fn record_lag(&mut self) -> Span {
        let p = &self.spec.params;
        if self.rng.random() < p.late_record_prob {
            Span::days(self.rng.exponential(p.late_record_mean_days))
        } else {
            Span::ZERO
        }
    }

    fn record_lag_for(&mut self, t: usize) -> Span {
        let base = self.record_lag();
        let extra = self.plumbing_extra_lag(t);
        Span(base.0.saturating_add(extra.0))
    }

    pub(super) fn arrival_lag(&mut self, t: usize) -> Span {
        match self.spec.tables[t].role {
            Role::Activity | Role::EventStream => self.record_lag_for(t),
            _ => self.plumbing_extra_lag(t),
        }
    }

    pub(super) fn level(&self, t: usize, row_id: i64) -> Option<f64> {
        let col = self.layouts[t].level?;
        self.engine.get(t, row_id)?[col].as_f64()
    }

    pub(super) fn schedule_arrival(&mut self, t: usize) -> Result<()> {
        let table = &self.spec.tables[t];
        let (pattern, base, start) = (&table.rate_pattern, table.rows_per_day, self.start);
        let scales = &self.narrative.tables[t].world.rate_scales;
        let epoch = self.rate_epoch[t];
        let when = if scales.is_empty() {
            next_arrival(
                &mut self.rng,
                self.engine.now(),
                |at| base * pattern.value(at.days_since(start)).exp(),
                |_, _| base * pattern.upper().exp(),
            )
        } else {
            next_arrival(
                &mut self.rng,
                self.engine.now(),
                |at| {
                    let d = at.days_since(start);
                    let mut mult = 1.0;
                    for sc in scales {
                        let w = sc.envelope.weight(d - sc.start_day);
                        if w > 0.0 {
                            mult *= 1.0 + (sc.multiplier - 1.0) * w;
                        }
                    }
                    (base * pattern.value(d).exp() * mult).max(0.0)
                },
                |t0, t1| {
                    let (d0, d1) = (t0.days_since(start), t1.days_since(start));
                    let mut max_mult = 1.0;
                    for sc in scales {
                        let w_max = sc.envelope.max_over(d0 - sc.start_day, d1 - sc.start_day);
                        if sc.multiplier > 1.0 && w_max > 0.0 {
                            max_mult *= 1.0 + (sc.multiplier - 1.0) * w_max;
                        }
                    }
                    base * pattern.upper().exp() * max_mult
                },
            )
        };
        self.engine.schedule(when, Action::Arrival { table: t, epoch })
    }

    /// Update a mutable column immediately (with `updated_at` if present), or announce it for a
    /// future `effective_at` timestamp when announcement columns exist.
    pub(super) fn apply_column_change(
        &mut self,
        t: usize,
        row_id: i64,
        col: usize,
        value: Value,
        effective: Option<Ts>,
        has_ann: bool,
    ) -> Result<()> {
        let now = self.engine.now();
        if let Some(eff) = effective.filter(|&e| e > now)
            && has_ann
        {
            return self.engine.announce(t, row_id, col, value, eff, Span::ZERO);
        }
        let mut changes = vec![(col, value)];
        if let Some(ua) = self.layouts[t].updated_at {
            changes.push((ua, Value::Ts(now)));
        }
        self.engine.update(t, row_id, &changes, Span::ZERO)
    }

    /// Mark an entity as deactivating, update or announce its status, and either schedule `Retire`
    /// at `effective` (when `Some` and announcement columns exist) or remove it from the active
    /// pool immediately (when `None`).
    pub(super) fn apply_deactivation(
        &mut self,
        t: usize,
        row_id: i64,
        entity_key: i64,
        effective: Option<Ts>,
    ) -> Result<()> {
        let status_col = self.layouts[t].status.expect("deactivating entity has a status column");
        let has_ann = self.layouts[t].status_ann.is_some();
        self.entities[t].get_mut(&row_id).expect("known entity").deactivating = true;
        self.apply_column_change(t, row_id, status_col, Value::from("inactive"), effective, has_ann)?;
        if let Some(at) = effective.filter(|_| has_ann) {
            self.engine.schedule(at, Action::Retire(t, entity_key))?;
        } else {
            if self.pools[t].contains(row_id) {
                self.pools[t].remove(row_id)?;
            }
            self.narrative.tables[t].world.inactive_entities.push(row_id);
        }
        Ok(())
    }

    /// Apply a level update (immediate or announced ahead of time).
    pub(super) fn apply_level_update(
        &mut self,
        t: usize,
        row_id: i64,
        new_level: f64,
        effective: Option<Ts>,
    ) -> Result<()> {
        let level_col = self.layouts[t].level.expect("level update needs a level column");
        let has_ann = self.layouts[t].level_ann.is_some();
        self.apply_column_change(t, row_id, level_col, Value::Float(new_level), effective, has_ann)?;
        Ok(())
    }

    fn record_entity_latent(&mut self, t: usize, row_id: i64, path: BlockPath, state: &EntityRow) {
        let layout = &self.layouts[t];
        let mut latent: Vec<Value> = Vec::with_capacity(layout.latent_columns.len());
        latent.push(Value::Int(row_id));
        latent.extend(state.values.iter().map(|v| Value::Float(*v)));
        latent.extend([
            Value::Int(path.0 as i64),
            Value::Int(path.1 as i64),
            Value::Float(state.propensity),
            Value::Float(state.hazard),
        ]);
        self.latents.add(&self.spec.tables[t].name, &layout.latent_columns, latent);
    }

    // ---- row creation -------------------------------------------------------------------------

    pub(super) fn sample_block(&mut self, t: usize) -> BlockPath {
        let table = &self.spec.tables[t];
        (self.rng.weighted(&table.top_weights), self.rng.weighted(&table.sub_weights))
    }

    pub(super) fn create(&mut self, t: usize, lag: Span) -> Result<Option<i64>> {
        let home = self.sample_block(t);
        let Some(parents) = self.pick_parents(t, home, &[]) else {
            return Ok(None);
        };
        self.insert_row_with_parents(t, home, &parents, lag, &RowOverrides::default())
    }

    /// Pick parents for each FK link of `t`; `forced_parents` may pre-fill specific link indices
    /// (used by `CohortActivity` bursts to wire directly to narrative cohorts).
    pub(super) fn pick_parents(
        &mut self,
        t: usize,
        home: BlockPath,
        forced_parents: &[(usize, usize, i64)],
    ) -> Option<Vec<Option<(usize, i64)>>> {
        let days = self.engine.now().days_since(self.start);
        let mut anchor = home;
        let n_links = self.spec.tables[t].links.len();
        let mut parents: Vec<Option<(usize, i64)>> = Vec::with_capacity(n_links);
        let mut has_anchor = false;
        for link_idx in 0..n_links {
            let p = self.layouts[t].parents[link_idx];
            if let Some(&(_, fp, frow)) = forced_parents.iter().find(|&&(li, _, _)| li == link_idx) {
                let self_ref = self.spec.tables[t].links[link_idx].self_ref;
                if !has_anchor
                    && !self_ref
                    && let Some(&bp) = self.paths[fp].get(&frow)
                {
                    anchor = bp;
                    has_anchor = true;
                }
                parents.push(Some((fp, frow)));
                continue;
            }
            let (null_prob, self_ref, base_stay_top, base_stay_sub) = {
                let link = &self.spec.tables[t].links[link_idx];
                (link.null_prob, link.self_ref, link.stay_top, link.stay_sub)
            };
            if null_prob > 0.0 && self.rng.random() < null_prob {
                parents.push(None);
                continue;
            }
            if let Some(inactive_row) = self.maybe_pick_inactive_parent(t, link_idx, p, days) {
                if !has_anchor
                    && !self_ref
                    && let Some(&bp) = self.paths[p].get(&inactive_row)
                {
                    anchor = bp;
                    has_anchor = true;
                }
                parents.push(Some((p, inactive_row)));
                continue;
            }
            if self_ref && self.pools[p].is_empty() {
                parents.push(None);
                continue;
            }
            let (eff_stay_top, eff_stay_sub) =
                self.effective_link_homophily(t, link_idx, base_stay_top, base_stay_sub, days);
            let link = &self.spec.tables[t].links[link_idx];
            let target =
                (link.top_map[anchor.0 % link.top_map.len()], link.sub_map[anchor.1 % link.sub_map.len()]);
            let entities = &self.entities[p];
            let claimed = &self.claimed_one_to_one[t][link_idx];
            let is_one_to_one = link.cardinality == LinkCardinality::OneToOne;
            let row_to_key = &self.row_to_key[p];
            let (engine, level_col) = (&self.engine, self.layouts[p].level);
            let node_shifts = &self.narrative.tables[p].world.node_shifts;
            let has_prop_shift = node_shifts.iter().any(|s| s.node_name == PROPENSITY);
            let paths_p = &self.paths[p];
            let entity_cohorts_p = &self.narrative.tables[p].world.entity_cohorts;
            let level_node_p = self.layouts[p].level_node;
            let schema_p = &self.engine.schema().tables[p];
            let accept = |row: i64| {
                let ek = row_to_key.get(&row).copied().unwrap_or(row);
                if is_one_to_one && claimed.contains(&ek) {
                    return 0.0;
                }
                let state = &entities[&row];
                let mut weight = state.propensity.powf(link.propensity_power);
                if has_prop_shift {
                    let ctx = EntitySelectorCtx {
                        bp: paths_p.get(&row).copied(),
                        fallback_bp: None,
                        cohorts: entity_cohorts_p.get(&ek),
                        level_z: level_node_p.map(|i| state.values[i]),
                        row_cells: engine.get(p, row),
                        schema_t: schema_p,
                    };
                    let extra = eval_entity_behavior_shift(node_shifts, days, PROPENSITY, &ctx);
                    if extra != 0.0 {
                        weight *= (0.7 * extra).exp().clamp(0.1, 10.0);
                    }
                }
                if let (Some(base), Some(col)) = (state.base_level, level_col)
                    && link.elasticity > 0.0
                    && let Some(current) = engine.get(p, row).and_then(|r| r[col].as_f64())
                {
                    weight *= (base / current).powf(link.elasticity).min(1.0);
                }
                weight
            };
            let chosen = self.pools[p].choose(
                &mut self.rng,
                target,
                eff_stay_top,
                eff_stay_sub,
                accept,
                LINK_ATTEMPTS,
            );
            let Some(chosen) = chosen else {
                if null_prob > 0.0 || self_ref {
                    parents.push(None);
                    continue;
                }
                return None;
            };
            if !has_anchor && !self_ref {
                anchor = self.paths[p][&chosen];
                has_anchor = true;
            }
            parents.push(Some((p, chosen)));
        }
        Some(parents)
    }

    pub(super) fn insert_row_with_parents(
        &mut self,
        t: usize,
        home: BlockPath,
        parents: &[Option<(usize, i64)>],
        lag: Span,
        overrides: &RowOverrides<'_>,
    ) -> Result<Option<i64>> {
        let table = &self.spec.tables[t];
        let layout = &self.layouts[t];
        let now = self.engine.now();
        let days = now.days_since(self.start);
        let time_values: Vec<f64> = table.time_patterns.iter().map(|p| p.value(days)).collect();

        // Collect all narrative cohort IDs inherited from this row or any of its parents.
        let mut inherited_cohorts: HashSet<String> = HashSet::new();
        if let Some(cid) = overrides.cohort_id {
            inherited_cohorts.insert(cid.to_owned());
        }
        for &(p, prow) in parents.iter().flatten() {
            let ek = self.entity_key_of(p, prow);
            if let Some(set) = self.narrative.tables[p].world.entity_cohorts.get(&ek) {
                inherited_cohorts.extend(set.iter().cloned());
            }
            if let Some(set) = self.narrative.tables[p].world.row_cohorts.get(&prow) {
                inherited_cohorts.extend(set.iter().cloned());
            }
        }

        let (entities, layouts, engine, paths, world_factors) = (
            &self.entities,
            &self.layouts,
            &self.engine,
            &self.paths,
            &self.narrative.world_factor_shifts,
        );
        let external = |src: &Source| -> f64 {
            if src.scope == TIME {
                return src.node[1..].parse::<usize>().map_or(0.0, |k| time_values[k]);
            }
            if src.scope == WORLD {
                return world_factors
                    .iter()
                    .filter(|sh| sh.factor == src.node)
                    .map(|sh| sh.delta_z * sh.envelope.weight(days - sh.start_day))
                    .sum();
            }
            let Some(k) = table.links.iter().position(|l| l.scope_name() == src.scope) else {
                return 0.0;
            };
            let Some((p, row)) = parents[k] else {
                return 0.0;
            };
            let Some(&node_i) = layouts[p].nodes.get(&src.node) else {
                return 0.0;
            };
            entities[p][&row].values[node_i]
        };

        let has_narrative_scm = !self.narrative.tables[t].world.edge_shifts.is_empty()
            || !self.narrative.tables[t].world.node_shifts.is_empty()
            || overrides.node_offsets.is_some();

        let values = if has_narrative_scm {
            let primary_parent_bp = parents
                .iter()
                .flatten()
                .next()
                .and_then(|&(p, prow)| paths[p].get(&prow).copied())
                .unwrap_or(home);
            let parent_level_z = parents
                .iter()
                .flatten()
                .find_map(|&(p, prow)| layouts[p].level_node.map(|li| entities[p][&prow].values[li]));
            let schema_t = &engine.schema().tables[t];
            let matches_insert_selector = |sel: &Selector, computed: &[f64]| -> bool {
                let ctx = EntitySelectorCtx {
                    bp: Some(home),
                    fallback_bp: Some(primary_parent_bp),
                    cohorts: Some(&inherited_cohorts),
                    level_z: layout.level_node.and_then(|li| computed.get(li).copied()).or(parent_level_z),
                    row_cells: None,
                    schema_t,
                };
                ctx.matches_with(sel, |column, label| {
                    if let Some(f) = table.features.iter().find(|f| f.name == column)
                        && let Some(&ni) = layout.nodes.get(&f.name)
                        && let Some(&z) = computed.get(ni)
                        && category_label(f.readout.category_index(z)) == label
                    {
                        return true;
                    }
                    parents.iter().flatten().any(|&(p, prow)| {
                        engine.schema().tables[p]
                            .index(column)
                            .ok()
                            .and_then(|ci| engine.get(p, prow).map(|r| r[ci].as_str() == Some(label)))
                            .unwrap_or(false)
                    })
                })
            };

            let edge_shifts = &self.narrative.tables[t].world.edge_shifts;
            let node_shifts = &self.narrative.tables[t].world.node_shifts;
            table.scm.evaluate_with(
                &mut self.rng,
                external,
                |node_idx, _, computed| {
                    let mut delta = 0.0;
                    for es in edge_shifts {
                        if es.target_node_idx != node_idx {
                            continue;
                        }
                        let w = es.envelope.weight(days - es.start_day);
                        if w <= 0.0 || !matches_insert_selector(&es.selector, computed) {
                            continue;
                        }
                        let input = if es.source.scope == SELF {
                            table
                                .scm
                                .index(&es.source.node)
                                .and_then(|i| computed.get(i).copied())
                                .unwrap_or(0.0)
                        } else {
                            external(&es.source)
                        };
                        delta += es.delta_weight * w * input;
                    }
                    delta
                },
                |node_idx, node, computed| {
                    let mut delta = 0.0;
                    for ns in node_shifts {
                        if ns.node_idx != node_idx {
                            continue;
                        }
                        let w = ns.envelope.weight(days - ns.start_day);
                        if w > 0.0 && matches_insert_selector(&ns.selector, computed) {
                            delta += ns.delta_z * w;
                        }
                    }
                    if let Some(offs) = overrides.node_offsets
                        && let Some(&d) = offs.get(&node.name)
                    {
                        delta += d;
                    }
                    delta
                },
            )
        } else {
            table.scm.evaluate(&mut self.rng, external)
        };

        let mut row = vec![Value::Null; self.engine.schema().tables[t].columns.len()];
        row[layout.time] = Value::Ts(now);
        if let Some(col) = layout.updated_at {
            row[col] = Value::Ts(now);
        }
        let assigned_key = if let Some(key_col) = layout.entity_key {
            let key = self.next_entity_key[t];
            self.next_entity_key[t] += 1;
            row[key_col] = Value::Int(key);
            if let Some(col) = layout.valid_to {
                row[col] = Value::Null;
            }
            if let Some(col) = layout.is_current {
                row[col] = Value::Bool(true);
            }
            Some(key)
        } else {
            None
        };
        if let Some(col) = layout.display_name {
            let id_for_name = assigned_key.unwrap_or_else(|| self.engine.next_row_id(t));
            row[col] = Value::Str(format!("{}_{:04}", table.name, id_for_name));
        }
        for (&col, parent) in layout.fks.iter().zip(parents) {
            row[col] = parent.map_or(Value::Null, |(_, parent_row)| Value::Int(parent_row));
        }
        for (feature, &col) in table.features.iter().zip(&layout.features) {
            row[col] = if feature.null_prob > 0.0 && self.rng.random() < feature.null_prob {
                Value::Null
            } else {
                feature.readout.value(&mut self.rng, values[layout.nodes[&feature.name]])
            };
        }
        for (nc, &col) in table.noise_columns.iter().zip(&layout.noise) {
            row[col] = nc.value(&mut self.rng, now);
        }
        if let Some(cat_ov) = overrides.category_overrides {
            for (col_name, val_str) in cat_ov {
                if let Ok(col_idx) = self.engine.schema().tables[t].index(col_name) {
                    let dtype = self.engine.schema().tables[t].columns[col_idx].dtype;
                    if dtype == ColumnType::String {
                        row[col_idx] = Value::Str(val_str.clone());
                    } else if dtype == ColumnType::Bool {
                        row[col_idx] = Value::Bool(val_str == "true");
                    }
                }
            }
        }
        let mut base_level = None;
        if let (Some(readout), Some(col), Some(node)) =
            (&table.level_readout, layout.level, layout.level_node)
        {
            let level = readout.value(&mut self.rng, values[node]).as_f64().unwrap_or(1.0).max(0.01);
            row[col] = Value::Float(level);
            base_level = Some(level);
        }
        if let Some(col) = layout.status {
            row[col] = Value::from(table.statuses()[0]);
        }
        self.apply_plumbing_to_row(t, days, &mut row);

        let dup_row = self.should_duplicate_row(t, days).then(|| row.clone());
        let rev_row = self.maybe_reversal_row(t, days, &row);
        let mirror_row = (!self.narrative.tables[t].warehouse.dual_writes.is_empty()).then(|| row.clone());
        let row_id = self.engine.insert(t, row, lag)?;
        if let Some(dup) = dup_row {
            let _ = self.engine.insert(t, dup, lag)?;
        }
        if let Some(rev) = rev_row {
            let _ = self.engine.insert(t, rev, lag)?;
        }
        if let Some(mirrored) = mirror_row {
            self.maybe_dual_write_mirror(t, days, &mirrored, parents, lag)?;
        }
        let entity_key = if let Some(key) = assigned_key {
            self.current_version[t].insert(key, row_id);
            self.row_to_key[t].insert(row_id, key);
            key
        } else {
            row_id
        };
        if !inherited_cohorts.is_empty() {
            if let Some(cid) = overrides.cohort_id {
                self.narrative.tables[t]
                    .world
                    .entity_cohorts
                    .entry(entity_key)
                    .or_default()
                    .insert(cid.to_owned());
            }
            self.narrative.tables[t].world.row_cohorts.entry(row_id).or_default().extend(inherited_cohorts);
        }

        let table = &self.spec.tables[t];
        for (link_idx, (link, parent)) in table.links.iter().zip(parents).enumerate() {
            if link.cardinality == LinkCardinality::OneToOne
                && let Some((p, prow)) = parent
            {
                let key = self.entity_key_of(*p, *prow);
                self.claimed_one_to_one[t][link_idx].insert(key);
            }
        }

        let (role, has_status) = (table.role, table.has_status);
        let register_pool = self.is_referenced[t] || role == Role::Entity;
        if register_pool {
            self.register_entity(t, (row_id, entity_key), home, values, base_level)?;
        } else {
            let layout = &self.layouts[t];
            let mut latent: Vec<Value> = Vec::with_capacity(layout.latent_columns.len());
            latent.push(Value::Int(row_id));
            latent.extend(values.iter().map(|v| Value::Float(*v)));
            self.latents.add(&self.spec.tables[t].name, &layout.latent_columns, latent);
            if role == Role::Bridge && has_status {
                let state = EntityRow::from_values(values, &self.layouts[t], &self.spec.params, None);
                self.entities[t].insert(row_id, state);
                let at = self.engine.now().plus_days(CHECK_INTERVAL_DAYS);
                self.engine.schedule(at, Action::HazardCheck(t, entity_key))?;
            } else if role == Role::Activity && has_status {
                let failure = self.layouts[t].failure.map_or(0.0, |i| values[i]);
                let at = self.delay(self.spec.params.resolve_mean_days);
                let parent = parents.iter().copied().flatten().next();
                self.engine.schedule(at, Action::Resolve { table: t, row_id, failure, parent })?;
            }
        }
        if overrides.allow_triggers && !self.narrative.tables[t].world.triggers.is_empty() {
            self.maybe_fire_causal_triggers(t, row_id, days, parents)?;
        }
        Ok(Some(row_id))
    }

    fn register_entity(
        &mut self,
        t: usize,
        ids: (i64, i64),
        path: BlockPath,
        values: Vec<f64>,
        base_level: Option<f64>,
    ) -> Result<()> {
        let (row_id, entity_key) = ids;
        let state = EntityRow::from_values(values, &self.layouts[t], &self.spec.params, base_level);
        self.record_entity_latent(t, row_id, path, &state);
        self.entities[t].insert(row_id, state);
        self.paths[t].insert(row_id, path);
        self.pools[t].add(row_id, path)?;

        let table = &self.spec.tables[t];
        let (role, has_status, has_level, scd_type) =
            (table.role, table.has_status, table.has_level(), table.scd_type);
        let has_attrs = !table.features.is_empty() || !table.noise_columns.is_empty();
        if matches!(role, Role::Entity | Role::Bridge) && has_status {
            let at = self.engine.now().plus_days(CHECK_INTERVAL_DAYS);
            self.engine.schedule(at, Action::HazardCheck(t, entity_key))?;
        }
        let per_year = self.spec.params.level_changes_per_year;
        if has_level && per_year > 0.0 {
            let at = self.delay(DAYS_PER_YEAR / per_year);
            self.engine.schedule(at, Action::LevelChange(t, entity_key))?;
        }
        let dim_per_year = self.spec.params.dim_updates_per_year;
        if scd_type != ScdType::None && has_attrs && dim_per_year > 0.0 {
            let at = self.delay(DAYS_PER_YEAR / dim_per_year);
            self.engine.schedule(at, Action::DimUpdate(t, entity_key))?;
        }
        Ok(())
    }

    // ---- periodic snapshots -------------------------------------------------------------------

    pub(super) fn on_snapshot_tick(&mut self, t: usize) -> Result<()> {
        let Some(cadence) = self.spec.tables[t].snapshot_cadence_days else {
            return Ok(());
        };
        if let Some(&parent) = self.layouts[t].parents.first() {
            let sample_frac = self.spec.tables[t].snapshot_sample_frac;
            let mut parent_ids: Vec<i64> = self.pools[parent].ids().to_vec();
            parent_ids.sort_unstable();
            for pid in parent_ids {
                if sample_frac < 1.0 && self.rng.random() >= sample_frac {
                    continue;
                }
                let home = self.paths[parent].get(&pid).copied().unwrap_or((0, 0));
                let lag = self.record_lag_for(t);
                self.insert_row_with_parents(t, home, &[Some((parent, pid))], lag, &RowOverrides::default())?;
            }
        }
        let next = self.engine.now().plus_days(cadence);
        self.engine.schedule(next, Action::SnapshotTick(t))
    }

    // ---- entity dynamics ----------------------------------------------------------------------

    fn on_hazard_check(&mut self, t: usize, entity_key: i64) -> Result<()> {
        let row_id = self.current_row_id(t, entity_key);
        let p = self.spec.params.clone();
        let Some(state) = self.entities[t].get(&row_id) else {
            return Ok(());
        };
        if state.deactivating {
            return Ok(());
        }
        let extra_hazard = self.active_entity_behavior_shift(t, row_id, entity_key, HAZARD);
        let hazard = state.hazard
            * (1.0 + p.failure_hazard_boost * f64::from(state.failures))
            * (0.8 * extra_hazard).exp();
        if self.rng.random() < 1.0 - (-hazard * CHECK_INTERVAL_DAYS / DAYS_PER_YEAR).exp() {
            let effective = self.layouts[t].status_ann.map(|_| {
                if self.rng.random() < p.deactivation_notice_prob {
                    self.delay(p.deactivation_notice_mean_days)
                } else {
                    self.engine.now()
                }
            });
            return self.apply_deactivation(t, row_id, entity_key, effective);
        }
        let at = self.engine.now().plus_days(CHECK_INTERVAL_DAYS);
        self.engine.schedule(at, Action::HazardCheck(t, entity_key))
    }

    fn on_level_change(&mut self, t: usize, entity_key: i64) -> Result<()> {
        let row_id = self.current_row_id(t, entity_key);
        let Some(state) = self.entities[t].get(&row_id) else {
            return Ok(());
        };
        if state.deactivating {
            return Ok(());
        }
        let drift = state.drift + 0.05 * self.active_entity_behavior_shift(t, row_id, entity_key, DRIFT);
        let p = self.spec.params.clone();
        let step = self.rng.normal(drift, p.level_volatility);
        let current = self.level(t, row_id).unwrap_or(1.0);
        let new_level = round_to(current * step.exp(), 2).max(0.01);
        let effective =
            (self.rng.random() < p.level_announce_prob).then(|| self.delay(p.level_notice_mean_days));
        self.apply_level_update(t, row_id, new_level, effective)?;
        let at = self.delay(DAYS_PER_YEAR / p.level_changes_per_year);
        self.engine.schedule(at, Action::LevelChange(t, entity_key))
    }

    /// Periodic slowly-changing dimension update (SCD Type 1 in-place or SCD Type 2 new version).
    fn on_dim_update(&mut self, t: usize, entity_key: i64) -> Result<()> {
        let row_id = self.current_row_id(t, entity_key);
        let Some(prev_state) = self.entities[t].get(&row_id).cloned() else {
            return Ok(());
        };
        if prev_state.deactivating {
            return Ok(());
        }
        let Some(old_row) = self.engine.get(t, row_id).map(<[Value]>::to_vec) else {
            return Ok(());
        };
        let now = self.engine.now();
        let scd_type = self.spec.tables[t].scd_type;
        let n_features = self.spec.tables[t].features.len();
        let n_noise = self.spec.tables[t].noise_columns.len();
        let n_total = n_features + n_noise;
        if scd_type == ScdType::None || n_total == 0 {
            return Ok(());
        }

        let n_picks = if n_total >= 2 && self.rng.random() < 0.25 { 2 } else { 1 };
        let mut chosen_features: Vec<usize> = Vec::new();
        let mut chosen_noise: Vec<usize> = Vec::new();
        let causal_prob = self.spec.params.dim_causal_update_prob;
        for _ in 0..n_picks {
            let pick_causal = if n_features > chosen_features.len() && n_noise > chosen_noise.len() {
                self.rng.random() < causal_prob
            } else {
                n_features > chosen_features.len()
            };
            if pick_causal {
                let remaining: Vec<usize> =
                    (0..n_features).filter(|i| !chosen_features.contains(i)).collect();
                if !remaining.is_empty() {
                    chosen_features.push(*self.rng.pick(&remaining));
                }
            } else {
                let remaining: Vec<usize> = (0..n_noise).filter(|i| !chosen_noise.contains(i)).collect();
                if !remaining.is_empty() {
                    chosen_noise.push(*self.rng.pick(&remaining));
                }
            }
        }

        let mut new_state = prev_state;
        let mut changes: Vec<(usize, Value)> = Vec::new();
        let mut causal_deltas: Vec<(usize, f64)> = Vec::new();

        for &f_idx in &chosen_features {
            let feature = self.spec.tables[t].features[f_idx].clone();
            let col = self.layouts[t].features[f_idx];
            let node_idx = self.layouts[t].nodes[&feature.name];
            let z_old = new_state.values[node_idx];
            let (z_new, new_val) = perturb_feature_value(&feature, z_old, &old_row[col], &mut self.rng);
            if new_val != old_row[col] {
                new_state.values[node_idx] = z_new;
                causal_deltas.push((node_idx, z_new - z_old));
                changes.push((col, new_val));
            }
        }
        for &nc_idx in &chosen_noise {
            let nc = self.spec.tables[t].noise_columns[nc_idx].clone();
            let col = self.layouts[t].noise[nc_idx];
            let new_val = perturb_noise_value(&nc, &old_row[col], &mut self.rng, now);
            if new_val != old_row[col] {
                changes.push((col, new_val));
            }
        }

        if !causal_deltas.is_empty() {
            let scm = &self.spec.tables[t].scm;
            for (b_idx, node) in scm.nodes.iter().enumerate() {
                if node.role != NodeRole::Behavior {
                    continue;
                }
                let mut delta = 0.0;
                for edge in &node.inputs {
                    if edge.source.scope == SELF
                        && let Some(&src_idx) = self.layouts[t].nodes.get(&edge.source.node)
                        && let Some((_, dz)) = causal_deltas.iter().find(|(idx, _)| *idx == src_idx)
                    {
                        delta += edge.weight * dz;
                    }
                }
                if delta != 0.0 {
                    new_state.values[b_idx] += delta / node.std.max(1e-6);
                }
            }
            new_state.recompute_behaviors(&self.layouts[t], &self.spec.params);
        }

        if !changes.is_empty() {
            match scd_type {
                ScdType::Type1 => {
                    if let Some(ua) = self.layouts[t].updated_at {
                        changes.push((ua, Value::Ts(now)));
                    }
                    self.engine.update(t, row_id, &changes, Span::ZERO)?;
                    self.entities[t].insert(row_id, new_state);
                }
                ScdType::Type2 => {
                    let layout = self.layouts[t].clone();
                    let mut pending_ann: Vec<(usize, Value, Ts)> = Vec::new();
                    let mut close_changes = vec![
                        (layout.valid_to.expect("SCD-2 has valid_to"), Value::Ts(now)),
                        (layout.is_current.expect("SCD-2 has is_current"), Value::Bool(false)),
                    ];
                    let mut new_row = old_row;
                    for (col_opt, ann_opt) in
                        [(layout.status, layout.status_ann), (layout.level, layout.level_ann)]
                    {
                        if let (Some(col), Some((sched, eff))) = (col_opt, ann_opt)
                            && let Value::Ts(eff_ts) = new_row[eff]
                            && eff_ts > now
                        {
                            pending_ann.push((col, new_row[sched].clone(), eff_ts));
                            close_changes.push((sched, Value::Null));
                            close_changes.push((eff, Value::Null));
                            new_row[sched] = Value::Null;
                            new_row[eff] = Value::Null;
                        }
                    }
                    self.engine.update(t, row_id, &close_changes, Span::ZERO)?;

                    new_row[layout.time] = Value::Ts(now);
                    new_row[layout.valid_to.expect("SCD-2 has valid_to")] = Value::Null;
                    new_row[layout.is_current.expect("SCD-2 has is_current")] = Value::Bool(true);
                    for (col, val) in changes {
                        new_row[col] = val;
                    }
                    let new_id = self.engine.insert(t, new_row, Span::ZERO)?;
                    for (col, val, eff_ts) in pending_ann {
                        self.engine.announce(t, new_id, col, val, eff_ts, Span::ZERO)?;
                    }

                    let path = self.paths[t].get(&row_id).copied().unwrap_or((0, 0));
                    if self.pools[t].contains(row_id) {
                        self.pools[t].remove(row_id)?;
                        self.pools[t].add(new_id, path)?;
                    }
                    self.paths[t].insert(new_id, path);
                    self.current_version[t].insert(entity_key, new_id);
                    self.row_to_key[t].insert(new_id, entity_key);

                    self.record_entity_latent(t, new_id, path, &new_state);
                    self.entities[t].insert(new_id, new_state);
                }
                ScdType::None => {}
            }
        }

        let per_year = self.spec.params.dim_updates_per_year;
        if per_year > 0.0 {
            let at = self.delay(DAYS_PER_YEAR / per_year);
            self.engine.schedule(at, Action::DimUpdate(t, entity_key))?;
        }
        Ok(())
    }

    // ---- activity lifecycle -------------------------------------------------------------------

    fn on_resolve(
        &mut self,
        t: usize,
        row_id: i64,
        failure: f64,
        parent: Option<(usize, i64)>,
    ) -> Result<()> {
        let p = self.spec.params.clone();
        let status = self.layouts[t].status.expect("activities with a lifecycle have a status");
        let risk = logit(p.base_failure_prob) + 1.5 * failure;
        if self.rng.random() < sigmoid(risk) {
            self.engine.update(t, row_id, &[(status, Value::from("failed"))], Span::ZERO)?;
            if let Some((pt, prow)) = parent {
                let pkey = self.entity_key_of(pt, prow);
                let live_prow = self.current_row_id(pt, pkey);
                if let Some(state) = self.entities[pt].get_mut(&live_prow) {
                    state.failures += 1;
                }
            }
            if self.rng.random() < p.hard_delete_prob {
                let at = self.delay(7.0);
                self.engine.schedule(at, Action::Delete(t, row_id))?;
            }
            return Ok(());
        }
        self.engine.update(t, row_id, &[(status, Value::from("done"))], Span::ZERO)?;
        let restatable = self.spec.tables[t]
            .features
            .iter()
            .position(|f| matches!(f.kind, FeatureKind::Numeric | FeatureKind::Amount));
        if let Some(k) = restatable
            && self.rng.random() < p.restate_prob
        {
            let at = self.delay(p.restate_delay_mean_days);
            self.engine.schedule(at, Action::Restate(t, row_id, k))?;
        }
        Ok(())
    }

    /// Restatement: a numeric value is corrected when the restatement happens.
    fn on_restate(&mut self, t: usize, row_id: i64, k: usize) -> Result<()> {
        let col = self.layouts[t].features[k];
        let Some(row) = self.engine.get(t, row_id) else { return Ok(()) };
        let Some(value) = row[col].as_f64() else { return Ok(()) };
        let digits = self.spec.tables[t].features[k].readout.digits;
        let restated = round_to(value * self.rng.uniform(0.5, 0.95), digits);
        self.engine.correct(t, row_id, &[(col, Value::Float(restated))], Span::ZERO)
    }
}

/// Perturb a causal dimension feature via a mean-reverting latent step, nudging across a
/// threshold/cutpoint if needed so the rendered value visibly transitions.
fn perturb_feature_value(feature: &FeatureSpec, z_old: f64, old_val: &Value, rng: &mut Rng) -> (f64, Value) {
    let mut z_new = (0.85 * z_old + rng.normal(0.0, 0.7)).clamp(-3.5, 3.5);
    let mut val = feature.readout.value(rng, z_new);
    if val != *old_val {
        return (z_new, val);
    }
    match feature.kind {
        FeatureKind::Flag => {
            let t = feature.readout.threshold;
            let current_true = matches!(old_val, Value::Bool(true));
            z_new = if current_true { (t - 0.6).clamp(-3.5, 3.5) } else { (t + 0.6).clamp(-3.5, 3.5) };
            val = Value::Bool(!current_true);
        }
        FeatureKind::Category => {
            let n = feature.n_categories.max(2);
            let cuts = &feature.readout.cuts;
            let cur_idx = feature.readout.category_index(z_old);
            let step_up = if cur_idx == 0 {
                true
            } else if cur_idx + 1 >= n {
                false
            } else {
                rng.random() < 0.5
            };
            let new_idx = if step_up { (cur_idx + 1).min(n - 1) } else { cur_idx.saturating_sub(1) };
            z_new = if cuts.is_empty() {
                z_new
            } else if new_idx == 0 {
                (cuts[0] - 0.5).clamp(-3.5, 3.5)
            } else if new_idx >= cuts.len() {
                (cuts[cuts.len() - 1] + 0.5).clamp(-3.5, 3.5)
            } else {
                f64::midpoint(cuts[new_idx - 1], cuts[new_idx])
            };
            val = Value::Str(category_label(new_idx));
        }
        FeatureKind::Numeric | FeatureKind::Amount | FeatureKind::Count => {
            let dir = if rng.random() < 0.5 { 1.0 } else { -1.0 };
            z_new = (z_old + dir * 0.85).clamp(-3.5, 3.5);
            val = feature.readout.value(rng, z_new);
            if val == *old_val {
                z_new = (z_old - dir * 0.85).clamp(-3.5, 3.5);
                val = feature.readout.value(rng, z_new);
            }
        }
    }
    (z_new, val)
}

/// Perturb an independent noise/attribute column on a slowly-changing dimension.
fn perturb_noise_value(nc: &NoiseColumnSpec, old_val: &Value, rng: &mut Rng, now: Ts) -> Value {
    match (nc.kind, old_val) {
        (NoiseColumnKind::Numeric, &Value::Float(v)) => {
            let step = rng.normal(0.0, (v.abs() * 0.12).max(0.5));
            Value::Float(round_to(v + step, nc.readout.digits))
        }
        (NoiseColumnKind::Amount, &Value::Float(v)) => {
            let factor = rng.normal(0.0, 0.15).exp();
            Value::Float(round_to((v * factor).max(0.01), nc.readout.digits))
        }
        (NoiseColumnKind::Count, &Value::Int(v)) => {
            let delta = if rng.random() < 0.5 { 1 } else { -1 } * (1 + rng.below(3) as i64);
            Value::Int((v + delta).max(0))
        }
        (NoiseColumnKind::Flag, &Value::Bool(b)) => Value::Bool(!b),
        (NoiseColumnKind::Category, _) => {
            let n = nc.cardinality.max(2);
            let z = rng.standard_normal();
            let mut candidate = nc.readout.value(rng, z);
            if candidate == *old_val {
                let fallback = rng.below(n);
                candidate = Value::Str(category_label(fallback));
                if candidate == *old_val {
                    candidate = Value::Str(category_label((fallback + 1) % n));
                }
            }
            candidate
        }
        (NoiseColumnKind::Code, _) => {
            let pool = nc.cardinality.max(2);
            let idx = NoiseColumnSpec::sample_code_index(pool, rng);
            let mut candidate = Value::Str(NoiseColumnSpec::format_code(idx));
            if candidate == *old_val {
                candidate = Value::Str(NoiseColumnSpec::format_code((idx + 1) % pool));
            }
            candidate
        }
        (NoiseColumnKind::Timestamp, _) => {
            let lag_days = rng.exponential(nc.time_offset_mean_days.clamp(0.01, 7.0));
            Value::Ts(now.plus_days(-lag_days))
        }
        _ => {
            let z = rng.standard_normal();
            nc.readout.value(rng, z)
        }
    }
}

pub fn simulate_random(
    spec: RandomWorldSpec,
    seed: u64,
    start: Ts,
    end: Ts,
    config: Option<serde_json::Value>,
) -> Result<SimulationResult> {
    RandomSimulator::new(spec, seed, start, config)?.run(end)
}

pub fn simulate_random_with_timeline(
    spec: RandomWorldSpec,
    seed: u64,
    start: Ts,
    end: Ts,
    timeline: &NarrativeTimeline,
    config: Option<serde_json::Value>,
) -> Result<SimulationResult> {
    let mut sim = RandomSimulator::new(spec, seed, start, config)?;
    sim.load_timeline(timeline)?;
    sim.run(end)
}
