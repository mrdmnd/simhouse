//! Compiling public-named [`NarrativeTimeline`]s back to internal IDs, clamping magnitudes, and
//! enforcing referential & schema-lifecycle safety invariants.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::causal::scm::{NodeRole, SELF, WORLD_FACTORS};
use crate::naming::dictionary::{NameMap, WorldDictionary};
use crate::warehouse::{RandomWorldSpec, Role, STATUS_COL, TableEvolutionHint, TableSpec};

use super::{
    IngestOp, Intervention, JoinOp, LifecycleOp, NarrativeBeat, NarrativeTimeline, Selector, WarehouseOp,
    WorldOp,
};

const MAX_EDGE_DELTA: f64 = 2.0;
const MAX_NODE_DELTA: f64 = 2.5;
const MIN_RATE_MULT: f64 = 0.2;
const MAX_RATE_MULT: f64 = 5.0;
const MAX_COHORT_COUNT: usize = 40;
const MAX_BURST_RATE: f64 = 25.0;
const MAX_EXTRA_LAG_DAYS: f64 = 14.0;
const MAX_EXTRA_NULL_PROB: f64 = 0.95;
const MIN_VALUE_MULT: f64 = 0.001;
const MAX_VALUE_MULT: f64 = 1000.0;
const MIN_LEVEL_FACTOR: f64 = 0.3;
const MAX_LEVEL_FACTOR: f64 = 3.0;
const MAX_SEED_ROWS: usize = 200;
const MAX_MIGRATION_OVERLAP_DAYS: f64 = 60.0;
const MAX_DROP_AFTER_DAYS: f64 = 90.0;

fn compile_node_offsets(
    dict: &WorldDictionary,
    table: &TableSpec,
    raw: &BTreeMap<String, f64>,
) -> BTreeMap<String, f64> {
    raw.iter()
        .filter_map(|(raw_node, &delta)| {
            let node_int = dict.resolve_node(table, raw_node);
            table.scm.node(&node_int).map(|_| (node_int, delta.clamp(-MAX_NODE_DELTA, MAX_NODE_DELTA)))
        })
        .collect()
}

fn compile_category_overrides(
    inv: &WorldDictionary,
    table: &TableSpec,
    raw: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    let mut cat_ov = BTreeMap::new();
    for (raw_col, raw_val) in raw {
        if let Some(col_int) = inv.resolve_col(&table.name, raw_col)
            && let Some(val_int) = inv.resolve_val(&table.name, &col_int, raw_val)
        {
            cat_ov.insert(col_int, val_int);
        }
    }
    cat_ov
}

/// Compile a timeline authored against public names (or internal names) into validated, clamped
/// internal IDs grounded in `spec`.
pub fn compile_timeline_from_public(
    timeline: &NarrativeTimeline,
    spec: &RandomWorldSpec,
    names: &NameMap,
    horizon_days: f64,
) -> std::result::Result<NarrativeTimeline, Vec<String>> {
    let inv = WorldDictionary::new(spec, names);
    let mut errors = Vec::new();
    let mut known_cohorts: BTreeSet<String> = BTreeSet::new();
    let mut beats: Vec<NarrativeBeat> = Vec::new();

    let mut sorted_beats = timeline.beats.clone();
    sorted_beats.sort_by(|a, b| a.day.total_cmp(&b.day).then_with(|| a.id.cmp(&b.id)));

    for beat in sorted_beats {
        match compile_beat(&beat, spec, &inv, &mut known_cohorts, 0.5, horizon_days) {
            Ok(compiled) => beats.push(compiled),
            Err(errs) => errors.extend(errs),
        }
    }

    if errors.is_empty() {
        validate_schema_lifecycle(&beats, spec, names, &mut errors);
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    let mut out = NarrativeTimeline { arcs: timeline.arcs.clone(), beats };
    out.sort();
    Ok(out)
}

fn validate_schema_lifecycle(
    beats: &[NarrativeBeat],
    spec: &RandomWorldSpec,
    names: &NameMap,
    errors: &mut Vec<String>,
) {
    let mut launch_day: HashMap<&str, f64> = HashMap::new();
    let mut deprecate_day: HashMap<&str, f64> = HashMap::new();
    let mut drop_day: HashMap<&str, f64> = HashMap::new();

    for beat in beats {
        for iv in &beat.interventions {
            let plan = iv.schema_lifecycle(beat.day);
            if let Some(t) = plan.launch
                && launch_day.insert(t, beat.day).is_some()
            {
                errors.push(format!(
                    "beat '{}': table '{}' cannot be launched more than once",
                    beat.id,
                    names.table_name(t)
                ));
            }
            if let Some((t, at)) = plan.deprecate
                && deprecate_day.insert(t, at).is_some()
            {
                errors.push(format!(
                    "beat '{}': table '{}' cannot be deprecated more than once",
                    beat.id,
                    names.table_name(t)
                ));
            }
            if let Some((t, at)) = plan.drop
                && drop_day.insert(t, at).is_some()
            {
                errors.push(format!(
                    "beat '{}': table '{}' cannot be dropped more than once",
                    beat.id,
                    names.table_name(t)
                ));
            }
        }
    }

    // 1. Temporal ordering per table: launch < deprecate <= drop.
    for (&t, &ld) in &launch_day {
        if let Some(&dd) = deprecate_day.get(t)
            && dd <= ld
        {
            errors.push(format!(
                "table '{}' cannot be deprecated (day {dd:.1}) at or before launch (day {ld:.1})",
                names.table_name(t)
            ));
        }
        if let Some(&rd) = drop_day.get(t)
            && rd <= ld
        {
            errors.push(format!(
                "table '{}' cannot be dropped (day {rd:.1}) at or before launch (day {ld:.1})",
                names.table_name(t)
            ));
        }
    }

    // 2. Must leave at least one surviving table.
    if !spec.tables.is_empty() && drop_day.len() >= spec.tables.len() {
        errors.push("cannot drop every table in the schema; at least one table must remain".to_owned());
    }

    // 3. FK launch & drop safety: no active child may reference a dormant or dropped parent.
    for child in &spec.tables {
        let child_launch = launch_day.get(child.name.as_str()).copied();
        let child_drop = drop_day.get(child.name.as_str()).copied();
        let child_pub = names.table_name(&child.name);
        for link in &child.links {
            let parent_pub = names.table_name(&link.parent);
            if let Some(&parent_launch) = launch_day.get(link.parent.as_str()) {
                match child_launch {
                    None => errors.push(format!(
                        "cannot launch parent table '{parent_pub}' at day {parent_launch:.1} while child table '{child_pub}' is active from day 0 (either launch a leaf table or also launch '{child_pub}')"
                    )),
                    Some(cl) if cl < parent_launch => errors.push(format!(
                        "child table '{child_pub}' launches at day {cl:.1} before its parent '{parent_pub}' launches at day {parent_launch:.1}"
                    )),
                    _ => {}
                }
            }
            if let Some(&parent_drop) = drop_day.get(link.parent.as_str()) {
                match child_drop {
                    None => errors.push(format!(
                        "cannot drop parent table '{parent_pub}' at day {parent_drop:.1} while child table '{child_pub}' still references it (use drop=false to freeze, or drop '{child_pub}' at or before day {parent_drop:.1})"
                    )),
                    Some(cd) if cd > parent_drop => errors.push(format!(
                        "cannot drop parent table '{parent_pub}' at day {parent_drop:.1} before child table '{child_pub}' drops at day {cd:.1}"
                    )),
                    _ => {}
                }
            }
        }
    }

    // 4. Other interventions cannot target a table before it launches or at/after it drops.
    for beat in beats {
        for iv in &beat.interventions {
            let Some(t) = iv.non_schema_target() else { continue };
            if let Some(&ld) = launch_day.get(t)
                && beat.day < ld
            {
                errors.push(format!(
                    "beat '{}' (day {:.1}) targets table '{}' before it launches at day {ld:.1}",
                    beat.id,
                    beat.day,
                    names.table_name(t)
                ));
            }
            if let Some(&rd) = drop_day.get(t)
                && beat.day >= rd
            {
                errors.push(format!(
                    "beat '{}' (day {:.1}) targets table '{}' at or after it drops at day {rd:.1}",
                    beat.id,
                    beat.day,
                    names.table_name(t)
                ));
            }
        }
    }
}

/// Ensure an LLM-planned timeline exercises every reserved schema-evolution candidate table.
pub(super) fn validate_evolution_candidates_covered(
    timeline: &NarrativeTimeline,
    spec: &RandomWorldSpec,
    names: &NameMap,
) -> Vec<String> {
    let mut launched: BTreeSet<&str> = BTreeSet::new();
    let mut deprecated: BTreeSet<&str> = BTreeSet::new();
    let mut migrated_pairs: BTreeSet<(&str, &str)> = BTreeSet::new();
    for beat in &timeline.beats {
        for iv in &beat.interventions {
            let plan = iv.schema_lifecycle(beat.day);
            if let Some(t) = plan.launch {
                launched.insert(t);
            }
            if let Some((t, _)) = plan.deprecate {
                deprecated.insert(t);
            }
            if let Intervention::Warehouse(WarehouseOp::MigrateTable { from_table, to_table, .. }) = iv {
                migrated_pairs.insert((from_table.as_str(), to_table.as_str()));
            }
        }
    }

    let mut errors = Vec::new();
    for t in &spec.tables {
        match t.evolution_hint.as_ref() {
            Some(TableEvolutionHint::LaunchCandidate) => {
                if !launched.contains(t.name.as_str()) {
                    errors.push(format!(
                        "missing required launch_table for candidate table '{}'",
                        names.table_name(&t.name)
                    ));
                }
            }
            Some(TableEvolutionHint::SuccessorOf { replaces }) => {
                let ok = migrated_pairs.contains(&(replaces.as_str(), t.name.as_str()))
                    || (launched.contains(t.name.as_str()) && deprecated.contains(replaces.as_str()));
                if !ok {
                    errors.push(format!(
                        "missing required migrate_table from '{}' to successor '{}'",
                        names.table_name(replaces),
                        names.table_name(&t.name)
                    ));
                }
            }
            None => {}
        }
    }
    errors
}

fn compile_beat(
    beat: &NarrativeBeat,
    spec: &RandomWorldSpec,
    inv: &WorldDictionary,
    known_cohorts: &mut BTreeSet<String>,
    min_day: f64,
    max_day: f64,
) -> std::result::Result<NarrativeBeat, Vec<String>> {
    let mut errors = Vec::new();
    if beat.id.trim().is_empty() {
        errors.push("beat id must not be empty".to_owned());
    }
    if beat.title.trim().is_empty() {
        errors.push(format!("beat '{}' title must not be empty", beat.id));
    }
    if !beat.day.is_finite() || beat.day < min_day || beat.day >= max_day {
        errors
            .push(format!("beat '{}' day {} must be inside [{min_day:.1}, {max_day:.1})", beat.id, beat.day));
    }
    if beat.interventions.is_empty() {
        errors.push(format!("beat '{}' must contain at least one intervention", beat.id));
    }

    let mut compiled = Vec::with_capacity(beat.interventions.len());
    for (idx, iv) in beat.interventions.iter().enumerate() {
        let ctx = format!("beat '{}' intervention #{idx}", beat.id);
        match compile_intervention(iv, spec, inv, known_cohorts, &ctx) {
            Ok(c) => compiled.push(c),
            Err(e) => errors.push(e),
        }
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    Ok(NarrativeBeat {
        id: beat.id.trim().to_owned(),
        arc_id: if beat.arc_id.trim().is_empty() {
            "arc_1".to_owned()
        } else {
            beat.arc_id.trim().to_owned()
        },
        day: beat.day,
        title: beat.title.trim().to_owned(),
        description: beat.description.trim().to_owned(),
        kind: beat.kind,
        interventions: compiled,
    })
}

fn compile_selector(
    selector: &Selector,
    table_spec: &TableSpec,
    spec: &RandomWorldSpec,
    inv: &WorldDictionary,
    known_cohorts: &BTreeSet<String>,
    ctx: &str,
) -> std::result::Result<Selector, String> {
    match selector {
        Selector::Global => Ok(Selector::Global),
        Selector::Block { top_block, sub_block } => {
            let n_top = table_spec.top_weights.len().max(1);
            let n_sub = table_spec.sub_weights.len().max(1);
            Ok(Selector::Block { top_block: *top_block % n_top, sub_block: sub_block.map(|s| s % n_sub) })
        }
        Selector::Cohort { cohort_id } => {
            if !known_cohorts.contains(cohort_id) {
                return Err(format!("{ctx}: unknown cohort '{cohort_id}' (must be spawned first)"));
            }
            Ok(Selector::Cohort { cohort_id: cohort_id.clone() })
        }
        Selector::LevelQuantile { above, z_cutoff } => {
            Ok(Selector::LevelQuantile { above: *above, z_cutoff: z_cutoff.clamp(-2.5, 2.5) })
        }
        Selector::Category { column, label } => {
            for (is_parent, owner) in std::iter::once((false, table_spec)).chain(
                table_spec
                    .links
                    .iter()
                    .filter_map(|l| spec.tables.iter().find(|t| t.name == l.parent).map(|p| (true, p))),
            ) {
                if let Some(col_int) = inv.resolve_col(&owner.name, column)
                    && owner.is_categorical(&col_int)
                {
                    let val_int = inv.resolve_val(&owner.name, &col_int, label).ok_or_else(|| {
                        let scope = if is_parent { "parent column " } else { "" };
                        format!("{ctx}: unknown category label '{label}' for {scope}'{column}'")
                    })?;
                    return Ok(Selector::Category { column: col_int, label: val_int });
                }
            }
            Err(format!("{ctx}: categorical column '{column}' not found on table or parents"))
        }
    }
}

fn clamp_drop_after(drop: bool, drop_after_days: Option<f64>) -> Option<f64> {
    drop.then(|| drop_after_days.map(|d| d.clamp(0.0, MAX_DROP_AFTER_DAYS)).filter(|&d| d > 0.0)).flatten()
}

fn find_table<'a>(
    spec: &'a RandomWorldSpec,
    inv: &WorldDictionary,
    raw: &str,
    ctx: &str,
) -> std::result::Result<&'a TableSpec, String> {
    let internal = inv.resolve_table(raw).ok_or_else(|| format!("{ctx}: unknown table '{raw}'"))?;
    spec.tables
        .iter()
        .find(|t| t.name == internal)
        .ok_or_else(|| format!("{ctx}: table '{internal}' missing from spec"))
}

#[allow(clippy::too_many_arguments)]
fn resolve_checked_col(
    inv: &WorldDictionary,
    t: &TableSpec,
    raw: &str,
    unknown_label: &str,
    check_label: &str,
    pred: fn(&TableSpec, &str) -> bool,
    req: &str,
    ctx: &str,
) -> std::result::Result<String, String> {
    let c = inv
        .resolve_col(&t.name, raw)
        .ok_or_else(|| format!("{ctx}: unknown {unknown_label} '{raw}' on '{}'", t.name))?;
    if !pred(t, &c) {
        return Err(format!("{ctx}: {check_label} '{c}' on '{}' {req}", t.name));
    }
    Ok(c)
}

fn compile_intervention(
    iv: &Intervention,
    spec: &RandomWorldSpec,
    inv: &WorldDictionary,
    known_cohorts: &mut BTreeSet<String>,
    ctx: &str,
) -> std::result::Result<Intervention, String> {
    match iv {
        Intervention::World(op) => compile_world_op(op, spec, inv, known_cohorts, ctx).map(Intervention::World),
        Intervention::Warehouse(op) => {
            compile_warehouse_op(op, spec, inv, known_cohorts, ctx).map(Intervention::Warehouse)
        }
    }
}

fn compile_world_op(
    op: &WorldOp,
    spec: &RandomWorldSpec,
    inv: &WorldDictionary,
    known_cohorts: &mut BTreeSet<String>,
    ctx: &str,
) -> std::result::Result<WorldOp, String> {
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
            let t = find_table(spec, inv, table, ctx)?;
            let target_int = inv.resolve_node(t, target_node);
            let Some(target_idx) = t.scm.index(&target_int) else {
                return Err(format!("{ctx}: unknown target_node '{target_node}' on '{}'", t.name));
            };
            let scope_int = inv
                .resolve_scope(&t.name, source_scope)
                .ok_or_else(|| format!("{ctx}: unknown source_scope '{source_scope}' on '{}'", t.name))?;
            let src_table = spec
                .scope_table(t, &scope_int)
                .ok_or_else(|| format!("{ctx}: scope '{scope_int}' is not a link of '{}'", t.name))?;
            let src_node_int = inv.resolve_node(src_table, source_node);
            let Some(src_idx) = src_table.scm.index(&src_node_int) else {
                return Err(format!("{ctx}: unknown source_node '{source_node}' on scope '{source_scope}'"));
            };
            if scope_int == SELF && src_idx >= target_idx {
                return Err(format!(
                    "{ctx}: self edge {src_node_int} -> {target_int} violates SCM topological order"
                ));
            }
            if src_table.scm.nodes[src_idx].role == NodeRole::Behavior {
                return Err(format!("{ctx}: behavior node '{src_node_int}' cannot be an edge source"));
            }
            let sel = compile_selector(selector, t, spec, inv, known_cohorts, ctx)?;
            Ok(WorldOp::ShiftEdge {
                table: t.name.clone(),
                target_node: target_int,
                source_scope: scope_int,
                source_node: src_node_int,
                selector: sel,
                delta_weight: delta_weight.clamp(-MAX_EDGE_DELTA, MAX_EDGE_DELTA),
                envelope: envelope.clamped(),
            })
        }
        WorldOp::ShiftNode { table, node, selector, delta_z, envelope } => {
            let t = find_table(spec, inv, table, ctx)?;
            let node_int = inv.resolve_node(t, node);
            if t.scm.node(&node_int).is_none() {
                return Err(format!("{ctx}: unknown SCM node '{node}' on '{}'", t.name));
            }
            let sel = compile_selector(selector, t, spec, inv, known_cohorts, ctx)?;
            Ok(WorldOp::ShiftNode {
                table: t.name.clone(),
                node: node_int,
                selector: sel,
                delta_z: delta_z.clamp(-MAX_NODE_DELTA, MAX_NODE_DELTA),
                envelope: envelope.clamped(),
            })
        }
        WorldOp::ScaleRate { table, multiplier, envelope } => {
            let t = find_table(spec, inv, table, ctx)?;
            if t.rows_per_day <= 0.0 {
                return Err(format!("{ctx}: table '{}' has no Poisson arrival process", t.name));
            }
            Ok(WorldOp::ScaleRate {
                table: t.name.clone(),
                multiplier: multiplier.clamp(MIN_RATE_MULT, MAX_RATE_MULT),
                envelope: envelope.clamped(),
            })
        }
        WorldOp::SpawnCohort {
            cohort_id,
            table,
            count,
            pin_block,
            node_offsets,
            category_overrides,
            spread_days,
        } => {
            let cid = cohort_id.trim();
            if cid.is_empty() {
                return Err(format!("{ctx}: cohort_id must not be empty"));
            }
            let t = find_table(spec, inv, table, ctx)?;
            if !matches!(t.role, Role::Entity | Role::Lookup | Role::Bridge) {
                return Err(format!(
                    "{ctx}: SpawnCohort target '{}' has role {} (expected entity/lookup/bridge)",
                    t.name, t.role
                ));
            }
            let offsets = compile_node_offsets(inv, t, node_offsets);
            let cat_ov = compile_category_overrides(inv, t, category_overrides);
            let n_top = t.top_weights.len().max(1);
            let n_sub = t.sub_weights.len().max(1);
            let pinned = pin_block.map(|(tb, sb)| (tb % n_top, sb % n_sub));
            known_cohorts.insert(cid.to_owned());
            Ok(WorldOp::SpawnCohort {
                cohort_id: cid.to_owned(),
                table: t.name.clone(),
                count: (*count).clamp(1, MAX_COHORT_COUNT),
                pin_block: pinned,
                node_offsets: offsets,
                category_overrides: cat_ov,
                spread_days: spread_days.clamp(0.0, 60.0),
            })
        }
        WorldOp::CohortActivity {
            table,
            source_cohort,
            target_cohort,
            extra_rows_per_day,
            duration_days,
            node_offsets,
        } => {
            let t = find_table(spec, inv, table, ctx)?;
            if !matches!(t.role, Role::Activity | Role::EventStream | Role::Bridge) {
                return Err(format!(
                    "{ctx}: CohortActivity table '{}' has role {} (expected activity/event_stream/bridge)",
                    t.name, t.role
                ));
            }
            if !known_cohorts.contains(source_cohort) {
                return Err(format!("{ctx}: unknown source_cohort '{source_cohort}'"));
            }
            if let Some(tc) = target_cohort
                && !known_cohorts.contains(tc)
            {
                return Err(format!("{ctx}: unknown target_cohort '{tc}'"));
            }
            Ok(WorldOp::CohortActivity {
                table: t.name.clone(),
                source_cohort: source_cohort.clone(),
                target_cohort: target_cohort.clone(),
                extra_rows_per_day: extra_rows_per_day.clamp(0.1, MAX_BURST_RATE),
                duration_days: duration_days.clamp(1.0, 120.0),
                node_offsets: compile_node_offsets(inv, t, node_offsets),
            })
        }
        WorldOp::MassLifecycle { table, selector, action, fraction } => {
            let t = find_table(spec, inv, table, ctx)?;
            let sel = compile_selector(selector, t, spec, inv, known_cohorts, ctx)?;
            let compiled_op = match action {
                LifecycleOp::Deactivate | LifecycleOp::AnnounceDeactivate { .. } => {
                    if !t.has_status || !matches!(t.role, Role::Entity | Role::Bridge) {
                        return Err(format!("{ctx}: table '{}' cannot be deactivated", t.name));
                    }
                    match action {
                        LifecycleOp::AnnounceDeactivate { notice_days } => {
                            LifecycleOp::AnnounceDeactivate { notice_days: notice_days.clamp(1.0, 60.0) }
                        }
                        _ => LifecycleOp::Deactivate,
                    }
                }
                LifecycleOp::ShiftLevel { factor, announce_days } => {
                    if !t.has_level() {
                        return Err(format!("{ctx}: table '{}' has no level column", t.name));
                    }
                    LifecycleOp::ShiftLevel {
                        factor: factor.clamp(MIN_LEVEL_FACTOR, MAX_LEVEL_FACTOR),
                        announce_days: announce_days.map(|d| d.clamp(1.0, 60.0)),
                    }
                }
                LifecycleOp::RestateRecent { lookback_days, column, factor, new_status, spread_days } => {
                    let col_int = column
                        .as_deref()
                        .map(|raw_col| {
                            resolve_checked_col(
                                inv,
                                t,
                                raw_col,
                                "restatement column",
                                "restatement column",
                                TableSpec::is_numeric_feature,
                                "must be numeric or amount",
                                ctx,
                            )
                        })
                        .transpose()?;
                    let status_int = match new_status {
                        Some(raw_st) => {
                            if !t.has_status {
                                return Err(format!("{ctx}: table '{}' has no status column", t.name));
                            }
                            let resolved = inv
                                .resolve_val(&t.name, STATUS_COL, raw_st)
                                .unwrap_or_else(|| "failed".to_owned());
                            if !t.statuses().contains(&resolved.as_str()) {
                                return Err(format!(
                                    "{ctx}: status '{raw_st}' is not valid for '{}'",
                                    t.name
                                ));
                            }
                            Some(resolved)
                        }
                        None => None,
                    };
                    if col_int.is_none() && status_int.is_none() {
                        return Err(format!(
                            "{ctx}: RestateRecent needs at least one of 'column' or 'new_status'"
                        ));
                    }
                    LifecycleOp::RestateRecent {
                        lookback_days: lookback_days.clamp(1.0, 120.0),
                        column: col_int,
                        factor: factor.map(|f| f.clamp(0.0, 3.0)),
                        new_status: status_int,
                        spread_days: spread_days.clamp(0.0, 30.0),
                    }
                }
            };
            Ok(WorldOp::MassLifecycle {
                table: t.name.clone(),
                selector: sel,
                action: compiled_op,
                fraction: fraction.clamp(0.05, 1.0),
            })
        }
        WorldOp::ReversalBurst { table, duration_days, amount_col, reversal_status, rate } => {
            let t = find_table(spec, inv, table, ctx)?;
            let is_referenced =
                spec.tables.iter().any(|other| other.links.iter().any(|l| l.parent == t.name));
            if is_referenced {
                return Err(format!(
                    "{ctx}: reversal_burst table '{table}' is referenced by child tables; pick a leaf table"
                ));
            }
            if !duration_days.is_finite() || *duration_days <= 0.0 {
                return Err(format!("{ctx}: reversal_burst requires positive duration_days"));
            }
            let c = resolve_checked_col(
                inv,
                t,
                amount_col,
                "amount_col",
                "reversal_burst amount_col",
                TableSpec::is_non_negative_numeric_col,
                "must be a strictly non-negative amount/count column",
                ctx,
            )?;
            let status_int = match reversal_status.as_deref() {
                Some(raw_st) => {
                    if !t.has_status {
                        return Err(format!("{ctx}: reversal_burst table '{table}' has no status column"));
                    }
                    let resolved = inv
                        .resolve_val(&t.name, STATUS_COL, raw_st)
                        .ok_or_else(|| format!("{ctx}: unknown status '{raw_st}' on '{table}'"))?;
                    Some(resolved)
                }
                None => None,
            };
            Ok(WorldOp::ReversalBurst {
                table: t.name.clone(),
                duration_days: duration_days.clamp(1.0, 30.0),
                amount_col: c,
                reversal_status: status_int,
                rate: rate.clamp(0.1, 0.6),
            })
        }
        WorldOp::PerturbEntities { table, selector, node_offsets, fraction } => {
            let t = find_table(spec, inv, table, ctx)?;
            let is_referenced =
                spec.tables.iter().any(|other| other.links.iter().any(|l| l.parent == t.name));
            if !is_referenced && !matches!(t.role, Role::Entity | Role::Lookup | Role::Bridge) {
                return Err(format!(
                    "{ctx}: perturb_entities table '{}' has no live entity pool (expected parent/entity table)",
                    t.name
                ));
            }
            let offsets = compile_node_offsets(inv, t, node_offsets);
            if offsets.is_empty() {
                return Err(format!(
                    "{ctx}: perturb_entities on '{}' requires at least one valid SCM node in node_offsets",
                    t.name
                ));
            }
            let sel = compile_selector(selector, t, spec, inv, known_cohorts, ctx)?;
            Ok(WorldOp::PerturbEntities {
                table: t.name.clone(),
                selector: sel,
                node_offsets: offsets,
                fraction: fraction.clamp(0.05, 1.0),
            })
        }
        WorldOp::ShiftLinking { child_table, fk_column, delta_stay_top, delta_stay_sub, envelope } => {
            let t = find_table(spec, inv, child_table, ctx)?;
            let fk_int = inv
                .resolve_col(&t.name, fk_column)
                .ok_or_else(|| format!("{ctx}: unknown fk_column '{fk_column}' on '{}'", t.name))?;
            if !t.links.iter().any(|l| l.column_name() == fk_int) {
                return Err(format!(
                    "{ctx}: column '{fk_column}' on '{}' is not a foreign key link",
                    t.name
                ));
            }
            let dt = delta_stay_top.clamp(-1.0, 1.0);
            let ds = delta_stay_sub.clamp(-1.0, 1.0);
            if dt.abs() < 1e-6 && ds.abs() < 1e-6 {
                return Err(format!(
                    "{ctx}: shift_linking requires non-zero delta_stay_top or delta_stay_sub"
                ));
            }
            Ok(WorldOp::ShiftLinking {
                child_table: t.name.clone(),
                fk_column: fk_int,
                delta_stay_top: dt,
                delta_stay_sub: ds,
                envelope: envelope.clamped(),
            })
        }
        WorldOp::ShiftWorldFactor { factor, delta_z, envelope } => {
            let trimmed = factor.trim();
            if !WORLD_FACTORS.contains(&trimmed) {
                return Err(format!(
                    "{ctx}: unknown world factor '{trimmed}' (expected one of: {})",
                    WORLD_FACTORS.join(", ")
                ));
            }
            if !delta_z.is_finite() || delta_z.abs() < 1e-6 {
                return Err(format!("{ctx}: shift_world_factor requires non-zero finite delta_z"));
            }
            Ok(WorldOp::ShiftWorldFactor {
                factor: trimmed.to_owned(),
                delta_z: delta_z.clamp(-MAX_NODE_DELTA, MAX_NODE_DELTA),
                envelope: envelope.clamped(),
            })
        }
        WorldOp::CausalTrigger {
            source_table,
            when,
            target_table,
            prob,
            delay_days,
            node_offsets,
            envelope,
        } => {
            let src_t = find_table(spec, inv, source_table, ctx)?;
            let tgt_t = find_table(spec, inv, target_table, ctx)?;
            if src_t.name == tgt_t.name {
                return Err(format!("{ctx}: causal_trigger source_table and target_table must differ"));
            }
            if !matches!(tgt_t.role, Role::Activity | Role::EventStream | Role::Bridge) {
                return Err(format!(
                    "{ctx}: causal_trigger target_table '{}' has role {} (expected activity/event_stream/bridge)",
                    tgt_t.name, tgt_t.role
                ));
            }
            let direct_child = tgt_t.links.iter().any(|l| l.parent == src_t.name);
            let shared_parent =
                src_t.links.iter().any(|sl| tgt_t.links.iter().any(|tl| tl.parent == sl.parent));
            if !direct_child && !shared_parent {
                return Err(format!(
                    "{ctx}: causal_trigger '{}' -> '{}' requires a direct FK or shared parent table",
                    src_t.name, tgt_t.name
                ));
            }
            if !delay_days.is_finite() || *delay_days <= 0.0 {
                return Err(format!("{ctx}: causal_trigger delay_days must be positive"));
            }
            let sel = compile_selector(when, src_t, spec, inv, known_cohorts, ctx)?;
            Ok(WorldOp::CausalTrigger {
                source_table: src_t.name.clone(),
                when: sel,
                target_table: tgt_t.name.clone(),
                prob: prob.clamp(0.05, 1.0),
                delay_days: delay_days.clamp(0.05, 30.0),
                node_offsets: compile_node_offsets(inv, tgt_t, node_offsets),
                envelope: envelope.clamped(),
            })
        }
    }
}

fn compile_warehouse_op(
    op: &WarehouseOp,
    spec: &RandomWorldSpec,
    inv: &WorldDictionary,
    known_cohorts: &mut BTreeSet<String>,
    ctx: &str,
) -> std::result::Result<WarehouseOp, String> {
    match op {
        WarehouseOp::IngestIncident { table, duration_days, op } => {
            let t = find_table(spec, inv, table, ctx)?;
            let is_referenced =
                spec.tables.iter().any(|other| other.links.iter().any(|l| l.parent == t.name));
            let require_window = |max_dur: f64| -> std::result::Result<Option<f64>, String> {
                match duration_days {
                    Some(d) if d.is_finite() && *d > 0.0 => Ok(Some(d.clamp(1.0, max_dur))),
                    _ => Err(format!("{ctx}: ingest_incident requires positive duration_days")),
                }
            };
            let (compiled_dur, compiled_op) = match op {
                IngestOp::ExtraLag { mean_days } => (
                    require_window(60.0)?,
                    IngestOp::ExtraLag { mean_days: mean_days.clamp(0.25, MAX_EXTRA_LAG_DAYS) },
                ),
                IngestOp::NullSpike { column, prob } => {
                    let c = inv
                        .resolve_col(&t.name, column)
                        .ok_or_else(|| format!("{ctx}: unknown null_spike column '{column}' on '{table}'"))?;
                    let is_nullable_fk = t.links.iter().any(|l| l.column_name() == c && l.null_prob > 0.0);
                    if !t.is_nullable_data_col(&c) && !is_nullable_fk {
                        return Err(format!(
                            "{ctx}: null_spike column '{column}' on '{table}' is NOT NULL in schema"
                        ));
                    }
                    (
                        require_window(60.0)?,
                        IngestOp::NullSpike { column: c, prob: prob.clamp(0.1, MAX_EXTRA_NULL_PROB) },
                    )
                }
                IngestOp::ScaleValue { column, multiplier } => {
                    if !multiplier.is_finite() || (*multiplier - 1.0).abs() < 1e-6 {
                        return Err(format!("{ctx}: scale_value multiplier must be finite and != 1.0"));
                    }
                    if (*multiplier + 1.0).abs() < 1e-6 {
                        let c = resolve_checked_col(
                            inv,
                            t,
                            column,
                            "column",
                            "sign-flip column",
                            TableSpec::is_non_negative_numeric_col,
                            "must be a strictly non-negative amount/count column (not signed numeric)",
                            ctx,
                        )?;
                        (require_window(30.0)?, IngestOp::ScaleValue { column: c, multiplier: -1.0 })
                    } else {
                        let c = resolve_checked_col(
                            inv,
                            t,
                            column,
                            "column",
                            "scale_value column",
                            TableSpec::is_numeric_data_col,
                            "must be numeric or amount",
                            ctx,
                        )?;
                        (
                            require_window(60.0)?,
                            IngestOp::ScaleValue {
                                column: c,
                                multiplier: multiplier.clamp(MIN_VALUE_MULT, MAX_VALUE_MULT),
                            },
                        )
                    }
                }
                IngestOp::SentinelNull { column, sentinel_value, prob } => {
                    let c = resolve_checked_col(
                        inv,
                        t,
                        column,
                        "column",
                        "sentinel_null column",
                        TableSpec::is_non_negative_numeric_col,
                        "must be a strictly non-negative amount/count column (not signed numeric)",
                        ctx,
                    )?;
                    if *sentinel_value >= 0.0 || !sentinel_value.is_finite() {
                        return Err(format!(
                            "{ctx}: sentinel_null sentinel_value must be negative (e.g. -1 or -999)"
                        ));
                    }
                    (
                        require_window(30.0)?,
                        IngestOp::SentinelNull {
                            column: c,
                            sentinel_value: *sentinel_value,
                            prob: prob.clamp(0.1, MAX_EXTRA_NULL_PROB),
                        },
                    )
                }
                IngestOp::TzOffset { column, offset_hours } => {
                    let c = resolve_checked_col(
                        inv,
                        t,
                        column,
                        "column",
                        "tz_offset column",
                        TableSpec::is_aux_timestamp_col,
                        "must be an auxiliary timestamp column (not created_at/updated_at)",
                        ctx,
                    )?;
                    if !offset_hours.is_finite() || offset_hours.abs() < 1.0 {
                        return Err(format!(
                            "{ctx}: tz_offset offset_hours must be non-zero integer hours (e.g. -24, -12, 8)"
                        ));
                    }
                    (
                        require_window(30.0)?,
                        IngestOp::TzOffset {
                            column: c,
                            offset_hours: offset_hours.round().clamp(-48.0, 48.0),
                        },
                    )
                }
                IngestOp::RenameCategory { column, old_label, new_label } => {
                    let c = resolve_checked_col(
                        inv,
                        t,
                        column,
                        "column",
                        "rename_category column",
                        TableSpec::is_categorical,
                        "must be categorical",
                        ctx,
                    )?;
                    let val_int = inv
                        .resolve_val(&t.name, &c, old_label)
                        .ok_or_else(|| format!("{ctx}: unknown old_label '{old_label}' for '{column}'"))?;
                    let cleaned = new_label.trim();
                    if cleaned.is_empty() || cleaned == old_label {
                        return Err(format!(
                            "{ctx}: rename_category new_label must be non-empty and differ from old_label"
                        ));
                    }
                    let dur =
                        duration_days.filter(|d| d.is_finite() && *d > 0.0).map(|d| d.clamp(1.0, 120.0));
                    (
                        dur,
                        IngestOp::RenameCategory {
                            column: c,
                            old_label: val_int,
                            new_label: cleaned.to_owned(),
                        },
                    )
                }
                IngestOp::DuplicateRow { rate } => {
                    if is_referenced {
                        return Err(format!(
                            "{ctx}: duplicate_row table '{table}' is referenced by child tables; pick a leaf table"
                        ));
                    }
                    (require_window(30.0)?, IngestOp::DuplicateRow { rate: rate.clamp(0.1, 1.0) })
                }
            };
            Ok(WarehouseOp::IngestIncident {
                table: t.name.clone(),
                duration_days: compiled_dur,
                op: compiled_op,
            })
        }
        WarehouseOp::ChurnDim { table, selector, updates_per_entity, duration_days, fraction } => {
            let t = find_table(spec, inv, table, ctx)?;
            if t.scd_type != crate::warehouse::ScdType::Type2 {
                return Err(format!("{ctx}: churn_dim table '{table}' is not an SCD-2 table"));
            }
            let sel = compile_selector(selector, t, spec, inv, known_cohorts, ctx)?;
            Ok(WarehouseOp::ChurnDim {
                table: t.name.clone(),
                selector: sel,
                updates_per_entity: (*updates_per_entity).clamp(1, 6),
                duration_days: duration_days.clamp(1.0, 60.0),
                fraction: fraction.clamp(0.05, 1.0),
            })
        }
        WarehouseOp::BackfillTimestamp { table, column, lookback_days, fraction } => {
            let t = find_table(spec, inv, table, ctx)?;
            let c = inv
                .resolve_col(&t.name, column)
                .ok_or_else(|| format!("{ctx}: unknown backfill column '{column}' on '{table}'"))?;
            let valid = (c == crate::warehouse::UPDATED_AT_COL
                && t.scd_type == crate::warehouse::ScdType::Type1)
                || t.is_aux_timestamp_col(&c);
            if !valid {
                return Err(format!(
                    "{ctx}: backfill_timestamp column '{column}' on '{table}' must be updated_at (SCD-1) or an auxiliary timestamp column"
                ));
            }
            Ok(WarehouseOp::BackfillTimestamp {
                table: t.name.clone(),
                column: c,
                lookback_days: lookback_days.clamp(7.0, 120.0),
                fraction: fraction.clamp(0.05, 1.0),
            })
        }
        WarehouseOp::LeakTestAccounts {
            cohort_id,
            table,
            count,
            column,
            prefix,
            pin_block,
            node_offsets,
            category_overrides,
            spread_days,
        } => {
            let cid = cohort_id.trim();
            if cid.is_empty() {
                return Err(format!("{ctx}: cohort_id must not be empty"));
            }
            let t = find_table(spec, inv, table, ctx)?;
            if !matches!(t.role, Role::Entity | Role::Lookup | Role::Bridge) {
                return Err(format!(
                    "{ctx}: LeakTestAccounts target '{}' has role {} (expected entity/lookup/bridge)",
                    t.name, t.role
                ));
            }
            let c = resolve_checked_col(
                inv,
                t,
                column,
                "leak_test_accounts.column",
                "leak_test_accounts column",
                TableSpec::is_string_name_col,
                "must be a display name or code string column",
                ctx,
            )?;
            let pref = if prefix.trim().is_empty() { "qa_test".to_owned() } else { prefix.trim().to_owned() };
            let offsets = compile_node_offsets(inv, t, node_offsets);
            let cat_ov = compile_category_overrides(inv, t, category_overrides);
            let n_top = t.top_weights.len().max(1);
            let n_sub = t.sub_weights.len().max(1);
            let pinned = pin_block.map(|(tb, sb)| (tb % n_top, sb % n_sub));
            known_cohorts.insert(cid.to_owned());
            Ok(WarehouseOp::LeakTestAccounts {
                cohort_id: cid.to_owned(),
                table: t.name.clone(),
                count: (*count).clamp(1, MAX_COHORT_COUNT),
                column: c,
                prefix: pref,
                pin_block: pinned,
                node_offsets: offsets,
                category_overrides: cat_ov,
                spread_days: spread_days.clamp(0.0, 60.0),
            })
        }
        WarehouseOp::JoinIncident { child_table, fk_column, duration_days, op } => {
            let child_t = find_table(spec, inv, child_table, ctx)?;
            let fk_int = inv
                .resolve_col(&child_t.name, fk_column)
                .ok_or_else(|| format!("{ctx}: unknown fk_column '{fk_column}' on '{}'", child_t.name))?;
            let link = child_t
                .links
                .iter()
                .find(|l| l.column_name() == fk_int)
                .ok_or_else(|| {
                    format!("{ctx}: column '{fk_column}' on '{}' is not a foreign key", child_t.name)
                })?;
            let parent_t = spec
                .tables
                .iter()
                .find(|t| t.name == link.parent)
                .ok_or_else(|| format!("{ctx}: parent table '{}' missing from spec", link.parent))?;
            let require_window = |max_dur: f64| -> std::result::Result<Option<f64>, String> {
                match duration_days {
                    Some(d) if d.is_finite() && *d > 0.0 => Ok(Some(d.clamp(1.0, max_dur))),
                    _ => Err(format!("{ctx}: join_incident requires positive duration_days")),
                }
            };
            let (compiled_dur, compiled_op) = match op {
                JoinOp::OrphanFk { rate } => {
                    (require_window(60.0)?, JoinOp::OrphanFk { rate: rate.clamp(0.05, 0.8) })
                }
                JoinOp::HardDeleteParent { selector, fraction } => {
                    let sel = compile_selector(selector, parent_t, spec, inv, known_cohorts, ctx)?;
                    (
                        None,
                        JoinOp::HardDeleteParent { selector: sel, fraction: fraction.clamp(0.05, 0.5) },
                    )
                }
                JoinOp::InactiveParentActivity { rate } => {
                    if !parent_t.has_status {
                        return Err(format!(
                            "{ctx}: inactive_parent_activity parent '{}' has no status column",
                            parent_t.name
                        ));
                    }
                    (
                        require_window(60.0)?,
                        JoinOp::InactiveParentActivity { rate: rate.clamp(0.05, 0.8) },
                    )
                }
            };
            Ok(WarehouseOp::JoinIncident {
                child_table: child_t.name.clone(),
                fk_column: fk_int,
                duration_days: compiled_dur,
                op: compiled_op,
            })
        }
        WarehouseOp::LaunchTable { table, seed_rows } => {
            let t = find_table(spec, inv, table, ctx)?;
            Ok(WarehouseOp::LaunchTable {
                table: t.name.clone(),
                seed_rows: seed_rows.map(|n| n.min(MAX_SEED_ROWS)),
            })
        }
        WarehouseOp::DeprecateTable { table, drop, drop_after_days } => {
            let t = find_table(spec, inv, table, ctx)?;
            Ok(WarehouseOp::DeprecateTable {
                table: t.name.clone(),
                drop: *drop,
                drop_after_days: clamp_drop_after(*drop, *drop_after_days),
            })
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
            let from_t = find_table(spec, inv, from_table, ctx)?;
            let to_t = find_table(spec, inv, to_table, ctx)?;
            if from_t.name == to_t.name {
                return Err(format!("{ctx}: MigrateTable from_table and to_table must differ"));
            }
            Ok(WarehouseOp::MigrateTable {
                from_table: from_t.name.clone(),
                to_table: to_t.name.clone(),
                overlap_days: overlap_days.clamp(0.0, MAX_MIGRATION_OVERLAP_DAYS),
                dual_write_dup_rate: dual_write_dup_rate.clamp(0.0, 1.0),
                drop_old: *drop_old,
                drop_after_days: clamp_drop_after(*drop_old, *drop_after_days),
                seed_rows: seed_rows.map(|n| n.min(MAX_SEED_ROWS)),
            })
        }
    }
}
