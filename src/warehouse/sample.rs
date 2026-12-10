//! Prior-driven sampling of warehouse specs (graph topology, roles, FKs, SCMs, noise, and
//! schema-evolution candidates).

use std::collections::HashMap;

use crate::causal::rates::{TemporalPattern, sample_pattern};
use crate::causal::readout::{FeatureKind, Readout, sample_readout};
use crate::causal::scm::{CausalEdge, NodeRole, Source, TIME, WORLD, sample_table_scm};
use crate::error::{Result, invalid};
use crate::rng::Rng;
use crate::warehouse::graphs::{Edge, GraphPrior, children_of, parents_of, sample_schema_graph};
use crate::warehouse::prior::{ColumnTypeMix, WorldPrior};

use super::spec::{
    DRIFT, FAILURE, FeatureSpec, HAZARD, LEVEL_COL, LinkCardinality, LinkSpec, NoiseColumnKind,
    NoiseColumnSpec, PROPENSITY, RandomParams, RandomWorldSpec, Role, ScdType, TableEvolutionHint, TableSpec,
};

const N_TIME_INPUTS: usize = 2;

fn int_between(rng: &mut Rng, (low, high): (usize, usize)) -> usize {
    rng.int_between(low as i64, high as i64) as usize
}

fn uniform(rng: &mut Rng, (low, high): (f64, f64)) -> f64 {
    rng.uniform(low, high)
}

fn log_uniform(rng: &mut Rng, (low, high): (f64, f64)) -> f64 {
    rng.uniform(low.ln(), high.ln()).exp()
}

pub fn sample_random_params(rng: &mut Rng) -> RandomParams {
    let base = RandomParams::default();
    let mut jitter = |x: f64, sigma: f64| x * rng.normal(0.0, sigma).exp();
    let deactivations_per_year = jitter(base.deactivations_per_year, 0.4);
    let deactivation_notice_mean_days = jitter(base.deactivation_notice_mean_days, 0.4);
    let level_changes_per_year = jitter(base.level_changes_per_year, 0.5);
    let level_notice_mean_days = jitter(base.level_notice_mean_days, 0.4);
    let dim_updates_per_year = jitter(base.dim_updates_per_year, 0.45);
    let resolve_mean_days = jitter(base.resolve_mean_days, 0.4);
    let restate_delay_mean_days = jitter(base.restate_delay_mean_days, 0.4);
    let late_record_mean_days = jitter(base.late_record_mean_days, 0.4);
    RandomParams {
        deactivations_per_year,
        deactivation_notice_prob: rng.uniform(0.0, 0.6),
        deactivation_notice_mean_days,
        failure_hazard_boost: rng.uniform(0.0, 0.8),
        level_changes_per_year,
        level_volatility: rng.uniform(0.03, 0.2),
        level_announce_prob: rng.uniform(0.0, 0.6),
        level_notice_mean_days,
        dim_updates_per_year,
        dim_causal_update_prob: rng.uniform(0.4, 0.7),
        resolve_mean_days,
        base_failure_prob: rng.uniform(0.02, 0.2),
        hard_delete_prob: rng.uniform(0.0, 0.5),
        restate_prob: rng.uniform(0.0, 0.08),
        restate_delay_mean_days,
        late_record_prob: rng.uniform(0.0, 0.2),
        late_record_mean_days,
    }
}

fn pick_graph_prior(rng: &mut Rng, prior: &WorldPrior) -> GraphPrior {
    if !prior.graph_weights.is_empty() {
        let filtered: Vec<(GraphPrior, f64)> = prior
            .graph_weights
            .iter()
            .copied()
            .filter(|(g, w)| *w > 0.0 && prior.graph_priors.contains(g))
            .collect();
        if !filtered.is_empty() {
            let weights: Vec<f64> = filtered.iter().map(|(_, w)| *w).collect();
            return filtered[rng.weighted(&weights)].0;
        }
    }
    *rng.pick(&prior.graph_priors)
}

fn pick_feature_kind(rng: &mut Rng, prior: &WorldPrior) -> FeatureKind {
    let raw = prior.column_type_mix.causal_feature_weights();
    let weights: Vec<f64> = prior
        .feature_kinds
        .iter()
        .map(|k| {
            let idx = FeatureKind::ALL.iter().position(|a| a == k).unwrap_or(0);
            raw[idx].max(0.0)
        })
        .collect();
    if weights.iter().sum::<f64>() > 0.0 {
        prior.feature_kinds[rng.weighted(&weights)]
    } else {
        *rng.pick(&prior.feature_kinds)
    }
}

fn pick_noise_kind(rng: &mut Rng, mix: &ColumnTypeMix) -> NoiseColumnKind {
    let weights = mix.noise_column_weights();
    if weights.iter().sum::<f64>() > 0.0 {
        NoiseColumnKind::ALL[rng.weighted(&weights)]
    } else {
        *rng.pick(&NoiseColumnKind::ALL)
    }
}

/// Assign roles and schema DAG edges `(parent, child)` with `parent < child`.
fn sample_roles_and_edges(
    rng: &mut Rng,
    n: usize,
    graph_prior: GraphPrior,
    prior: &WorldPrior,
) -> Result<(Vec<Role>, Vec<Edge>)> {
    if n == 1 {
        return Ok((vec![Role::Activity], Vec::new()));
    }
    let max_parents = prior.fk_shapes.max_parents.max(1);
    let rw = &prior.role_weights;
    let total_w =
        (rw.lookup + rw.entity + rw.bridge + rw.activity + rw.event_stream + rw.snapshot + rw.staging)
            .max(1e-9);
    let staging_share = (rw.staging / total_w).clamp(0.0, 0.35);
    let max_staging = if n >= 4 { ((n as f64 * staging_share).ceil() as usize).min(n - 3) } else { 0 };
    let n_staging = if max_staging > 0 {
        (0..max_staging).filter(|_| rng.random() < staging_share * 1.5).count()
    } else {
        0
    };
    let n_connected = n - n_staging;

    // Core parentable tables (`Lookup` + `Entity`) vs. satellite leaf tables (`Activity`, `EventStream`,
    // `Bridge`, `Snapshot`). Guarantee at least 2 core tables when `n_connected >= 4` so multi-FK
    // and bridge tables have parents to connect to.
    let parent_share = ((rw.lookup + rw.entity) / (total_w - rw.staging).max(1e-9)).clamp(0.3, 0.65);
    let min_core = if n_connected >= 4 { 2 } else { 1 };
    let max_core = (n_connected - 1).max(min_core);
    let n_core = ((n_connected as f64 * parent_share).round() as usize).clamp(min_core, max_core);
    let mut edges = sample_schema_graph(rng, n_core, graph_prior, max_parents)?;

    // Choose roles for the core tables (`0..n_core`).
    let mut roles: Vec<Role> = vec![Role::Entity; n];
    let lookup_ratio = rw.lookup / (rw.lookup + rw.entity).max(1e-9);
    let mut entity_indices: Vec<usize> = Vec::new();
    let mut lookup_indices: Vec<usize> = Vec::new();
    for (i, role_slot) in roles.iter_mut().enumerate().take(n_core) {
        let is_root = parents_of(&edges, i).is_empty();
        let can_be_lookup = is_root && (entity_indices.len() + (n_core - 1 - i)) >= 1;
        if can_be_lookup && rng.random() < lookup_ratio {
            *role_slot = Role::Lookup;
            lookup_indices.push(i);
        } else {
            *role_slot = Role::Entity;
            entity_indices.push(i);
        }
    }
    if entity_indices.is_empty() {
        roles[0] = Role::Entity;
        entity_indices.push(0);
        lookup_indices.retain(|&idx| idx != 0);
    }

    // Assign roles and edges for satellite tables (`n_core..n_connected`).
    let mut has_activity = false;
    let leaf_choices = [
        (Role::Activity, rw.activity.max(0.0)),
        (Role::EventStream, rw.event_stream.max(0.0)),
        (Role::Bridge, rw.bridge.max(0.0)),
        (Role::Snapshot, rw.snapshot.max(0.0)),
    ];
    for leaf in n_core..n_connected {
        let role = if !has_activity && rw.activity > 0.0 {
            Role::Activity
        } else {
            let eligible: Vec<(Role, f64)> = leaf_choices
                .iter()
                .copied()
                .filter(|&(r, w)| {
                    w > 0.0
                        && match r {
                            Role::Bridge => entity_indices.len() >= 2 && max_parents >= 2,
                            Role::Snapshot => !entity_indices.is_empty(),
                            _ => true,
                        }
                })
                .collect();
            if eligible.is_empty() {
                Role::Activity
            } else {
                let w: Vec<f64> = eligible.iter().map(|(_, w)| *w).collect();
                eligible[rng.weighted(&w)].0
            }
        };
        if role == Role::Activity {
            has_activity = true;
        }
        roles[leaf] = role;
        match role {
            Role::Bridge => {
                let k = (2 + rng
                    .binomial((max_parents.min(entity_indices.len()).saturating_sub(2)) as u64, 0.25)
                    as usize)
                    .min(entity_indices.len());
                for idx in rng.sample_indices(entity_indices.len(), k) {
                    edges.push((entity_indices[idx], leaf));
                }
            }
            Role::Snapshot => {
                let parent = *rng.pick(&entity_indices);
                edges.push((parent, leaf));
            }
            Role::EventStream => {
                let cap = max_parents.min(2).min(n_core);
                let k = 1 + rng.binomial(cap.saturating_sub(1) as u64, 0.35) as usize;
                for parent in rng.sample_indices(n_core, k) {
                    edges.push((parent, leaf));
                }
            }
            _ => {
                let cap = max_parents.min(n_core);
                let k = 1 + rng.binomial(cap.saturating_sub(1) as u64, 0.45) as usize;
                let mut picked = rng.sample_indices(n_core, k);
                if !picked.iter().any(|p| roles[*p] == Role::Entity) {
                    picked[0] = *rng.pick(&entity_indices);
                }
                picked.sort_unstable();
                picked.dedup();
                for parent in picked {
                    edges.push((parent, leaf));
                }
            }
        }
    }

    // Ensure every Lookup table is actually referenced by at least one table.
    for &lkp in &lookup_indices {
        if children_of(&edges, lkp).is_empty() {
            let candidates: Vec<usize> = (lkp + 1..n_connected)
                .filter(|&c| roles[c] != Role::Snapshot && parents_of(&edges, c).len() < max_parents)
                .collect();
            if let Some(&child) = candidates.first() {
                edges.push((lkp, child));
            }
        }
    }

    // Disconnected staging / archive clutter tables at the end (zero FKs).
    for role in &mut roles[n_connected..n] {
        *role = Role::Staging;
    }

    edges.sort_by_key(|&(p, c)| (c, p));
    edges.dedup();
    Ok((roles, edges))
}

fn sample_noise_columns(rng: &mut Rng, count: usize, prior: &WorldPrior) -> Vec<NoiseColumnSpec> {
    let mut out = Vec::with_capacity(count);
    let mut kind_counts: HashMap<NoiseColumnKind, usize> = HashMap::new();
    for _ in 0..count {
        let kind = pick_noise_kind(rng, &prior.column_type_mix);
        let idx = kind_counts.entry(kind).or_default();
        *idx += 1;
        let name = format!("noise_{}_{}", kind.prefix(), *idx);
        let null_prob = if prior.noise.noise_null_prob > 0.0 && rng.random() < prior.noise.noise_null_prob {
            uniform(rng, prior.noise.noise_null_rate_range)
        } else {
            0.0
        };
        let (cardinality, readout, time_offset_mean_days) = match kind.as_feature_kind() {
            Some(fk) => {
                let k =
                    if fk == FeatureKind::Category { int_between(rng, prior.categories).max(2) } else { 0 };
                let r = sample_readout(
                    rng,
                    fk,
                    k,
                    prior.noise.category_dirichlet_alpha,
                    prior.noise.skewed_flags,
                );
                (k, r, 0.0)
            }
            None => match kind {
                NoiseColumnKind::Code => {
                    let card = int_between(rng, prior.noise.code_cardinality_range).max(2);
                    (card, Readout::new(FeatureKind::Numeric), 0.0)
                }
                NoiseColumnKind::Timestamp => {
                    let offset = log_uniform(
                        rng,
                        (
                            prior.noise.aux_timestamp_offset_days.0.max(0.05),
                            prior.noise.aux_timestamp_offset_days.1.max(0.1),
                        ),
                    );
                    (0, Readout::new(FeatureKind::Numeric), offset)
                }
                _ => unreachable!("non-feature noise kind"),
            },
        };
        out.push(NoiseColumnSpec { name, kind, null_prob, cardinality, readout, time_offset_mean_days });
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn sample_one_table(
    rng: &mut Rng,
    prior: &WorldPrior,
    name: String,
    role: Role,
    parent_indices: &[usize],
    has_children: bool,
    tables: &[TableSpec],
    evolution_hint: Option<TableEvolutionHint>,
) -> TableSpec {
    let is_entity = role == Role::Entity;
    let is_parent = role.is_parent_role();

    let feat_range = match role {
        Role::Bridge => (1, prior.features_per_table.1.clamp(1, 2)),
        Role::Lookup => (1, prior.features_per_table.1.clamp(1, 3)),
        _ => prior.features_per_table,
    };
    let n_features = int_between(rng, feat_range);
    let mut features = Vec::with_capacity(n_features);
    for j in 0..n_features {
        let kind = pick_feature_kind(rng, prior);
        let n_cat = if kind == FeatureKind::Category { int_between(rng, prior.categories).max(2) } else { 0 };
        let null_prob = if prior.noise.feature_null_prob > 0.0 && rng.random() < prior.noise.feature_null_prob
        {
            uniform(rng, prior.noise.feature_null_rate_range)
        } else {
            0.0
        };
        let readout =
            sample_readout(rng, kind, n_cat, prior.noise.category_dirichlet_alpha, prior.noise.skewed_flags);
        features.push(FeatureSpec {
            name: format!("{}_{}", kind.prefix(), j + 1),
            kind,
            n_categories: n_cat,
            readout,
            null_prob,
        });
    }
    let hidden: Vec<String> =
        (0..int_between(rng, prior.hidden_per_table)).map(|k| format!("hidden_{}", k + 1)).collect();
    let has_status = match role {
        Role::Entity => rng.random() < prior.entity_status_prob,
        Role::Activity => rng.random() < prior.activity_lifecycle_prob,
        Role::Bridge => rng.random() < prior.lifecycle.bridge_status_prob,
        Role::Lookup | Role::EventStream | Role::Snapshot | Role::Staging => false,
    };
    let level_readout = (is_entity && rng.random() < prior.entity_level_prob).then(|| Readout {
        offset: rng.uniform(1.0, 5.0),
        scale: rng.uniform(0.2, 0.8),
        digits: 2,
        ..Readout::new(FeatureKind::Amount)
    });

    let n_top = int_between(rng, prior.top_blocks);
    let n_sub = int_between(rng, prior.sub_blocks);
    let top_weights = rng.dirichlet(1.0, n_top);
    let sub_weights = rng.dirichlet(1.0, n_sub);

    // Build LinkSpecs with real FK shapes (nullable, parallel, 1:1, self-referential).
    let (mut anchor_top, mut anchor_sub) = (n_top, n_sub);
    let mut links: Vec<LinkSpec> = Vec::with_capacity(parent_indices.len() + 2);
    let can_be_one_to_one = parent_indices.len() == 1
        && matches!(role, Role::Entity | Role::Activity)
        && tables[parent_indices[0]].role == Role::Entity
        && prior.fk_shapes.one_to_one_prob > 0.0
        && rng.random() < prior.fk_shapes.one_to_one_prob;

    for (k, &p) in parent_indices.iter().enumerate() {
        let target = &tables[p];
        let (target_top, target_sub) = (target.top_weights.len(), target.sub_weights.len());
        let allow_null = !can_be_one_to_one
            && !matches!(role, Role::Snapshot | Role::Bridge)
            && (k > 0 || !matches!(role, Role::Activity))
            && prior.fk_shapes.nullable_fk_prob > 0.0
            && rng.random() < prior.fk_shapes.nullable_fk_prob;
        let null_prob = if allow_null { uniform(rng, prior.fk_shapes.fk_null_rate_range) } else { 0.0 };
        links.push(LinkSpec {
            parent: target.name.clone(),
            column: TableSpec::fk(&target.name),
            alias: target.name.clone(),
            cardinality: if can_be_one_to_one && k == 0 {
                LinkCardinality::OneToOne
            } else {
                LinkCardinality::ManyToOne
            },
            null_prob,
            self_ref: false,
            stay_top: uniform(rng, prior.stay_top),
            stay_sub: uniform(rng, prior.stay_sub),
            propensity_power: uniform(rng, prior.propensity_power),
            elasticity: if target.has_level() { uniform(rng, prior.elasticity) } else { 0.0 },
            top_map: (0..anchor_top).map(|_| rng.below(target_top)).collect(),
            sub_map: (0..anchor_sub).map(|_| rng.below(target_sub)).collect(),
        });
        if k == 0 {
            (anchor_top, anchor_sub) = (target_top, target_sub);
        }
    }

    if matches!(role, Role::Entity | Role::Activity | Role::EventStream)
        && !parent_indices.is_empty()
        && !can_be_one_to_one
        && prior.fk_shapes.parallel_fk_prob > 0.0
        && rng.random() < prior.fk_shapes.parallel_fk_prob
    {
        let target = &tables[parent_indices[0]];
        let (target_top, target_sub) = (target.top_weights.len(), target.sub_weights.len());
        let null_prob = if rng.random() < prior.fk_shapes.nullable_fk_prob.max(0.25) {
            uniform(rng, prior.fk_shapes.fk_null_rate_range)
        } else {
            0.0
        };
        links.push(LinkSpec {
            parent: target.name.clone(),
            column: format!("{}_alt_id", target.name),
            alias: format!("{}_alt", target.name),
            cardinality: LinkCardinality::ManyToOne,
            null_prob,
            self_ref: false,
            stay_top: uniform(rng, prior.stay_top),
            stay_sub: uniform(rng, prior.stay_sub),
            propensity_power: uniform(rng, prior.propensity_power),
            elasticity: 0.0,
            top_map: (0..anchor_top).map(|_| rng.below(target_top)).collect(),
            sub_map: (0..anchor_sub).map(|_| rng.below(target_sub)).collect(),
        });
    }

    let has_self_fk =
        is_parent && prior.fk_shapes.self_fk_prob > 0.0 && rng.random() < prior.fk_shapes.self_fk_prob;
    if has_self_fk {
        let null_prob = uniform(rng, prior.fk_shapes.self_fk_null_rate_range).max(0.15);
        links.push(LinkSpec {
            parent: name.clone(),
            column: format!("parent_{name}_id"),
            alias: "self_parent".to_owned(),
            cardinality: LinkCardinality::ManyToOne,
            null_prob,
            self_ref: true,
            stay_top: uniform(rng, prior.stay_top),
            stay_sub: uniform(rng, prior.stay_sub),
            propensity_power: uniform(rng, prior.propensity_power),
            elasticity: 0.0,
            top_map: (0..n_top).map(|k| k % n_top).collect(),
            sub_map: (0..n_sub).map(|k| k % n_sub).collect(),
        });
    }

    // Build causal SCM over hidden factors, causal features, level, and behavior nodes.
    let mut observable: Vec<(String, NodeRole)> =
        hidden.iter().map(|h| (h.clone(), NodeRole::Hidden)).collect();
    observable.extend(features.iter().map(|f| (f.name.clone(), NodeRole::Feature)));
    if level_readout.is_some() {
        observable.push((LEVEL_COL.to_owned(), NodeRole::Level));
    }
    let mut order: Vec<(String, NodeRole)> =
        rng.permutation(observable.len()).into_iter().map(|k| observable[k].clone()).collect();
    let mut behaviors = Vec::new();
    if is_parent || has_children || has_self_fk {
        behaviors.push(PROPENSITY);
    }
    if (is_entity || role == Role::Bridge) && has_status {
        behaviors.push(HAZARD);
    }
    if level_readout.is_some() {
        behaviors.push(DRIFT);
    }
    if role == Role::Activity && has_status {
        behaviors.push(FAILURE);
    }
    order.extend(behaviors.into_iter().map(|b| (b.to_owned(), NodeRole::Behavior)));

    let mut external: Vec<Source> = (0..N_TIME_INPUTS).map(|k| Source::new(TIME, format!("t{k}"))).collect();
    let mut required_scopes: Vec<String> = Vec::new();
    for link in &links {
        if link.self_ref {
            continue;
        }
        let parent = tables.iter().find(|t| t.name == link.parent).expect("parent precedes child");
        let scope = link.scope_name().to_owned();
        external.extend(
            parent
                .scm
                .nodes
                .iter()
                .filter(|node| node.role != NodeRole::Behavior)
                .map(|node| Source::new(&scope, &node.name)),
        );
        required_scopes.push(scope);
    }
    let mut scm =
        sample_table_scm(rng, &order, &external, &required_scopes, &prior.activations, prior.max_inputs);

    // Subscribe table nodes to shared world-level macro latent factors (`WORLD` scope).
    let first_numeric_feat = features
        .iter()
        .find(|f| matches!(f.kind, FeatureKind::Amount | FeatureKind::Numeric | FeatureKind::Count))
        .map(|f| f.name.as_str());
    for node in &mut scm.nodes {
        match node.name.as_str() {
            PROPENSITY => {
                node.inputs.push(CausalEdge { source: Source::new(WORLD, "macro_demand"), weight: 0.55 });
            }
            HAZARD => {
                node.inputs
                    .push(CausalEdge { source: Source::new(WORLD, "price_sensitivity"), weight: 0.50 });
                node.inputs.push(CausalEdge { source: Source::new(WORLD, "risk_pressure"), weight: 0.40 });
            }
            DRIFT | LEVEL_COL => {
                node.inputs
                    .push(CausalEdge { source: Source::new(WORLD, "price_sensitivity"), weight: -0.45 });
            }
            FAILURE => {
                node.inputs.push(CausalEdge { source: Source::new(WORLD, "risk_pressure"), weight: 0.60 });
            }
            name if Some(name) == first_numeric_feat => {
                node.inputs.push(CausalEdge { source: Source::new(WORLD, "macro_demand"), weight: 0.45 });
            }
            _ => {}
        }
    }

    // Compute realistic target width and fill remaining columns with independent noise columns.
    let has_display_name = matches!(role, Role::Lookup | Role::Entity);
    let scd_type = if is_entity {
        let u = rng.random();
        if u < prior.entity_scd2_prob {
            ScdType::Type2
        } else if u < prior.entity_scd2_prob + prior.entity_scd1_prob {
            ScdType::Type1
        } else {
            ScdType::None
        }
    } else {
        ScdType::None
    };
    let mut spec = TableSpec {
        name,
        role,
        links,
        features,
        noise_columns: Vec::new(),
        hidden,
        initial_rows: 0,
        rows_per_day: 0.0,
        snapshot_cadence_days: None,
        snapshot_sample_frac: 0.0,
        rate_pattern: TemporalPattern::default(),
        time_patterns: Vec::new(),
        has_display_name,
        scd_type,
        has_status,
        level_readout,
        top_weights,
        sub_weights,
        scm,
        evolution_hint,
    };
    let structural_cols = spec.table().columns.len();
    let target_width = role.width_prior(&prior.width_by_role).sample(rng);
    spec.noise_columns = sample_noise_columns(rng, target_width.saturating_sub(structural_cols), prior);

    (spec.initial_rows, spec.rows_per_day, spec.snapshot_cadence_days, spec.snapshot_sample_frac) = match role
    {
        Role::Lookup => (int_between(rng, prior.lookup_initial_rows), 0.0, None, 0.0),
        Role::Entity => (
            int_between(rng, prior.entity_initial_rows),
            log_uniform(rng, prior.entity_rows_per_day),
            None,
            0.0,
        ),
        Role::Bridge => (0, log_uniform(rng, prior.bridge_rows_per_day), None, 0.0),
        Role::Activity => (0, log_uniform(rng, prior.activity_rows_per_day), None, 0.0),
        Role::EventStream => (0, log_uniform(rng, prior.event_stream_rows_per_day), None, 0.0),
        Role::Snapshot => {
            let cadence = if prior.lifecycle.snapshot_cadence_days.is_empty() {
                14.0
            } else {
                *rng.pick(&prior.lifecycle.snapshot_cadence_days)
            };
            (0, 0.0, Some(cadence), prior.lifecycle.snapshot_sample_frac.clamp(0.05, 1.0))
        }
        Role::Staging => (
            int_between(rng, prior.staging_initial_rows),
            log_uniform(rng, prior.staging_rows_per_day),
            None,
            0.0,
        ),
    };
    spec.rate_pattern = sample_pattern(rng, 0.7);
    spec.time_patterns = (0..N_TIME_INPUTS).map(|_| sample_pattern(rng, 1.0)).collect();
    spec
}

/// Sample an uncalibrated warehouse spec (call [`RandomWorldSpec::calibrate`] before simulating).
pub fn sample_random_spec(
    structure_rng: &mut Rng,
    params_rng: &mut Rng,
    prior: &WorldPrior,
    n_tables: Option<usize>,
) -> Result<RandomWorldSpec> {
    let rng = structure_rng;
    let n = n_tables.unwrap_or_else(|| int_between(rng, prior.n_tables));
    if n < 1 {
        return invalid("A random world needs at least one table");
    }
    if prior.graph_priors.is_empty() || prior.feature_kinds.is_empty() || prior.activations.is_empty() {
        return invalid("The prior needs at least one graph prior, feature kind, and activation");
    }
    let graph_prior = pick_graph_prior(rng, prior);
    let (roles, edges) = sample_roles_and_edges(rng, n, graph_prior, prior)?;

    let mut counters: HashMap<Role, usize> = HashMap::new();
    let names: Vec<String> = roles
        .iter()
        .map(|role| {
            let count = counters.entry(*role).or_default();
            *count += 1;
            format!("{role}_{count}")
        })
        .collect();

    let mut tables: Vec<TableSpec> = Vec::with_capacity(n);
    for (i, &role) in roles.iter().enumerate() {
        let parent_indices = parents_of(&edges, i);
        let has_children = !children_of(&edges, i).is_empty();
        let table = sample_one_table(
            rng,
            prior,
            names[i].clone(),
            role,
            &parent_indices,
            has_children,
            &tables,
            None,
        );
        tables.push(table);
    }
    Ok(RandomWorldSpec { graph_prior, tables, params: sample_random_params(params_rng), calibrated: false })
}

/// Sample a warehouse spec that optionally reserves 1–2 schema-evolution candidate tables (a v2
/// migration successor paired with an existing leaf table, plus an optional standalone launch
/// candidate) while honoring the requested total table count `n_tables`.
pub fn sample_random_spec_with_evolution(
    structure_rng: &mut Rng,
    params_rng: &mut Rng,
    prior: &WorldPrior,
    n_tables: Option<usize>,
    include_evolution: bool,
) -> Result<RandomWorldSpec> {
    if !include_evolution {
        return sample_random_spec(structure_rng, params_rng, prior, n_tables);
    }
    let total_n = n_tables.unwrap_or_else(|| int_between(structure_rng, prior.n_tables));
    let reserve = if total_n >= 7 { 2 } else { usize::from(total_n >= 4) };
    let core_n = total_n.saturating_sub(reserve).max(1);
    let mut spec = sample_random_spec(structure_rng, params_rng, prior, Some(core_n))?;
    if reserve == 0 {
        return Ok(spec);
    }

    let mut counters: HashMap<Role, usize> = HashMap::new();
    for t in &spec.tables {
        *counters.entry(t.role).or_default() += 1;
    }
    let next_name = |counters: &mut HashMap<Role, usize>, role: Role| -> String {
        let c = counters.entry(role).or_default();
        *c += 1;
        format!("{role}_{c}")
    };

    let referenced: Vec<String> = spec.referenced_tables().into_iter().map(str::to_owned).collect();
    let is_referenced = |name: &str| referenced.iter().any(|r| r == name);

    // Candidate 1: v2 successor paired with an existing leaf Activity/EventStream/Staging table.
    let mut legacy_candidates: Vec<usize> = spec
        .tables
        .iter()
        .enumerate()
        .filter(|(_, t)| {
            !is_referenced(&t.name)
                && matches!(t.role, Role::Activity | Role::EventStream | Role::Staging)
                && t.rows_per_day > 0.0
        })
        .map(|(i, _)| i)
        .collect();
    if legacy_candidates.is_empty() {
        legacy_candidates = spec
            .tables
            .iter()
            .enumerate()
            .filter(|(_, t)| !is_referenced(&t.name) && !t.role.is_parent_role())
            .map(|(i, _)| i)
            .collect();
    }

    let mut added = 0usize;
    if !legacy_candidates.is_empty() {
        let legacy = spec.tables[*structure_rng.pick(&legacy_candidates)].clone();
        let mut parent_indices: Vec<usize> = Vec::new();
        for l in &legacy.links {
            if !l.self_ref
                && let Some(pi) = spec.tables.iter().position(|t| t.name == l.parent)
                && !parent_indices.contains(&pi)
            {
                parent_indices.push(pi);
            }
        }
        let succ_name = next_name(&mut counters, legacy.role);
        let mut succ = sample_one_table(
            structure_rng,
            prior,
            succ_name,
            legacy.role,
            &parent_indices,
            false,
            &spec.tables,
            Some(TableEvolutionHint::SuccessorOf { replaces: legacy.name.clone() }),
        );
        if legacy.rows_per_day > 0.0 {
            succ.rows_per_day = (legacy.rows_per_day * structure_rng.uniform(0.85, 1.35)).max(0.5);
        }
        spec.tables.push(succ);
        added += 1;
    }

    // Candidate 2 (or fallback): standalone LaunchCandidate leaf table.
    while added < reserve {
        let parent_pool: Vec<usize> = {
            let entities: Vec<usize> = spec
                .tables
                .iter()
                .enumerate()
                .filter(|(_, t)| t.evolution_hint.is_none() && t.role == Role::Entity)
                .map(|(i, _)| i)
                .collect();
            if entities.is_empty() {
                let parents: Vec<usize> = spec
                    .tables
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.evolution_hint.is_none() && t.role.is_parent_role())
                    .map(|(i, _)| i)
                    .collect();
                if parents.is_empty() { vec![0] } else { parents }
            } else {
                entities
            }
        };
        let parent_idx = *structure_rng.pick(&parent_pool);
        let u = structure_rng.random();
        let role = if u < 0.45 {
            Role::Activity
        } else if u < 0.80 {
            Role::EventStream
        } else {
            Role::Snapshot
        };
        let launch_name = next_name(&mut counters, role);
        let launch_tbl = sample_one_table(
            structure_rng,
            prior,
            launch_name,
            role,
            &[parent_idx],
            false,
            &spec.tables,
            Some(TableEvolutionHint::LaunchCandidate),
        );
        spec.tables.push(launch_tbl);
        added += 1;
    }

    Ok(spec)
}
