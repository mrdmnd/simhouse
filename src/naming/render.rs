//! Applying a [`Naming`] to a spec, building [`NameMap`]s (`neutral` / `named`), and rendering a
//! simulated world with public names and deterministic semantic strings.

use std::collections::{BTreeMap, HashMap};

use serde_json::Value as Json;

use crate::causal::readout::category_label;
use crate::error::Result;
use crate::naming::strings::{RowContext, SemanticKind, StringGenerator};
use crate::store::result::{Latents, SimulationResult};
use crate::store::schema::{Column, ForeignKey, Schema, Table, Value};
use crate::warehouse::{
    DISPLAY_NAME_COL, ENTITY_KEY_COL, LEVEL_COL, RANDOM_DOMAIN, RandomWorldSpec, STATUS_COL, ScdType,
    TableSpec,
};

use super::dictionary::NameMap;
use super::{NameMode, Naming, naming_error};

/// Apply value ranges and flag rates (causal + noise) to an uncalibrated spec.
pub fn apply_naming(spec: &RandomWorldSpec, naming: &Naming) -> Result<RandomWorldSpec> {
    let mut spec = spec.clone();
    for i in 0..spec.tables.len() {
        let table = &spec.tables[i];
        let names = naming.table(&table.name)?;
        let mut features = table.features.clone();
        for f in &mut features {
            let column = names.column(&f.name)?;
            f.readout.apply_naming(column.range, column.true_rate);
        }
        let mut level_readout = table.level_readout.clone();
        if let Some(level) = &mut level_readout {
            level.apply_naming(names.column(LEVEL_COL)?.range, None);
        }
        let mut noise_columns = table.noise_columns.clone();
        for nc in &mut noise_columns {
            if let Some(column) = names.noise_columns.get(&nc.name) {
                nc.readout.apply_naming(column.range, column.true_rate);
            }
        }
        let updated = TableSpec { features, noise_columns, level_readout, ..table.clone() };
        spec = spec.replace_table(&updated);
    }
    Ok(spec)
}

pub(super) fn lookup<'a, V>(map: &'a BTreeMap<String, V>, key: &str) -> Result<&'a V> {
    map.get(key).map_or_else(|| naming_error(format!("name map has no entry {key}")), Ok)
}

fn relabel_categories(labels: &[String]) -> BTreeMap<String, String> {
    (0..labels.len()).map(category_label).zip(labels).map(|(a, b)| (a, b.clone())).collect()
}

pub fn neutral_map(spec: &RandomWorldSpec) -> Result<NameMap> {
    let schema = spec.schema()?;
    Ok(NameMap {
        mode: NameMode::Neutral,
        domain: RANDOM_DOMAIN.to_owned(),
        domain_description: String::new(),
        tables: spec.tables.iter().map(|t| (t.name.clone(), t.name.clone())).collect(),
        table_descriptions: schema.tables.iter().map(|t| (t.name.clone(), t.description.clone())).collect(),
        columns: spec
            .tables
            .iter()
            .map(|t| {
                let mut cols: BTreeMap<String, String> =
                    t.named_columns().into_iter().map(|c| (c.clone(), c)).collect();
                if t.has_display_name {
                    cols.insert(DISPLAY_NAME_COL.to_owned(), DISPLAY_NAME_COL.to_owned());
                }
                for nc in &t.noise_columns {
                    cols.insert(nc.name.clone(), nc.name.clone());
                }
                (t.name.clone(), cols)
            })
            .collect(),
        fk_columns: BTreeMap::new(),
        column_descriptions: schema
            .tables
            .iter()
            .map(|t| {
                (t.name.clone(), t.columns.iter().map(|c| (c.name.clone(), c.description.clone())).collect())
            })
            .collect(),
        values: BTreeMap::new(),
        string_generators: BTreeMap::new(),
        lookup_rosters: BTreeMap::new(),
    })
}

pub fn named_map(spec: &RandomWorldSpec, naming: &Naming) -> Result<NameMap> {
    let mut columns = BTreeMap::new();
    let mut fk_columns = BTreeMap::new();
    let mut descriptions = BTreeMap::new();
    let mut values = BTreeMap::new();
    let mut string_generators = BTreeMap::new();
    let mut lookup_rosters = BTreeMap::new();
    for t in &spec.tables {
        let tn = naming.table(&t.name)?;
        let mut table_cols: BTreeMap<String, String> =
            tn.columns.iter().map(|(id, c)| (id.clone(), c.name.clone())).collect();
        let mut table_descriptions: BTreeMap<String, String> =
            tn.columns.iter().map(|(id, c)| (id.clone(), c.public_description(true))).collect();
        let mut table_values: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
        let mut table_generators: BTreeMap<String, StringGenerator> = BTreeMap::new();

        if t.has_display_name {
            if let Some(dn) = &tn.display_name {
                table_cols.insert(DISPLAY_NAME_COL.to_owned(), dn.name.clone());
                table_descriptions.insert(DISPLAY_NAME_COL.to_owned(), dn.public_description(false));
                if let Some(generator) = &dn.generator {
                    table_generators.insert(DISPLAY_NAME_COL.to_owned(), generator.clone());
                }
            } else {
                table_cols.insert(DISPLAY_NAME_COL.to_owned(), DISPLAY_NAME_COL.to_owned());
            }
        }
        if !tn.lookup_roster.is_empty() {
            lookup_rosters.insert(t.name.clone(), tn.lookup_roster.clone());
        }

        for f in &t.features {
            let labels = &tn.column(&f.name)?.labels;
            if !labels.is_empty() {
                table_values.insert(f.name.clone(), relabel_categories(labels));
            }
        }
        for nc in &t.noise_columns {
            if let Some(c) = tn.noise_columns.get(&nc.name) {
                table_cols.insert(nc.name.clone(), c.name.clone());
                table_descriptions.insert(nc.name.clone(), c.public_description(false));
                if !c.labels.is_empty() {
                    table_values.insert(nc.name.clone(), relabel_categories(&c.labels));
                }
                if let Some(generator) = &c.generator {
                    table_generators.insert(nc.name.clone(), generator.clone());
                }
            } else {
                table_cols.insert(nc.name.clone(), nc.name.clone());
            }
        }
        if !tn.status_labels.is_empty() {
            table_values.insert(STATUS_COL.to_owned(), tn.status_labels.iter().cloned().collect());
            let shown: Vec<&str> = tn.status_labels.iter().map(|(_, l)| l.as_str()).collect();
            table_descriptions.insert(STATUS_COL.to_owned(), format!("one of {}", shown.join(", ")));
        }
        if !tn.fk_columns.is_empty() {
            fk_columns.insert(t.name.clone(), tn.fk_columns.clone());
        }
        if !table_generators.is_empty() {
            string_generators.insert(t.name.clone(), table_generators);
        }
        columns.insert(t.name.clone(), table_cols);
        descriptions.insert(t.name.clone(), table_descriptions);
        values.insert(t.name.clone(), table_values);
    }
    Ok(NameMap {
        mode: NameMode::Named,
        domain: naming.domain.clone(),
        domain_description: naming.description.clone(),
        tables: naming.tables.iter().map(|(id, t)| (id.clone(), t.name.clone())).collect(),
        table_descriptions: naming.tables.iter().map(|(id, t)| (id.clone(), t.description.clone())).collect(),
        columns,
        fk_columns,
        column_descriptions: descriptions,
        values,
        string_generators,
        lookup_rosters,
    })
}

struct ColRender<'a> {
    base_name: String,
    relabel: Option<&'a BTreeMap<String, String>>,
    generator: Option<&'a StringGenerator>,
    is_display_name: bool,
    occurrence: usize,
}

struct TableRenderPlan<'a> {
    public_table: Table,
    col_renders: Vec<ColRender<'a>>,
    has_generator: bool,
    first_fk_parent: Option<(usize, usize)>,
    entity_key_col: Option<usize>,
    roster: Option<&'a Vec<BTreeMap<String, String>>>,
}

struct LatentRowMeta {
    top_blocks: Vec<HashMap<i64, usize>>,
    lookup_ranks: Vec<HashMap<i64, usize>>,
}

/// Extract per-row `top_block` and `@propensity`-ordered lookup ranks from `latents`.
fn extract_latent_metadata(latents: &Latents, spec: &RandomWorldSpec, names: &NameMap) -> LatentRowMeta {
    let n_tables = spec.tables.len();
    let mut top_blocks: Vec<HashMap<i64, usize>> = vec![HashMap::new(); n_tables];
    let mut lookup_ranks: Vec<HashMap<i64, usize>> = vec![HashMap::new(); n_tables];
    for (t_idx, t) in spec.tables.iter().enumerate() {
        if let Some(latent) = latents.0.get(&t.name) {
            if let Some(tb_col) = latent.index("top_block") {
                for row in &latent.rows {
                    if let (Some(row_id), Some(tb)) = (row[0].as_i64(), row[tb_col].as_i64()) {
                        top_blocks[t_idx].insert(row_id, tb.max(0) as usize);
                    }
                }
            }
            if names.lookup_rosters.contains_key(&t.name) {
                let prop_col = latent.index("propensity");
                let mut rows: Vec<(i64, f64)> = latent
                    .rows
                    .iter()
                    .filter_map(|row| {
                        let row_id = row[0].as_i64()?;
                        let prop = prop_col.and_then(|c| row[c].as_f64()).unwrap_or(0.0);
                        Some((row_id, prop))
                    })
                    .collect();
                if rows.is_empty() {
                    rows = (1..=t.initial_rows as i64).map(|id| (id, 0.0)).collect();
                }
                rows.sort_by(|(id_a, pa), (id_b, pb)| pa.total_cmp(pb).then_with(|| id_a.cmp(id_b)));
                for (rank, (row_id, _)) in rows.into_iter().enumerate() {
                    lookup_ranks[t_idx].insert(row_id, rank);
                }
            }
        } else if names.lookup_rosters.contains_key(&t.name) {
            for (rank, row_id) in (1..=t.initial_rows as i64).enumerate() {
                lookup_ranks[t_idx].insert(row_id, rank);
            }
        }
    }
    LatentRowMeta { top_blocks, lookup_ranks }
}

fn build_table_render_plan<'a>(
    t: &TableSpec,
    internal: &Table,
    table_index: &HashMap<&str, usize>,
    names: &'a NameMap,
) -> Result<TableRenderPlan<'a>> {
    let public = lookup(&names.tables, &t.name)?;
    let _ = lookup(&names.columns, &t.name)?;
    let key_map = names.full_table_columns(t);
    let entity_key_col =
        (t.scd_type == ScdType::Type2).then(|| internal.index(ENTITY_KEY_COL).ok()).flatten();

    let mut fk_descriptions: BTreeMap<String, String> = BTreeMap::new();
    let mut first_fk_parent: Option<(usize, usize)> = None;
    for link in &t.links {
        let internal_col = link.column_name();
        if first_fk_parent.is_none()
            && !link.self_ref
            && let (Ok(fk_idx), Some(&parent_idx)) =
                (internal.index(&internal_col), table_index.get(link.parent.as_str()))
        {
            first_fk_parent = Some((fk_idx, parent_idx));
        }
        let parent_public = lookup(&names.tables, &link.parent)?;
        fk_descriptions.insert(internal_col, link.describe_fk(parent_public));
    }

    let descriptions = names.column_descriptions.get(&t.name);
    let mut base_of: BTreeMap<&str, &str> = BTreeMap::new();
    for (i, col) in internal.columns.iter().enumerate() {
        if let Some((scheduled, effective)) = internal.announcement_indices(i) {
            base_of.insert(&internal.columns[scheduled].name, &col.name);
            base_of.insert(&internal.columns[effective].name, &col.name);
        }
    }

    let mut columns = Vec::with_capacity(internal.columns.len());
    for (i, col) in internal.columns.iter().enumerate() {
        if base_of.contains_key(col.name.as_str()) {
            continue;
        }
        let description = if col.name == t.pkey() {
            "primary key".to_owned()
        } else if let Some(d) = fk_descriptions.get(&col.name) {
            d.clone()
        } else {
            descriptions.and_then(|d| d.get(&col.name)).unwrap_or(&col.description).clone()
        };
        let column = Column { name: lookup(&key_map, &col.name)?.clone(), description, ..col.clone() };
        if internal.announcement_indices(i).is_some() {
            columns.extend(column.with_announcements());
        } else {
            columns.push(column);
        }
    }
    let foreign_keys = internal
        .foreign_keys
        .iter()
        .map(|fk| {
            Ok(ForeignKey {
                column: lookup(&key_map, &fk.column)?.clone(),
                references: lookup(&names.tables, &fk.references)?.clone(),
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let public_table = Table {
        name: public.clone(),
        description: names.table_descriptions.get(&t.name).unwrap_or(&internal.description).clone(),
        pkey: lookup(&key_map, &t.pkey())?.clone(),
        time_col: internal.time_col.clone(),
        columns,
        foreign_keys,
        created_at: internal.created_at,
        deprecated_at: internal.deprecated_at,
        dropped_at: internal.dropped_at,
    };

    let value_maps = names.values.get(&t.name);
    let gen_map = names.string_generators.get(&t.name);
    let mut sem_counts: HashMap<SemanticKind, usize> = HashMap::new();
    let mut has_generator = false;
    let col_renders: Vec<ColRender<'a>> = internal
        .columns
        .iter()
        .map(|c| {
            let base = *base_of.get(c.name.as_str()).unwrap_or(&c.name.as_str());
            let generator = gen_map.and_then(|g| g.get(base));
            let occurrence = if let Some(StringGenerator::Semantic { semantic }) = generator {
                let count = sem_counts.entry(*semantic).or_default();
                let occ = *count;
                *count += 1;
                occ
            } else {
                0
            };
            has_generator |= generator.is_some();
            ColRender {
                base_name: base.to_owned(),
                relabel: value_maps.and_then(|v| v.get(base)),
                generator,
                is_display_name: base == DISPLAY_NAME_COL,
                occurrence,
            }
        })
        .collect();

    Ok(TableRenderPlan {
        public_table,
        col_renders,
        has_generator,
        first_fk_parent,
        entity_key_col,
        roster: names.lookup_rosters.get(&t.name),
    })
}

fn rename_narrative_latents(latents: &mut Latents, names: &NameMap) {
    for latent_name in ["_narrative_cohorts", "_narrative_schema_events"] {
        if let Some(tbl) = latents.0.get_mut(latent_name)
            && let Some(tbl_idx) = tbl.index("table")
        {
            for row in &mut tbl.rows {
                if let Value::Str(internal_t) = &mut row[tbl_idx]
                    && let Some(public_t) = names.tables.get(internal_t.as_str())
                {
                    *internal_t = public_t.clone();
                }
            }
        }
    }
}

/// Render a finished random world under `names`: same events, public labels and semantic strings.
pub fn rename_result(
    result: SimulationResult,
    spec: &RandomWorldSpec,
    names: &NameMap,
) -> Result<SimulationResult> {
    let table_index: HashMap<&str, usize> =
        spec.tables.iter().enumerate().map(|(i, t)| (t.name.as_str(), i)).collect();
    let LatentRowMeta { top_blocks, lookup_ranks } = extract_latent_metadata(&result.latents, spec, names);

    let plans: Vec<TableRenderPlan<'_>> = spec
        .tables
        .iter()
        .map(|t| build_table_render_plan(t, result.schema.table(&t.name)?, &table_index, names))
        .collect::<Result<_>>()?;
    let schema = Schema::new(&names.domain, plans.iter().map(|p| p.public_table.clone()).collect())?;

    let world_salt = result.seed;
    let mut first_code_raw: HashMap<(usize, i64, usize), String> = HashMap::new();
    let mut events = result.events;
    for event in &mut events {
        let t_idx = event.table;
        let t_spec = &spec.tables[t_idx];
        let plan = &plans[t_idx];
        let entity_id = plan.entity_key_col.and_then(|c| event.row[c].as_i64()).unwrap_or(event.row_id);
        let roster_row = plan
            .roster
            .and_then(|roster| lookup_ranks[t_idx].get(&event.row_id).and_then(|&rank| roster.get(rank)));
        let row_ctx = plan.has_generator.then(|| {
            let (aligned_block, n_top_blocks) = if t_spec.top_weights.len() > 1
                && let Some(&b) = top_blocks[t_idx].get(&event.row_id)
            {
                (Some(b), t_spec.top_weights.len())
            } else if let Some((fk_col, parent_t)) = plan.first_fk_parent
                && spec.tables[parent_t].top_weights.len() > 1
                && let Some(parent_row_id) = event.row[fk_col].as_i64()
                && let Some(&b) = top_blocks[parent_t].get(&parent_row_id)
            {
                (Some(b), spec.tables[parent_t].top_weights.len())
            } else {
                (None, 0)
            };
            RowContext::for_row(world_salt, &t_spec.name, entity_id, aligned_block, n_top_blocks)
        });

        for (col_idx, (cell, render)) in event.row.iter_mut().zip(&plan.col_renders).enumerate() {
            if let Value::Str(old) = &*cell {
                if let Some(new) = render.relabel.and_then(|m| m.get(old)) {
                    *cell = Value::Str(new.clone());
                } else if let Some(new) = roster_row.and_then(|r| r.get(&render.base_name)) {
                    *cell = Value::Str(new.clone());
                } else if let Some(generator) = render.generator {
                    let code_index = old.strip_prefix("code_").and_then(|s| s.parse::<usize>().ok());
                    let base_ctx = row_ctx.as_ref().expect("row_ctx built when table has generators");
                    let versioned_ctx;
                    let effective_ctx = if render.is_display_name {
                        base_ctx
                    } else {
                        let first =
                            first_code_raw.entry((t_idx, entity_id, col_idx)).or_insert_with(|| old.clone());
                        if old == first {
                            base_ctx
                        } else {
                            let ver = code_index.map_or(1, |i| i as u64 + 1);
                            versioned_ctx = base_ctx.with_attr_version(ver);
                            &versioned_ctx
                        }
                    };
                    let rendered = generator.render(
                        effective_ctx,
                        &render.base_name,
                        code_index,
                        render.is_display_name,
                        render.occurrence,
                    );
                    *cell = Value::Str(rendered);
                }
            }
        }
    }

    let mut config = result.config;
    if let Json::Object(map) = &mut config {
        map.insert("names".to_owned(), serde_json::to_value(names)?);
    }
    let mut latents = result.latents;
    rename_narrative_latents(&mut latents, names);
    Ok(SimulationResult { schema, config, events, latents, ..result })
}
