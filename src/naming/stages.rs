//! Hierarchical 3-stage LLM naming: summaries, templates, prompts, parsers/validators, and blind
//! causal consistency checking.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as Json, json};

use crate::causal::readout::{FeatureKind, round_to};
use crate::error::Result;
use crate::llm::{ChatModel, ReasoningEffort};
use crate::naming::strings::StringGenerator;
use crate::store::schema::{effective_name, scheduled_name};
use crate::warehouse::{
    DISPLAY_NAME_COL, DRIFT, ENTITY_KEY_COL, FAILURE, HAZARD, IS_CURRENT_COL, LEVEL_COL, LinkCardinality,
    NoiseColumnKind, NoiseColumnSpec, PROPENSITY, RandomWorldSpec, Role, STATUS_COL, ScdType, TIME_COL,
    TableSpec, UPDATED_AT_COL, VALID_FROM_COL, VALID_TO_COL,
};

use super::render::{lookup, named_map};
use super::{
    ColumnNaming, Naming, SchemaBlueprint, TableBlueprint, behaviors_json, lookup_roster_columns,
    naming_error, noise_category_count,
};
use crate::warehouse::effects::{Effect, LINK_PREFIX, NodeRef, effects};

#[rustfmt::skip]
const RESERVED: &[&str] = &[
    "all", "and", "any", "as", "asc", "between", "by", "case", "check", "column", "create",
    "default", "delete", "desc", "distinct", "else", "end", "exists", "false", "foreign", "from",
    "group", "having", "in", "index", "insert", "is", "join", "key", "like", "limit", "not",
    "null", "offset", "on", "or", "order", "over", "partition", "primary", "range", "references",
    "rows", "select", "table", "then", "true", "union", "update", "user", "values", "when",
    "where", "window", "with",
];

const MAX_NAME_LEN: usize = 40;

pub(super) fn lifecycle_summary(t: &TableSpec) -> Option<&'static str> {
    t.has_status.then_some(match t.role {
        Role::Entity => "rows start active and may become inactive",
        Role::Bridge => "links start active and may become inactive",
        Role::Activity => "rows start pending, then resolve to done or failed",
        Role::Lookup | Role::EventStream | Role::Snapshot | Role::Staging => "immutable rows",
    })
}

pub(super) fn describe_links(t: &TableSpec) -> Vec<Json> {
    t.links
        .iter()
        .map(|l| {
            json!({
                "column": l.column_name(),
                "target": l.parent,
                "cardinality": match l.cardinality {
                    LinkCardinality::ManyToOne => "many_to_one",
                    LinkCardinality::OneToOne => "one_to_one",
                },
                "nullable": l.null_prob > 0.0,
                "self_ref": l.self_ref,
            })
        })
        .collect()
}

pub(super) fn describe_causal_columns(t: &TableSpec) -> Vec<Json> {
    let mut columns: Vec<Json> = t
        .features
        .iter()
        .map(|f| {
            let mut column = json!({"id": f.name, "type": f.kind.as_str()});
            if f.kind == FeatureKind::Category {
                column["levels"] = json!(f.n_categories);
            }
            if f.null_prob > 0.0 {
                column["nullable"] = json!(true);
            }
            column
        })
        .collect();
    if t.has_level() {
        columns.push(json!({"id": LEVEL_COL, "type": "level (positive amount that changes over time)"}));
    }
    columns
}

pub(super) fn describe_noise_column(nc: &NoiseColumnSpec) -> Json {
    let mut col = json!({"id": nc.name, "type": nc.kind.as_str()});
    match nc.kind {
        NoiseColumnKind::Category => {
            col["levels"] = json!(noise_category_count(nc));
        }
        NoiseColumnKind::Code => {
            col["type"] = json!("high_cardinality_string");
            col["distinct_values"] = json!(nc.cardinality.max(2));
        }
        NoiseColumnKind::Timestamp => {
            col["avg_lag_days"] = json!(round_to(nc.time_offset_mean_days, 1));
        }
        NoiseColumnKind::Numeric
        | NoiseColumnKind::Amount
        | NoiseColumnKind::Count
        | NoiseColumnKind::Flag => {}
    }
    if nc.null_prob > 0.0 {
        col["null_rate"] = json!(round_to(nc.null_prob, 2));
    }
    col
}

// ---- stage summaries & reply templates ----------------------------------------------------------

fn causal_column_template(kind: FeatureKind, n_categories: usize) -> Json {
    let mut column = json!({"name": "...", "description": "..."});
    if kind.has_range() {
        column["range"] = json!([0, 0]);
    } else if kind == FeatureKind::Category {
        column["labels"] = json!(vec!["..."; n_categories]);
    } else {
        column["true_rate"] = json!(0.5);
    }
    column
}

fn noise_column_template(nc: &NoiseColumnSpec, covered_by_roster: bool) -> Json {
    if let Some(fk) = nc.kind.as_feature_kind() {
        let mut column = causal_column_template(fk, noise_category_count(nc));
        if fk == FeatureKind::Flag {
            column["true_rate"] = json!(0.25);
        }
        return column;
    }
    let mut column = json!({"name": "...", "description": "..."});
    if nc.kind == NoiseColumnKind::Code && !covered_by_roster {
        column["generator"] = json!({"kind": "semantic|pattern|pool|grammar"});
    }
    column
}

fn display_name_template(role: Role) -> Json {
    let mut column = json!({"name": "...", "description": "..."});
    if role != Role::Lookup {
        column["generator"] = json!({"kind": "semantic|grammar|pool|pattern"});
    }
    column
}

fn roster_template(n_rows: usize, roster_cols: &[String]) -> Json {
    let row: Map<String, Json> = roster_cols.iter().map(|c| (c.clone(), json!("..."))).collect();
    Json::Array(vec![Json::Object(row); n_rows])
}

/// Stage 1 structure summary: table topology, roles, FK shapes, row rates, and inter-table edge counts.
#[must_use]
pub fn blueprint_summary(spec: &RandomWorldSpec) -> Json {
    let mut edge_counts: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    let all_effects = effects(spec);
    for e in &all_effects {
        let src = spec.resolve_scope_table_name(&e.cause.0);
        *edge_counts.entry((src, e.effect.0.as_str())).or_default() += 1;
    }
    let tables: Vec<Json> = spec
        .tables
        .iter()
        .map(|t| {
            let mut entry = json!({
                "id": t.name,
                "role": t.role.as_str(),
                "links": describe_links(t),
                "lifecycle": lifecycle_summary(t),
                "new_rows_per_day": round_to(t.rows_per_day, 2),
                "n_causal_columns": t.features.len() + usize::from(t.has_level()),
                "n_noise_columns": t.noise_columns.len(),
            });
            if !t.hidden.is_empty() {
                entry["hidden_factors"] = json!(t.hidden);
            }
            if let Some(hint) = &t.evolution_hint {
                entry["evolution_role"] = json!(hint);
            }
            entry
        })
        .collect();
    let causal_links: Vec<String> = edge_counts
        .into_iter()
        .filter(|((src, dst), _)| src != dst)
        .map(|((src, dst), n)| format!("{src} -> {dst} ({n} direct causal effects)"))
        .collect();
    json!({
        "tables": tables,
        "cross_table_causal_flows": causal_links,
    })
}

/// Stage 1 reply shape.
#[must_use]
pub fn blueprint_template(spec: &RandomWorldSpec) -> Json {
    let mut tables = Map::new();
    for t in &spec.tables {
        let mut entry = json!({"name": "...", "description": "..."});
        if !t.links.is_empty() {
            let fks: Map<String, Json> = t.links.iter().map(|l| (l.column_name(), json!("..._id"))).collect();
            entry["fk_columns"] = Json::Object(fks);
        }
        if t.has_status {
            let labels: Map<String, Json> =
                t.statuses().iter().map(|s| ((*s).to_owned(), json!("..."))).collect();
            entry["status_labels"] = Json::Object(labels);
        }
        if !t.hidden.is_empty() {
            let hidden: Map<String, Json> = t.hidden.iter().map(|h| (h.clone(), json!("..."))).collect();
            entry["hidden_factors"] = Json::Object(hidden);
        }
        tables.insert(t.name.clone(), entry);
    }
    json!({"domain": "...", "description": "...", "tables": tables})
}

/// Stage 2 structure summary: fixed blueprint metadata + causal columns + direct effects.
#[must_use]
pub fn causal_summary(spec: &RandomWorldSpec, blueprint: &SchemaBlueprint) -> Json {
    let tables: Vec<Json> = spec
        .tables
        .iter()
        .map(|t| {
            let bp = blueprint.tables.get(&t.name);
            let fks: Vec<Json> = t
                .links
                .iter()
                .map(|l| {
                    let internal_col = l.column_name();
                    let pub_col =
                        bp.and_then(|b| b.fk_columns.get(&internal_col)).cloned().unwrap_or(internal_col);
                    let target_pub =
                        blueprint.tables.get(&l.parent).map_or(l.parent.as_str(), |p| p.name.as_str());
                    json!({
                        "column": pub_col,
                        "references": format!("{} ({})", target_pub, l.parent),
                        "nullable": l.null_prob > 0.0,
                        "self_ref": l.self_ref,
                    })
                })
                .collect();
            let mut entry = json!({
                "id": t.name,
                "name": bp.map_or(t.name.as_str(), |b| b.name.as_str()),
                "role": t.role.as_str(),
                "description": bp.map_or("", |b| b.description.as_str()),
                "foreign_keys": fks,
                "columns": describe_causal_columns(t),
            });
            if let Some(b) = bp {
                if !b.status_labels.is_empty() {
                    let st: Map<String, Json> =
                        b.status_labels.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
                    entry["status_labels"] = Json::Object(st);
                }
                if !b.hidden_factors.is_empty() {
                    entry["hidden_factors"] = json!(b.hidden_factors);
                }
            }
            entry
        })
        .collect();
    json!({
        "domain": blueprint.domain,
        "description": blueprint.description,
        "tables": tables,
        "effects": effects(spec).iter().map(Effect::describe).collect::<Vec<_>>(),
        "behaviors": behaviors_json(),
    })
}

/// Stage 2 reply shape: causal columns.
#[must_use]
pub fn causal_template(spec: &RandomWorldSpec) -> Json {
    let mut tables = Map::new();
    for t in &spec.tables {
        let mut columns = Map::new();
        for f in &t.features {
            columns.insert(f.name.clone(), causal_column_template(f.kind, f.n_categories));
        }
        if t.has_level() {
            columns.insert(LEVEL_COL.to_owned(), causal_column_template(FeatureKind::Amount, 0));
        }
        tables.insert(t.name.clone(), json!({"columns": columns}));
    }
    json!({ "tables": tables })
}

/// Stage 3 per-table summary for display-name / lookup-roster + a batch of independent noise columns.
#[must_use]
pub fn noise_summary(
    spec: &RandomWorldSpec,
    naming: &Naming,
    table: &TableSpec,
    batch: &[NoiseColumnSpec],
    already_named: &BTreeMap<String, ColumnNaming>,
    include_identity: bool,
) -> Json {
    let tn = naming.tables.get(&table.name);
    let pub_name = tn.map_or(table.name.as_str(), |n| n.name.as_str());
    let fks: Vec<Json> = table
        .links
        .iter()
        .map(|l| {
            let internal_col = l.column_name();
            let pub_col = tn.and_then(|n| n.fk_columns.get(&internal_col)).cloned().unwrap_or(internal_col);
            let target_pub = naming.tables.get(&l.parent).map_or(l.parent.as_str(), |p| p.name.as_str());
            json!({"column": pub_col, "references": target_pub})
        })
        .collect();
    let mut existing: Vec<Json> = vec![
        json!({"name": format!("{pub_name}_id"), "description": "primary key"}),
        json!({"name": table.time_col_name(), "description": "row creation or version start timestamp"}),
    ];
    match table.scd_type {
        ScdType::None => {}
        ScdType::Type1 => {
            existing.push(json!({"name": UPDATED_AT_COL, "description": "last update timestamp"}));
        }
        ScdType::Type2 => {
            existing.push(json!({"name": ENTITY_KEY_COL, "description": "stable natural entity key"}));
            existing.push(
                json!({"name": VALID_TO_COL, "description": "version end timestamp (NULL if current)"}),
            );
            existing.push(json!({"name": IS_CURRENT_COL, "description": "whether this version is current"}));
        }
    }
    if table.has_status {
        existing.push(json!({"name": STATUS_COL, "description": "lifecycle status"}));
    }
    for fk in &fks {
        existing.push(
            json!({"name": fk["column"], "description": format!("foreign key to {}", fk["references"])}),
        );
    }
    if let Some(n) = tn {
        if !include_identity && let Some(dn) = &n.display_name {
            existing.push(json!({"name": dn.name, "description": dn.description}));
        }
        for c in n.columns.values() {
            existing.push(json!({"name": c.name, "description": c.description}));
        }
    }
    for c in already_named.values() {
        existing.push(json!({"name": c.name, "description": c.description}));
    }
    let other_tables: Vec<String> = spec
        .tables
        .iter()
        .filter(|other| other.name != table.name)
        .map(|other| {
            let name = naming.tables.get(&other.name).map_or(other.name.as_str(), |n| n.name.as_str());
            format!("{name} ({})", other.role.as_str())
        })
        .collect();
    let mut summary = json!({
        "domain": naming.domain,
        "domain_description": naming.description,
        "other_tables": other_tables,
        "table": {
            "id": table.name,
            "name": pub_name,
            "role": table.role.as_str(),
            "description": tn.map_or("", |n| n.description.as_str()),
            "foreign_keys": fks,
            "existing_columns": existing,
        },
        "noise_columns": batch.iter().map(describe_noise_column).collect::<Vec<_>>(),
    });
    if include_identity && table.has_display_name {
        summary["display_name"] = json!({
            "id": DISPLAY_NAME_COL,
            "type": "display_name",
            "role": table.role.as_str(),
            "description": "Primary human-readable name/title column for rows in this dimension/lookup table",
        });
        let roster_cols = lookup_roster_columns(table, batch);
        if !roster_cols.is_empty() {
            summary["lookup_roster"] = json!({
                "n_rows": table.initial_rows,
                "columns": roster_cols,
                "ordering": "Order rows from LEAST frequently referenced (niche/tail) to MOST frequently referenced (flagship/popular). All fields on a row must agree with each other.",
            });
        }
    }
    summary
}

/// Stage 3 reply shape for one batch of noise columns (plus optional `display_name` & `lookup_roster`).
#[must_use]
pub fn noise_template(table: &TableSpec, batch: &[NoiseColumnSpec], include_identity: bool) -> Json {
    let roster_cols = if include_identity { lookup_roster_columns(table, batch) } else { Vec::new() };
    let roster_set: HashSet<&str> = roster_cols.iter().map(String::as_str).collect();
    let columns: Map<String, Json> = batch
        .iter()
        .map(|nc| (nc.name.clone(), noise_column_template(nc, roster_set.contains(nc.name.as_str()))))
        .collect();
    let mut out = Map::new();
    if include_identity && table.has_display_name {
        out.insert(DISPLAY_NAME_COL.to_owned(), display_name_template(table.role));
    }
    out.insert("columns".to_owned(), Json::Object(columns));
    if !roster_cols.is_empty() {
        out.insert("lookup_roster".to_owned(), roster_template(table.initial_rows, &roster_cols));
    }
    Json::Object(out)
}

// ---- validation & parsing -----------------------------------------------------------------------

fn is_identifier(text: &str) -> bool {
    let mut chars = text.chars();
    chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        && text.len() <= MAX_NAME_LEN
}

fn check_snake_case(value: Option<&Json>, at: &str, errors: &mut Vec<String>) -> Option<String> {
    let Some(text) = value.and_then(Json::as_str).filter(|t| is_identifier(t)) else {
        let shown = value.map_or_else(|| "null".to_owned(), Json::to_string);
        errors
            .push(format!("{at}: {shown} is not lowercase snake_case of at most {MAX_NAME_LEN} characters"));
        return None;
    };
    if RESERVED.contains(&text) {
        errors.push(format!("{at}: {text:?} is a SQL keyword"));
    }
    Some(text.to_owned())
}

fn check_identifier(value: Option<&Json>, at: &str, errors: &mut Vec<String>) -> String {
    let Some(text) = check_snake_case(value, at, errors) else {
        return String::new();
    };
    if text.ends_with("_id") {
        errors.push(format!("{at}: {text:?} must not end in '_id'"));
    }
    text
}

fn check_fk_identifier(value: Option<&Json>, at: &str, pkey: &str, errors: &mut Vec<String>) -> String {
    let Some(text) = check_snake_case(value, at, errors) else {
        return String::new();
    };
    if !text.ends_with("_id") || text.len() <= 3 {
        errors.push(format!("{at}: {text:?} must end in '_id'"));
    }
    if text == pkey {
        errors.push(format!("{at}: {text:?} collides with the table primary key"));
    }
    text
}

fn text(value: Option<&Json>, at: &str, errors: &mut Vec<String>) -> String {
    match value.and_then(Json::as_str).map(str::trim) {
        Some(t) if !t.is_empty() => t.to_owned(),
        _ => {
            errors.push(format!("{at}: expected a non-empty string"));
            String::new()
        }
    }
}

fn number(value: Option<&Json>) -> Option<f64> {
    value.and_then(Json::as_f64).filter(|x| x.is_finite())
}

fn parse_column_name(col: &Json, at: &str, errors: &mut Vec<String>) -> String {
    let name = check_identifier(col.get("name"), &format!("{at}.name"), errors);
    if matches!(
        name.as_str(),
        TIME_COL
            | UPDATED_AT_COL
            | ENTITY_KEY_COL
            | VALID_FROM_COL
            | VALID_TO_COL
            | IS_CURRENT_COL
            | STATUS_COL
    ) {
        errors.push(format!("{at}.name: {name:?} is reserved"));
    }
    if name.starts_with(&scheduled_name("")) || name.ends_with(&effective_name("")) {
        errors.push(format!("{at}.name: {name:?} uses a prefix or suffix reserved for announcements"));
    }
    name
}

fn parse_range(col: &Json, kind: FeatureKind, at: &str, errors: &mut Vec<String>) -> Option<(f64, f64)> {
    let bounds = col.get("range").and_then(Json::as_array).filter(|b| b.len() == 2);
    let low = bounds.and_then(|b| number(b.first()));
    let high = bounds.and_then(|b| number(b.get(1)));
    match (low, high) {
        (Some(low), Some(high)) if low < high => {
            if kind == FeatureKind::Amount && low <= 0.0 {
                errors.push(format!("{at}.range: amounts and levels need low > 0"));
                None
            } else if kind == FeatureKind::Count && low < 0.0 {
                errors.push(format!("{at}.range: counts need low >= 0"));
                None
            } else {
                Some((low, high))
            }
        }
        _ => {
            errors.push(format!("{at}.range: expected [low, high] with low < high"));
            None
        }
    }
}

fn parse_labels(col: &Json, n_categories: usize, at: &str, errors: &mut Vec<String>) -> Vec<String> {
    let labels: Option<Vec<String>> = col.get("labels").and_then(Json::as_array).and_then(|raw| {
        raw.iter()
            .map(|x| x.as_str().map(str::trim).filter(|s| !s.is_empty() && s.len() <= MAX_NAME_LEN))
            .map(|s| s.map(str::to_owned))
            .collect()
    });
    match labels {
        Some(labels)
            if labels.len() == n_categories
                && labels.iter().collect::<HashSet<_>>().len() == n_categories =>
        {
            labels
        }
        _ => {
            errors.push(format!("{at}.labels: expected {n_categories} distinct short strings"));
            Vec::new()
        }
    }
}

fn parse_true_rate(col: &Json, at: &str, errors: &mut Vec<String>) -> Option<f64> {
    let raw = col.get("true_rate").filter(|r| !r.is_null())?;
    match number(Some(raw)) {
        Some(rate) if (0.01..=0.99).contains(&rate) => Some(rate),
        _ => {
            errors.push(format!("{at}.true_rate: expected a number in [0.01, 0.99]"));
            None
        }
    }
}

fn parse_string_generator(col: &Json, at: &str, errors: &mut Vec<String>) -> Option<StringGenerator> {
    let gen_at = format!("{at}.generator");
    let Some(raw_gen) = col.get("generator").filter(|g| !g.is_null()) else {
        errors.push(format!("{gen_at}: missing string generator (semantic, pattern, pool, or grammar)"));
        return None;
    };
    let parsed =
        StringGenerator::deserialize(raw_gen).map_err(|e| errors.push(format!("{gen_at}: {e}"))).ok()?;
    let before = errors.len();
    parsed.validate(&gen_at, errors);
    (errors.len() == before).then_some(parsed)
}

fn parse_base_col(col: &Json, at: &str, errors: &mut Vec<String>) -> ColumnNaming {
    ColumnNaming {
        name: parse_column_name(col, at, errors),
        description: text(col.get("description"), &format!("{at}.description"), errors),
        range: None,
        labels: Vec::new(),
        true_rate: None,
        generator: None,
    }
}

fn parse_display_name(col: &Json, role: Role, at: &str, errors: &mut Vec<String>) -> ColumnNaming {
    let mut column = parse_base_col(col, at, errors);
    if role != Role::Lookup {
        column.generator = parse_string_generator(col, at, errors);
    }
    column
}

fn parse_lookup_roster(
    raw: Option<&Json>,
    n_rows: usize,
    roster_cols: &[String],
    at: &str,
    errors: &mut Vec<String>,
) -> Vec<BTreeMap<String, String>> {
    if roster_cols.is_empty() {
        return Vec::new();
    }
    let Some(arr) = raw.and_then(Json::as_array) else {
        errors.push(format!("{at}: expected a list of {n_rows} row objects"));
        return Vec::new();
    };
    if arr.len() != n_rows {
        errors.push(format!("{at}: expected exactly {n_rows} roster entries, got {}", arr.len()));
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n_rows);
    let mut seen_display: HashSet<String> = HashSet::new();
    for (idx, item) in arr.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            errors.push(format!("{at}[{idx}]: expected an object"));
            continue;
        };
        let mut row = BTreeMap::new();
        for col in roster_cols {
            let val = obj.get(col).and_then(Json::as_str).map(str::trim);
            match val {
                Some(s) if !s.is_empty() && s.len() <= 80 => {
                    if col == DISPLAY_NAME_COL && !seen_display.insert(s.to_ascii_lowercase()) {
                        errors.push(format!("{at}[{idx}].{col}: duplicate lookup display name {s:?}"));
                    }
                    row.insert(col.clone(), s.to_owned());
                }
                _ => {
                    errors.push(format!("{at}[{idx}].{col}: expected a non-empty string (<= 80 chars)"));
                }
            }
        }
        out.push(row);
    }
    out
}

fn parse_column(
    col: &Json,
    kind: FeatureKind,
    n_categories: usize,
    at: &str,
    errors: &mut Vec<String>,
) -> ColumnNaming {
    let mut column = parse_base_col(col, at, errors);
    if kind.has_range() {
        column.range = parse_range(col, kind, at, errors);
    } else if kind == FeatureKind::Category {
        column.labels = parse_labels(col, n_categories, at, errors);
    } else {
        column.true_rate = parse_true_rate(col, at, errors);
    }
    column
}

fn parse_noise_column(
    col: &Json,
    nc: &NoiseColumnSpec,
    covered_by_roster: bool,
    at: &str,
    errors: &mut Vec<String>,
) -> ColumnNaming {
    if let Some(fk) = nc.kind.as_feature_kind() {
        return parse_column(col, fk, noise_category_count(nc), at, errors);
    }
    let mut column = parse_base_col(col, at, errors);
    if nc.kind == NoiseColumnKind::Code && !covered_by_roster {
        column.generator = parse_string_generator(col, at, errors);
        let distinct = nc.cardinality.max(2);
        if let Some(StringGenerator::Pool { values }) = &column.generator
            && values.len() < distinct
        {
            errors.push(format!(
                "{at}.generator.values: a pool needs at least {distinct} values (one per distinct value); \
                 use grammar, pattern, or semantic instead"
            ));
        }
    }
    column
}

fn parse_fk_columns(
    t: &TableSpec,
    entry: &Json,
    table_public_name: &str,
    at: &str,
    errors: &mut Vec<String>,
) -> BTreeMap<String, String> {
    let mut fk_columns = BTreeMap::new();
    if t.links.is_empty() {
        return fk_columns;
    }
    let pkey = format!("{table_public_name}_id");
    match entry.get("fk_columns").filter(|f| f.is_object()) {
        Some(raw_fks) => {
            for link in &t.links {
                let internal_col = link.column_name();
                let fk_at = format!("{at}.fk_columns.{internal_col}");
                let name = check_fk_identifier(raw_fks.get(&internal_col), &fk_at, &pkey, errors);
                fk_columns.insert(internal_col, name);
            }
            let distinct: HashSet<&str> = fk_columns.values().map(String::as_str).collect();
            if distinct.len() != fk_columns.len() {
                errors.push(format!(
                    "{at}.fk_columns: foreign key column names must be unique within the table"
                ));
            }
        }
        None => errors.push(format!("{at}.fk_columns: missing")),
    }
    fk_columns
}

fn parse_status_labels(
    t: &TableSpec,
    entry: &Json,
    at: &str,
    errors: &mut Vec<String>,
) -> Vec<(String, String)> {
    let mut status_labels = Vec::new();
    if !t.has_status {
        return status_labels;
    }
    match entry.get("status_labels").filter(|s| s.is_object()) {
        Some(raw) => {
            for status in t.statuses() {
                let label =
                    check_identifier(raw.get(*status), &format!("{at}.status_labels.{status}"), errors);
                status_labels.push(((*status).to_owned(), label));
            }
            let distinct: HashSet<&str> = status_labels.iter().map(|(_, l)| l.as_str()).collect();
            if distinct.len() != status_labels.len() {
                errors.push(format!("{at}.status_labels: labels must be distinct"));
            }
        }
        None => errors.push(format!("{at}.status_labels: missing")),
    }
    status_labels
}

fn parse_hidden_factors(t: &TableSpec, entry: &Json) -> BTreeMap<String, String> {
    let raw_hidden = entry.get("hidden_factors");
    t.hidden
        .iter()
        .filter_map(|h| {
            raw_hidden.and_then(|r| r.get(h)).and_then(Json::as_str).map(|s| (h.clone(), s.to_owned()))
        })
        .collect()
}

/// Validate a Stage 1 blueprint reply against the spec.
pub fn parse_blueprint(
    raw: &Json,
    spec: &RandomWorldSpec,
) -> std::result::Result<SchemaBlueprint, Vec<String>> {
    let mut errors = Vec::new();
    if !raw.is_object() {
        return Err(vec!["reply must be a JSON object".to_owned()]);
    }
    let domain = text(raw.get("domain"), "domain", &mut errors);
    let description = text(raw.get("description"), "description", &mut errors);
    let Some(raw_tables) = raw.get("tables").filter(|t| t.is_object()) else {
        errors.push("tables: expected an object keyed by table id".to_owned());
        return Err(errors);
    };
    let mut tables = BTreeMap::new();
    for t in &spec.tables {
        let at = format!("tables.{}", t.name);
        match raw_tables.get(&t.name).filter(|e| e.is_object()) {
            Some(entry) => {
                let name = check_identifier(entry.get("name"), &format!("{at}.name"), &mut errors);
                let desc = text(entry.get("description"), &format!("{at}.description"), &mut errors);
                let fk_columns = parse_fk_columns(t, entry, &name, &at, &mut errors);
                let status_labels = parse_status_labels(t, entry, &at, &mut errors);
                let hidden_factors = parse_hidden_factors(t, entry);
                tables.insert(
                    t.name.clone(),
                    TableBlueprint { name, description: desc, fk_columns, status_labels, hidden_factors },
                );
            }
            None => errors.push(format!("{at}: missing")),
        }
    }
    let public: HashSet<&str> = tables.values().map(|t| t.name.as_str()).collect();
    if public.len() != tables.len() {
        errors.push("tables: table names must be unique".to_owned());
    }
    if errors.is_empty() { Ok(SchemaBlueprint { domain, description, tables }) } else { Err(errors) }
}

/// Validate a Stage 2 causal-column reply against the spec and Stage 1 blueprint.
pub fn parse_causal(
    raw: &Json,
    spec: &RandomWorldSpec,
    blueprint: &SchemaBlueprint,
) -> std::result::Result<Naming, Vec<String>> {
    let mut errors = Vec::new();
    if !raw.is_object() {
        return Err(vec!["reply must be a JSON object".to_owned()]);
    }
    let Some(raw_tables) = raw.get("tables").filter(|t| t.is_object()) else {
        errors.push("tables: expected an object keyed by table id".to_owned());
        return Err(errors);
    };
    let mut tables = BTreeMap::new();
    for t in &spec.tables {
        let bp = &blueprint.tables[&t.name];
        let at = format!("tables.{}", t.name);
        let mut expected: Vec<(&str, FeatureKind, usize)> =
            t.features.iter().map(|f| (f.name.as_str(), f.kind, f.n_categories)).collect();
        if t.has_level() {
            expected.push((LEVEL_COL, FeatureKind::Amount, 0));
        }
        let mut columns = BTreeMap::new();
        if !expected.is_empty() {
            let Some(raw_columns) =
                raw_tables.get(&t.name).and_then(|e| e.get("columns")).filter(|c| c.is_object())
            else {
                errors.push(format!("{at}.columns: missing"));
                continue;
            };
            for (id, kind, n_categories) in expected {
                let cat = format!("{at}.columns.{id}");
                match raw_columns.get(id).filter(|c| c.is_object()) {
                    Some(col) => {
                        columns
                            .insert(id.to_owned(), parse_column(col, kind, n_categories, &cat, &mut errors));
                    }
                    None => errors.push(format!("{cat}: missing")),
                }
            }
            let public: HashSet<&str> = columns.values().map(|c| c.name.as_str()).collect();
            if public.len() != columns.len() {
                errors.push(format!("{at}.columns: column names must be unique within the table"));
            }
            let reserved_cols: HashSet<&str> = bp.fk_columns.values().map(String::as_str).collect();
            for col in columns.values() {
                if reserved_cols.contains(col.name.as_str()) {
                    errors.push(format!("{at}.columns: {:?} collides with a foreign key column", col.name));
                }
            }
        }
        tables.insert(t.name.clone(), bp.to_table_naming(columns));
    }
    if errors.is_empty() {
        Ok(Naming { domain: blueprint.domain.clone(), description: blueprint.description.clone(), tables })
    } else {
        Err(errors)
    }
}

/// Parsed Stage 3 output for one per-table batch (noise columns + optional `display_name` & `lookup_roster`).
#[derive(Clone, Debug, PartialEq)]
pub struct TableNoiseBatch {
    pub display_name: Option<ColumnNaming>,
    pub columns: BTreeMap<String, ColumnNaming>,
    pub lookup_roster: Vec<BTreeMap<String, String>>,
}

/// Validate a Stage 3 per-table noise-column (+ `display_name` / `lookup_roster`) batch reply.
pub fn parse_table_noise(
    raw: &Json,
    table: &TableSpec,
    batch: &[NoiseColumnSpec],
    taken_names: &BTreeSet<String>,
    include_identity: bool,
) -> std::result::Result<TableNoiseBatch, Vec<String>> {
    let mut errors = Vec::new();
    if !raw.is_object() {
        return Err(vec!["reply must be a JSON object".to_owned()]);
    }
    let roster_cols = if include_identity { lookup_roster_columns(table, batch) } else { Vec::new() };
    let roster_set: HashSet<&str> = roster_cols.iter().map(String::as_str).collect();

    let mut seen: HashSet<String> = HashSet::new();
    let display_name = if include_identity && table.has_display_name {
        let at = format!("{}.{DISPLAY_NAME_COL}", table.name);
        if let Some(col) = raw.get(DISPLAY_NAME_COL).filter(|c| c.is_object()) {
            let dn = parse_display_name(col, table.role, &at, &mut errors);
            if !dn.name.is_empty() {
                if taken_names.contains(&dn.name) {
                    errors.push(format!(
                        "{at}.name: {:?} collides with an existing column in this table",
                        dn.name
                    ));
                } else {
                    seen.insert(dn.name.clone());
                }
            }
            Some(dn)
        } else {
            errors.push(format!("{at}: missing"));
            None
        }
    } else {
        None
    };

    let mut parsed = BTreeMap::new();
    if !batch.is_empty() {
        let Some(raw_columns) = raw.get("columns").filter(|c| c.is_object()) else {
            errors.push("columns: expected an object keyed by noise column id".to_owned());
            return Err(errors);
        };
        for nc in batch {
            let at = format!("{}.columns.{}", table.name, nc.name);
            let covered = roster_set.contains(nc.name.as_str());
            match raw_columns.get(&nc.name).filter(|c| c.is_object()) {
                Some(col) => {
                    let naming = parse_noise_column(col, nc, covered, &at, &mut errors);
                    if !naming.name.is_empty() {
                        if taken_names.contains(&naming.name) {
                            errors.push(format!(
                                "{at}.name: {:?} collides with an existing column in this table",
                                naming.name
                            ));
                        } else if !seen.insert(naming.name.clone()) {
                            errors.push(format!(
                                "{at}.name: {:?} duplicates another column name in this table",
                                naming.name
                            ));
                        }
                    }
                    parsed.insert(nc.name.clone(), naming);
                }
                None => errors.push(format!("{at}: missing")),
            }
        }
    }

    let lookup_roster = if include_identity && !roster_cols.is_empty() {
        parse_lookup_roster(
            raw.get("lookup_roster"),
            table.initial_rows,
            &roster_cols,
            &format!("{}.lookup_roster", table.name),
            &mut errors,
        )
    } else {
        Vec::new()
    };

    if errors.is_empty() {
        Ok(TableNoiseBatch { display_name, columns: parsed, lookup_roster })
    } else {
        Err(errors)
    }
}

// ---- blind consistency check --------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Consistency {
    pub n_pairs: usize,
    pub answered: usize,
    pub correct: usize,
    #[serde(default)]
    pub disagreements: Vec<String>,
}

impl Consistency {
    #[must_use]
    pub fn accuracy(&self) -> f64 {
        if self.answered == 0 {
            return if self.n_pairs == 0 { 1.0 } else { 0.0 };
        }
        self.correct as f64 / self.answered as f64
    }

    #[must_use]
    pub fn coverage(&self) -> f64 {
        if self.n_pairs == 0 { 1.0 } else { self.answered as f64 / self.n_pairs as f64 }
    }

    #[must_use]
    pub fn to_json(&self) -> Json {
        json!({
            "n_pairs": self.n_pairs,
            "answered": self.answered,
            "correct": self.correct,
            "accuracy": self.accuracy(),
            "coverage": self.coverage(),
            "disagreements": self.disagreements,
        })
    }
}

fn phrase(node: &NodeRef, spec: &RandomWorldSpec, naming: &Naming) -> Result<Option<String>> {
    let (raw_scope, node_id) = (node.0.as_str(), node.1.as_str());
    let table_id = if naming.tables.contains_key(raw_scope) {
        raw_scope
    } else {
        spec.resolve_scope_table_name(raw_scope)
    };
    let tn = naming.table(table_id)?;
    if let Some(column) = tn.columns.get(node_id) {
        return Ok(Some(format!("{}.{}", tn.name, column.name)));
    }
    let name = &tn.name;
    let out = match node_id {
        PROPENSITY => format!("how often new rows reference a given {name}"),
        HAZARD => format!("the chance a {name} becomes {}", tn.status("inactive").unwrap_or("inactive")),
        DRIFT => format!("the long-run trend of {name}.{}", tn.column(LEVEL_COL)?.name),
        FAILURE => format!("the chance a {name} ends as {}", tn.status("failed").unwrap_or("failed")),
        _ => {
            if let Some(parent) = node_id.strip_prefix(LINK_PREFIX) {
                let parent = &naming.table(parent)?.name;
                format!("how often a given {parent} is picked when a new {name} is created")
            } else if spec.table(table_id)?.hidden.iter().any(|h| h == node_id) {
                return Ok(None);
            } else {
                return naming_error(format!("Unknown node {table_id}.{node_id}"));
            }
        }
    };
    Ok(Some(out))
}

/// `(cause phrase, effect phrase, sign)` for every effect between visible nodes.
pub fn check_pairs(spec: &RandomWorldSpec, naming: &Naming) -> Result<Vec<(String, String, i32)>> {
    let mut pairs = Vec::new();
    for e in effects(spec) {
        if let (Some(cause), Some(effect)) =
            (phrase(&e.cause, spec, naming)?, phrase(&e.effect, spec, naming)?)
        {
            pairs.push((cause, effect, e.sign()));
        }
    }
    Ok(pairs)
}

/// Compact causal-only public schema summary shown to the blind consistency checker.
pub fn public_schema_summary(spec: &RandomWorldSpec, naming: &Naming) -> Result<Json> {
    let names = named_map(spec, naming)?;
    let tables = spec
        .tables
        .iter()
        .map(|t| {
            let column_names = lookup(&names.columns, &t.name)?;
            let descriptions = lookup(&names.column_descriptions, &t.name)?;
            let mut columns = Map::new();
            for c in t.named_columns() {
                columns.insert(lookup(column_names, &c)?.clone(), json!(lookup(descriptions, &c)?));
            }
            if t.has_status {
                columns.insert(STATUS_COL.to_owned(), json!(lookup(descriptions, STATUS_COL)?));
            }
            let fks: Vec<Json> = t
                .links
                .iter()
                .map(|l| {
                    json!({
                        "column": names.fk_column_name(&t.name, l),
                        "references": names.table_name(&l.parent),
                    })
                })
                .collect();
            Ok(json!({
                "name": names.table_name(&t.name),
                "role": t.role.as_str(),
                "description": names.table_descriptions.get(&t.name).map_or("", String::as_str),
                "foreign_keys": fks,
                "columns": columns,
            }))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({"domain": naming.domain, "tables": tables}))
}

// ---- prompts ------------------------------------------------------------------------------------

pub const BLUEPRINT_SYSTEM: &str = "\
You design the table-level schema blueprint for a realistic production analytics data warehouse \
(Snowflake/BigQuery/Postgres style).

You receive a table dependency graph with table roles, foreign keys (including cardinality, \
nullable FKs, parallel FKs to the same parent, and self-referential hierarchy FKs), row rates, \
and inter-table causal flows.

Pick ONE coherent real-world business domain guided by the domain hint, and name every table \
following authentic modern data-warehouse conventions by role:
- lookup: small static reference/dimension tables (e.g. dim_regions, plan_tiers, currencies, warehouses)
- entity: core business dimensions/master records (e.g. dim_customers, dim_accounts, products, \
drivers; 1:1 child entities as extension tables like customer_profiles or account_billing_settings)
- bridge: many-to-many junction/mapping tables (e.g. bridge_account_users, product_warehouse_links, \
user_team_memberships)
- activity: core transactional fact tables (e.g. fct_orders, fct_invoices, fct_shipments, bookings, \
support_tickets)
- event_stream: high-volume append-only event/telemetry tables (e.g. click_events, \
app_session_events, tracking_events, api_request_logs)
- snapshot: periodic point-in-time rollup tables (e.g. account_daily_snapshot, inventory_snapshots)
- staging: raw/ingested staging tables (e.g. stg_crm_leads, stg_stripe_charges, raw_webhook_payloads)

Also give semantic foreign-key column names for every link in fk_columns:
- Parallel FKs to the same parent must reflect distinct business roles (e.g. origin_warehouse_id \
and destination_warehouse_id, or primary_region_id and billing_region_id).
- Self-referential FKs should read naturally (e.g. parent_account_id, manager_employee_id).
- Nullable FKs should reflect optional relationships (e.g. promo_campaign_id, referral_partner_id).

Schema evolution roles (when `evolution_role` is present on a table):
- `{\"kind\": \"successor_of\", \"replaces\": \"<legacy_id>\"}`: this table is the next-generation v2/replacement table migrating off `<legacy_id>`. Name it as an authentic v2 or modernized successor of `<legacy_id>` (e.g. `fct_orders_v2`, `fct_checkout_orders`, `stg_fhir_provider_sync` replacing `stg_ehr_provider_imports`).
- `{\"kind\": \"launch_candidate\"}`: this table is a new product line, channel, or telemetry module launched mid-year. Name it as a realistic newly launched capability in this domain (e.g. `fct_telehealth_visits`, `mobile_app_events`, `loyalty_daily_snapshot`).

Rules:
- All identifiers are lowercase snake_case, start with a letter, at most 40 characters, and are \
not SQL keywords.
- Table names must be globally unique and must NOT end in \"_id\".
- FK column names MUST end in \"_id\", be unique within their table, and must NOT equal \
\"<table_name>_id\" (the table's own primary key).
- Status labels rename the lifecycle states and must be distinct snake_case identifiers.
- Reply with JSON only, in exactly the requested shape.";

pub const CAUSAL_SYSTEM: &str = "\
You name the core causal columns of a synthetic analytics data warehouse so that the column names \
agree with how the data is generated.

You receive the fixed table blueprint (real warehouse table names, roles, descriptions, and FK \
columns), each table's causal columns, and the list of direct effects. Each effect reads \
\"cause -> effect (sign, strength)\": with everything else fixed, raising the cause raises (+) \
or lowers (-) the effect. Effects cross tables through foreign keys: \
\"entity_1.num_2 -> activity_1.amt_1\" means a new activity's amount depends on the referenced \
entity's num_2. Effects into @-nodes are behaviors, not columns (see \"behaviors\").

Choose realistic, warehouse-conventional column names matching each table's role so a domain \
expert seeing only the schema would guess the direction of as many effects as possible:
- Flags: is_*, has_*, can_*
- Amounts: *_usd, *_amount, *_fee, *_cost, *_price, *_revenue, *_balance
- Counts: *_count, num_*, *_qty, *_days
- Numerics: *_score, *_rate, *_pct, *_ratio, *_hours, *_index
- Categories: *_tier, *_channel, *_segment, *_type, *_priority (ordered from lowest to highest \
underlying quantity)

Give realistic ranges (central 90% of values) for every column with \"range\", ordered labels for \
categories, and an optional true_rate in [0.01, 0.99] for flags.

Rules:
- Column names are lowercase snake_case, start with a letter, at most 40 characters, are not SQL \
keywords, and must NOT end in \"_id\".
- Column names must be unique within their table, must NOT collide with any FK column, and are \
never \"created_at\" or \"status\".
- Reply with JSON only, in exactly the requested shape.";

pub const NOISE_SYSTEM: &str = "\
You name the display-name column (when present), static lookup roster (for lookup tables), and \
additional non-causal operational/catalog columns on a single table of a realistic production \
analytics data warehouse.

You receive the business domain, the target table's role, description, foreign keys, already-named \
columns, optional display_name / lookup_roster requirements, and a batch of independent columns to \
name (each with its data type, nullability, and cardinality or lag).

Choose realistic, distinct warehouse column names that genuinely belong on this table given its role:
- lookup / entity (dim_*): human-readable names, geographic/contact attributes (city, country, \
location, timezone, email, phone, company), profile attributes, reference codes, flags, limits, \
verification timestamps
- bridge: assignment weights, priority/rank, share ratios, effective/expiry timestamps, flags
- activity (fct_*): operational measures (tax, discount, shipping, latency, retries), channel/method \
categories, locations/venues, reference codes/SKUs, notes/summaries, fulfillment timestamps, flags
- event_stream (*_events): telemetry/session attributes (duration_ms, payload_bytes, device_os, \
app_version, ip_address, request_uuid, utm_channel, is_bot_traffic, ingested_at)
- snapshot (*_snapshot): period rollups (mtd_*, trailing_30d_*, open_*_count, health_band, \
captured_at)
- staging (stg_* / raw_*): source ingestion fields (raw_*_amt, src_*_code, ingest_batch_num, \
payload_bytes, ext_ref_code, synced_at, is_deduped)

Naming & metadata conventions by type:
- numeric / amount / count: realistic central-90% \"range\": [low, high] (low > 0 for amount; \
low >= 0 for count)
- category: exact requested number of distinct short \"labels\"
- high_cardinality_string (and entity display_name): specify a \"generator\" object using one of \
four kinds (prefer semantic, grammar, or pool for human-facing names/locations/emails/text, and \
use pattern only for genuine alphanumeric codes/SKUs/reference IDs; for entity display_name of \
physical sites, hotels, stores, branches, routes, products, or venues, prefer a domain-specific \
grammar template using {city} and custom slots rather than generic company_name):
  1) {\"kind\": \"semantic\", \"semantic\": \"<kind>\"} where <kind> is one of: \
person_name, first_name, last_name, username, email, phone, company_name, job_title, city, \
state_region, country, country_code, continent, timezone, postal_code, street_address, location, \
url, domain_name, ip_address, uuid, semver, currency_code. \
Multiple semantic columns on the same table (e.g. city + country + timezone + currency_code, or \
first_name + last_name + email + company_name) stay automatically coherent per row, and geographic \
columns align with the table's relational clusters.
  2) {\"kind\": \"grammar\", \"template\": \"{city} {venue_type}\", \"slots\": {\"venue_type\": [\"Circuit\", \"Grand Prix\", \"Street Course\"]}} \
combining custom slot lists (>=2 options each) with optional built-in row-coherent tokens \
({city}, {state_region}, {country}, {country_code}, {continent}, {first}, {last}, {company}, {A}, {a}, {D}, {X}, {N}).
  3) {\"kind\": \"pool\", \"values\": [\"...\", \"...\"]} with distinct realistic domain values: at least \
distinct_values of them for a high_cardinality_string column (so pools only fit columns with \
distinct_values <= 100), or 8-40 for a display_name.
  4) {\"kind\": \"pattern\", \"template\": \"INV-{A}{A}-{N}\"} using {A} uppercase letter, {a} \
lowercase letter, {D} digit, {X} hex char, {N} 4-digit index.
- lookup_roster (when requested on a lookup table): provide an array of EXACTLY n_rows realistic, \
internally consistent objects covering the listed roster columns, ordered from LEAST frequently \
referenced (niche/tail) to MOST frequently referenced (flagship/popular), with distinct \
display_name values.
- flag: is_*/has_* name and optional \"true_rate\" in [0.01, 0.99]
- timestamp: *_at name (never \"created_at\") matching the average lag before row creation

Rules:
- Column names are lowercase snake_case, start with a letter, at most 40 characters, are not SQL \
keywords, and must NOT end in \"_id\".
- Column names must be unique within the table, must NOT duplicate or collide with any listed \
existing column, and are never \"created_at\" or \"status\".
- Reply with JSON only, in exactly the requested shape.";

pub const CHECK_SYSTEM: &str = "\
You see the schema of a database with meaningful names, and a numbered list of (cause, effect) \
pairs. For each pair, judge whether, with everything else fixed, increasing the cause would \
typically increase (+) or decrease (-) the effect in this domain. Answer \"?\" only if you truly \
cannot tell. Reply with JSON only: {\"answers\": {\"1\": \"+\", \"2\": \"-\", ...}}.";

pub const REPLY_MARKER: &str = "Reply shape:\n";
pub const PAIRS_MARKER: &str = "Pairs:\n";

fn pretty(value: &Json) -> String {
    serde_json::to_string_pretty(value).unwrap_or_default()
}

pub(super) fn stage_prompt(
    hint: Option<&str>,
    section: &str,
    summary: &Json,
    template: &Json,
    feedback: &[String],
) -> String {
    let mut parts = Vec::with_capacity(4);
    if let Some(h) = hint {
        parts.push(format!("Domain hint: {h}"));
    }
    parts.push(format!("{section}:\n{}", pretty(summary)));
    if !feedback.is_empty() {
        parts.push(format!("Your previous reply had problems; fix them:\n- {}", feedback.join("\n- ")));
    }
    parts.push(format!("{REPLY_MARKER}{}", pretty(template)));
    parts.join("\n\n")
}

#[must_use]
pub fn check_prompt(schema: &Json, pairs: &[(String, String, i32)]) -> String {
    let listed: Map<String, Json> = pairs
        .iter()
        .enumerate()
        .map(|(i, (cause, effect, _))| ((i + 1).to_string(), json!({"cause": cause, "effect": effect})))
        .collect();
    format!("Schema:\n{}\n\n{PAIRS_MARKER}{}", pretty(schema), pretty(&Json::Object(listed)))
}

pub fn blind_check(chat: &dyn ChatModel, spec: &RandomWorldSpec, naming: &Naming) -> Result<Consistency> {
    let pairs = check_pairs(spec, naming)?;
    if pairs.is_empty() {
        return Ok(Consistency::default());
    }
    let reply = chat.complete_json_with_effort(
        CHECK_SYSTEM,
        &check_prompt(&public_schema_summary(spec, naming)?, &pairs),
        Some(ReasoningEffort::None),
    )?;
    let answers = reply.get("answers").filter(|a| a.is_object());
    let (mut answered, mut correct) = (0, 0);
    let mut disagreements = Vec::new();
    for (i, (cause, effect, sign)) in pairs.iter().enumerate() {
        let guess = answers.and_then(|a| a.get((i + 1).to_string())).and_then(Json::as_str).map(str::trim);
        let up = match guess {
            Some("+") => true,
            Some("-") => false,
            _ => continue,
        };
        answered += 1;
        if up == (*sign > 0) {
            correct += 1;
        } else {
            let truth = if *sign > 0 { "increases" } else { "decreases" };
            disagreements.push(format!("{cause} {truth} {effect}, but a reader guessed the opposite"));
        }
    }
    Ok(Consistency { n_pairs: pairs.len(), answered, correct, disagreements })
}
