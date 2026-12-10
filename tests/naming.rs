//! Hierarchical LLM naming with a scripted stand-in model (no network).

mod common;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use common::{RANDOM_SEED, start};
use serde_json::{Map, Value as Json, json};
use simhouse::generate::{GenerateOptions, generate};
use simhouse::naming::strings::RowContext;
use simhouse::naming::{
    BLUEPRINT_SYSTEM, CAUSAL_SYSTEM, CHECK_SYSTEM, ChatModel, DEFAULT_MODEL, LlmNamer, NOISE_SYSTEM,
    NameMode, Namer, OpenRouterChat, PAIRS_MARKER, REPLY_MARKER, ReasoningEffort, blueprint_template,
    causal_template, noise_template, parse_blueprint, parse_causal, parse_table_noise,
};
use simhouse::rng::{Rng, Stream};
use simhouse::store::event::Op;
use simhouse::store::result::SimulationResult;
use simhouse::store::schema::{Table, effective_name, scheduled_name};
use simhouse::warehouse::prior::WorldPrior;
use simhouse::warehouse::{DISPLAY_NAME_COL, NoiseColumnKind, Role, sample_random_spec};

const DAYS: f64 = 40.0;
const NAMED_RANGE: (f64, f64) = (2.0, 40.0);
const NOISE_RANGE: (f64, f64) = (100.0, 500.0);

type DeriveName = fn(&str) -> String;

/// The column an announcement companion belongs to, and how the companion's name derives from it.
fn companion_of<'a>(table: &'a Table, name: &str) -> Option<(&'a str, DeriveName)> {
    table.columns.iter().enumerate().find_map(|(i, column)| {
        let (scheduled, effective) = table.announcement_indices(i)?;
        let derive: DeriveName = if table.columns[scheduled].name == name {
            scheduled_name
        } else if table.columns[effective].name == name {
            effective_name
        } else {
            return None;
        };
        Some((column.name.as_str(), derive))
    })
}

/// Stand-in hierarchical chat model:
/// - Stage 1 (`BLUEPRINT_SYSTEM`): names tables with role-aware prefixes (`dim_`/`fct_`/`stg_`/...) and semantic FKs.
/// - Stage 2 (`CAUSAL_SYSTEM`): names causal columns.
/// - Blind check (`CHECK_SYSTEM`): answers `+` to every pair.
/// - Stage 3 (`NOISE_SYSTEM`): names noise columns per table with distinct ranges, category labels, and string generators.
#[derive(Default)]
struct ScriptedChat {
    blueprint_calls: AtomicUsize,
    causal_calls: AtomicUsize,
    check_calls: AtomicUsize,
    noise_calls: AtomicUsize,
    efforts: Mutex<BTreeMap<&'static str, Vec<Option<ReasoningEffort>>>>,
}

fn fill_generator(cid: &str, idx: usize) -> Json {
    if cid == DISPLAY_NAME_COL {
        return json!({
            "kind": "grammar",
            "template": "{city} {venue}",
            "slots": {"venue": ["Circuit", "Grand Prix", "Hub", "Depot"]},
        });
    }
    match idx % 4 {
        0 => json!({"kind": "semantic", "semantic": "location"}),
        1 => json!({"kind": "pattern", "template": "SKU-{A}{A}-{N}"}),
        2 => json!({"kind": "grammar", "template": "{country} {D}{D}", "slots": {}}),
        _ => json!({"kind": "semantic", "semantic": "email"}),
    }
}

fn fill_column_entry(cid: &str, col: &Json, prefix: &str, range: (f64, f64), idx: usize) -> Json {
    let mut filled = json!({"name": format!("{prefix}_{cid}"), "description": format!("column {cid}")});
    if col.get("range").is_some() {
        filled["range"] = json!([range.0, range.1]);
    } else if let Some(labels) = col.get("labels").and_then(Json::as_array) {
        filled["labels"] = json!((0..labels.len()).map(|i| format!("{cid}_v{i}")).collect::<Vec<_>>());
    } else if col.get("generator").is_some() {
        filled["generator"] = fill_generator(cid, idx);
    } else if col.get("true_rate").is_some() {
        filled["true_rate"] = json!(0.3);
    }
    filled
}

fn fill_lookup_roster(template_roster: &[Json]) -> Json {
    let rows: Vec<Json> = template_roster
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let filled: Map<String, Json> = row
                .as_object()
                .unwrap()
                .keys()
                .map(|col| {
                    let val = if col == DISPLAY_NAME_COL {
                        format!("Rank {:02} Venue", i + 1)
                    } else {
                        format!("VEN-{:02}-{col}", i + 1)
                    };
                    (col.clone(), json!(val))
                })
                .collect();
            Json::Object(filled)
        })
        .collect();
    Json::Array(rows)
}

impl ChatModel for ScriptedChat {
    fn identity(&self) -> String {
        "scripted|hierarchical-v3".to_owned()
    }

    fn complete_json_with_effort(
        &self,
        system: &str,
        user: &str,
        effort: Option<ReasoningEffort>,
    ) -> simhouse::Result<Json> {
        let stage = if system == BLUEPRINT_SYSTEM {
            "blueprint"
        } else if system == CAUSAL_SYSTEM {
            "causal"
        } else if system == CHECK_SYSTEM {
            "check"
        } else if system == NOISE_SYSTEM {
            "noise"
        } else {
            "other"
        };
        self.efforts.lock().unwrap().entry(stage).or_default().push(effort);
        self.complete_json(system, user)
    }

    fn complete_json(&self, system: &str, user: &str) -> simhouse::Result<Json> {
        if system == CHECK_SYSTEM {
            self.check_calls.fetch_add(1, Ordering::SeqCst);
            let pairs: Map<String, Json> = serde_json::from_str(user.split_once(PAIRS_MARKER).unwrap().1)?;
            let answers: Map<String, Json> = pairs.keys().map(|k| (k.clone(), json!("+"))).collect();
            return Ok(json!({ "answers": answers }));
        }
        let template: Json = serde_json::from_str(user.split_once(REPLY_MARKER).unwrap().1)?;
        if system == BLUEPRINT_SYSTEM {
            self.blueprint_calls.fetch_add(1, Ordering::SeqCst);
            return Ok(Self::fill_blueprint(&template));
        }
        if system == CAUSAL_SYSTEM {
            self.causal_calls.fetch_add(1, Ordering::SeqCst);
            return Ok(Self::fill_causal(&template));
        }
        if system == NOISE_SYSTEM {
            self.noise_calls.fetch_add(1, Ordering::SeqCst);
            return Ok(Self::fill_noise(&template));
        }
        panic!("unexpected system prompt");
    }
}

impl ScriptedChat {
    fn fill_blueprint(template: &Json) -> Json {
        let mut tables = Map::new();
        for (tid, entry) in template["tables"].as_object().unwrap() {
            let mut table = json!({
                "name": format!("wh_{tid}"),
                "description": format!("warehouse table {tid}"),
            });
            if let Some(fks) = entry.get("fk_columns").and_then(Json::as_object) {
                let renamed: Map<String, Json> = fks
                    .keys()
                    .map(|fk| {
                        let stem = fk.strip_suffix("_id").unwrap_or(fk);
                        (fk.clone(), json!(format!("ref_{stem}_id")))
                    })
                    .collect();
                table["fk_columns"] = Json::Object(renamed);
            }
            if let Some(statuses) = entry.get("status_labels").and_then(Json::as_object) {
                let labels: Map<String, Json> =
                    statuses.keys().map(|s| (s.clone(), json!(format!("is_{s}")))).collect();
                table["status_labels"] = Json::Object(labels);
            }
            if let Some(hidden) = entry.get("hidden_factors").and_then(Json::as_object) {
                let labels: Map<String, Json> =
                    hidden.keys().map(|h| (h.clone(), json!("a hidden factor"))).collect();
                table["hidden_factors"] = Json::Object(labels);
            }
            tables.insert(tid.clone(), table);
        }
        json!({"domain": "test warehouse", "description": "a hierarchical test", "tables": tables})
    }

    fn fill_causal(template: &Json) -> Json {
        let mut tables = Map::new();
        for (tid, entry) in template["tables"].as_object().unwrap() {
            let mut columns = Map::new();
            for (idx, (cid, col)) in entry["columns"].as_object().unwrap().iter().enumerate() {
                columns.insert(cid.clone(), fill_column_entry(cid, col, "c", NAMED_RANGE, idx));
            }
            tables.insert(tid.clone(), json!({"columns": columns}));
        }
        json!({ "tables": tables })
    }

    fn fill_noise(template: &Json) -> Json {
        let mut out = Map::new();
        if let Some(dn) = template.get(DISPLAY_NAME_COL) {
            out.insert(
                DISPLAY_NAME_COL.to_owned(),
                fill_column_entry(DISPLAY_NAME_COL, dn, "d", NOISE_RANGE, 0),
            );
        }
        let mut columns = Map::new();
        if let Some(cols) = template.get("columns").and_then(Json::as_object) {
            for (idx, (cid, col)) in cols.iter().enumerate() {
                columns.insert(cid.clone(), fill_column_entry(cid, col, "n", NOISE_RANGE, idx));
            }
        }
        out.insert("columns".to_owned(), Json::Object(columns));
        if let Some(roster) = template.get("lookup_roster").and_then(Json::as_array) {
            out.insert("lookup_roster".to_owned(), fill_lookup_roster(roster));
        }
        Json::Object(out)
    }
}

struct RaisingChat;

impl ChatModel for RaisingChat {
    fn identity(&self) -> String {
        "scripted|hierarchical-v3".to_owned()
    }

    fn complete_json(&self, _system: &str, _user: &str) -> simhouse::Result<Json> {
        panic!("the cache should have answered")
    }
}

struct Fixture {
    cache: PathBuf,
    blueprint_calls: usize,
    causal_calls: usize,
    check_calls: usize,
    noise_calls: usize,
    renderings: HashMap<NameMode, SimulationResult>,
}

fn options(namer: Option<&dyn Namer>, names: NameMode) -> GenerateOptions<'_> {
    GenerateOptions { namer, names, start: start(), days: DAYS, ..Default::default() }
}

fn fixture() -> &'static Fixture {
    static FIXTURE: OnceLock<Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let cache = option_env!("CARGO_TARGET_TMPDIR")
            .map_or_else(std::env::temp_dir, PathBuf::from)
            .join("simhouse-tests")
            .join("naming-cache-v2");
        let _ = std::fs::remove_dir_all(&cache);
        let mut namer = LlmNamer::new(ScriptedChat::default(), Some(cache.clone()));
        namer.min_accuracy = 0.0;
        let renderings = [NameMode::Neutral, NameMode::Named]
            .into_iter()
            .map(|mode| (mode, generate(RANDOM_SEED, &options(Some(&namer), mode)).unwrap()))
            .collect();
        Fixture {
            cache,
            blueprint_calls: namer.chat.blueprint_calls.load(Ordering::SeqCst),
            causal_calls: namer.chat.causal_calls.load(Ordering::SeqCst),
            check_calls: namer.chat.check_calls.load(Ordering::SeqCst),
            noise_calls: namer.chat.noise_calls.load(Ordering::SeqCst),
            renderings,
        }
    })
}

fn names(result: &SimulationResult) -> &Json {
    &result.config["names"]
}

#[test]
fn hierarchical_stages_and_cache_answers_repeat_requests() {
    let f = fixture();
    assert_eq!(f.blueprint_calls, 1, "Stage 1 should run once");
    assert_eq!(f.causal_calls, 1, "Stage 2 should run once");
    assert_eq!(f.check_calls, 1, "Blind check should run once");
    assert!(f.noise_calls >= 1, "Stage 3 should expand noise columns per table");

    let mut namer = LlmNamer::new(RaisingChat, Some(f.cache.clone()));
    namer.min_accuracy = 0.0;
    let again = generate(RANDOM_SEED, &options(Some(&namer), NameMode::Named)).unwrap();
    assert_eq!(again.events, f.renderings[&NameMode::Named].events);
}

#[test]
fn renderings_share_events_and_differ_only_in_names() {
    let f = fixture();
    let neutral = &f.renderings[&NameMode::Neutral];
    let rendered = &f.renderings[&NameMode::Named];
    let names = names(rendered);
    assert_eq!(names["mode"], NameMode::Named.as_str());
    assert_eq!(rendered.events.len(), neutral.events.len());
    for (internal, public) in neutral.schema.tables.iter().zip(&rendered.schema.tables) {
        assert_eq!(public.name, names["tables"][&internal.name]);
        let fk_map = names.get("fk_columns").and_then(|m| m.get(&internal.name));
        let public_name = |name: &str| {
            if name == internal.pkey {
                format!("{}_id", public.name)
            } else if let Some(fk) = internal.foreign_keys.iter().find(|fk| fk.column == name) {
                if let Some(custom) = fk_map.and_then(|m| m.get(name)).and_then(Json::as_str) {
                    custom.to_owned()
                } else {
                    let parent_pub = names["tables"][&fk.references].as_str().unwrap();
                    format!("{parent_pub}_id")
                }
            } else {
                names["columns"][&internal.name].get(name).and_then(Json::as_str).unwrap_or(name).to_owned()
            }
        };
        for (ic, pc) in internal.columns.iter().zip(&public.columns) {
            let expected = match companion_of(internal, &ic.name) {
                Some((base, derive)) => derive(&public_name(base)),
                None => public_name(&ic.name),
            };
            assert_eq!(pc.name, expected);
        }
    }
    for (ours, theirs) in neutral.events.iter().zip(&rendered.events) {
        assert_eq!(
            (theirs.op, theirs.table, theirs.row_id, theirs.occurred_at, theirs.recorded_at),
            (ours.op, ours.table, ours.row_id, ours.occurred_at, ours.recorded_at)
        );
        let table = &neutral.schema.tables[ours.table];
        let has_roster = names.get("lookup_rosters").and_then(|m| m.get(&table.name)).is_some();
        for ((column, a), b) in table.columns.iter().zip(&ours.row).zip(&theirs.row) {
            let base = companion_of(table, &column.name).map_or(column.name.as_str(), |(base, _)| base);
            let relabel = names["values"][&table.name].get(base);
            let has_gen = names
                .get("string_generators")
                .and_then(|m| m.get(&table.name))
                .and_then(|m| m.get(base))
                .is_some();
            let is_roster_col = has_roster
                && names["lookup_rosters"][&table.name][0].as_object().is_some_and(|r| r.contains_key(base));
            match (relabel, is_roster_col, has_gen, a.as_str()) {
                (Some(map), _, _, Some(old)) => {
                    assert_eq!(*b, map[old].as_str().unwrap().into(), "{}.{}", table.name, column.name);
                }
                (None, true, _, Some(_)) => {
                    let rendered_str = b.as_str().expect("roster cell is string");
                    assert!(!rendered_str.is_empty());
                    assert!(!rendered_str.starts_with("code_"));
                }
                (None, false, true, Some(old)) => {
                    let rendered_str = b.as_str().expect("generated cell is string");
                    assert!(!rendered_str.is_empty());
                    assert_ne!(
                        rendered_str, old,
                        "{}.{} should be semantically rendered",
                        table.name, column.name
                    );
                }
                _ => assert_eq!(*b, *a, "{}.{}", table.name, column.name),
            }
        }
    }
}

#[test]
fn named_schema_uses_llm_names_semantic_fks_and_noise_columns() {
    let result = &fixture().renderings[&NameMode::Named];
    assert_eq!(result.domain(), "test warehouse");
    let mut saw_noise = false;
    let mut saw_display_name = false;
    let mut saw_semantic_value = false;
    for table in &result.schema.tables {
        assert!(table.name.starts_with("wh_"));
        assert_eq!(table.pkey, format!("{}_id", table.name));
        for fk in &table.foreign_keys {
            assert!(
                fk.column.starts_with("ref_") && fk.column.ends_with("_id"),
                "expected semantic FK rename on {}.{} -> {}",
                table.name,
                fk.column,
                fk.references
            );
        }
        for col in &table.columns {
            if col.name.starts_with("n_") {
                saw_noise = true;
            }
            if col.name == format!("d_{DISPLAY_NAME_COL}") {
                saw_display_name = true;
            }
            assert!(
                !col.name.starts_with("attr_"),
                "noise column should have been renamed, found {}.{}",
                table.name,
                col.name
            );
        }
    }
    assert!(saw_noise, "expected renamed noise columns in default warehouse world");
    assert!(saw_display_name, "expected renamed display_name columns on entity/lookup tables");

    let mut statuses = Vec::new();
    for e in &result.events {
        let table = &result.schema.tables[e.table];
        if let Ok(col) = table.index("status") {
            statuses.extend(e.row[col].as_str().map(str::to_owned));
        }
        for cell in &e.row {
            if let Some(s) = cell.as_str() {
                assert!(!s.starts_with("code_"), "unrenamed code placeholder {s} in {}", table.name);
                if s.starts_with("SKU-") || s.contains(", ") || s.contains('@') || s.starts_with("Rank ") {
                    saw_semantic_value = true;
                }
            }
        }
    }
    assert!(!statuses.is_empty());
    assert!(statuses.iter().all(|s| s.starts_with("is_")));
    assert!(saw_semantic_value, "expected rendered semantic/roster/pattern string values");
}

fn weights(result: &SimulationResult) -> BTreeMap<(String, String, String, String), f64> {
    let mut out = BTreeMap::new();
    for t in result.config["spec"]["tables"].as_array().unwrap() {
        for n in t["scm"]["nodes"].as_array().unwrap() {
            for e in n["inputs"].as_array().unwrap() {
                let key = |v: &Json| v.as_str().unwrap().to_owned();
                out.insert(
                    (key(&t["name"]), key(&n["name"]), key(&e["scope"]), key(&e["node"])),
                    e["weight"].as_f64().unwrap(),
                );
            }
        }
    }
    out
}

#[test]
fn naming_never_changes_mechanism_weights() {
    let plain =
        generate(RANDOM_SEED, &GenerateOptions { days: 1.0, ..options(None, NameMode::Neutral) }).unwrap();
    let named = weights(&fixture().renderings[&NameMode::Named]);
    assert!(!named.is_empty());
    assert_eq!(named, weights(&plain));
}

#[test]
fn values_follow_the_requested_ranges_for_causal_and_noise_columns() {
    let result = &fixture().renderings[&NameMode::Named];
    let naming = &result.config["naming"]["naming"]["tables"];
    let (mut causal_in, mut causal_total) = (0_usize, 0_usize);
    let (mut noise_in, mut noise_total) = (0_usize, 0_usize);
    for e in result.events.iter().filter(|e| e.op == Op::Insert) {
        let table = &result.schema.tables[e.table];
        let tid = table.name.strip_prefix("wh_").unwrap();
        for column in naming[tid]["columns"].as_object().unwrap().values() {
            if column.get("range").is_none() {
                continue;
            }
            let col = table.index(column["name"].as_str().unwrap()).unwrap();
            let Some(value) = e.row[col].as_f64() else {
                continue;
            };
            causal_in += usize::from((NAMED_RANGE.0..=NAMED_RANGE.1).contains(&value));
            causal_total += 1;
        }
        if let Some(noise_cols) = naming[tid].get("noise_columns").and_then(Json::as_object) {
            for column in noise_cols.values() {
                if column.get("range").is_none() {
                    continue;
                }
                let col = table.index(column["name"].as_str().unwrap()).unwrap();
                let Some(value) = e.row[col].as_f64() else {
                    continue;
                };
                noise_in += usize::from((NOISE_RANGE.0..=NOISE_RANGE.1).contains(&value));
                noise_total += 1;
            }
        }
    }
    assert!(causal_total > 500, "{causal_total}");
    assert!(causal_in as f64 / causal_total as f64 > 0.75, "{causal_in}/{causal_total}");
    if noise_total > 0 {
        assert!(noise_in as f64 / noise_total as f64 > 0.75, "{noise_in}/{noise_total}");
    }
}

#[test]
fn parse_rejects_bad_names_fks_and_noise_collisions() {
    let spec = sample_random_spec(
        &mut Rng::new(RANDOM_SEED, Stream::Structure),
        &mut Rng::new(RANDOM_SEED, Stream::Params),
        &WorldPrior::default(),
        None,
    )
    .unwrap();
    let good_bp = ScriptedChat::fill_blueprint(&blueprint_template(&spec));
    let bp = parse_blueprint(&good_bp, &spec).unwrap();
    let good_causal = ScriptedChat::fill_causal(&causal_template(&spec));
    assert!(parse_causal(&good_causal, &spec, &bp).is_ok());

    let first = &spec.tables[0];
    let column_ids = first.named_columns();

    // Stage 1 blueprint rejects SQL keyword, non-snake_case, and FK not ending in _id.
    let child = spec.tables.iter().find(|t| !t.links.is_empty()).unwrap();
    let fk_key = child.links[0].column_name();
    let mut bad_bp = good_bp.clone();
    bad_bp["tables"][&first.name]["name"] = json!("select");
    bad_bp["tables"][&spec.tables[1].name]["name"] = json!("Bad Name");
    bad_bp["tables"][&child.name]["fk_columns"][&fk_key] = json!("not_a_fk");
    let bp_errors = parse_blueprint(&bad_bp, &spec).unwrap_err().join("\n");
    for needle in ["SQL keyword", "snake_case", "must end in '_id'"] {
        assert!(bp_errors.contains(needle), "{needle} missing from {bp_errors}");
    }

    // Stage 2 rejects _id suffix on causal column and duplicate column names.
    let mut bad_causal = good_causal.clone();
    bad_causal["tables"][&first.name]["columns"][&column_ids[0]]["name"] = json!("customer_id");
    let causal_errors = parse_causal(&bad_causal, &spec, &bp).unwrap_err().join("\n");
    assert!(causal_errors.contains("must not end in '_id'"), "{causal_errors}");

    if column_ids.len() >= 2 {
        let mut dup_causal = good_causal.clone();
        for cid in &column_ids[..2] {
            dup_causal["tables"][&first.name]["columns"][cid]["name"] = json!("same");
        }
        assert!(parse_causal(&dup_causal, &spec, &bp).unwrap_err().join("\n").contains("unique"));
    }

    // Stage 3 rejects noise column colliding with existing column, invalid generator, or bad lookup roster.
    let wide = spec.tables.iter().find(|t| !t.noise_columns.is_empty()).unwrap();
    let taken: BTreeSet<String> = BTreeSet::from(["already_taken".to_owned()]);
    let mut bad_noise = ScriptedChat::fill_noise(&noise_template(wide, &wide.noise_columns, true));
    bad_noise["columns"][&wide.noise_columns[0].name]["name"] = json!("already_taken");
    if wide.role != Role::Lookup
        && let Some(code_col) = wide.noise_columns.iter().find(|nc| nc.kind == NoiseColumnKind::Code)
    {
        bad_noise["columns"][&code_col.name]["generator"] =
            json!({"kind": "semantic", "semantic": "not_a_real_semantic_kind"});
    }
    let noise_err =
        parse_table_noise(&bad_noise, wide, &wide.noise_columns, &taken, true).unwrap_err().join("\n");
    assert!(noise_err.contains("collides"), "{noise_err}");

    // A code column's pool must cover every distinct code, or distinct codes would share a label.
    let (coded, code_col) = spec
        .tables
        .iter()
        .filter(|t| t.role != Role::Lookup)
        .find_map(|t| t.noise_columns.iter().find(|nc| nc.kind == NoiseColumnKind::Code).map(|nc| (t, nc)))
        .expect("a non-lookup table with a code column");
    let mut short_pool = ScriptedChat::fill_noise(&noise_template(coded, &coded.noise_columns, true));
    short_pool["columns"][&code_col.name]["generator"] = json!({"kind": "pool", "values": ["Alpha", "Beta"]});
    let pool_err = parse_table_noise(&short_pool, coded, &coded.noise_columns, &BTreeSet::new(), true)
        .unwrap_err()
        .join("\n");
    assert!(pool_err.contains("a pool needs at least"), "{pool_err}");

    if let Some(lookup_tbl) = spec.tables.iter().find(|t| t.role == Role::Lookup && t.has_display_name) {
        let good_lookup =
            ScriptedChat::fill_noise(&noise_template(lookup_tbl, &lookup_tbl.noise_columns, true));
        let mut bad_roster = good_lookup.clone();
        bad_roster["lookup_roster"] = json!([{"display_name": "Only One"}]);
        let roster_err =
            parse_table_noise(&bad_roster, lookup_tbl, &lookup_tbl.noise_columns, &BTreeSet::new(), true)
                .unwrap_err()
                .join("\n");
        assert!(roster_err.contains("expected exactly"), "{roster_err}");

        // Duplicate display_name values inside a full-length lookup roster are also rejected.
        let dup_row = good_lookup["lookup_roster"][0].clone();
        bad_roster["lookup_roster"] = Json::Array(vec![dup_row; lookup_tbl.initial_rows]);
        let dup_err =
            parse_table_noise(&bad_roster, lookup_tbl, &lookup_tbl.noise_columns, &BTreeSet::new(), true)
                .unwrap_err()
                .join("\n");
        assert!(dup_err.contains("duplicate lookup display name"), "{dup_err}");
    }
}

#[test]
fn lookup_roster_ranks_by_propensity_and_named_world_is_prefix_invariant() {
    // Pick a seed guaranteed to have a Lookup table with `has_display_name`.
    let seed = (0..20_u64)
        .find(|&s| {
            let spec = sample_random_spec(
                &mut Rng::new(s, Stream::Structure),
                &mut Rng::new(s, Stream::Params),
                &WorldPrior::default(),
                None,
            )
            .unwrap();
            spec.tables.iter().any(|t| t.role == Role::Lookup && t.has_display_name)
        })
        .expect("a warehouse seed with a lookup table");

    let mut namer = LlmNamer::new(ScriptedChat::default(), None);
    namer.min_accuracy = 0.0;
    let short_named = generate(
        seed,
        &GenerateOptions {
            namer: Some(&namer),
            names: NameMode::Named,
            start: start(),
            days: 15.0,
            ..Default::default()
        },
    )
    .unwrap();
    let long_named = generate(
        seed,
        &GenerateOptions {
            namer: Some(&namer),
            names: NameMode::Named,
            start: start(),
            days: 35.0,
            ..Default::default()
        },
    )
    .unwrap();

    // Prefix invariance: every event up to day 15 is byte-for-byte identical in short vs. long run.
    let cutoff = start().plus_days(15.0);
    let prefix: Vec<_> = long_named.events.iter().filter(|e| e.occurred_at <= cutoff).collect();
    assert_eq!(short_named.events.iter().collect::<Vec<_>>(), prefix);

    // Lookup roster rank aligns strictly with `@propensity` in Named mode.
    let spec_tables = long_named.config["spec"]["tables"].as_array().unwrap();
    let (lkp_idx, lkp_spec) = spec_tables
        .iter()
        .enumerate()
        .find(|(_, t)| t["role"] == "lookup" && t["has_display_name"] == true)
        .expect("lookup table");
    let lkp_internal = lkp_spec["name"].as_str().unwrap();
    let lkp_schema = &long_named.schema.tables[lkp_idx];
    let dn_col = lkp_schema.index(&format!("d_{DISPLAY_NAME_COL}")).unwrap();

    let latent = long_named.latents.0.get(lkp_internal).expect("lookup latents");
    let prop_col = latent.index("propensity").expect("propensity latent");
    let prop_by_row: HashMap<i64, f64> =
        latent.rows.iter().map(|r| (r[0].as_i64().unwrap(), r[prop_col].as_f64().unwrap())).collect();

    let mut ranked_rows: Vec<(usize, f64)> = long_named
        .events
        .iter()
        .filter(|e| e.op == Op::Insert && e.table == lkp_idx)
        .map(|e| {
            let label = e.row[dn_col].as_str().unwrap();
            let rank: usize =
                label.strip_prefix("Rank ").unwrap().split_once(' ').unwrap().0.parse().unwrap();
            (rank, prop_by_row[&e.row_id])
        })
        .collect();
    ranked_rows.sort_by_key(|(rank, _)| *rank);
    assert!(ranked_rows.len() >= 6);
    assert!(
        ranked_rows.windows(2).all(|w| w[0].1 <= w[1].1),
        "lookup roster ranks should be monotone in @propensity: {ranked_rows:?}"
    );

    // Verify Entity display_name grammar embeds a block-aligned city matching RowContext.
    let (ent_idx, ent_spec) = spec_tables
        .iter()
        .enumerate()
        .find(|(_, t)| t["role"] == "entity" && t["top_weights"].as_array().unwrap().len() > 1)
        .expect("multi-block entity table");
    let ent_internal = ent_spec["name"].as_str().unwrap();
    let ent_n_top = ent_spec["top_weights"].as_array().unwrap().len();
    let ent_schema = &long_named.schema.tables[ent_idx];
    let ent_dn_col = ent_schema.index(&format!("d_{DISPLAY_NAME_COL}")).unwrap();
    let ent_latent = long_named.latents.0.get(ent_internal).expect("entity latents");
    let tb_col = ent_latent.index("top_block").expect("top_block");
    let tb_by_row: HashMap<i64, usize> = ent_latent
        .rows
        .iter()
        .map(|r| (r[0].as_i64().unwrap(), r[tb_col].as_i64().unwrap() as usize))
        .collect();
    let ent_key_col = ent_schema.index("entity_key").ok();
    let mut seen_dn_by_key: HashMap<i64, String> = HashMap::new();
    for e in long_named.events.iter().filter(|e| e.op == Op::Insert && e.table == ent_idx) {
        let rendered = e.row[ent_dn_col].as_str().unwrap();
        let entity_id = ent_key_col.and_then(|c| e.row[c].as_i64()).unwrap_or(e.row_id);
        let ctx = RowContext::for_row(seed, ent_internal, entity_id, Some(tb_by_row[&e.row_id]), ent_n_top);
        assert!(
            rendered.starts_with(ctx.geo().city),
            "expected block-aligned city prefix {:?} in {rendered:?}",
            ctx.geo().city
        );
        if let Some(prev) = seen_dn_by_key.insert(entity_id, rendered.to_owned()) {
            assert_eq!(
                prev, rendered,
                "SCD-2 display_name drifted across versions of entity_key {entity_id}"
            );
        }
    }
}

#[test]
fn openrouter_chat_defaults_to_gpt6_luna_and_needs_a_key() {
    assert_eq!(DEFAULT_MODEL, "openai/gpt-6-luna");
    assert!(OpenRouterChat::with_key(None, None).is_err());
    assert!(OpenRouterChat::with_key(None, Some(String::new())).is_err());
    let chat = OpenRouterChat::with_key(None, Some("k".into())).unwrap();
    assert_eq!(chat.identity(), "openrouter|openai/gpt-6-luna");
    let namer = LlmNamer::new(chat, None);
    assert!(namer.max_concurrency >= 16);
}

#[test]
fn stages_use_calibrated_reasoning_effort() {
    let mut namer = LlmNamer::new(ScriptedChat::default(), None);
    namer.min_accuracy = 0.0;
    let opts = GenerateOptions {
        namer: Some(&namer),
        names: NameMode::Named,
        start: start(),
        days: 15.0,
        ..Default::default()
    };
    let _ = generate(RANDOM_SEED, &opts).unwrap();
    let efforts = namer.chat.efforts.lock().unwrap();
    assert_eq!(efforts["blueprint"], vec![Some(ReasoningEffort::Low)]);
    assert_eq!(efforts["causal"], vec![Some(ReasoningEffort::Low)]);
    assert_eq!(efforts["check"], vec![Some(ReasoningEffort::None)]);
    assert!(efforts["noise"].iter().all(|e| *e == Some(ReasoningEffort::None)));
}
