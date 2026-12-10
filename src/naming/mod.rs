//! Hierarchical LLM naming for random warehouse worlds, aligned with their causal mechanisms
//! and real-world data warehouse conventions by table role.
//!
//! Pipeline (structure first, then hierarchical names):
//!
//! 1. **Stage 1 — Schema Blueprint (`stages`):**
//!    One compact world-level call chooses a coherent domain, warehouse-conventional table names
//!    per [`Role`], semantic foreign-key column names, lifecycle status labels, and hidden factor
//!    descriptions — without noise-column clutter.
//! 2. **Stage 2 — Causal Core + Blind Consistency Check (`stages`):**
//!    Given the fixed Stage 1 blueprint, one focused call names the causal columns (`features` +
//!    `level`) and sets realistic ranges/labels/flag rates. A blind check asks the model to guess
//!    each effect's direction; disagreements trigger retries.
//! 3. **Stage 3 — Noise Column Expansion (`stages`):**
//!    Bounded parallel per-table calls name `display_name`, static `lookup_roster`s, and
//!    independent catalog-width noise columns with full awareness of already-named columns.
//! 4. **Application & Rendering (`render`):**
//!    Applies readout ranges/rates before calibration, so the exact same simulated world can be
//!    rendered as `neutral` or `named`.

pub mod dictionary;
mod render;
mod stages;
pub mod strings;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};

use crate::causal::readout::round_to;
use crate::error::{Error, Result};
pub use crate::llm::{
    API_KEY_ENV, CACHE_DIR_ENV, ChatModel, DEFAULT_MODEL, OPENROUTER_URL, OpenRouterChat, ReasoningEffort,
};
use crate::llm::{DiskCache, default_cache_dir as llm_default_cache_dir, retry_validated};
use crate::naming::strings::StringGenerator;
use crate::rng::Rng;
use crate::warehouse::effects::{Effect, LINK_PREFIX, effects};
use crate::warehouse::{
    DISPLAY_NAME_COL, DRIFT, FAILURE, HAZARD, NoiseColumnKind, NoiseColumnSpec, PROPENSITY, RandomWorldSpec,
    Role, TableSpec,
};

pub use dictionary::{NameMap, WorldDictionary};
pub use render::{apply_naming, named_map, neutral_map, rename_result};
pub use stages::{
    BLUEPRINT_SYSTEM, CAUSAL_SYSTEM, CHECK_SYSTEM, Consistency, NOISE_SYSTEM, PAIRS_MARKER, REPLY_MARKER,
    TableNoiseBatch, blind_check, blueprint_summary, blueprint_template, causal_summary, causal_template,
    check_pairs, check_prompt, noise_summary, noise_template, parse_blueprint, parse_causal,
    parse_table_noise, public_schema_summary,
};

pub const PROMPT_VERSION: u32 = 6;

const DEFAULT_MAX_CONCURRENCY: usize = 24;
pub(super) const MAX_NOISE_BATCH: usize = 48;

#[rustfmt::skip]
pub const DOMAIN_HINTS: &[&str] = &[
    "online retail", "subscription software", "outpatient clinics", "peer-to-peer marketplace",
    "freight logistics", "ride hailing", "food delivery", "hotel bookings", "airline operations",
    "consumer banking", "credit cards", "insurance claims", "real estate rentals",
    "mortgage lending", "university courses", "K-12 schools", "public library",
    "municipal permits", "utility billing",
    "telecom plans", "mobile games", "music streaming", "video streaming", "news publishing",
    "online advertising", "recruiting and hiring", "freelance gigs", "event ticketing",
    "gym memberships", "veterinary clinics", "pharmacy prescriptions", "clinical trials",
    "hospital wards",
    "manufacturing quality control", "warehouse inventory", "car dealership", "auto repair shops",
    "electric vehicle charging", "solar installations", "agriculture and farms", "fisheries",
    "restaurant reservations", "coffee shop chain", "craft brewery", "wine club", "bike sharing",
    "parking garages", "toll roads", "public transit", "waste collection", "water utility",
    "charity donations", "crowdfunding", "open-source projects", "IT support tickets",
    "cloud infrastructure", "cybersecurity alerts", "customer support center",
    "legal case management", "property management", "museum visits", "sports league",
    "fantasy sports", "dating app",
    "language learning app", "fitness tracking", "home services marketplace", "pet adoption",
    "blood donation", "elections and polling", "scientific grants", "court filings",
];

pub(super) fn naming_error<T>(message: impl Into<String>) -> Result<T> {
    Err(Error::Naming(message.into()))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum NameMode {
    #[default]
    Neutral,
    Named,
}

impl NameMode {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            NameMode::Neutral => "neutral",
            NameMode::Named => "named",
        }
    }
}

impl std::fmt::Display for NameMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

pub(super) fn noise_category_count(nc: &NoiseColumnSpec) -> usize {
    nc.cardinality.max(nc.readout.frequencies.len()).max(2)
}

/// Internal column ids covered by a static `lookup_roster` on `table` for a given noise batch.
///
/// Only `Role::Lookup` tables with `has_display_name` use rosters; the roster covers
/// `display_name` plus every `NoiseColumnKind::Code` column in the first batch so every string
/// identity attribute on a lookup row is mutually coherent.
#[must_use]
pub fn lookup_roster_columns(table: &TableSpec, batch: &[NoiseColumnSpec]) -> Vec<String> {
    if table.role != Role::Lookup || !table.has_display_name {
        return Vec::new();
    }
    let mut cols = vec![DISPLAY_NAME_COL.to_owned()];
    for nc in batch {
        if nc.kind == NoiseColumnKind::Code {
            cols.push(nc.name.clone());
        }
    }
    cols
}

pub(super) fn behaviors_json() -> Json {
    json!({
        PROPENSITY: "how often new rows reference this row",
        HAZARD: "the chance this row becomes inactive",
        DRIFT: "the long-run trend of this row's level",
        FAILURE: "the chance this activity ends as failed",
        format!("{LINK_PREFIX}<table>"): "how often a row of <table> is picked for this foreign key",
    })
}

/// Complete structural summary of a world (used for cache keying and inspection).
#[must_use]
pub fn describe(spec: &RandomWorldSpec) -> Json {
    let tables: Vec<Json> = spec
        .tables
        .iter()
        .map(|t| {
            let mut table_json = json!({
                "id": t.name,
                "role": t.role.as_str(),
                "links": stages::describe_links(t),
                "lifecycle": stages::lifecycle_summary(t),
                "columns": stages::describe_causal_columns(t),
                "hidden_factors": t.hidden,
                "new_rows_per_day": round_to(t.rows_per_day, 2),
                "has_display_name": t.has_display_name,
                "scd_type": t.scd_type.as_str(),
            });
            if t.role == Role::Lookup {
                table_json["initial_rows"] = json!(t.initial_rows);
            }
            if !t.noise_columns.is_empty() {
                table_json["noise_columns"] =
                    json!(t.noise_columns.iter().map(stages::describe_noise_column).collect::<Vec<_>>());
            }
            if let Some(hint) = &t.evolution_hint {
                table_json["evolution_role"] = json!(hint);
            }
            table_json
        })
        .collect();
    json!({
        "tables": tables,
        "effects": effects(spec).iter().map(Effect::describe).collect::<Vec<_>>(),
        "behaviors": behaviors_json(),
    })
}

// ---- naming data --------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColumnNaming {
    pub name: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<(f64, f64)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub labels: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub true_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generator: Option<StringGenerator>,
}

impl ColumnNaming {
    pub(super) fn public_description(&self, ordinal: bool) -> String {
        if let Some((low, high)) = self.range {
            return format!("{} (typically {} to {})", self.description, short(low), short(high));
        }
        if !self.labels.is_empty() {
            if ordinal {
                return format!("{} (one of {}; increasing order)", self.description, self.labels.join(", "));
            }
            return format!("{} (one of {})", self.description, self.labels.join(", "));
        }
        if let Some(hint) = self.generator.as_ref().and_then(StringGenerator::description_hint) {
            return format!("{} ({hint})", self.description);
        }
        self.description.clone()
    }
}

/// `%g`-style formatting for range bounds.
fn short(x: f64) -> String {
    let rounded = round_to(x, 6);
    if rounded.fract() == 0.0 && rounded.abs() < 1e15 {
        format!("{rounded:.0}")
    } else {
        format!("{rounded}")
    }
}

/// Stage 1 blueprint output for a single table (before column naming).
#[derive(Clone, Debug, PartialEq)]
pub struct TableBlueprint {
    pub name: String,
    pub description: String,
    /// Keyed by internal FK column name (e.g. `lookup_1_alt_id` -> `billing_region_id`).
    pub fk_columns: BTreeMap<String, String>,
    /// `(internal status, public label)` in lifecycle order.
    pub status_labels: Vec<(String, String)>,
    pub hidden_factors: BTreeMap<String, String>,
}

impl TableBlueprint {
    pub(super) fn to_table_naming(&self, columns: BTreeMap<String, ColumnNaming>) -> TableNaming {
        TableNaming {
            name: self.name.clone(),
            description: self.description.clone(),
            columns,
            display_name: None,
            lookup_roster: Vec::new(),
            noise_columns: BTreeMap::new(),
            fk_columns: self.fk_columns.clone(),
            status_labels: self.status_labels.clone(),
            hidden_factors: self.hidden_factors.clone(),
        }
    }
}

/// Stage 1 world-level blueprint: domain, warehouse table names, semantic FKs, statuses, latents.
#[derive(Clone, Debug, PartialEq)]
pub struct SchemaBlueprint {
    pub domain: String,
    pub description: String,
    /// Keyed by internal table id.
    pub tables: BTreeMap<String, TableBlueprint>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TableNaming {
    pub name: String,
    pub description: String,
    /// Causal columns keyed by internal column id (`features`, then `level`).
    pub columns: BTreeMap<String, ColumnNaming>,
    /// Human-readable display name column on `Lookup` and `Entity` tables.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<ColumnNaming>,
    /// Static row-level coherent string roster for `Lookup` tables (`initial_rows` entries),
    /// ordered from lowest to highest `@propensity`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lookup_roster: Vec<BTreeMap<String, String>>,
    /// Independent warehouse width columns keyed by internal noise column id.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub noise_columns: BTreeMap<String, ColumnNaming>,
    /// Semantic FK column renames keyed by internal FK column name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fk_columns: BTreeMap<String, String>,
    /// `(internal status, public label)` in lifecycle order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub status_labels: Vec<(String, String)>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub hidden_factors: BTreeMap<String, String>,
}

impl TableNaming {
    pub(super) fn column(&self, id: &str) -> Result<&ColumnNaming> {
        self.columns
            .get(id)
            .map_or_else(|| naming_error(format!("{}: no naming for column {id}", self.name)), Ok)
    }

    pub(super) fn status(&self, status: &str) -> Option<&str> {
        self.status_labels.iter().find(|(s, _)| s == status).map(|(_, label)| label.as_str())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Naming {
    pub domain: String,
    pub description: String,
    /// Keyed by internal table id.
    pub tables: BTreeMap<String, TableNaming>,
}

impl Naming {
    pub fn table(&self, id: &str) -> Result<&TableNaming> {
        self.tables.get(id).map_or_else(|| naming_error(format!("no naming for table {id}")), Ok)
    }
}

// ---- namer --------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NamingOutcome {
    pub naming: Naming,
    pub consistency: Consistency,
    pub model: String,
    pub hint: String,
    pub attempts: usize,
}

impl NamingOutcome {
    #[must_use]
    pub fn to_json(&self) -> Json {
        json!({
            "naming": serde_json::to_value(&self.naming).expect("naming serializes"),
            "consistency": self.consistency.to_json(),
            "model": self.model,
            "hint": self.hint,
            "attempts": self.attempts,
            "prompt_version": PROMPT_VERSION,
        })
    }
}

pub trait Namer: Sync {
    fn name(&self, spec: &RandomWorldSpec, hint: &str) -> Result<NamingOutcome>;
}

#[must_use]
pub fn default_cache_dir() -> PathBuf {
    llm_default_cache_dir("naming")
}

pub struct LlmNamer<C: ChatModel> {
    pub chat: C,
    pub cache_dir: Option<PathBuf>,
    pub max_attempts: usize,
    pub min_accuracy: f64,
    pub max_concurrency: usize,
}

impl<C: ChatModel> LlmNamer<C> {
    pub fn new(chat: C, cache_dir: Option<PathBuf>) -> Self {
        LlmNamer {
            chat,
            cache_dir,
            max_attempts: 3,
            min_accuracy: 0.75,
            max_concurrency: DEFAULT_MAX_CONCURRENCY,
        }
    }

    fn cache_key(&self, spec: &RandomWorldSpec, hint: &str) -> Json {
        json!({
            "v": PROMPT_VERSION,
            "model": self.chat.identity(),
            "hint": hint,
            "summary": describe(spec),
            "min_accuracy": self.min_accuracy,
        })
    }

    /// Stage 1: world-level schema blueprint (domain, table names, semantic FK names, statuses, latents).
    fn run_stage1_blueprint(&self, spec: &RandomWorldSpec, hint: &str) -> Result<SchemaBlueprint> {
        let summary = blueprint_summary(spec);
        let template = blueprint_template(spec);
        let (bp, _) = retry_validated(
            &self.chat,
            BLUEPRINT_SYSTEM,
            Some(ReasoningEffort::Low),
            self.max_attempts,
            |feedback| stages::stage_prompt(Some(hint), "Blueprint structure", &summary, &template, feedback),
            |raw| parse_blueprint(&raw, spec),
            |errs| {
                Error::Naming(format!(
                    "Stage 1 (schema blueprint) failed after retries:\n- {}",
                    errs.join("\n- ")
                ))
            },
        )?;
        Ok(bp)
    }

    /// Stage 2: causal core columns + blind consistency check.
    fn run_stage2_causal(
        &self,
        spec: &RandomWorldSpec,
        blueprint: &SchemaBlueprint,
        hint: &str,
    ) -> Result<NamingOutcome> {
        let has_causal = spec.tables.iter().any(|t| !t.features.is_empty() || t.has_level());
        if !has_causal && effects(spec).is_empty() {
            let tables = spec
                .tables
                .iter()
                .map(|t| (t.name.clone(), blueprint.tables[&t.name].to_table_naming(BTreeMap::new())))
                .collect();
            return Ok(NamingOutcome {
                naming: Naming {
                    domain: blueprint.domain.clone(),
                    description: blueprint.description.clone(),
                    tables,
                },
                consistency: Consistency::default(),
                model: self.chat.identity(),
                hint: hint.to_owned(),
                attempts: 1,
            });
        }
        let summary = causal_summary(spec, blueprint);
        let template = causal_template(spec);
        let mut feedback: Vec<String> = Vec::new();
        let mut best: Option<NamingOutcome> = None;
        for attempt in 1..=self.max_attempts.max(1) {
            let effort = if attempt == 1 { ReasoningEffort::Low } else { ReasoningEffort::Medium };
            let raw = self.chat.complete_json_with_effort(
                CAUSAL_SYSTEM,
                &stages::stage_prompt(None, "Causal structure", &summary, &template, &feedback),
                Some(effort),
            )?;
            let naming = match parse_causal(&raw, spec, blueprint) {
                Ok(naming) => naming,
                Err(errors) => {
                    feedback = errors;
                    continue;
                }
            };
            let consistency = blind_check(&self.chat, spec, &naming)?;
            let accuracy = consistency.accuracy();
            feedback = std::iter::once(
                "The blind reader disagreed with these effects; rename the columns so they read naturally:"
                    .to_owned(),
            )
            .chain(consistency.disagreements.iter().cloned())
            .collect();
            let outcome = NamingOutcome {
                naming,
                consistency,
                model: self.chat.identity(),
                hint: hint.to_owned(),
                attempts: attempt,
            };
            if best.as_ref().is_none_or(|b| accuracy > b.consistency.accuracy()) {
                best = Some(outcome);
            }
            if accuracy >= self.min_accuracy {
                break;
            }
        }
        best.ok_or_else(|| {
            Error::Naming(format!(
                "Stage 2 (causal columns) failed after retries:\n- {}",
                feedback.join("\n- ")
            ))
        })
    }

    /// Stage 3: name `display_name`, `lookup_roster` (if lookup), and all independent noise columns
    /// on a single table (batched if wide).
    fn run_stage3_table_noise(
        &self,
        spec: &RandomWorldSpec,
        naming: &Naming,
        table: &TableSpec,
    ) -> Result<TableNoiseBatch> {
        let tn = naming.table(&table.name)?;
        let mut taken: BTreeSet<String> = BTreeSet::new();
        taken.insert(format!("{}_id", tn.name));
        for col_name in table.reserved_structural_columns() {
            taken.insert(col_name.to_owned());
        }
        for fk in tn.fk_columns.values() {
            taken.insert(fk.clone());
        }
        for col in tn.columns.values() {
            taken.insert(col.name.clone());
        }

        let mut display_name: Option<ColumnNaming> = None;
        let mut lookup_roster: Vec<BTreeMap<String, String>> = Vec::new();
        let mut all_noise: BTreeMap<String, ColumnNaming> = BTreeMap::new();
        let batches: Vec<&[NoiseColumnSpec]> = if table.noise_columns.is_empty() {
            vec![&[]]
        } else {
            table.noise_columns.chunks(MAX_NOISE_BATCH).collect()
        };
        for (batch_idx, batch) in batches.into_iter().enumerate() {
            let include_identity = batch_idx == 0;
            let summary = noise_summary(spec, naming, table, batch, &all_noise, include_identity);
            let template = noise_template(table, batch, include_identity);
            let (parsed, _) = retry_validated(
                &self.chat,
                NOISE_SYSTEM,
                Some(ReasoningEffort::None),
                self.max_attempts,
                |feedback| stages::stage_prompt(None, "Table noise context", &summary, &template, feedback),
                |raw| parse_table_noise(&raw, table, batch, &taken, include_identity),
                |errs| {
                    Error::Naming(format!(
                        "Stage 3 (noise columns on {}) failed after retries:\n- {}",
                        table.name,
                        errs.join("\n- ")
                    ))
                },
            )?;
            if let Some(dn) = parsed.display_name {
                taken.insert(dn.name.clone());
                display_name = Some(dn);
            }
            if !parsed.lookup_roster.is_empty() {
                lookup_roster = parsed.lookup_roster;
            }
            for (cid, col) in parsed.columns {
                taken.insert(col.name.clone());
                all_noise.insert(cid, col);
            }
        }
        Ok(TableNoiseBatch { display_name, columns: all_noise, lookup_roster })
    }

    /// Stage 3 across all tables with `display_name` or noise columns, executed with bounded concurrency.
    fn run_stage3_noise(&self, spec: &RandomWorldSpec, naming: &mut Naming) -> Result<()> {
        let work_indices: Vec<usize> = spec
            .tables
            .iter()
            .enumerate()
            .filter(|(_, t)| t.has_display_name || !t.noise_columns.is_empty())
            .map(|(i, _)| i)
            .collect();
        if work_indices.is_empty() {
            return Ok(());
        }

        let workers = self.max_concurrency.max(1).min(work_indices.len());
        let naming_ref: &Naming = naming;
        let run_one = |idx: usize| -> Result<(String, TableNoiseBatch)> {
            let table = &spec.tables[idx];
            self.run_stage3_table_noise(spec, naming_ref, table).map(|b| (table.name.clone(), b))
        };
        let results: Vec<(String, TableNoiseBatch)> = if workers == 1 {
            work_indices.into_iter().map(run_one).collect::<Result<_>>()?
        } else {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .map_err(|e| Error::Naming(format!("Failed to build Stage 3 thread pool: {e}")))?;
            pool.install(|| work_indices.par_iter().copied().map(run_one).collect::<Result<_>>())?
        };

        for (tid, batch) in results {
            if let Some(tn) = naming.tables.get_mut(&tid) {
                tn.display_name = batch.display_name;
                tn.lookup_roster = batch.lookup_roster;
                tn.noise_columns = batch.columns;
            }
        }
        Ok(())
    }

    fn compute(&self, spec: &RandomWorldSpec, hint: &str) -> Result<NamingOutcome> {
        let blueprint = self.run_stage1_blueprint(spec, hint)?;
        let mut outcome = self.run_stage2_causal(spec, &blueprint, hint)?;
        self.run_stage3_noise(spec, &mut outcome.naming)?;
        Ok(outcome)
    }
}

impl<C: ChatModel> Namer for LlmNamer<C> {
    fn name(&self, spec: &RandomWorldSpec, hint: &str) -> Result<NamingOutcome> {
        let key = self.cache_key(spec, hint);
        DiskCache::get_or_compute(self.cache_dir.as_deref(), &key, Error::Naming, || self.compute(spec, hint))
    }
}

pub fn pick_hint(rng: &mut Rng) -> &'static str {
    rng.pick(DOMAIN_HINTS)
}
