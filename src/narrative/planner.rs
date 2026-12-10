//! Cached LLM narrative planner (`LlmNarrativePlanner`) and public schema briefing.

use std::fmt::Write as _;
use std::path::PathBuf;

use serde_json::{Value as Json, json};

use crate::causal::readout::{FeatureKind, category_label, round_to};
use crate::causal::scm::NodeRole;
use crate::error::{Error, Result};
use crate::llm::{ChatModel, DiskCache, ReasoningEffort, default_cache_dir, retry_validated};
use crate::naming::dictionary::NameMap;
use crate::rng::Rng;
use crate::warehouse::effects;
use crate::warehouse::{LEVEL_COL, RandomWorldSpec, STATUS_COL, TableEvolutionHint};

use super::compile::{compile_timeline_from_public, validate_evolution_candidates_covered};
use super::{
    Intervention, NARRATIVE_PROMPT_VERSION, NarrativeBeat, NarrativeMode, NarrativeOutcome, NarrativeTimeline,
};

/// Trait for pre-compiled narrative timeline planners.
pub trait NarrativePlanner: Sync {
    fn plan(
        &self,
        spec: &RandomWorldSpec,
        names: &NameMap,
        horizon_days: f64,
        rng: &mut Rng,
    ) -> Result<NarrativeOutcome>;
}

#[must_use]
pub fn default_narrative_cache_dir() -> PathBuf {
    default_cache_dir("narrative")
}

fn public_schema_brief(spec: &RandomWorldSpec, names: &NameMap) -> Json {
    let tables: Vec<Json> = spec
        .tables
        .iter()
        .map(|t| {
            let features: Vec<Json> = t
                .features
                .iter()
                .map(|f| {
                    let labels: Vec<String> = if f.kind == FeatureKind::Category {
                        (0..f.n_categories.max(2))
                            .map(|i| names.value_name(&t.name, &f.name, &category_label(i)).to_owned())
                            .collect()
                    } else {
                        Vec::new()
                    };
                    json!({
                        "name": names.column_name(&t.name, &f.name),
                        "kind": f.kind.as_str(),
                        "nullable": f.null_prob > 0.0,
                        "labels": labels,
                    })
                })
                .collect();
            let behaviors: Vec<&str> = t
                .scm
                .nodes
                .iter()
                .filter(|n| n.role == NodeRole::Behavior)
                .map(|n| n.name.as_str())
                .collect();
            let parents: Vec<&str> = t.links.iter().map(|l| names.table_name(&l.parent)).collect();
            let foreign_keys: Vec<Json> = t
                .links
                .iter()
                .map(|l| {
                    json!({
                        "column": names.fk_column_name(&t.name, l),
                        "parent": names.table_name(&l.parent),
                        "nullable": l.null_prob > 0.0,
                    })
                })
                .collect();
            let children: Vec<&str> = spec
                .tables
                .iter()
                .filter(|child| child.links.iter().any(|l| l.parent == t.name))
                .map(|child| names.table_name(&child.name))
                .collect();
            let statuses: Vec<&str> =
                t.statuses().iter().map(|s| names.value_name(&t.name, STATUS_COL, s)).collect();
            let evolution_hint = t.evolution_hint.as_ref().map(|h| match h {
                TableEvolutionHint::LaunchCandidate => json!({"kind": "launch_candidate"}),
                TableEvolutionHint::SuccessorOf { replaces } => {
                    json!({"kind": "successor_of", "replaces": names.table_name(replaces)})
                }
            });
            json!({
                "table": names.table_name(&t.name),
                "role": t.role.as_str(),
                "parents": parents,
                "foreign_keys": foreign_keys,
                "children": children,
                "is_leaf": children.is_empty(),
                "evolution_hint": evolution_hint,
                "has_level": t.has_level(),
                "level_col": t.has_level().then(|| names.column_name(&t.name, LEVEL_COL)),
                "statuses": statuses,
                "rows_per_day": round_to(t.rows_per_day, 2),
                "n_top_blocks": t.top_weights.len(),
                "n_sub_blocks": t.sub_weights.len(),
                "features": features,
                "behaviors": behaviors,
            })
        })
        .collect();

    let schema_evolution_candidates: Vec<Json> = spec
        .tables
        .iter()
        .filter_map(|t| {
            let pub_t = names.table_name(&t.name);
            match t.evolution_hint.as_ref()? {
                TableEvolutionHint::LaunchCandidate => Some(json!({
                    "required_op": "launch_table",
                    "table": pub_t,
                    "guidance": "Launch this dormant table mid-horizon as a new product/feature/telemetry rollout.",
                })),
                TableEvolutionHint::SuccessorOf { replaces } => Some(json!({
                    "required_op": "migrate_table",
                    "from_table": names.table_name(replaces),
                    "to_table": pub_t,
                    "guidance": "Cut over from from_table to dormant to_table with a realistic overlap_days dual-write window (optionally drop_old=true after drop_after_days).",
                })),
            }
        })
        .collect();

    let causal_edges: Vec<String> = effects(spec)
        .into_iter()
        .filter(|e| e.scm_edge)
        .take(40)
        .map(|e| {
            let ct = names.table_name(&e.cause.0);
            let et = names.table_name(&e.effect.0);
            let cn = names.column_name(&e.cause.0, &e.cause.1);
            let en = names.column_name(&e.effect.0, &e.effect.1);
            let sign = if e.weight >= 0.0 { "+" } else { "-" };
            format!("{ct}.{cn} -> {et}.{en} ({sign}{:.2})", e.weight.abs())
        })
        .collect();

    json!({
        "domain": names.domain,
        "domain_description": names.domain_description,
        "tables": tables,
        "schema_evolution_candidates": schema_evolution_candidates,
        "causal_edges": causal_edges,
    })
}

fn parse_timeline_json(raw: &Json) -> std::result::Result<NarrativeTimeline, Vec<String>> {
    match serde_json::from_value::<NarrativeTimeline>(raw.clone()) {
        Ok(t) => Ok(t),
        Err(top_err) => {
            let mut details = Vec::new();
            if let Some(beats_arr) = raw.get("beats").and_then(Json::as_array) {
                for (bi, bval) in beats_arr.iter().enumerate() {
                    if let Err(be) = serde_json::from_value::<NarrativeBeat>(bval.clone()) {
                        let bid = bval.get("id").and_then(Json::as_str).unwrap_or("?");
                        let mut found_iv = false;
                        if let Some(ivs) = bval.get("interventions").and_then(Json::as_array) {
                            for (ii, iv) in ivs.iter().enumerate() {
                                if let Err(ie) = serde_json::from_value::<Intervention>(iv.clone()) {
                                    found_iv = true;
                                    details.push(format!(
                                        "beat '{bid}' (#{bi}) intervention #{ii} parse error: {ie} (got {iv})"
                                    ));
                                }
                            }
                        }
                        if !found_iv {
                            details.push(format!("beat '{bid}' (#{bi}) parse error: {be}"));
                        }
                    }
                }
            }
            if details.is_empty() {
                details.push(format!("JSON schema parse error: {top_err}"));
            }
            Err(details)
        }
    }
}

const PLANNER_SYSTEM: &str = "\
You are a data-world narrative architect for a causal relational database simulator.
Given a database schema, domain, table roles, causal features, behavior nodes (@propensity, \
@hazard, @drift, @failure), and existing causal edges, author 2 to 3 realistic multi-act historical \
story arcs that introduce genuine, non-stationary distribution shifts and domain-authentic \
idiosyncrasies over time (e.g., a fraud/abuse ring discovered and banned with retroactive \
chargebacks + permanent risk-rule tightening; a competitor launch or repricing driving segment \
churn; a major product/policy overhaul shifting causal edges; a temporary ETL/webhook outage \
delaying recorded_at or dropping nullable fields).

Return ONLY a valid JSON object matching this exact schema:
{
  \"arcs\": [
    {\"id\": \"arc_1\", \"title\": \"...\", \"theme\": \"...\", \"summary\": \"...\"}
  ],
  \"beats\": [
    {
      \"id\": \"beat_1\",
      \"arc_id\": \"arc_1\",
      \"day\": 45.0,
      \"title\": \"...\",
      \"description\": \"...\",
      \"kind\": \"foreshadowing\" | \"crisis\" | \"intervention\" | \"aftermath\" | \"incident\",
      \"interventions\": [ ... ]
    }
  ]
}

Supported intervention objects — strictly demarcated into two domains (use exact public \
table/column names from the schema; behavior nodes keep their '@' prefix like '@failure', \
'@hazard', '@drift', '@propensity'):

=== WORLD EVENTS (\"domain\": \"world\" — underlying phenomena in the outside world / DGP) ===
1. {\"domain\": \"world\", \"type\": \"shift_edge\", \"table\": \"...\", \"target_node\": \"...\", \"source_scope\": \"self\" | \"<parent_table>\", \"source_node\": \"...\", \"selector\": <Selector>, \"delta_weight\": -2.0..2.0, \"envelope\": <Envelope>}
2. {\"domain\": \"world\", \"type\": \"shift_node\", \"table\": \"...\", \"node\": \"...\", \"selector\": <Selector>, \"delta_z\": -2.5..2.5, \"envelope\": <Envelope>}
3. {\"domain\": \"world\", \"type\": \"scale_rate\", \"table\": \"...\", \"multiplier\": 0.2..5.0, \"envelope\": <Envelope>}
4. {\"domain\": \"world\", \"type\": \"spawn_cohort\", \"cohort_id\": \"...\", \"table\": \"<entity/lookup/bridge>\", \"count\": 2..30, \"pin_block\": [0, 0] | null, \"node_offsets\": {\"col\": 1.5}, \"category_overrides\": {}, \"spread_days\": 0.0..14.0} — spawns real-world tagged entities (e.g. fraud ring or enterprise wave).
5. {\"domain\": \"world\", \"type\": \"cohort_activity\", \"table\": \"<activity/event_stream/bridge>\", \"source_cohort\": \"...\", \"target_cohort\": \"...\" | null, \"extra_rows_per_day\": 0.5..15.0, \"duration_days\": 5.0..60.0, \"node_offsets\": {\"col\": 1.5}}
6. {\"domain\": \"world\", \"type\": \"mass_lifecycle\", \"table\": \"...\", \"selector\": <Selector>, \"action\": <LifecycleOp>, \"fraction\": 0.1..1.0} — bulk real-world lifecycle mutation on existing rows/entities.
7. {\"domain\": \"world\", \"type\": \"reversal_burst\", \"table\": \"<leaf_table>\", \"duration_days\": 3.0..21.0, \"amount_col\": \"<amount_or_count_col>\", \"reversal_status\": \"<public_status>\" | null, \"rate\": 0.15..0.5} — refund/credit-memo burst inserting paired negative adjustment rows on a leaf table (is_leaf=true).
8. {\"domain\": \"world\", \"type\": \"perturb_entities\", \"table\": \"<parent_or_entity_table>\", \"selector\": <Selector>, \"node_offsets\": {\"col_or_hidden\": 1.5}, \"fraction\": 0.1..1.0} — shifts stored SCM latents on *existing* live parent entities, rippling across all foreign keys into every downstream child table.
9. {\"domain\": \"world\", \"type\": \"shift_linking\", \"child_table\": \"...\", \"fk_column\": \"<fk_col>\", \"delta_stay_top\": -0.5..0.5, \"delta_stay_sub\": -0.5..0.5, \"envelope\": <Envelope>} — shifts block-homophily linking on a child->parent join edge (e.g. recommendation or matching algorithm change).
10. {\"domain\": \"world\", \"type\": \"shift_world_factor\", \"factor\": \"macro_demand\" | \"price_sensitivity\" | \"risk_pressure\", \"delta_z\": -2.5..2.5, \"envelope\": <Envelope>} — shifts a shared world-level macro latent factor simultaneously across every subscribed table (and modulates arrival volume for macro_demand).
11. {\"domain\": \"world\", \"type\": \"causal_trigger\", \"source_table\": \"...\", \"when\": <Selector>, \"target_table\": \"<activity/event_stream/bridge>\", \"prob\": 0.1..0.9, \"delay_days\": 0.25..7.0, \"node_offsets\": {}, \"envelope\": <Envelope>} — cross-table causal cascade: arrivals in source_table matching `when` trigger follow-up rows in target_table linked to the same shared parent (or directly to the source row).

=== DATA WAREHOUSE MANAGEMENT EVENTS (\"domain\": \"warehouse\" — ETL, storage, hygiene & schema) ===
12. {\"domain\": \"warehouse\", \"type\": \"ingest_incident\", \"table\": \"...\", \"duration_days\": 3.0..21.0 | null, \"op\": <IngestOp>} — ETL/operational data-quality mutation on newly arriving rows during [beat.day, beat.day + duration_days) (use duration_days=null ONLY for open-ended rename_category).
13. {\"domain\": \"warehouse\", \"type\": \"join_incident\", \"child_table\": \"...\", \"fk_column\": \"<fk_col>\", \"duration_days\": 3.0..21.0 | null, \"op\": <JoinOp>} — cross-table / join-edge warehouse incident (orphan FKs, hard-deleted parents without cascade, or ghost activity on inactive parents).
14. {\"domain\": \"warehouse\", \"type\": \"churn_dim\", \"table\": \"<scd2_table>\", \"selector\": <Selector>, \"updates_per_entity\": 2..5, \"duration_days\": 5.0..30.0, \"fraction\": 0.1..1.0} — bulk SCD-2 dimension re-segmentation/rebuild (creates multi-version fan-out on naive joins).
15. {\"domain\": \"warehouse\", \"type\": \"backfill_timestamp\", \"table\": \"...\", \"column\": \"<updated_at_or_aux_timestamp_col>\", \"lookback_days\": 20.0..90.0, \"fraction\": 0.1..1.0} — bulk backfill overwriting updated_at (on SCD-1 tables) or an aux timestamp column on historical rows with the beat timestamp.
16. {\"domain\": \"warehouse\", \"type\": \"leak_test_accounts\", \"cohort_id\": \"...\", \"table\": \"<entity/lookup/bridge>\", \"count\": 2..30, \"column\": \"<display_name_or_code_col>\", \"prefix\": \"qa_test\", \"pin_block\": [0, 0] | null, \"node_offsets\": {}, \"category_overrides\": {}, \"spread_days\": 0.0..14.0} — QA/load-test accounts leaking into production with a synthetic name prefix.
17. {\"domain\": \"warehouse\", \"type\": \"launch_table\", \"table\": \"<leaf_table>\", \"seed_rows\": null | 0..50} — table stays completely absent from snapshots before this beat, then launches and begins accumulating rows at this beat.
18. {\"domain\": \"warehouse\", \"type\": \"deprecate_table\", \"table\": \"<table_name>\", \"drop\": false | true, \"drop_after_days\": null | 7.0..45.0} — freezes new writes at this beat; prefer drop=false so the frozen table remains queryable in production.
19. {\"domain\": \"warehouse\", \"type\": \"migrate_table\", \"from_table\": \"<existing_table>\", \"to_table\": \"<leaf_table>\", \"overlap_days\": 7.0..30.0, \"dual_write_dup_rate\": 0.0..0.8, \"drop_old\": false, \"drop_after_days\": null, \"seed_rows\": null | 0..50} — compound migration launching dormant to_table, dual-writing (optionally mirroring overlapping rows into from_table) during overlap_days, then freezing from_table (keep drop_old=false so both tables remain visible in production).

Selector objects:
- {\"type\": \"global\"}
- {\"type\": \"block\", \"top_block\": 0, \"sub_block\": null | 0}
- {\"type\": \"cohort\", \"cohort_id\": \"<previously spawned cohort_id>\"}
- {\"type\": \"level_quantile\", \"above\": true, \"z_cutoff\": 0.8}
- {\"type\": \"category\", \"column\": \"<cat_col>\", \"label\": \"<public_label>\"}

Envelope objects:
- {\"type\": \"step\"}
- {\"type\": \"window\", \"duration_days\": 20.0}
- {\"type\": \"ramp\", \"ramp_days\": 10.0, \"duration_days\": null | 60.0}

LifecycleOp objects (for world.mass_lifecycle.action):
- {\"op\": \"deactivate\"}
- {\"op\": \"announce_deactivate\", \"notice_days\": 14.0}
- {\"op\": \"shift_level\", \"factor\": 0.5..2.0, \"announce_days\": null | 10.0}
- {\"op\": \"restate_recent\", \"lookback_days\": 25.0, \"column\": \"<numeric_or_amount_col>\" | null, \"factor\": 0.0..1.5 | null, \"new_status\": \"<public_status>\" | null, \"spread_days\": 3.0}

IngestOp objects (for warehouse.ingest_incident.op):
- {\"op\": \"extra_lag\", \"mean_days\": 1.0..10.0} — delayed recorded_at ingestion lag.
- {\"op\": \"null_spike\", \"column\": \"<nullable_data_or_fk_col>\", \"prob\": 0.3..0.9} — nulls out a nullable data column OR a nullable foreign key column (upstream sync outage).
- {\"op\": \"scale_value\", \"column\": \"<numeric_col>\", \"multiplier\": -1.0 | 0.01 | 0.1 | 10.0 | 24.0 | 60.0 | 100.0 | 1000.0} — ALWAYS use a canonical unit-conversion factor (100.0 dollars->cents, 60.0 hours->min, etc.) OR -1.0 for a billing/ETL sign-flip bug (requires a non-negative amount/count column).
- {\"op\": \"sentinel_null\", \"column\": \"<amount_or_count_col>\", \"sentinel_value\": -1 | -999, \"prob\": 0.3..0.8} — legacy sync writes a negative sentinel instead of SQL NULL.
- {\"op\": \"tz_offset\", \"column\": \"<aux_timestamp_col>\", \"offset_hours\": -24 | -12 | -8 | 8 | 12 | 24} — shifts an auxiliary timestamp column (NOT created_at/updated_at).
- {\"op\": \"rename_category\", \"column\": \"<categorical_col>\", \"old_label\": \"<existing_value>\", \"new_label\": \"<casing_or_format_variant>\"} — mid-year label rebrand/casing drift without backfill (use duration_days=null).
- {\"op\": \"duplicate_row\", \"rate\": 0.3..0.8} — retry storm inserting exact duplicate payload rows (fresh PK) on a leaf table (is_leaf=true).

JoinOp objects (for warehouse.join_incident.op):
- {\"op\": \"orphan_fk\", \"rate\": 0.15..0.5} — writes non-null unmatched FK (-1) on arriving child rows during duration_days (silently drops on INNER JOIN).
- {\"op\": \"hard_delete_parent\", \"selector\": <Selector>, \"fraction\": 0.1..0.35} — hard-deletes matching parent rows without cascade (use duration_days=null), leaving existing child rows orphaned.
- {\"op\": \"inactive_parent_activity\", \"rate\": 0.15..0.5} — attaches newly arriving child rows to inactive parents during duration_days (ghost billing / status desync).

Rules:
- Every beat's day must be strictly inside [10.0, horizon_days - 5.0].
- Any cohort referenced by cohort_activity or selector must be created by an earlier (or same-beat) spawn_cohort or leak_test_accounts.
- For shift_edge with source_scope='self', source_node must precede target_node (use a feature/level as source and a behavior like '@failure'/'@hazard'/'@drift' as target, or use a parent table as source_scope).
- For ingest_incident with op='null_spike', column MUST be nullable (either a feature with nullable=true or a nullable FK).
- For launch_table, migrate_table.to_table, or deprecate_table/migrate_table with drop=true: prefer tables with is_leaf=true (never launch a parent table later than its active children, and never drop a parent while children still reference it).
- Do not target a table with other interventions before its launch_table/migrate_table day or at/after its drop day.
- MANDATORY: Every entry in `schema_evolution_candidates` MUST be executed in your timeline — weave each `migrate_table` (from_table -> to_table, typically with 10-25d overlap_days and drop_old=false) and each `launch_table` into a domain-authentic multi-act story arc.
- Author 3-5 rich, diverse multi-act arcs (10-16 beats total) spanning BOTH domains: outside-world dynamics (regime shifts `shift_node`/`shift_edge`/`scale_rate`, cohorts & bursts, lifecycle waves, `reversal_burst`) AND warehouse management events (schema migrations, canonical unit-scale & sign-flip ingest incidents, duplicate storms, sentinel nulls, timezone offsets when aux timestamps exist, category renames, `leak_test_accounts`, nullable data/FK null spikes, `churn_dim`, `backfill_timestamp`).";

/// Cached LLM Narrative Planner with validation retries and on-disk SHA-256 caching.
pub struct LlmNarrativePlanner<C: ChatModel> {
    pub chat: C,
    pub cache_dir: Option<PathBuf>,
    pub max_attempts: usize,
}

impl<C: ChatModel> LlmNarrativePlanner<C> {
    pub fn new(chat: C, cache_dir: Option<PathBuf>) -> Self {
        LlmNarrativePlanner { chat, cache_dir, max_attempts: 3 }
    }

    fn cache_key(&self, brief: &Json, horizon_days: f64) -> Json {
        json!({
            "v": NARRATIVE_PROMPT_VERSION,
            "kind": "planned",
            "model": self.chat.identity(),
            "horizon_days": round_to(horizon_days, 1),
            "brief": brief,
        })
    }

    fn compute(
        &self,
        spec: &RandomWorldSpec,
        names: &NameMap,
        brief: &Json,
        horizon_days: f64,
    ) -> Result<NarrativeOutcome> {
        let brief_pretty = serde_json::to_string_pretty(brief)?;
        let max_attempts = self.max_attempts.max(1);
        let (compiled, attempts) = retry_validated(
            &self.chat,
            PLANNER_SYSTEM,
            Some(ReasoningEffort::Medium),
            max_attempts,
            |feedback| {
                let mut prompt =
                    format!("Simulation horizon: {horizon_days:.1} days.\n\nSchema brief:\n{brief_pretty}\n");
                if !feedback.is_empty() {
                    prompt.push_str("\nYour previous JSON had validation errors — fix EVERY error below:\n");
                    for err in feedback {
                        let _ = writeln!(prompt, "- {err}");
                    }
                }
                prompt
            },
            |raw| {
                let timeline = parse_timeline_json(&raw)?;
                if timeline.beats.is_empty() {
                    return Err(vec!["beats array must not be empty (author 2-3 multi-act arcs)".to_owned()]);
                }
                let compiled = compile_timeline_from_public(&timeline, spec, names, horizon_days)?;
                let missing = validate_evolution_candidates_covered(&compiled, spec, names);
                if !missing.is_empty() {
                    return Err(missing);
                }
                Ok(compiled)
            },
            |errs| {
                Error::Narrative(format!(
                    "LLM narrative planner failed after {max_attempts} attempt(s):\n- {}",
                    errs.join("\n- ")
                ))
            },
        )?;

        Ok(NarrativeOutcome {
            mode: NarrativeMode::Planned,
            model: self.chat.identity(),
            timeline: compiled,
            attempts,
        })
    }
}

impl<C: ChatModel> NarrativePlanner for LlmNarrativePlanner<C> {
    fn plan(
        &self,
        spec: &RandomWorldSpec,
        names: &NameMap,
        horizon_days: f64,
        _rng: &mut Rng,
    ) -> Result<NarrativeOutcome> {
        let brief = public_schema_brief(spec, names);
        let key = self.cache_key(&brief, horizon_days);
        DiskCache::get_or_compute(self.cache_dir.as_deref(), &key, Error::Narrative, || {
            self.compute(spec, names, &brief, horizon_days)
        })
    }
}
