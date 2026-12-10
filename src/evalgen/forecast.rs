//! Track 1: Agentic Forecast Task Proposer modelled on `the-join-gold` SQL templates.
//!
//! Each proposed task defines a single **anchor-parameterized `DuckDB` SQL template** (`sql`) using
//! `timestamps(timestamp)` and `INTERVAL '{timedelta}'`, returning `(time_col, entity_col,
//! target_col)` at any anchor timestamp `t` over the realized future window
//! `(t.timestamp, t.timestamp + INTERVAL '{timedelta}']`.
//!
//! This matches `hindsight.core.labels.compute_labels` and `hindsight.core.episodes` directly so
//! a single task definition can be evaluated at arbitrary historical (GLM/bin-fitting) and future
//! (eval) anchors.

use std::collections::HashSet;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};

use crate::error::{Error, Result};
use crate::llm::{DiskCache, ReasoningEffort, ToolChatModel, ToolDef};
use crate::store::world::World;

use super::harness::agent::{AgentLoopOpts, AgentStop, run_warehouse_agent};
use super::harness::{SnapshotMount, SqlExecutor, SqlQueryResult, quote_ident, schema_brief_json};
use super::{DEFAULT_MAX_SQL_CHARS, DEFAULT_MAX_SQL_ROWS};

pub const FORECAST_PROPOSER_PROMPT_VERSION: u32 = 4;

/// Target distribution subtype matching `hindsight.core.bins` / `hindsight.data.catalog.Subtype`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ForecastSubtype {
    Binary,
    Count,
    Bounded,
    Nonnegative,
    Real,
}

impl ForecastSubtype {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            ForecastSubtype::Binary => "binary",
            ForecastSubtype::Count => "count",
            ForecastSubtype::Bounded => "bounded",
            ForecastSubtype::Nonnegative => "nonnegative",
            ForecastSubtype::Real => "real",
        }
    }

    #[must_use]
    pub fn task_type(self) -> &'static str {
        match self {
            ForecastSubtype::Binary => "binary_classification",
            ForecastSubtype::Count
            | ForecastSubtype::Bounded
            | ForecastSubtype::Nonnegative
            | ForecastSubtype::Real => "regression",
        }
    }
}

/// One proposed anchor-parameterized forecasting task (modelled on `the-join-gold` manifests).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ForecastTaskProposal {
    pub task_id: String,
    pub name: String,
    pub kind: String,
    pub task_type: String,
    pub description: String,
    pub subtype: ForecastSubtype,
    pub label_family: String,
    pub entity_table: String,
    pub entity_col: String,
    pub target_col: String,
    pub time_col: String,
    pub timedelta: String,
    pub horizon_days: f64,
    /// Anchor-parameterized `DuckDB` SQL template using `timestamps(timestamp)` and
    /// `INTERVAL '{timedelta}'`, returning `(time_col, entity_col, target_col)`.
    pub sql: String,
    #[serde(default)]
    pub validated_rows: usize,
    /// Trivial-baseline scores measured during validation (absent for tasks proposed before
    /// baseline validation existed).
    #[serde(default)]
    pub baselines: Option<BaselineScores>,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Trivial-baseline scores for one task template, measured over several historical anchors.
///
/// Errors are Brier scores for binary targets and mean absolute errors for regression targets.
/// The climatology uses the pooled mean over all evaluated pairs, which is slightly generous to
/// the baseline (it sees some future anchors); that makes the "too easy" check stricter.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BaselineScores {
    pub n_pairs: usize,
    pub mean_y: f64,
    pub sd_y: f64,
    pub mean_abs_y: f64,
    /// Error of predicting each entity's label from its previous window (last-value persistence).
    pub persistence_error: f64,
    /// Error of predicting the pooled mean (or base rate) of all labels.
    pub climatology_error: f64,
}

/// Raw item submitted by the LLM via `submit_tasks`.
#[derive(Clone, Debug, Deserialize)]
struct RawForecastProposal {
    name: String,
    description: String,
    subtype: ForecastSubtype,
    label_family: String,
    entity_table: String,
    entity_col: String,
    target_col: String,
    #[serde(default = "default_time_col")]
    time_col: String,
    horizon_days: f64,
    sql: String,
    #[serde(default)]
    tags: Vec<String>,
}

fn default_time_col() -> String {
    "date".to_owned()
}

/// Format `horizon_days` into the pandas-style `timedelta` string expected by
/// `hindsight.data.catalog.parse_timedelta` (e.g. `"21 days 00:00:00"`).
#[must_use]
pub fn format_timedelta(horizon_days: f64) -> String {
    let total_secs = (horizon_days * 86_400.0).round().max(1.0) as u64;
    let days = total_secs / 86_400;
    let rem = total_secs % 86_400;
    let hours = rem / 3600;
    let mins = (rem % 3600) / 60;
    let secs = rem % 60;
    format!("{days} days {hours:02}:{mins:02}:{secs:02}")
}

/// Configuration for [`ForecastProposer`].
#[derive(Clone, Debug)]
pub struct ForecastProposerConfig {
    pub target_tasks: usize,
    pub max_turns: usize,
    pub max_sql_rows: usize,
    pub max_sql_chars: usize,
    pub default_horizon_days: f64,
    pub min_validated_rows: usize,
    /// Number of historical windows (anchors) over which baselines are measured.
    pub baseline_anchors: usize,
    /// Minimum persisted (anchor, entity) label pairs needed to score baselines.
    pub min_baseline_pairs: usize,
    /// A baseline whose error is within this fraction of the scale of the target (or, for binary
    /// targets, within this absolute error rate) is treated as already solving the task.
    pub easy_error_fraction: f64,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub cache_dir: Option<PathBuf>,
}

impl Default for ForecastProposerConfig {
    fn default() -> Self {
        ForecastProposerConfig {
            target_tasks: 5,
            max_turns: 16,
            max_sql_rows: DEFAULT_MAX_SQL_ROWS,
            max_sql_chars: DEFAULT_MAX_SQL_CHARS,
            default_horizon_days: 21.0,
            min_validated_rows: 10,
            baseline_anchors: 4,
            min_baseline_pairs: 10,
            easy_error_fraction: 0.05,
            reasoning_effort: Some(ReasoningEffort::Medium),
            cache_dir: None,
        }
    }
}

/// Output of a [`ForecastProposer::propose`] run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ForecastProposalOutcome {
    pub model: String,
    pub turns: usize,
    pub sql_queries_executed: usize,
    #[serde(default)]
    pub python_calls_executed: usize,
    pub tasks: Vec<ForecastTaskProposal>,
}

const FORECAST_PROPOSER_SYSTEM: &str = "\
You are an expert relational ML task architect proposing diverse, high-signal forecasting tasks \
for a simulated living data warehouse (`simhouse`), modelled directly on `the-join-gold` task \
manifests.

Every task is defined by ONE **anchor-parameterized DuckDB SQL template** (`sql`) that can be \
executed at ANY anchor timestamp `t` (both historical train anchors for GLM/bin-fitting and \
evaluation anchors for ground truth):

Canonical template shape (follow this exact pattern):
```sql
WITH eligible AS (
    SELECT DISTINCT t.timestamp AS ts, a.entity_id AS e
    FROM timestamps t
    JOIN some_event_table a
      ON a.created_at > t.timestamp - 3 * INTERVAL '{timedelta}' AND a.created_at <= t.timestamp
    WHERE a.entity_id IS NOT NULL
),
fut AS (
    SELECT t.timestamp AS ts, CAST(a.entity_id AS BIGINT) AS e, COUNT(*) AS n
    FROM timestamps t
    JOIN some_event_table a
      ON a.created_at > t.timestamp AND a.created_at <= t.timestamp + INTERVAL '{timedelta}'
    JOIN eligible lb ON lb.ts = t.timestamp AND lb.e = a.entity_id
    WHERE a.entity_id IS NOT NULL
    GROUP BY 1, 2
),
live_ts AS (SELECT DISTINCT ts FROM fut)
SELECT el.ts AS date, el.e AS entity_id, CAST(COALESCE(f.n, 0) AS DOUBLE) AS future_count
FROM eligible el
JOIN live_ts lt ON lt.ts = el.ts
LEFT JOIN fut f ON f.ts = el.ts AND f.e = el.e
```

CRITICAL RULES:
1. **Anchor-parameterized SQL template**:
   - Reference `timestamps(timestamp)` and `INTERVAL '{timedelta}'` (literal `{timedelta}` \
     placeholder, never hardcoded dates!).
   - Use **bare table names** (e.g. `dim_members`, `fct_orders`), NEVER `snap_01.*` or `main.*`, \
     so the template runs identically at any anchor or settled evaluation state.
   - Start with a named cohort CTE (`eligible` or `cur`) that selects strictly from `<= t.timestamp`.
   - Output **exactly 3 columns** named `(time_col, entity_col, target_col)` with zero NULLs, one \
     row per `(timestamp, entity)`, `BIGINT` 0/1 for `binary` and finite `DOUBLE` for regression.
2. **Realized future outcomes ONLY**:
   - `fut` MUST measure realized future events/values strictly in `(t.timestamp, t.timestamp + \
     INTERVAL '{timedelta}']`.
   - NEVER define labels by reading `scheduled_*` or `*_effective_at` columns! Those are \
     anchor-time input features already visible to the forecaster.
3. **3-phase workflow**:
   - **Understand**: use `sql(query)` to inspect tables, timestamps, entity activity, and event \
     rates.
   - **Ideate diversely**: spread tasks across entity tables, direct & multi-hop label sources, \
     subtypes (`binary`, `count`, `bounded`, `nonnegative`, `real`), horizons, cohorts, and label \
     families (churn/inactivity, event existence, counts, sums/means, rates/ratios, thresholds, \
     variety/distinct counts, novelty, trend next vs. current window, time-to-next-event).
   - **Test before submitting**: test your SQL template on a historical timestamp inside the \
     snapshot (e.g. `WITH timestamps AS (SELECT timestamp - INTERVAL '21 days' AS timestamp FROM \
     main.timestamps)`) using `sql(query)` to verify it executes cleanly with non-empty rows and \
     no NULLs, then call `submit_tasks`.
4. **Trivial baselines are checked**: every template is scored against last-value persistence \
   (predict each entity's label from the previous window) and the global climatology (base rate \
   for binary targets, pooled mean for regression). Templates that either baseline already solves \
   are rejected, so choose targets that the recent past cannot answer on its own.";

fn submit_forecast_tool_def() -> ToolDef {
    ToolDef {
        name: "submit_tasks".to_owned(),
        description: "Submit the final list of anchor-parameterized forecasting task templates. \
            Returns acceptance or per-task validation errors to fix."
            .to_owned(),
        parameters: json!({
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Unique kebab-case task name."},
                            "description": {"type": "string", "description": "Exact natural language description of cohort, target, window, and units."},
                            "subtype": {"type": "string", "enum": ["binary", "count", "bounded", "nonnegative", "real"]},
                            "label_family": {"type": "string", "description": "e.g. churn, count, sum, mean, ratio, novelty, trend, variety, threshold, time_until_next."},
                            "entity_table": {"type": "string"},
                            "entity_col": {"type": "string"},
                            "target_col": {"type": "string"},
                            "time_col": {"type": "string", "default": "date"},
                            "horizon_days": {"type": "number"},
                            "sql": {"type": "string", "description": "Anchor-parameterized DuckDB SQL template using timestamps(timestamp), INTERVAL '{timedelta}', bare table names, and returning (time_col, entity_col, target_col)."},
                            "tags": {"type": "array", "items": {"type": "string"}}
                        },
                        "required": [
                            "name", "description", "subtype", "label_family",
                            "entity_table", "entity_col", "target_col",
                            "horizon_days", "sql"
                        ]
                    }
                }
            },
            "required": ["tasks"]
        }),
    }
}

/// Multi-turn agentic proposer for Track 1 (Forecasting) anchor-parameterized SQL templates.
pub struct ForecastProposer<C: ToolChatModel> {
    pub chat: C,
    pub config: ForecastProposerConfig,
}

impl<C: ToolChatModel> ForecastProposer<C> {
    #[must_use]
    pub fn new(chat: C, config: ForecastProposerConfig) -> Self {
        ForecastProposer { chat, config }
    }

    /// Run the proposer agent on `(world, snapshots)` using `sql` for live `DuckDB` exploration.
    pub fn propose(
        &self,
        world: &World,
        snapshots: &[SnapshotMount],
        sql: &dyn SqlExecutor,
    ) -> Result<ForecastProposalOutcome> {
        if snapshots.is_empty() {
            return Err(Error::EvalGen("ForecastProposer requires at least one snapshot".to_owned()));
        }
        let brief = schema_brief_json(world, snapshots);
        let key = json!({
            "v": FORECAST_PROPOSER_PROMPT_VERSION,
            "kind": "forecast_propose",
            "model": self.chat.identity(),
            "target_tasks": self.config.target_tasks,
            "default_horizon_days": self.config.default_horizon_days,
            "brief": brief,
        });
        DiskCache::get_or_compute(self.config.cache_dir.as_deref(), &key, Error::EvalGen, || {
            self.run_loop(world, snapshots, &brief, sql)
        })
    }

    fn run_loop(
        &self,
        world: &World,
        snapshots: &[SnapshotMount],
        brief: &Json,
        sql: &dyn SqlExecutor,
    ) -> Result<ForecastProposalOutcome> {
        let anchor = snapshots.last().map_or(world.manifest.end, |s| s.as_of);
        let brief_pretty = serde_json::to_string_pretty(brief)?;
        let user_prompt = format!(
            "Propose {} diverse anchor-parameterized forecasting task templates for this \
             warehouse (suggested default horizon: {:.1} days; vary horizons sensibly by \
             entity activity). You have both `sql(query)` and a sandboxed `python(code)` \
             tool (with `query(sql) -> list[dict]`, `tables`, `anchor`) for profiling \
             distributions, class balance, and multi-anchor stability before submitting.\n\n\
             Warehouse schema brief:\n{brief_pretty}",
            self.config.target_tasks, self.config.default_horizon_days
        );
        let max_turns = self.config.max_turns.max(1);
        let stop = run_warehouse_agent(
            &self.chat,
            snapshots,
            sql,
            AgentLoopOpts {
                system_prompt: FORECAST_PROPOSER_SYSTEM,
                user_prompt,
                empty_nudge: "Please use `sql(query)` to explore the snapshots or call `submit_tasks` to \
                              submit your validated forecast task templates.",
                submit_tool: submit_forecast_tool_def(),
                enable_python: true,
                max_turns,
                max_sql_rows: self.config.max_sql_rows,
                max_sql_chars: self.config.max_sql_chars,
                reasoning_effort: self.config.reasoning_effort,
                trace: None,
            },
            |args| {
                self.validate_submission(world, snapshots, anchor, args, sql).map_err(|errors| {
                    format!(
                        "Submission rejected; fix EVERY error below and call `submit_tasks` again:\n- {}",
                        errors.join("\n- ")
                    )
                })
            },
        );
        match stop {
            AgentStop::Submitted { value: tasks, turns, sql_queries, python_calls } => {
                Ok(ForecastProposalOutcome {
                    model: self.chat.identity(),
                    turns,
                    sql_queries_executed: sql_queries,
                    python_calls_executed: python_calls,
                    tasks,
                })
            }
            AgentStop::LlmError { error, .. } => Err(error),
            AgentStop::Exhausted { turns, .. } => Err(Error::EvalGen(format!(
                "ForecastProposer exhausted {turns} turn(s) without an accepted submission"
            ))),
        }
    }

    /// Score last-value persistence and the pooled mean over `baseline_anchors` historical windows
    /// before `anchor`, using only windows that lie entirely after the world starts.
    fn measure_baselines(
        &self,
        world: &World,
        snapshots: &[SnapshotMount],
        anchor: crate::time::Ts,
        sql: &dyn SqlExecutor,
        raw: &RawForecastProposal,
        timedelta: &str,
    ) -> std::result::Result<BaselineScores, String> {
        let window_days = raw.horizon_days.max(1.0);
        let whole_windows = (anchor.days_since(world.start()) / window_days).floor() as usize;
        // Anchors `1..=n + 1` need `n + 1` whole windows of history.
        let n_anchors = whole_windows.saturating_sub(1).min(self.config.baseline_anchors);
        if n_anchors < 1 {
            return Err(format!(
                "history too short: need at least two {window_days:.0}-day windows before the anchor"
            ));
        }
        let probe = baseline_probe_sql(raw, timedelta, anchor, n_anchors);
        let res = sql.execute(snapshots, &probe, 1).map_err(|e| format!("probe failed: {e}"))?;
        parse_baseline_row(&res)
    }

    fn validate_submission(
        &self,
        world: &World,
        snapshots: &[SnapshotMount],
        anchor: crate::time::Ts,
        args: &Json,
        sql: &dyn SqlExecutor,
    ) -> std::result::Result<Vec<ForecastTaskProposal>, Vec<String>> {
        let Some(tasks_val) = args.get("tasks") else {
            return Err(vec!["missing 'tasks' array".to_owned()]);
        };
        let raw_tasks: Vec<RawForecastProposal> = match serde_json::from_value(tasks_val.clone()) {
            Ok(list) => list,
            Err(e) => return Err(vec![format!("invalid 'tasks' schema: {e}")]),
        };
        if raw_tasks.is_empty() {
            return Err(vec!["'tasks' array must not be empty".to_owned()]);
        }

        let mut errors = Vec::new();
        let mut seen_names = HashSet::new();
        let mut validated = Vec::with_capacity(raw_tasks.len());

        for (idx, raw) in raw_tasks.into_iter().enumerate() {
            let label = format!("task #{idx} ('{}')", raw.name);
            if !is_kebab_case(&raw.name) {
                errors.push(format!("{label}: name must be non-empty kebab-case (a-z, 0-9, '-')"));
            }
            if !seen_names.insert(raw.name.clone()) {
                errors.push(format!("{label}: duplicate task name"));
            }
            if raw.description.trim().is_empty() {
                errors.push(format!("{label}: description must not be empty"));
            }
            if !raw.horizon_days.is_finite() || raw.horizon_days <= 0.0 {
                errors.push(format!("{label}: horizon_days must be positive"));
            }

            let sql_trimmed = raw.sql.trim();
            let lower_sql = sql_trimmed.to_ascii_lowercase();
            let mut sql_ok = true;
            if sql_trimmed.is_empty() {
                errors.push(format!("{label}: sql must not be empty"));
                sql_ok = false;
            } else {
                if !lower_sql.contains("timestamps") {
                    errors.push(format!(
                        "{label}: sql must be anchor-parameterized using `timestamps(timestamp)`"
                    ));
                    sql_ok = false;
                }
                if !sql_trimmed.contains("{timedelta}") {
                    errors.push(format!(
                        "{label}: sql must use the `{{timedelta}}` placeholder (e.g. `INTERVAL '{{timedelta}}'`)"
                    ));
                    sql_ok = false;
                }
                if lower_sql.contains("snap_") {
                    errors.push(format!(
                        "{label}: sql template must use bare table names, not hardcoded `snap_*` schemas"
                    ));
                    sql_ok = false;
                }
                if lower_sql.contains("scheduled_") || lower_sql.contains("_effective_at") {
                    errors.push(format!(
                        "{label}: sql must predict realized future outcomes, not read \
                         anchor-time announcement columns (`scheduled_*` / `*_effective_at`)"
                    ));
                    sql_ok = false;
                }
            }

            // Verify entity_table and entity_col exist at anchor snapshot.
            let table_ok = if let Ok(t) = world.schema.table(&raw.entity_table) {
                if !t.exists_at(anchor) {
                    errors.push(format!(
                        "{label}: entity_table '{}' does not exist at anchor {}",
                        raw.entity_table,
                        anchor.to_iso()
                    ));
                    false
                } else if t.column(&raw.entity_col).is_err() {
                    errors.push(format!(
                        "{label}: entity_col '{}' not found in table '{}'",
                        raw.entity_col, raw.entity_table
                    ));
                    false
                } else {
                    true
                }
            } else {
                errors.push(format!("{label}: unknown entity_table '{}'", raw.entity_table));
                false
            };

            let timedelta = format_timedelta(raw.horizon_days.max(1.0));
            let mut validated_rows = 0usize;
            let mut baselines: Option<BaselineScores> = None;

            // Live dry-run of the SQL template at a historical test anchor `anchor - horizon_days`
            // (so both pre-anchor history and `(t, t + timedelta]` exist inside `main`).
            if table_ok && sql_ok {
                let test_anchor = anchor.plus_days(-raw.horizon_days);
                let probe_sql = wrap_template_for_probe(sql_trimmed, &timedelta, test_anchor);
                match sql.execute(snapshots, &probe_sql, self.config.max_sql_rows) {
                    Ok(res) => {
                        let expected_cols =
                            [raw.time_col.as_str(), raw.entity_col.as_str(), raw.target_col.as_str()];
                        if res.columns.len() != 3 {
                            errors.push(format!(
                                "{label}: sql must return exactly 3 columns {:?}, got {:?}",
                                expected_cols, res.columns
                            ));
                        } else if !expected_cols
                            .iter()
                            .all(|c| res.columns.iter().any(|got| got.eq_ignore_ascii_case(c)))
                        {
                            errors.push(format!(
                                "{label}: sql returned columns {:?}, expected {:?}",
                                res.columns, expected_cols
                            ));
                        }
                        if res.rows.iter().any(|r| r.iter().any(Json::is_null)) {
                            errors.push(format!("{label}: sql returned NULL values in dry-run"));
                        }
                        validated_rows = res.total_rows;
                        if validated_rows < self.config.min_validated_rows {
                            errors.push(format!(
                                "{label}: sql returned only {validated_rows} row(s) at test \
                                 anchor {} (min {})",
                                test_anchor.to_iso(),
                                self.config.min_validated_rows
                            ));
                        }
                        match self.measure_baselines(world, snapshots, anchor, sql, &raw, &timedelta) {
                            Ok(scores) => {
                                let cfg = &self.config;
                                errors.extend(
                                    assess_baselines(
                                        raw.subtype,
                                        &scores,
                                        cfg.min_baseline_pairs,
                                        cfg.easy_error_fraction,
                                    )
                                    .into_iter()
                                    .map(|reason| format!("{label}: {reason}")),
                                );
                                baselines = Some(scores);
                            }
                            Err(e) => {
                                errors.push(format!("{label}: baseline validation failed: {e}"));
                            }
                        }
                    }
                    Err(e) => {
                        errors.push(format!("{label}: sql dry-run failed: {e}"));
                    }
                }
            }

            validated.push(ForecastTaskProposal {
                task_id: format!("fc_{:03}", idx + 1),
                name: raw.name,
                kind: "forecast".to_owned(),
                task_type: raw.subtype.task_type().to_owned(),
                description: raw.description.trim().to_owned(),
                subtype: raw.subtype,
                label_family: raw.label_family.trim().to_owned(),
                entity_table: raw.entity_table,
                entity_col: raw.entity_col,
                target_col: raw.target_col,
                time_col: raw.time_col,
                timedelta,
                horizon_days: raw.horizon_days,
                sql: sql_trimmed.to_owned(),
                validated_rows,
                baselines,
                tags: raw.tags,
            });
        }

        if !errors.is_empty() {
            return Err(errors);
        }
        Ok(validated)
    }
}

/// SQL that evaluates the template at `anchor - k * timedelta` for `k = 1..=n_anchors + 1` and
/// returns one aggregate row over the persistence pairs `(label at t, label at t - timedelta)`
/// for the same entity, plus the errors of last-value persistence and of the pooled mean.
///
/// The aggregation happens in SQL so the result is always one row and the executor's row cap
/// never truncates it. Pairs exist only for anchors `1..=n_anchors`, so the oldest anchor serves
/// purely as the previous window.
#[must_use]
fn baseline_probe_sql(
    raw: &RawForecastProposal,
    timedelta: &str,
    anchor: crate::time::Ts,
    n_anchors: usize,
) -> String {
    let body = raw.sql.replace("{timedelta}", timedelta);
    let body = body.trim().trim_end_matches(';').trim_end();
    let (persist_expr, clim_expr) = match raw.subtype {
        ForecastSubtype::Binary => ("(y - y_prev) * (y - y_prev)", "(y - m) * (y - m)"),
        _ => ("ABS(y - y_prev)", "ABS(y - m)"),
    };
    let (tc, ec, gc) =
        (quote_ident(&raw.time_col), quote_ident(&raw.entity_col), quote_ident(&raw.target_col));
    let iso = anchor.to_iso();
    let k_max = n_anchors + 1;
    format!(
        "/* simhouse_baseline_probe */\n\
         WITH timestamps AS (\n\
           SELECT CAST('{iso}' AS TIMESTAMPTZ) - INTERVAL '{timedelta}' * g.k AS timestamp\n\
           FROM generate_series(1, {k_max}) AS g(k)\n\
         ),\n\
         lbl_src AS (\n{body}\n),\n\
         lbl AS (\n\
           SELECT CAST({tc} AS TIMESTAMPTZ) AS ts, {ec} AS e, CAST({gc} AS DOUBLE) AS y FROM lbl_src\n\
         ),\n\
         pairs AS (\n\
           SELECT c.y AS y, p.y AS y_prev\n\
           FROM lbl c\n\
           JOIN lbl p ON p.e = c.e AND p.ts = c.ts - INTERVAL '{timedelta}'\n\
         ),\n\
         stats AS (SELECT AVG(y) AS m FROM pairs)\n\
         SELECT COUNT(*) AS n_pairs, AVG(y) AS mean_y, STDDEV_POP(y) AS sd_y,\n\
                AVG(ABS(y)) AS mean_abs_y,\n\
                AVG({persist_expr}) AS persistence_error,\n\
                AVG({clim_expr}) AS climatology_error\n\
         FROM pairs CROSS JOIN stats"
    )
}

/// Parse the single aggregate row produced by [`baseline_probe_sql`].
fn parse_baseline_row(res: &SqlQueryResult) -> std::result::Result<BaselineScores, String> {
    let row = res.rows.first().ok_or_else(|| "baseline probe returned no rows".to_owned())?;
    let field = |name: &str| -> Option<f64> {
        let idx = res.columns.iter().position(|c| c.eq_ignore_ascii_case(name))?;
        row.get(idx)?.as_f64()
    };
    let n_pairs = field("n_pairs").unwrap_or(0.0);
    if n_pairs < 1.0 {
        return Err("no (anchor, entity) label pairs to score persistence on".to_owned());
    }
    let need = |name: &str| -> std::result::Result<f64, String> {
        field(name)
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("baseline probe returned NULL for `{name}`"))
    };
    Ok(BaselineScores {
        n_pairs: n_pairs as usize,
        mean_y: need("mean_y")?,
        sd_y: need("sd_y")?,
        mean_abs_y: need("mean_abs_y")?,
        persistence_error: need("persistence_error")?,
        climatology_error: need("climatology_error")?,
    })
}

/// Reasons a template is trivially solved by a baseline (empty when the task is non-trivial).
#[must_use]
pub fn assess_baselines(
    subtype: ForecastSubtype,
    s: &BaselineScores,
    min_pairs: usize,
    easy_fraction: f64,
) -> Vec<String> {
    if s.n_pairs < min_pairs {
        return vec![format!(
            "baseline validation found only {} persisted label pair(s) (min {min_pairs}); the \
             target needs more repeated history to evaluate",
            s.n_pairs
        )];
    }
    if !s.sd_y.is_finite() || s.sd_y <= 0.0 {
        return vec![
            "label has no variation across entities or anchors, so there is nothing to forecast".to_owned(),
        ];
    }
    let mut reasons = Vec::new();
    if subtype == ForecastSubtype::Binary {
        let majority = s.mean_y.max(1.0 - s.mean_y);
        if majority >= 1.0 - easy_fraction {
            reasons.push(format!(
                "predicting the majority class is already right {:.1}% of the time (base rate \
                 {:.1}%); choose a target with a less lopsided outcome",
                majority * 100.0,
                s.mean_y * 100.0
            ));
        }
        if s.persistence_error <= easy_fraction {
            reasons.push(format!(
                "last-value persistence is right {:.1}% of the time, so the previous window already \
                 answers this task; choose a target that recent history cannot answer on its own",
                (1.0 - s.persistence_error) * 100.0
            ));
        }
    } else {
        let scale = s.mean_abs_y;
        if s.persistence_error <= easy_fraction * scale {
            reasons.push(format!(
                "last-value persistence has mean absolute error {:.3} on labels averaging {:.3} in \
                 magnitude, so the previous window already answers this task",
                s.persistence_error, scale
            ));
        }
        if s.climatology_error <= easy_fraction * scale {
            reasons.push(format!(
                "the pooled mean has mean absolute error {:.3} on labels averaging {:.3} in \
                 magnitude, so the label barely varies",
                s.climatology_error, scale
            ));
        }
    }
    reasons
}

/// Bind `timestamps(timestamp)` to a single historical `test_anchor` and substitute `{timedelta}`
/// so the template can be dry-run inside the agent's read-only `DuckDB` snapshot session.
fn wrap_template_for_probe(template: &str, timedelta: &str, test_anchor: crate::time::Ts) -> String {
    let rendered = template.replace("{timedelta}", timedelta);
    let trimmed = rendered.trim().trim_end_matches(';');
    let anchor_cte =
        format!("timestamps AS (SELECT CAST('{}' AS TIMESTAMPTZ) AS timestamp)", test_anchor.to_iso());
    // If the template already starts with `WITH `, prepend `timestamps AS (...)` as the first CTE.
    let upper = trimmed.to_ascii_uppercase();
    if let Some(rest) = upper.strip_prefix("WITH RECURSIVE ") {
        let orig_rest = &trimmed[trimmed.len() - rest.len()..];
        format!("WITH RECURSIVE {anchor_cte}, {orig_rest}")
    } else if let Some(rest) = upper.strip_prefix("WITH ") {
        let orig_rest = &trimmed[trimmed.len() - rest.len()..];
        format!("WITH {anchor_cte}, {orig_rest}")
    } else {
        format!("WITH {anchor_cte} {trimmed}")
    }
}

fn is_kebab_case(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('-')
        && !s.ends_with('-')
        && s.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binary(mean_y: f64, persistence_error: f64) -> BaselineScores {
        BaselineScores {
            n_pairs: 200,
            mean_y,
            sd_y: (mean_y * (1.0 - mean_y)).sqrt(),
            mean_abs_y: mean_y,
            persistence_error,
            climatology_error: mean_y * (1.0 - mean_y),
        }
    }

    fn regression(scale: f64, persistence_error: f64, climatology_error: f64) -> BaselineScores {
        BaselineScores {
            n_pairs: 200,
            mean_y: scale,
            sd_y: scale,
            mean_abs_y: scale,
            persistence_error,
            climatology_error,
        }
    }

    #[test]
    fn balanced_binary_task_that_history_cannot_solve_passes() {
        let s = binary(0.5, 0.4);
        assert!(assess_baselines(ForecastSubtype::Binary, &s, 10, 0.05).is_empty());
    }

    #[test]
    fn binary_task_that_persistence_solves_is_rejected() {
        let s = binary(0.5, 0.02);
        let reasons = assess_baselines(ForecastSubtype::Binary, &s, 10, 0.05);
        assert_eq!(reasons.len(), 1);
        assert!(reasons[0].contains("last-value persistence"), "{reasons:?}");
    }

    #[test]
    fn lopsided_binary_task_is_rejected_by_majority_class() {
        let s = binary(0.97, 0.2);
        let reasons = assess_baselines(ForecastSubtype::Binary, &s, 10, 0.05);
        assert!(reasons.iter().any(|r| r.contains("majority class")), "{reasons:?}");
    }

    #[test]
    fn constant_label_is_rejected() {
        let mut s = binary(0.5, 0.4);
        s.sd_y = 0.0;
        let reasons = assess_baselines(ForecastSubtype::Binary, &s, 10, 0.05);
        assert!(reasons[0].contains("no variation"), "{reasons:?}");
    }

    #[test]
    fn too_few_pairs_is_rejected() {
        let mut s = binary(0.5, 0.4);
        s.n_pairs = 3;
        let reasons = assess_baselines(ForecastSubtype::Binary, &s, 10, 0.05);
        assert!(reasons[0].contains("only 3 persisted"), "{reasons:?}");
    }

    #[test]
    fn regression_scale_relative_thresholds_apply() {
        // Mean |y| = 10; 5% tolerance means 0.5.
        let good = regression(10.0, 3.0, 4.0);
        assert!(assess_baselines(ForecastSubtype::Real, &good, 10, 0.05).is_empty());

        let persistence_solves = regression(10.0, 0.4, 4.0);
        let reasons = assess_baselines(ForecastSubtype::Real, &persistence_solves, 10, 0.05);
        assert!(reasons.iter().any(|r| r.contains("last-value persistence")), "{reasons:?}");

        let barely_varies = regression(10.0, 3.0, 0.4);
        let reasons = assess_baselines(ForecastSubtype::Count, &barely_varies, 10, 0.05);
        assert!(reasons.iter().any(|r| r.contains("barely varies")), "{reasons:?}");
    }

    fn raw_template(subtype: ForecastSubtype, sql: &str) -> RawForecastProposal {
        RawForecastProposal {
            name: "t".to_owned(),
            description: "d".to_owned(),
            subtype,
            label_family: "churn".to_owned(),
            entity_table: "e".to_owned(),
            entity_col: "entity_id".to_owned(),
            target_col: "y_col".to_owned(),
            time_col: "date".to_owned(),
            horizon_days: 14.0,
            sql: sql.to_owned(),
            tags: Vec::new(),
        }
    }

    #[test]
    fn baseline_probe_substitutes_timedelta_and_quotes_identifiers() {
        let raw = raw_template(
            ForecastSubtype::Binary,
            "WITH c AS (SELECT t.timestamp AS ts, 1 AS entity_id, 1 AS y_col FROM timestamps t \
             WHERE t.timestamp + INTERVAL '{timedelta}' > t.timestamp);",
        );
        let anchor = crate::time::Ts::parse("2024-03-01T00:00:00Z").expect("parse anchor");
        let sql = baseline_probe_sql(&raw, "14 days 00:00:00", anchor, 2);
        assert!(sql.starts_with("/* simhouse_baseline_probe */"));
        assert!(!sql.contains("{timedelta}"));
        assert!(sql.contains("INTERVAL '14 days 00:00:00' * g.k"));
        assert!(sql.contains("generate_series(1, 3)"));
        assert!(sql.contains("CAST(\"date\" AS TIMESTAMPTZ)"));
        assert!(sql.contains("\"entity_id\" AS e"));
        assert!(sql.contains("(y - y_prev) * (y - y_prev)"));
        // Trailing semicolon must not leak into the CTE body.
        assert!(!sql.contains(";\n),"));
    }
}
