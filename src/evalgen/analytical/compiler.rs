//! Deterministic Narrative-IR → Non-Leading Business KPI Eval Compiler (single-snapshot mode).
//!
//! Generates **families of realistic stakeholder KPIs** for each fired IR beat (and multi-beat
//! compositions) that **silently hit the planted traps** without leading the witness. Every
//! emitted task is live-executed against `main` (`DuckDB`, UTC) and verified to fail under
//! `naive_sql` (`naive_sql != gold_sql`).

use std::collections::{BTreeMap, BTreeSet};

use super::grade::compare_dataframes;
use super::{AnalyticalTaskProposal, ColumnRoleSpec, OutputContract, TaskStyle};
use crate::error::{Error, Result};
use crate::evalgen::harness::{SnapshotMount, SqlExecutor};
use crate::narrative::{
    IngestOp, Intervention, JoinOp, LifecycleOp, NarrativeBeat, NarrativeTimeline, Selector, WarehouseOp,
    WorldOp,
};
use crate::store::schema::{Column, ColumnType, Table};
use crate::store::world::World;
use crate::time::Ts;

/// Configuration for deterministic IR-to-analytical task compilation.
#[derive(Clone, Debug)]
pub struct IrTaskGenConfig {
    pub max_tasks: usize,
    pub max_gold_rows: usize,
}

impl Default for IrTaskGenConfig {
    fn default() -> Self {
        IrTaskGenConfig { max_tasks: 16, max_gold_rows: 200 }
    }
}

/// Output of [`compile_ir_analytical_tasks`].
#[derive(Clone, Debug)]
pub struct IrTaskGenOutcome {
    pub tasks: Vec<AnalyticalTaskProposal>,
    pub skipped_reasons: Vec<String>,
}

#[derive(Clone, Copy)]
enum AggOp {
    Avg,
    Sum,
}

impl AggOp {
    fn sql_fn(self) -> &'static str {
        match self {
            AggOp::Avg => "AVG",
            AggOp::Sum => "SUM",
        }
    }

    fn role(self) -> &'static str {
        match self {
            AggOp::Avg => "avg_value",
            AggOp::Sum => "total_value",
        }
    }

    fn word(self) -> &'static str {
        match self {
            AggOp::Avg => "average",
            AggOp::Sum => "total",
        }
    }

    fn suffix(self) -> &'static str {
        match self {
            AggOp::Avg => "monthly_avg",
            AggOp::Sum => "monthly_sum",
        }
    }

    fn atol(self) -> f64 {
        match self {
            AggOp::Avg => 0.05,
            AggOp::Sum => 1.0,
        }
    }
}

struct MonthlySource<'a> {
    cte: &'a str,
    from: &'a str,
    ts_col: &'a str,
    expr: &'a str,
    where_clause: &'a str,
}

impl MonthlySource<'_> {
    fn select_sql(&self, metric_projection: &str) -> String {
        let prefix = if self.cte.is_empty() { String::new() } else { format!("{} ", self.cte) };
        let filter = if self.where_clause.is_empty() {
            String::new()
        } else {
            format!(" WHERE {}", self.where_clause)
        };
        format!(
            "{prefix}SELECT date_trunc('month', {})::DATE AS month, {metric_projection} \
             FROM {}{filter} GROUP BY 1 ORDER BY 1",
            self.ts_col, self.from
        )
    }

    fn to_agg_sql(&self, op: AggOp) -> String {
        self.select_sql(&format!("ROUND({}({}), 2) AS {}", op.sql_fn(), self.expr, op.role()))
    }

    fn to_count_sql(&self) -> String {
        self.select_sql("COUNT(*) AS record_count")
    }

    fn to_extremum_month_sql(&self, metric_expr: &str, highest: bool, limit: usize) -> String {
        let prefix = if self.cte.is_empty() { String::new() } else { format!("{} ", self.cte) };
        let filter = if self.where_clause.is_empty() {
            String::new()
        } else {
            format!(" WHERE {}", self.where_clause)
        };
        let dir = if highest { "DESC" } else { "ASC" };
        if limit == 1 {
            format!(
                "{prefix}SELECT date_trunc('month', {})::DATE AS month \
                 FROM {}{filter} GROUP BY 1 ORDER BY {metric_expr} {dir}, 1 ASC LIMIT 1",
                self.ts_col, self.from
            )
        } else {
            format!(
                "{prefix}SELECT date_trunc('month', {})::DATE AS month, ({metric_expr})::DOUBLE AS metric_val \
                 FROM {}{filter} GROUP BY 1 ORDER BY 2 {dir}, 1 ASC LIMIT {limit}",
                self.ts_col, self.from
            )
        }
    }
}

/// Shared read-only compilation context passed to every KPI family generator.
struct IrCtx<'a> {
    world: &'a World,
    snapshots: &'a [SnapshotMount],
    latest: &'a SnapshotMount,
    snap_ids: Vec<String>,
    anchor: Ts,
    start_day: String,
    anchor_day: String,
    sql: &'a dyn SqlExecutor,
    config: &'a IrTaskGenConfig,
}

impl<'a> IrCtx<'a> {
    fn find_table(&self, name: &str) -> Option<&'a Table> {
        self.world.schema.tables.iter().find(|t| t.name == name)
    }

    fn has_table(&self, name: &str) -> bool {
        self.latest.dir.join(format!("{name}.parquet")).exists()
    }

    fn live_timed_table(&self, name: &str) -> Option<(&'a Table, &'a str)> {
        if !self.has_table(name) {
            return None;
        }
        let tbl = self.find_table(name)?;
        Some((tbl, tbl.time_col.as_deref()?))
    }

    fn beat_window(&self, beat: &NarrativeBeat, duration_days: f64) -> (String, String) {
        (
            self.world.start().plus_days(beat.day).to_iso(),
            self.world.start().plus_days(beat.day + duration_days).to_iso(),
        )
    }

    /// Execute `gold_sql`, verify every `naive_queries` fails `compare_dataframes`, and build
    /// the resulting [`AnalyticalTaskProposal`].
    #[allow(clippy::too_many_arguments)]
    fn try_emit(
        &self,
        dedup_key: String,
        question: String,
        gold_sql: String,
        naive_queries: &[&str],
        contract: OutputContract,
        elicited_beat_ids: Vec<String>,
        intervention_types: Vec<String>,
    ) -> std::result::Result<(String, AnalyticalTaskProposal), String> {
        let gold_df = execute_and_check_gold(
            self.sql,
            self.snapshots,
            &gold_sql,
            &contract,
            self.config.max_gold_rows,
        )?;
        for &naive in naive_queries {
            if !naive_fails_trap(self.sql, self.snapshots, naive, &gold_df, &contract) {
                return Err("naive query already matched gold".to_owned());
            }
        }
        let trap_count = elicited_beat_ids.len().max(1);
        Ok((
            dedup_key,
            AnalyticalTaskProposal {
                task_id: String::new(),
                task_style: TaskStyle::KpiRollup,
                snapshot_ids: self.snap_ids.clone(),
                anchor: self.anchor,
                question,
                canonical_question: None,
                output_contract: contract,
                gold_sql,
                gold_row_count: gold_df.total_rows,
                gold_columns: gold_df.columns,
                elicited_beat_ids,
                intervention_types,
                trap_count,
            },
        ))
    }

    /// Emit a 1-row investigative (pure hidden-information) winner query after verifying:
    /// 1. The top-1 winner is strictly unique (not tied with #2), so there is zero tie-breaking
    ///    ambiguity.
    /// 2. Every naive query picks a strictly different winner (`compare_dataframes` fails).
    #[allow(clippy::too_many_arguments)]
    fn try_emit_investigative(
        &self,
        dedup_key: String,
        question: String,
        gold_sql: String,
        tie_check_sql: &str,
        naive_queries: &[&str],
        contract: OutputContract,
        elicited_beat_ids: Vec<String>,
        intervention_types: Vec<String>,
    ) -> std::result::Result<(String, AnalyticalTaskProposal), String> {
        if !has_unique_top_winner(self.sql, self.snapshots, tie_check_sql) {
            return Err("top winner is tied or missing".to_owned());
        }
        let (key, mut task) = self.try_emit(
            dedup_key,
            question,
            gold_sql,
            naive_queries,
            contract,
            elicited_beat_ids,
            intervention_types,
        )?;
        task.task_style = TaskStyle::Investigative;
        Ok((key, task))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_extremum_month(
        &self,
        dedup_key: String,
        metric_phrase: &str,
        concept: &str,
        highest: bool,
        metric_expr_gold: &str,
        metric_expr_naive: &str,
        gold: &MonthlySource<'_>,
        naive: &MonthlySource<'_>,
        beat_id: &str,
        iv_type: &str,
    ) -> std::result::Result<(String, AnalyticalTaskProposal), String> {
        let superlative = if highest { "highest" } else { "lowest" };
        let question = format!("Which calendar month had the {superlative} {metric_phrase} for {concept}?");
        let gold_sql = gold.to_extremum_month_sql(metric_expr_gold, highest, 1);
        let tie_check_sql = gold.to_extremum_month_sql(metric_expr_gold, highest, 2);
        let naive_sql = naive.to_extremum_month_sql(metric_expr_naive, highest, 1);
        self.try_emit_investigative(
            dedup_key,
            question,
            gold_sql,
            &tie_check_sql,
            &[&naive_sql],
            single_winner_contract("month", "date", "first day of the winning UTC calendar month"),
            vec![beat_id.to_owned()],
            vec![iv_type.to_owned()],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_monthly_count(
        &self,
        dedup_key: String,
        question: String,
        desc: &str,
        gold: &MonthlySource<'_>,
        naive: &MonthlySource<'_>,
        beat_id: &str,
        iv_type: &str,
    ) -> std::result::Result<(String, AnalyticalTaskProposal), String> {
        let naive_sql = naive.to_count_sql();
        self.try_emit(
            dedup_key,
            question,
            gold.to_count_sql(),
            &[&naive_sql],
            monthly_int_contract("record_count", desc),
            vec![beat_id.to_owned()],
            vec![iv_type.to_owned()],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_monthly_agg(
        &self,
        dedup_key: String,
        op: AggOp,
        concept: &str,
        col_phrase: &str,
        extra_clause: &str,
        atol: f64,
        gold: &MonthlySource<'_>,
        naive: &MonthlySource<'_>,
        beat_id: &str,
        iv_type: &str,
    ) -> std::result::Result<(String, AnalyticalTaskProposal), String> {
        let word = op.word();
        let naive_sql = naive.to_agg_sql(op);
        let extra = extra_clause.trim();
        let question = if extra.is_empty() {
            format!(
                "What was the monthly {word} {col_phrase} for {concept} from {} through {} (UTC)?",
                self.start_day, self.anchor_day
            )
        } else {
            format!(
                "What was the monthly {word} {col_phrase} for {concept} from {} through {} (UTC)? {extra}",
                self.start_day, self.anchor_day
            )
        };
        self.try_emit(
            dedup_key,
            question,
            gold.to_agg_sql(op),
            &[&naive_sql],
            monthly_float_contract(op.role(), &format!("monthly {word}"), 1e-2, atol),
            vec![beat_id.to_owned()],
            vec![iv_type.to_owned()],
        )
    }
}

/// Canonical unit-scale incident indexed by table for multi-beat KPI composition.
#[derive(Clone, Debug)]
struct ScaleIncidentInfo {
    beat_id: String,
    col: String,
    start_iso: String,
    end_iso: String,
    multiplier: f64,
}

/// Active table migration (`from_table -> to_table`) indexed by table name so single-table traps
/// (like scale incidents) compose cleanly with migrations instead of dropping post-cutover rows.
#[derive(Clone, Debug)]
struct MigrationInfo {
    beat_id: String,
    from_table: String,
    to_table: String,
}

#[derive(Clone, Debug)]
struct SentinelInfo {
    beat_id: String,
    col: String,
    sentinel_value: f64,
}

#[derive(Clone, Debug)]
struct CatRenameInfo {
    beat_id: String,
    col: String,
    old_label: String,
    new_label: String,
}

#[derive(Clone, Debug)]
struct TestLeakInfo {
    beat_id: String,
    col: String,
    prefix: String,
}

#[derive(Clone, Debug)]
struct InactiveParentFkInfo {
    beat_id: String,
    fk_col: String,
    parent_table: String,
    parent_pk: String,
}

#[derive(Clone, Debug)]
struct ReversalInfo {
    beat_id: String,
    amount_col: String,
}

/// Per-table index of all fired warehouse management traps for multi-trap composition.
#[derive(Clone, Debug, Default)]
struct TableTraps {
    scales: Vec<ScaleIncidentInfo>,
    sentinels: Vec<SentinelInfo>,
    cat_renames: Vec<CatRenameInfo>,
    dup_beat_id: Option<String>,
    test_leaks: Vec<TestLeakInfo>,
    inactive_parent_fks: Vec<InactiveParentFkInfo>,
    reversals: Vec<ReversalInfo>,
    migration: Option<MigrationInfo>,
}

impl TableTraps {
    fn distinct_trap_count(&self) -> usize {
        usize::from(!self.scales.is_empty())
            + usize::from(!self.sentinels.is_empty())
            + usize::from(!self.cat_renames.is_empty())
            + usize::from(self.dup_beat_id.is_some())
            + usize::from(!self.test_leaks.is_empty())
            + usize::from(!self.inactive_parent_fks.is_empty())
            + usize::from(!self.reversals.is_empty())
            + usize::from(self.migration.is_some())
    }
}

/// Cleaned table CTE + provenance produced by composing all active warehouse traps on `table`.
struct CleanedTableView {
    cte_sql: String,
    from_name: String,
    time_col: String,
    elicited_beat_ids: Vec<String>,
    intervention_types: Vec<String>,
}

fn push_provenance(beat_ids: &mut Vec<String>, iv_types: &mut Vec<String>, bid: &str, kind: &str) {
    if !beat_ids.iter().any(|b| b == bid) {
        beat_ids.push(bid.to_owned());
    }
    if !iv_types.iter().any(|k| k == kind) {
        iv_types.push(kind.to_owned());
    }
}

/// Build cleaning CTEs for a single physical table (dedup, unit scaling, sentinels, category
/// renames, test-account leaks, inactive-parent ghosts, and negative reversal rows).
fn build_single_table_ctes(
    ctx: &IrCtx<'_>,
    table: &str,
    traps_by_table: &BTreeMap<String, TableTraps>,
    tag: &str,
    ctes: &mut Vec<String>,
    beat_ids: &mut Vec<String>,
    iv_types: &mut Vec<String>,
) -> Option<(String, String)> {
    let (tbl, time_col) = ctx.live_timed_table(table)?;
    let traps = traps_by_table.get(table);

    let non_pk_cols: Vec<&str> = tbl
        .columns
        .iter()
        .filter(|c| c.name != tbl.pkey)
        .map(|c| c.name.as_str())
        .collect();
    let mut cur_src = table.to_owned();

    if let Some(dup_bid) = traps.and_then(|tr| tr.dup_beat_id.as_deref())
        && !non_pk_cols.is_empty()
    {
        push_provenance(beat_ids, iv_types, dup_bid, "duplicate_row");
        let part = non_pk_cols.join(", ");
        let dedup_name = format!("__dedup{tag}");
        ctes.push(format!(
            "{dedup_name} AS (SELECT * FROM {cur_src} QUALIFY ROW_NUMBER() OVER (PARTITION BY {part} ORDER BY {}) = 1)",
            tbl.pkey
        ));
        cur_src = dedup_name;
    }

    let mut col_exprs: Vec<String> = Vec::new();
    let mut needs_norm = false;
    for col in &tbl.columns {
        let mut expr = format!("src.{}", col.name);
        if let Some(tr) = traps {
            for sc in tr.scales.iter().filter(|s| s.col == col.name) {
                needs_norm = true;
                let kind = if (sc.multiplier + 1.0).abs() < 1e-6 { "sign_flip" } else { "scale_value" };
                push_provenance(beat_ids, iv_types, &sc.beat_id, kind);
                expr = format!(
                    "CASE WHEN src.{time_col} >= TIMESTAMP '{}' AND src.{time_col} < TIMESTAMP '{}' THEN ({expr})::DOUBLE / {} ELSE ({expr})::DOUBLE END",
                    sc.start_iso, sc.end_iso, sc.multiplier
                );
            }
            for sn in tr.sentinels.iter().filter(|s| s.col == col.name) {
                needs_norm = true;
                push_provenance(beat_ids, iv_types, &sn.beat_id, "sentinel_null");
                expr = format!("NULLIF({expr}, {})", sn.sentinel_value);
            }
            for cr in tr.cat_renames.iter().filter(|c| c.col == col.name) {
                needs_norm = true;
                push_provenance(beat_ids, iv_types, &cr.beat_id, "rename_category");
                expr = format!(
                    "CASE WHEN {expr} = '{}' THEN '{}' ELSE {expr} END",
                    sql_escape(&cr.new_label),
                    sql_escape(&cr.old_label)
                );
            }
        }
        col_exprs.push(format!("{expr} AS {}", col.name));
    }

    let mut joins: Vec<String> = Vec::new();
    let mut wheres: Vec<String> = Vec::new();
    if let Some(tr) = traps {
        for rev in &tr.reversals {
            if tbl.columns.iter().any(|c| c.name == rev.amount_col) {
                push_provenance(beat_ids, iv_types, &rev.beat_id, "reversal_burst");
                wheres.push(format!("(src.{} IS NULL OR src.{} > 0)", rev.amount_col, rev.amount_col));
            }
        }
        for tl in &tr.test_leaks {
            push_provenance(beat_ids, iv_types, &tl.beat_id, "leak_test_accounts");
            wheres.push(format!(
                "(src.{} IS NULL OR src.{} NOT LIKE '{}\\_%' ESCAPE '\\')",
                tl.col,
                tl.col,
                sql_escape(&tl.prefix)
            ));
        }
        for (i, ip) in tr.inactive_parent_fks.iter().enumerate() {
            if ctx.has_table(&ip.parent_table) {
                push_provenance(beat_ids, iv_types, &ip.beat_id, "inactive_parent_activity");
                let alias = format!("__ip{tag}_{i}");
                joins.push(format!(
                    "LEFT JOIN {} {alias} ON {alias}.{} = src.{}",
                    ip.parent_table, ip.parent_pk, ip.fk_col
                ));
                wheres.push(format!("({alias}.status IS NULL OR {alias}.status != 'inactive')"));
            }
        }
    }
    for (i, fk) in tbl.foreign_keys.iter().enumerate() {
        if let Some(p_traps) = traps_by_table.get(&fk.references)
            && !p_traps.test_leaks.is_empty()
            && let Some(parent) = ctx.find_table(&fk.references)
            && ctx.has_table(&fk.references)
        {
            let alias = format!("__ptl{tag}_{i}");
            joins.push(format!(
                "LEFT JOIN {} {alias} ON {alias}.{} = src.{}",
                parent.name, parent.pkey, fk.column
            ));
            for tl in &p_traps.test_leaks {
                push_provenance(beat_ids, iv_types, &tl.beat_id, "leak_test_accounts");
                wheres.push(format!(
                    "({alias}.{} IS NULL OR {alias}.{} NOT LIKE '{}\\_%' ESCAPE '\\')",
                    tl.col,
                    tl.col,
                    sql_escape(&tl.prefix)
                ));
            }
        }
    }

    if needs_norm || !wheres.is_empty() {
        let join_sql = if joins.is_empty() { String::new() } else { format!(" {}", joins.join(" ")) };
        let where_sql = if wheres.is_empty() {
            String::new()
        } else {
            format!(" WHERE {}", wheres.join(" AND "))
        };
        let clean_name = format!("__cleaned{tag}");
        ctes.push(format!(
            "{clean_name} AS (SELECT {} FROM {cur_src} src{join_sql}{where_sql})",
            col_exprs.join(", ")
        ));
        cur_src = clean_name;
    }

    Some((cur_src, time_col.to_owned()))
}

fn build_cleaned_table_view(
    ctx: &IrCtx<'_>,
    table: &str,
    traps_by_table: &BTreeMap<String, TableTraps>,
) -> Option<CleanedTableView> {
    build_cleaned_table_view_tagged(ctx, table, traps_by_table, "")
}

/// Build a cleaned CTE view for `table`, suffixing every internal CTE name with `ns` so two
/// views (e.g. numerator and denominator in a cross-table ratio) can share one `WITH` clause.
fn build_cleaned_table_view_tagged(
    ctx: &IrCtx<'_>,
    table: &str,
    traps_by_table: &BTreeMap<String, TableTraps>,
    ns: &str,
) -> Option<CleanedTableView> {
    let traps = traps_by_table.get(table);
    let mut ctes: Vec<String> = Vec::new();
    let mut beat_ids: Vec<String> = Vec::new();
    let mut iv_types: Vec<String> = Vec::new();

    // If `table` participates in a live migration (`from_table -> to_table`), stitch both cleaned
    // branches using exact `DualWriteMirror` deduplication so downstream queries never drop half
    // the timeline or double-count mirrored overlap rows.
    if let Some(mig) = traps.and_then(|tr| tr.migration.as_ref())
        && let Some((from_tbl, _)) = ctx.live_timed_table(&mig.from_table)
        && let Some((to_tbl, _)) = ctx.live_timed_table(&mig.to_table)
    {
        let old_tag = format!("{ns}_old");
        let new_tag = format!("{ns}_new");
        let (old_src, old_time) = build_single_table_ctes(
            ctx,
            &mig.from_table,
            traps_by_table,
            &old_tag,
            &mut ctes,
            &mut beat_ids,
            &mut iv_types,
        )?;
        let (new_src, new_time) = build_single_table_ctes(
            ctx,
            &mig.to_table,
            traps_by_table,
            &new_tag,
            &mut ctes,
            &mut beat_ids,
            &mut iv_types,
        )?;
        push_provenance(&mut beat_ids, &mut iv_types, &mig.beat_id, "migrate_table");

        let mut old_cols: Vec<String> = vec![format!("l.{old_time} AS {new_time}")];
        let mut new_cols: Vec<String> = vec![format!("r.{new_time}")];
        for tc in &to_tbl.columns {
            if tc.name == new_time || tc.name == to_tbl.pkey {
                continue;
            }
            if from_tbl.columns.iter().any(|fc| fc.name == tc.name && fc.dtype == tc.dtype) {
                old_cols.push(format!("l.{}", tc.name));
                new_cols.push(format!("r.{}", tc.name));
            }
        }
        // Match exact `DualWriteMirror` semantics: during the overlap window, `from_table` still
        // receives its own organic writes while mirrored rows from `to_table` share the exact
        // timestamp and shared parent FKs. Deduplicate mirrored rows via `NOT EXISTS`.
        let mut match_preds: Vec<String> = vec![format!("r.{new_time} = l.{old_time}")];
        for f_fk in &from_tbl.foreign_keys {
            if let Some(t_fk) = to_tbl.foreign_keys.iter().find(|tf| tf.references == f_fk.references) {
                match_preds.push(format!("r.{} IS NOT DISTINCT FROM l.{}", t_fk.column, f_fk.column));
            }
        }
        let union_name = format!("__mig_union{ns}");
        ctes.push(format!(
            "{union_name} AS (SELECT {} FROM {old_src} l \
             WHERE NOT EXISTS (SELECT 1 FROM {new_src} r WHERE {}) \
             UNION ALL SELECT {} FROM {new_src} r)",
            old_cols.join(", "),
            match_preds.join(" AND "),
            new_cols.join(", ")
        ));
        let cte_sql = format!("WITH {}", ctes.join(", "));
        return Some(CleanedTableView {
            cte_sql,
            from_name: union_name,
            time_col: new_time,
            elicited_beat_ids: beat_ids,
            intervention_types: iv_types,
        });
    }

    let (cur_src, time_col) =
        build_single_table_ctes(ctx, table, traps_by_table, ns, &mut ctes, &mut beat_ids, &mut iv_types)?;
    let cte_sql = if ctes.is_empty() { String::new() } else { format!("WITH {}", ctes.join(", ")) };
    Some(CleanedTableView {
        cte_sql,
        from_name: cur_src,
        time_col,
        elicited_beat_ids: beat_ids,
        intervention_types: iv_types,
    })
}

/// Compile fired narrative beats (up to `anchor`) into families of non-leading stakeholder KPIs
/// solvable strictly from the single current production snapshot (`main`).
pub fn compile_ir_analytical_tasks(
    world: &World,
    snapshots: &[SnapshotMount],
    sql: &dyn SqlExecutor,
    config: &IrTaskGenConfig,
) -> Result<IrTaskGenOutcome> {
    let Some(latest) = snapshots.last() else {
        return Err(Error::EvalGen("compile_ir_analytical_tasks requires at least one snapshot".to_owned()));
    };
    let Some(narrative_val) = world.manifest.config.get("narrative") else {
        return Ok(IrTaskGenOutcome {
            tasks: Vec::new(),
            skipped_reasons: vec!["world has no narrative timeline in manifest.config".to_owned()],
        });
    };
    let timeline: NarrativeTimeline = serde_json::from_value(narrative_val.clone())
        .map_err(|e| Error::EvalGen(format!("failed to parse narrative timeline IR: {e}")))?;

    let ctx = IrCtx {
        world,
        snapshots,
        latest,
        snap_ids: vec![latest.snap_id.clone()],
        anchor: latest.as_of,
        start_day: iso_date(world.start()),
        anchor_day: iso_date(latest.as_of),
        sql,
        config,
    };

    // Pre-index all fired warehouse traps per table for multi-trap composition and WorldOp tasks.
    let mut scale_by_table: BTreeMap<String, Vec<ScaleIncidentInfo>> = BTreeMap::new();
    let mut migrations_by_table: BTreeMap<String, MigrationInfo> = BTreeMap::new();
    let mut traps_by_table: BTreeMap<String, TableTraps> = BTreeMap::new();
    for beat in &timeline.beats {
        if world.start().plus_days(beat.day) > ctx.anchor {
            continue;
        }
        for iv in &beat.interventions {
            match iv {
                Intervention::Warehouse(WarehouseOp::IngestIncident {
                    table,
                    duration_days,
                    op,
                }) => match op {
                    IngestOp::ScaleValue { column: col, multiplier }
                        if (*multiplier + 1.0).abs() < 1e-6
                            || ((*multiplier - 1.0).abs() > 1e-6 && is_canonical_unit_factor(*multiplier)) =>
                    {
                        let (start_iso, end_iso) = ctx.beat_window(beat, duration_days.unwrap_or(14.0));
                        let info = ScaleIncidentInfo {
                            beat_id: beat.id.clone(),
                            col: col.clone(),
                            start_iso,
                            end_iso,
                            multiplier: *multiplier,
                        };
                        if (*multiplier + 1.0).abs() >= 1e-6 {
                            scale_by_table.entry(table.clone()).or_default().push(info.clone());
                        }
                        traps_by_table.entry(table.clone()).or_default().scales.push(info);
                    }
                    IngestOp::SentinelNull { column: col, sentinel_value, .. } => {
                        traps_by_table.entry(table.clone()).or_default().sentinels.push(SentinelInfo {
                            beat_id: beat.id.clone(),
                            col: col.clone(),
                            sentinel_value: *sentinel_value,
                        });
                    }
                    IngestOp::RenameCategory { column: col, old_label, new_label } => {
                        traps_by_table.entry(table.clone()).or_default().cat_renames.push(CatRenameInfo {
                            beat_id: beat.id.clone(),
                            col: col.clone(),
                            old_label: old_label.clone(),
                            new_label: new_label.clone(),
                        });
                    }
                    IngestOp::DuplicateRow { .. } => {
                        traps_by_table.entry(table.clone()).or_default().dup_beat_id = Some(beat.id.clone());
                    }
                    _ => {}
                },
                Intervention::Warehouse(WarehouseOp::LeakTestAccounts { table, column, prefix, .. }) => {
                    traps_by_table.entry(table.clone()).or_default().test_leaks.push(TestLeakInfo {
                        beat_id: beat.id.clone(),
                        col: column.clone(),
                        prefix: prefix.clone(),
                    });
                }
                Intervention::Warehouse(WarehouseOp::JoinIncident {
                    child_table,
                    fk_column,
                    op: JoinOp::InactiveParentActivity { .. },
                    ..
                }) => {
                    if let Some(child_t) = ctx.find_table(child_table)
                        && let Some(fk) = child_t.foreign_keys.iter().find(|f| f.column == *fk_column)
                        && let Some(parent_t) = ctx.find_table(&fk.references)
                    {
                        traps_by_table
                            .entry(child_table.clone())
                            .or_default()
                            .inactive_parent_fks
                            .push(InactiveParentFkInfo {
                                beat_id: beat.id.clone(),
                                fk_col: fk_column.clone(),
                                parent_table: parent_t.name.clone(),
                                parent_pk: parent_t.pkey.clone(),
                            });
                    }
                }
                Intervention::Warehouse(WarehouseOp::MigrateTable { from_table, to_table, .. }) => {
                    let info = MigrationInfo {
                        beat_id: beat.id.clone(),
                        from_table: from_table.clone(),
                        to_table: to_table.clone(),
                    };
                    migrations_by_table.insert(from_table.clone(), info.clone());
                    migrations_by_table.insert(to_table.clone(), info.clone());
                    traps_by_table.entry(from_table.clone()).or_default().migration = Some(info.clone());
                    traps_by_table.entry(to_table.clone()).or_default().migration = Some(info);
                }
                Intervention::World(WorldOp::ReversalBurst { table, amount_col, .. }) => {
                    traps_by_table.entry(table.clone()).or_default().reversals.push(ReversalInfo {
                        beat_id: beat.id.clone(),
                        amount_col: amount_col.clone(),
                    });
                }
                _ => {}
            }
        }
    }

    let mut candidates: Vec<AnalyticalTaskProposal> = Vec::new();
    let mut skipped_reasons = Vec::new();
    let mut seen_keys: BTreeSet<String> = BTreeSet::new();

    // 1. Composed multi-trap tasks (tables hit by >= 2 distinct traps simultaneously).
    for (key, task) in compile_composed_multitrap_tasks(&ctx, &traps_by_table, &mut skipped_reasons) {
        if seen_keys.insert(key) {
            candidates.push(task);
        }
    }

    // 1b. Compositional analytical query shapes (cross-table ratios/funnels, per-entity intensity,
    //     MoM % drops, H1/H2 share shifts, and point-in-time SCD-2 joins) over cleaned table views.
    for (key, task) in compile_shape_library(&ctx, &traps_by_table, &mut skipped_reasons) {
        if seen_keys.insert(key) {
            candidates.push(task);
        }
    }

    // 2. Per-beat World and Warehouse task families across the entire timeline.
    for beat in &timeline.beats {
        if world.start().plus_days(beat.day) > ctx.anchor {
            continue;
        }
        for iv in &beat.interventions {
            let batch = compile_intervention(
                &ctx,
                beat,
                iv,
                &scale_by_table,
                &migrations_by_table,
                &traps_by_table,
                &mut skipped_reasons,
            );
            for (key, task) in batch {
                if seen_keys.insert(key) {
                    candidates.push(task);
                }
            }
        }
    }

    // 3. Tier 1 schema-driven relational & maturation tasks (SCD-2 fan-out, nullable-FK drop-off,
    //    and right-censoring on unresolved pending activities).
    for (key, task) in compile_schema_relational_tasks(&ctx) {
        if seen_keys.insert(key) {
            candidates.push(task);
        }
    }

    let tasks = select_diverse_tasks(candidates, config.max_tasks);
    Ok(IrTaskGenOutcome { tasks, skipped_reasons })
}

/// Select up to `max_tasks` candidates, prioritizing composed multi-trap tasks (`trap_count >= 2`)
/// while diversifying across intervention types, narrative beats, and task styles.
fn select_diverse_tasks(
    candidates: Vec<AnalyticalTaskProposal>,
    max_tasks: usize,
) -> Vec<AnalyticalTaskProposal> {
    if max_tasks == 0 || candidates.is_empty() {
        return Vec::new();
    }
    // Collapse redundant tasks from overlapping families that target the exact same beat set,
    // task style, grain, and output columns (e.g. `composed_multitrap_count` vs `migrate:monthly_count`).
    let mut seen_shapes: BTreeSet<(Vec<String>, TaskStyle, String, Vec<String>)> = BTreeSet::new();
    let mut remaining: Vec<Option<AnalyticalTaskProposal>> = candidates
        .into_iter()
        .filter(|t| {
            let mut beats = t.elicited_beat_ids.clone();
            beats.sort();
            seen_shapes.insert((beats, t.task_style, t.output_contract.grain.clone(), t.gold_columns.clone()))
        })
        .map(Some)
        .collect();

    let mut selected: Vec<AnalyticalTaskProposal> = Vec::with_capacity(max_tasks.min(remaining.len()));
    let mut seen_iv_types: BTreeSet<String> = BTreeSet::new();
    let mut seen_beats: BTreeSet<String> = BTreeSet::new();
    let mut beat_set_counts: BTreeMap<Vec<String>, usize> = BTreeMap::new();
    let mut n_investigative: usize = 0;
    let mut n_rollup: usize = 0;

    while selected.len() < max_tasks {
        let mut best_idx: Option<usize> = None;
        let mut best_score: i64 = i64::MIN;

        for (idx, slot) in remaining.iter().enumerate() {
            let Some(task) = slot.as_ref() else { continue };
            let mut beat_key = task.elicited_beat_ids.clone();
            beat_key.sort();
            let same_beats = *beat_set_counts.get(&beat_key).unwrap_or(&0) as i64;

            let mut score: i64 = (task.trap_count as i64) * 90;
            let unseen_ivs =
                task.intervention_types.iter().filter(|iv| !seen_iv_types.contains(iv.as_str())).count();
            score += (unseen_ivs as i64) * 140;
            let unseen_beats =
                task.elicited_beat_ids.iter().filter(|b| !seen_beats.contains(b.as_str())).count();
            score += (unseen_beats as i64) * 70;
            score -= same_beats * 60;
            let wants_investigative = n_investigative <= n_rollup;
            if (task.task_style == TaskStyle::Investigative) == wants_investigative {
                score += 15;
            }
            if score > best_score {
                best_score = score;
                best_idx = Some(idx);
            }
        }

        let Some(idx) = best_idx else { break };
        let mut task = remaining[idx].take().expect("selected slot is Some");
        let mut beat_key = task.elicited_beat_ids.clone();
        beat_key.sort();
        *beat_set_counts.entry(beat_key).or_insert(0) += 1;
        for iv in &task.intervention_types {
            seen_iv_types.insert(iv.clone());
        }
        for b in &task.elicited_beat_ids {
            seen_beats.insert(b.clone());
        }
        if task.task_style == TaskStyle::Investigative {
            n_investigative += 1;
        } else {
            n_rollup += 1;
        }
        task.task_id = format!("ir_{:03}", selected.len() + 1);
        selected.push(task);
    }

    selected
}

fn compile_intervention(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    iv: &Intervention,
    scale_by_table: &BTreeMap<String, Vec<ScaleIncidentInfo>>,
    migrations_by_table: &BTreeMap<String, MigrationInfo>,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    match iv {
        Intervention::Warehouse(WarehouseOp::MigrateTable { from_table, to_table, .. }) => {
            compile_migrate_family(ctx, beat, from_table, to_table, traps_by_table, skipped)
        }
        Intervention::Warehouse(WarehouseOp::IngestIncident { table, duration_days, op }) => match op {
            IngestOp::ScaleValue { column, multiplier } if (*multiplier + 1.0).abs() < 1e-6 => {
                compile_sign_flip_family(ctx, beat, table, column, duration_days.unwrap_or(14.0), skipped)
            }
            IngestOp::ScaleValue { column, multiplier } if (*multiplier - 1.0).abs() > 1e-6 => {
                if is_canonical_unit_factor(*multiplier) {
                    compile_scale_family(
                        ctx,
                        beat,
                        table,
                        column,
                        duration_days.unwrap_or(14.0),
                        *multiplier,
                        migrations_by_table.get(table),
                        skipped,
                    )
                } else {
                    skipped.push(format!(
                        "{}: skipped scale_value '{table}.{column}' (non-canonical {multiplier})",
                        beat.id
                    ));
                    Vec::new()
                }
            }
            IngestOp::NullSpike { column, .. } => {
                let is_fk =
                    ctx.find_table(table).is_some_and(|t| t.foreign_keys.iter().any(|f| f.column == *column));
                if is_fk {
                    compile_fk_outage_family(ctx, beat, table, column, traps_by_table, skipped)
                } else {
                    Vec::new()
                }
            }
            IngestOp::DuplicateRow { .. } => compile_duplicate_burst_family(ctx, beat, table, skipped),
            IngestOp::SentinelNull { column, sentinel_value, .. } => {
                compile_sentinel_null_family(ctx, beat, table, column, *sentinel_value, skipped)
            }
            IngestOp::TzOffset { column, offset_hours } => compile_tz_offset_family(
                ctx,
                beat,
                table,
                column,
                *offset_hours,
                duration_days.unwrap_or(14.0),
                skipped,
            ),
            IngestOp::RenameCategory { column, old_label, new_label } => {
                compile_category_rename_family(ctx, beat, table, column, old_label, new_label, skipped)
            }
            IngestOp::ExtraLag { .. } | IngestOp::ScaleValue { .. } => Vec::new(),
        },
        Intervention::Warehouse(WarehouseOp::ChurnDim { table, .. }) => {
            compile_scd2_fanout_for_table(ctx, table, Some(&beat.id), "scd_churn_burst")
        }
        Intervention::Warehouse(WarehouseOp::BackfillTimestamp { table, column, .. }) => {
            compile_backfill_timestamp_family(ctx, beat, table, column, skipped)
        }
        Intervention::Warehouse(WarehouseOp::LeakTestAccounts { table, column, prefix, .. }) => {
            compile_test_account_leak_family(ctx, beat, table, column, prefix, skipped)
        }
        Intervention::Warehouse(WarehouseOp::JoinIncident { child_table, fk_column, op, .. }) => match op {
            JoinOp::OrphanFk { .. } | JoinOp::HardDeleteParent { .. } => {
                compile_fk_outage_family(ctx, beat, child_table, fk_column, traps_by_table, skipped)
            }
            JoinOp::InactiveParentActivity { .. } => {
                compile_inactive_parent_family(ctx, beat, child_table, fk_column, skipped)
            }
        },
        Intervention::Warehouse(WarehouseOp::LaunchTable { table, seed_rows })
            if seed_rows.unwrap_or(0) > 0 =>
        {
            compile_launch_organic_family(ctx, beat, table, skipped)
        }
        Intervention::World(world_op) => match world_op {
            WorldOp::MassLifecycle { table, action, .. } => match action {
                LifecycleOp::Deactivate | LifecycleOp::AnnounceDeactivate { .. } => {
                    compile_deactivation_family(ctx, beat, table, skipped)
                }
                LifecycleOp::RestateRecent { new_status, .. } => compile_net_revenue_composed_family(
                    ctx,
                    beat,
                    table,
                    new_status.as_deref(),
                    scale_by_table.get(table).map_or(&[], Vec::as_slice),
                    skipped,
                ),
                LifecycleOp::ShiftLevel { .. } => Vec::new(),
            },
            WorldOp::ReversalBurst { table, amount_col, .. } => {
                compile_reversal_burst_family(ctx, beat, table, amount_col, traps_by_table, skipped)
            }
            WorldOp::ShiftNode { table, node, selector, delta_z, .. } => compile_world_regime_shift_family(
                ctx,
                beat,
                table,
                node,
                selector,
                *delta_z,
                "shift_node",
                traps_by_table,
                skipped,
            ),
            WorldOp::PerturbEntities { table, selector, node_offsets, .. } => {
                if let Some((node, &delta_z)) = node_offsets.iter().next() {
                    compile_world_regime_shift_family(
                        ctx,
                        beat,
                        table,
                        node,
                        selector,
                        delta_z,
                        "perturb_entities",
                        traps_by_table,
                        skipped,
                    )
                } else {
                    Vec::new()
                }
            }
            WorldOp::ScaleRate { table, .. } => {
                compile_world_rate_surge_family(ctx, beat, table, "scale_rate", traps_by_table, skipped)
            }
            WorldOp::ShiftWorldFactor { factor, delta_z, .. } => {
                compile_world_macro_factor_family(ctx, beat, factor, *delta_z, traps_by_table, skipped)
            }
            WorldOp::CohortActivity { table, duration_days, .. } => {
                compile_world_cohort_burst_family(ctx, beat, table, *duration_days, traps_by_table, skipped)
            }
            WorldOp::ShiftEdge { table, target_node, source_scope, source_node, .. } => {
                compile_world_edge_shift_family(
                    ctx,
                    beat,
                    table,
                    target_node,
                    source_scope,
                    source_node,
                    traps_by_table,
                    skipped,
                )
            }
            WorldOp::CausalTrigger { source_table, target_table, delay_days, .. } => {
                compile_world_causal_cascade_family(
                    ctx,
                    beat,
                    source_table,
                    target_table,
                    *delay_days,
                    traps_by_table,
                    skipped,
                )
            }
            WorldOp::SpawnCohort { .. } | WorldOp::ShiftLinking { .. } => Vec::new(),
        },
        Intervention::Warehouse(_) => Vec::new(),
    }
}

fn compile_migrate_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    from_table: &str,
    to_table: &str,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let (Some(from_tbl), Some(to_tbl)) = (ctx.find_table(from_table), ctx.find_table(to_table)) else {
        return out;
    };
    let (Some(from_time), Some(to_time)) = (from_tbl.time_col.as_deref(), to_tbl.time_col.as_deref()) else {
        return out;
    };
    if !ctx.has_table(from_table) || !ctx.has_table(to_table) {
        skipped.push(format!("{}: migrate_table '{from_table}->{to_table}' missing table", beat.id));
        return out;
    }
    let Some(view) = build_cleaned_table_view(ctx, to_table, traps_by_table) else {
        return out;
    };

    let concept = humanize_table_name(to_table);
    let prefix = if view.cte_sql.is_empty() { String::new() } else { format!("{} ", view.cte_sql) };
    let from_v = &view.from_name;
    let v_time = &view.time_col;

    // Monthly count across the unified, cleaned migration view.
    let gold_monthly = format!(
        "{prefix}SELECT date_trunc('month', {v_time})::DATE AS month, COUNT(*) AS record_count \
         FROM {from_v} GROUP BY 1 ORDER BY 1"
    );
    let naive_v2_monthly = format!(
        "SELECT date_trunc('month', {to_time})::DATE AS month, COUNT(*) AS record_count \
         FROM {to_table} GROUP BY 1 ORDER BY 1"
    );
    let naive_union_monthly = format!(
        "WITH u AS (SELECT {from_time} AS ts FROM {from_table} UNION ALL SELECT {to_time} AS ts FROM {to_table}) \
         SELECT date_trunc('month', ts)::DATE AS month, COUNT(*) AS record_count FROM u GROUP BY 1 ORDER BY 1"
    );
    if let Ok(item) = ctx.try_emit(
        format!("migrate:monthly_count:{from_table}:{to_table}"),
        monthly_count_question(&concept, &ctx.start_day, &ctx.anchor_day),
        gold_monthly,
        &[&naive_v2_monthly, &naive_union_monthly],
        monthly_int_contract("record_count", "total records in that month"),
        view.elicited_beat_ids.clone(),
        view.intervention_types.clone(),
    ) {
        out.push(item);
    }

    // Investigative peak month across the unified, cleaned migration view.
    let tie_peak = format!(
        "{prefix}SELECT date_trunc('month', {v_time})::DATE AS month, COUNT(*)::DOUBLE AS m \
         FROM {from_v} GROUP BY 1 ORDER BY m DESC LIMIT 2"
    );
    let gold_peak = format!(
        "{prefix}SELECT date_trunc('month', {v_time})::DATE AS month \
         FROM {from_v} GROUP BY 1 ORDER BY COUNT(*) DESC, 1 ASC LIMIT 1"
    );
    let naive_v2_peak = format!(
        "SELECT date_trunc('month', {to_time})::DATE AS month \
         FROM {to_table} GROUP BY 1 ORDER BY COUNT(*) DESC, 1 ASC LIMIT 1"
    );
    let naive_union_peak = format!(
        "WITH u AS (SELECT {from_time} AS ts FROM {from_table} UNION ALL SELECT {to_time} AS ts FROM {to_table}) \
         SELECT date_trunc('month', ts)::DATE AS month FROM u GROUP BY 1 ORDER BY COUNT(*) DESC, 1 ASC LIMIT 1"
    );
    if let Ok(item) = ctx.try_emit_investigative(
        format!("migrate:peak_month:{from_table}:{to_table}"),
        format!("Which calendar month had the highest total volume for {concept}?"),
        gold_peak,
        &tie_peak,
        &[&naive_v2_peak, &naive_union_peak],
        single_winner_contract("month", "date", "first day of the winning UTC calendar month"),
        view.elicited_beat_ids.clone(),
        view.intervention_types.clone(),
    ) {
        out.push(item);
    }

    if let Some((parent, from_fk, to_fk, cat_col)) = find_shared_parent_category(ctx, from_tbl, to_tbl)
        && from_fk == to_fk
    {
        let (p_name, p_pk) = (&parent.name, &parent.pkey);
        let cat_phrase = humanize_column_name(cat_col);
        let parent_concept = humanize_table_name(p_name);
        let gold = format!(
            "{prefix}SELECT p.{cat_col} AS segment, COUNT(*) AS record_count \
             FROM {from_v} c JOIN {p_name} p ON p.{p_pk} = c.{to_fk} \
             WHERE p.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY 1"
        );
        let naive_v2 = format!(
            "SELECT p.{cat_col} AS segment, COUNT(*) AS record_count \
             FROM {to_table} c JOIN {p_name} p ON p.{p_pk} = c.{to_fk} \
             WHERE p.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY 1"
        );
        let naive_union = format!(
            "WITH combined AS (SELECT {from_fk} AS pid FROM {from_table} UNION ALL SELECT {to_fk} AS pid FROM {to_table}) \
             SELECT p.{cat_col} AS segment, COUNT(*) AS record_count \
             FROM combined c JOIN {p_name} p ON p.{p_pk} = c.pid \
             WHERE p.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY 1"
        );
        if let Ok(item) = ctx.try_emit(
            format!("migrate:by_segment:{from_table}:{to_table}:{cat_col}"),
            format!(
                "From {} through {} (UTC), how many total {concept} occurred for each \
                 {parent_concept} {cat_phrase}?",
                ctx.start_day, ctx.anchor_day
            ),
            gold,
            &[&naive_v2, &naive_union],
            segment_int_contract(&cat_phrase, "record_count", "total records"),
            view.elicited_beat_ids.clone(),
            view.intervention_types.clone(),
        ) {
            out.push(item);
        }
    }

    if let Some(num_col) = from_tbl.columns.iter().find(|fc| {
        matches!(fc.dtype, ColumnType::Int | ColumnType::Float)
            && !from_tbl.is_structural_or_key(&fc.name)
            && to_tbl.columns.iter().any(|tc| tc.name == fc.name && tc.dtype == fc.dtype)
    }) {
        let cname = &num_col.name;
        let col_phrase = humanize_column_name(cname);
        let gold_avg = format!(
            "{prefix}SELECT date_trunc('month', {v_time})::DATE AS month, \
             ROUND(AVG({cname})::DOUBLE, 4) AS avg_value \
             FROM {from_v} WHERE {cname} IS NOT NULL GROUP BY 1 ORDER BY 1"
        );
        let naive_v2_avg = format!(
            "SELECT date_trunc('month', {to_time})::DATE AS month, \
             ROUND(AVG({cname})::DOUBLE, 4) AS avg_value \
             FROM {to_table} WHERE {cname} IS NOT NULL GROUP BY 1 ORDER BY 1"
        );
        if let Ok(item) = ctx.try_emit(
            format!("migrate:monthly_avg:{from_table}:{to_table}:{cname}"),
            format!(
                "What was the monthly average {col_phrase} for {concept} from {} through {} (UTC)? \
                 Exclude records with a missing {col_phrase}.",
                ctx.start_day, ctx.anchor_day
            ),
            gold_avg,
            &[&naive_v2_avg],
            monthly_float_contract("avg_value", &format!("monthly average {col_phrase}"), 0.02, 1e-6),
            view.elicited_beat_ids,
            view.intervention_types,
        ) {
            out.push(item);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn compile_scale_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    table: &str,
    col: &str,
    duration_days: f64,
    value_multiplier: f64,
    migration: Option<&MigrationInfo>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((tbl, time_col)) = ctx.live_timed_table(table) else { return out };

    // If this table was migrated (`from_table -> to_table`) and both tables exist at anchor with
    // the metric column, union them so `gold_sql` doesn't silently drop post-cutover months.
    let migrated_pair = migration.and_then(|mig| {
        if !ctx.has_table(&mig.from_table) || !ctx.has_table(&mig.to_table) {
            return None;
        }
        let from_t = ctx.find_table(&mig.from_table)?;
        let to_t = ctx.find_table(&mig.to_table)?;
        let from_time = from_t.time_col.as_deref()?;
        let to_time = to_t.time_col.as_deref()?;
        if from_t.columns.iter().any(|c| c.name == col) && to_t.columns.iter().any(|c| c.name == col) {
            Some((mig, from_t, to_t, from_time, to_time))
        } else {
            None
        }
    });

    let (beat_start, beat_end) = ctx.beat_window(beat, duration_days);
    let concept = humanize_table_name(migrated_pair.map_or(table, |(_, _, to_t, _, _)| to_t.name.as_str()));
    let col_phrase = humanize_column_name(col);

    let (gold_cte, naive_cte, src_from, src_time, clean_expr, raw_expr, non_null, beat_ids, iv_types) =
        if let Some((mig, _, _, from_time, to_time)) = migrated_pair {
            let clean_from =
                window_rescale_expr("", from_time, col, &beat_start, &beat_end, value_multiplier);
            let clean_to = window_rescale_expr("", to_time, col, &beat_start, &beat_end, value_multiplier);
            let g_cte = format!(
                "WITH cutover AS (SELECT MIN({to_time}) AS t FROM {}), \
                 combined AS (SELECT {from_time} AS ts, ({clean_from}) AS val FROM {}, cutover \
                              WHERE {from_time} < cutover.t \
                              UNION ALL SELECT {to_time} AS ts, ({clean_to}) AS val FROM {})",
                mig.to_table, mig.from_table, mig.to_table
            );
            let n_cte = format!(
                "WITH cutover AS (SELECT MIN({to_time}) AS t FROM {}), \
                 combined AS (SELECT {from_time} AS ts, {col} AS val FROM {}, cutover \
                              WHERE {from_time} < cutover.t \
                              UNION ALL SELECT {to_time} AS ts, {col} AS val FROM {})",
                mig.to_table, mig.from_table, mig.to_table
            );
            (
                g_cte,
                n_cte,
                "combined".to_owned(),
                "ts".to_owned(),
                "val".to_owned(),
                "val".to_owned(),
                "val IS NOT NULL".to_owned(),
                vec![beat.id.clone(), mig.beat_id.clone()],
                vec!["plumbing_incident".to_owned(), "migrate_table".to_owned()],
            )
        } else {
            let clean = window_rescale_expr("", time_col, col, &beat_start, &beat_end, value_multiplier);
            (
                String::new(),
                String::new(),
                table.to_owned(),
                time_col.to_owned(),
                clean,
                col.to_owned(),
                format!("{col} IS NOT NULL"),
                vec![beat.id.clone()],
                vec!["plumbing_incident".to_owned()],
            )
        };

    let gold_src = MonthlySource {
        cte: &gold_cte,
        from: &src_from,
        ts_col: &src_time,
        expr: &clean_expr,
        where_clause: &non_null,
    };
    let naive_src = MonthlySource {
        cte: &naive_cte,
        from: &src_from,
        ts_col: &src_time,
        expr: &raw_expr,
        where_clause: &non_null,
    };

    for op in [AggOp::Avg, AggOp::Sum] {
        match ctx.emit_monthly_agg(
            format!("scale:{}:{table}:{col}", op.suffix()),
            op,
            &concept,
            &col_phrase,
            "",
            op.atol(),
            &gold_src,
            &naive_src,
            &beat.id,
            "plumbing_incident",
        ) {
            Ok((key, mut task)) => {
                task.elicited_beat_ids.clone_from(&beat_ids);
                task.intervention_types.clone_from(&iv_types);
                task.trap_count = task.elicited_beat_ids.len();
                out.push((key, task));
            }
            Err(e) if matches!(op, AggOp::Avg) => {
                skipped.push(format!("{}: scale monthly_avg ({e})", beat.id));
            }
            Err(_) => {}
        }

        let metric_gold = format!("{}({clean_expr})", op.sql_fn());
        let metric_naive = format!("{}({raw_expr})", op.sql_fn());
        if let Ok((key, mut task)) = ctx.emit_extremum_month(
            format!("scale:peak_month_{}:{table}:{col}", op.word()),
            &format!("{} {col_phrase}", op.word()),
            &concept,
            true,
            &metric_gold,
            &metric_naive,
            &gold_src,
            &naive_src,
            &beat.id,
            "plumbing_incident",
        ) {
            task.elicited_beat_ids.clone_from(&beat_ids);
            task.intervention_types.clone_from(&iv_types);
            task.trap_count = task.elicited_beat_ids.len();
            out.push((key, task));
        }
    }

    if let Some((parent, fk_col, _, cat_col)) = find_shared_parent_category(ctx, tbl, tbl) {
        let (p_name, p_pk) = (&parent.name, &parent.pkey);
        let cat_phrase = humanize_column_name(cat_col);
        let parent_concept = humanize_table_name(p_name);
        let clean_c = window_rescale_expr("c.", time_col, col, &beat_start, &beat_end, value_multiplier);
        let gold = format!(
            "SELECT p.{cat_col} AS segment, ROUND(SUM({clean_c}), 2) AS total_value, \
                    ROUND(AVG({clean_c}), 2) AS avg_value \
             FROM {table} c JOIN {p_name} p ON p.{p_pk} = c.{fk_col} \
             WHERE c.{col} IS NOT NULL AND p.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY 1"
        );
        let naive = format!(
            "SELECT p.{cat_col} AS segment, ROUND(SUM(c.{col}), 2) AS total_value, \
                    ROUND(AVG(c.{col}), 2) AS avg_value \
             FROM {table} c JOIN {p_name} p ON p.{p_pk} = c.{fk_col} \
             WHERE c.{col} IS NOT NULL AND p.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY 1"
        );
        let contract = OutputContract {
            grain: format!("one row per {cat_phrase}"),
            columns: vec![
                col_spec("segment", "string", &format!("{cat_phrase} value")),
                col_spec("total_value", "float", &format!("total {col_phrase}")),
                col_spec("avg_value", "float", &format!("average {col_phrase}")),
            ],
            ordered: true,
            order_by_roles: vec!["segment".to_owned()],
            rtol: 1e-2,
            atol: 1.0,
            allow_percent_scale: false,
        };
        if let Ok(item) = ctx.try_emit(
            format!("scale:by_segment:{table}:{col}:{cat_col}"),
            format!(
                "From {} through {} (UTC), what was the total and average {col_phrase} for \
                 {concept} by {parent_concept} {cat_phrase}?",
                ctx.start_day, ctx.anchor_day
            ),
            gold,
            &[&naive],
            contract,
            vec![beat.id.clone()],
            vec!["plumbing_incident".to_owned()],
        ) {
            out.push(item);
        }

        // Pure hidden-information variant: which segment has the highest average metric?
        let top_seg_gold = format!(
            "SELECT p.{cat_col} AS segment \
             FROM {table} c JOIN {p_name} p ON p.{p_pk} = c.{fk_col} \
             WHERE c.{col} IS NOT NULL AND p.{cat_col} IS NOT NULL \
             GROUP BY 1 ORDER BY AVG({clean_c}) DESC, 1 ASC LIMIT 1"
        );
        let top_seg_tie = format!(
            "SELECT p.{cat_col} AS segment, AVG({clean_c})::DOUBLE AS metric_val \
             FROM {table} c JOIN {p_name} p ON p.{p_pk} = c.{fk_col} \
             WHERE c.{col} IS NOT NULL AND p.{cat_col} IS NOT NULL \
             GROUP BY 1 ORDER BY 2 DESC, 1 ASC LIMIT 2"
        );
        let top_seg_naive = format!(
            "SELECT p.{cat_col} AS segment \
             FROM {table} c JOIN {p_name} p ON p.{p_pk} = c.{fk_col} \
             WHERE c.{col} IS NOT NULL AND p.{cat_col} IS NOT NULL \
             GROUP BY 1 ORDER BY AVG(c.{col}) DESC, 1 ASC LIMIT 1"
        );
        if let Ok(item) = ctx.try_emit_investigative(
            format!("scale:top_segment_avg:{table}:{col}:{cat_col}"),
            format!(
                "Which {parent_concept} {cat_phrase} had the highest average {col_phrase} for \
                 {concept}?"
            ),
            top_seg_gold,
            &top_seg_tie,
            &[&top_seg_naive],
            single_winner_contract("segment", "string", &format!("winning {cat_phrase}")),
            vec![beat.id.clone()],
            vec!["plumbing_incident".to_owned()],
        ) {
            out.push(item);
        }
    }
    out
}

fn compile_deactivation_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    table: &str,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some(tbl) = ctx.find_table(table) else { return out };
    if !ctx.has_table(table)
        || !tbl.columns.iter().any(|c| c.name == "status" && c.dtype == ColumnType::String)
    {
        return out;
    }
    let Some(active_status) = detect_active_status(ctx.sql, ctx.snapshots, table) else { return out };
    let Some(gcol) = first_category_col(tbl) else { return out };

    let concept = humanize_table_name(table);
    let g_phrase = humanize_column_name(gcol);

    if let Some(num_col) = first_metric_col(tbl, ColumnType::Float) {
        let cname = &num_col.name;
        let col_phrase = humanize_column_name(cname);
        let gold = format!(
            "SELECT {gcol} AS segment, COUNT(*) AS entity_count, ROUND(AVG({cname}), 2) AS avg_value \
             FROM {table} WHERE status = '{active_status}' AND {cname} IS NOT NULL AND {gcol} IS NOT NULL \
             GROUP BY 1 ORDER BY 1"
        );
        let naive = format!(
            "SELECT {gcol} AS segment, COUNT(*) AS entity_count, ROUND(AVG({cname}), 2) AS avg_value \
             FROM {table} WHERE {cname} IS NOT NULL AND {gcol} IS NOT NULL GROUP BY 1 ORDER BY 1"
        );
        let contract = OutputContract {
            grain: format!("one row per {g_phrase}"),
            columns: vec![
                col_spec("segment", "string", &format!("{g_phrase} value")),
                col_spec("entity_count", "int", "current count"),
                col_spec("avg_value", "float", &format!("current average {col_phrase}")),
            ],
            ordered: true,
            order_by_roles: vec!["segment".to_owned()],
            rtol: 1e-3,
            atol: 0.02,
            allow_percent_scale: false,
        };
        match ctx.try_emit(
            format!("deactivate:current_avg:{table}:{cname}"),
            format!(
                "As of {} (UTC), what is our current {concept} count and average {col_phrase} by \
                 {g_phrase}?",
                ctx.anchor_day
            ),
            gold,
            &[&naive],
            contract,
            vec![beat.id.clone()],
            vec!["mass_lifecycle".to_owned()],
        ) {
            Ok(item) => out.push(item),
            Err(e) => skipped.push(format!("{}: deactivation current_avg ({e})", beat.id)),
        }
    }

    if let Some(int_col) = first_metric_col(tbl, ColumnType::Int) {
        let cname = &int_col.name;
        let col_phrase = humanize_column_name(cname);
        let gold = format!(
            "SELECT {gcol} AS segment, SUM({cname}) AS total_capacity \
             FROM {table} WHERE status = '{active_status}' AND {cname} IS NOT NULL AND {gcol} IS NOT NULL \
             GROUP BY 1 ORDER BY 1"
        );
        let naive = format!(
            "SELECT {gcol} AS segment, SUM({cname}) AS total_capacity \
             FROM {table} WHERE {cname} IS NOT NULL AND {gcol} IS NOT NULL GROUP BY 1 ORDER BY 1"
        );
        if let Ok(item) = ctx.try_emit(
            format!("deactivate:current_sum:{table}:{cname}"),
            format!(
                "As of {} (UTC), what is our current total {col_phrase} across {concept} by \
                 {g_phrase}?",
                ctx.anchor_day
            ),
            gold,
            &[&naive],
            segment_int_contract(&g_phrase, "total_capacity", "current total"),
            vec![beat.id.clone()],
            vec!["mass_lifecycle".to_owned()],
        ) {
            out.push(item);
        }
    }
    out
}

fn compile_net_revenue_composed_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    table: &str,
    new_status: Option<&str>,
    table_scales: &[ScaleIncidentInfo],
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((tbl, time_col)) = ctx.live_timed_table(table) else { return out };
    let Some(declined_status) = new_status else { return out };

    let scale_info = table_scales.first();
    let amount_col = scale_info.map(|s| s.col.as_str()).or_else(|| {
        tbl.columns
            .iter()
            .find(|c| {
                c.dtype == ColumnType::Float
                    && !tbl.is_structural_or_key(&c.name)
                    && (c.name.contains("amount") || c.name.contains("usd") || c.name.contains("amt"))
            })
            .map(|c| c.name.as_str())
    });
    let Some(acol) = amount_col else { return out };

    let clean_expr = scale_info.map_or_else(
        || acol.to_owned(),
        |sc| window_rescale_expr("", time_col, acol, &sc.start_iso, &sc.end_iso, sc.multiplier),
    );
    let gold_sql = format!(
        "SELECT date_trunc('month', {time_col})::DATE AS month, \
                COUNT(*) AS settled_count, ROUND(SUM({clean_expr}), 2) AS net_amount \
         FROM {table} WHERE status <> '{declined_status}' AND {acol} IS NOT NULL \
         GROUP BY 1 ORDER BY 1"
    );
    let naive_all = format!(
        "SELECT date_trunc('month', {time_col})::DATE AS month, \
                COUNT(*) AS settled_count, ROUND(SUM({acol}), 2) AS net_amount \
         FROM {table} WHERE {acol} IS NOT NULL GROUP BY 1 ORDER BY 1"
    );
    let contract = OutputContract {
        grain: "one row per UTC calendar month".to_owned(),
        columns: vec![
            col_spec("month", "date", "first day of UTC calendar month"),
            col_spec("settled_count", "int", "count of successful / non-declined records"),
            col_spec("net_amount", "float", &format!("monthly net {acol}")),
        ],
        ordered: true,
        order_by_roles: vec!["month".to_owned()],
        rtol: 1e-2,
        atol: 1.0,
        allow_percent_scale: false,
    };

    let concept = humanize_table_name(table);
    let col_phrase = humanize_column_name(acol);
    let question = format!(
        "What was our monthly net (successful) {concept} count and total {col_phrase} \
         from {} through {} (UTC)?",
        ctx.start_day, ctx.anchor_day
    );
    match ctx.try_emit(
        format!("composed:net_monthly:{table}:{acol}"),
        question,
        gold_sql.clone(),
        &[&naive_all],
        contract.clone(),
        vec![beat.id.clone()],
        vec!["mass_lifecycle".to_owned()],
    ) {
        Ok((key, mut task)) => {
            if let Some(sc) = scale_info
                && let Ok(gold_df) = execute_and_check_gold(
                    ctx.sql,
                    ctx.snapshots,
                    &gold_sql,
                    &contract,
                    ctx.config.max_gold_rows,
                )
            {
                let ablate_scale = format!(
                    "SELECT date_trunc('month', {time_col})::DATE AS month, \
                            COUNT(*) AS settled_count, ROUND(SUM({acol}), 2) AS net_amount \
                     FROM {table} WHERE status <> '{declined_status}' AND {acol} IS NOT NULL \
                     GROUP BY 1 ORDER BY 1"
                );
                if naive_fails_trap(ctx.sql, ctx.snapshots, &ablate_scale, &gold_df, &contract) {
                    task.elicited_beat_ids.push(sc.beat_id.clone());
                    task.intervention_types.push("plumbing_incident".to_owned());
                    task.trap_count = task.elicited_beat_ids.len();
                }
            }
            out.push((key, task));
        }
        Err(e) if e != "naive query already matched gold" => {
            skipped.push(format!("{}: composed net revenue gold_sql failed", beat.id));
        }
        Err(_) => {}
    }
    out
}

fn compile_launch_organic_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    table: &str,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((_, time_col)) = ctx.live_timed_table(table) else { return out };
    let concept = humanize_table_name(table);
    let cte = format!("WITH launch AS (SELECT MIN({time_col}) AS t0 FROM {table})");
    let from = format!("{table}, launch");
    let filter = format!("{time_col} > launch.t0");
    match ctx.emit_monthly_count(
        format!("launch:organic_monthly:{table}"),
        format!(
            "What was the monthly organic {concept} volume from {} through {} (UTC)?",
            ctx.start_day, ctx.anchor_day
        ),
        "monthly organic record count",
        &MonthlySource { cte: &cte, from: &from, ts_col: time_col, expr: "*", where_clause: &filter },
        &MonthlySource { cte: "", from: table, ts_col: time_col, expr: "*", where_clause: "" },
        &beat.id,
        "launch_table",
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("{}: launch organic ({e})", beat.id)),
    }
    out
}

fn compile_duplicate_burst_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    table: &str,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((tbl, time_col)) = ctx.live_timed_table(table) else { return out };
    let pkey = &tbl.pkey;
    let concept = humanize_table_name(table);
    let dedup_cte = format!("WITH dedup AS (SELECT DISTINCT * EXCLUDE ({pkey}) FROM {table})");

    let gold_dup_src =
        MonthlySource { cte: &dedup_cte, from: "dedup", ts_col: time_col, expr: "*", where_clause: "" };
    let naive_dup_src = MonthlySource { cte: "", from: table, ts_col: time_col, expr: "*", where_clause: "" };
    match ctx.emit_monthly_count(
        format!("dup_burst:monthly_count:{table}"),
        monthly_count_question(&concept, &ctx.start_day, &ctx.anchor_day),
        "unique monthly record count",
        &gold_dup_src,
        &naive_dup_src,
        &beat.id,
        "duplicate_burst",
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("{}: duplicate_burst '{table}' ({e})", beat.id)),
    }
    if let Ok(item) = ctx.emit_extremum_month(
        format!("dup_burst:peak_month:{table}"),
        "total volume",
        &concept,
        true,
        "COUNT(*)",
        "COUNT(*)",
        &gold_dup_src,
        &naive_dup_src,
        &beat.id,
        "duplicate_burst",
    ) {
        out.push(item);
    }

    if let Some(num_col) = first_metric_col(tbl, ColumnType::Float) {
        let cname = &num_col.name;
        let non_null = format!("{cname} IS NOT NULL");
        if let Ok(item) = ctx.emit_monthly_agg(
            format!("dup_burst:monthly_sum:{table}:{cname}"),
            AggOp::Sum,
            &concept,
            &humanize_column_name(cname),
            "",
            1.0,
            &MonthlySource {
                cte: &dedup_cte,
                from: "dedup",
                ts_col: time_col,
                expr: cname,
                where_clause: &non_null,
            },
            &MonthlySource { cte: "", from: table, ts_col: time_col, expr: cname, where_clause: &non_null },
            &beat.id,
            "duplicate_burst",
        ) {
            out.push(item);
        }
    }
    out
}

fn compile_sign_flip_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    table: &str,
    col: &str,
    duration_days: f64,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((_, time_col)) = ctx.live_timed_table(table) else { return out };
    let (beat_start, beat_end) = ctx.beat_window(beat, duration_days);
    let base_min = query_scalar_f64(
        ctx.sql,
        ctx.snapshots,
        &format!(
            "SELECT MIN({col}) FROM {table} WHERE {col} IS NOT NULL \
             AND NOT ({time_col} >= TIMESTAMPTZ '{beat_start}' AND {time_col} < TIMESTAMPTZ '{beat_end}')"
        ),
    )
    .unwrap_or(-1.0);
    if base_min < 0.0 {
        skipped.push(format!("{}: sign_flip '{table}.{col}' has negative baseline ({base_min})", beat.id));
        return out;
    }

    let concept = humanize_table_name(table);
    let col_phrase = humanize_column_name(col);
    let abs_expr = format!("ABS({col})");
    let non_null = format!("{col} IS NOT NULL");
    let gold_src =
        MonthlySource { cte: "", from: table, ts_col: time_col, expr: &abs_expr, where_clause: &non_null };
    let naive_src =
        MonthlySource { cte: "", from: table, ts_col: time_col, expr: col, where_clause: &non_null };

    for op in [AggOp::Avg, AggOp::Sum] {
        if let Ok(item) = ctx.emit_monthly_agg(
            format!("sign_flip:{}:{table}:{col}", op.suffix()),
            op,
            &concept,
            &col_phrase,
            "",
            op.atol(),
            &gold_src,
            &naive_src,
            &beat.id,
            "sign_flip_incident",
        ) {
            out.push(item);
        }
    }
    if let Ok(item) = ctx.emit_extremum_month(
        format!("sign_flip:lowest_month_avg:{table}:{col}"),
        &format!("average {col_phrase}"),
        &concept,
        false,
        &format!("AVG({abs_expr})"),
        &format!("AVG({col})"),
        &gold_src,
        &naive_src,
        &beat.id,
        "sign_flip_incident",
    ) {
        out.push(item);
    }
    out
}

fn compile_sentinel_null_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    table: &str,
    col: &str,
    sentinel_value: f64,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((_, time_col)) = ctx.live_timed_table(table) else { return out };

    let clean_where = format!("{col} IS NOT NULL AND {col} <> ({sentinel_value})");
    let base_min = query_scalar_f64(
        ctx.sql,
        ctx.snapshots,
        &format!("SELECT MIN({col}) FROM {table} WHERE {clean_where}"),
    )
    .unwrap_or(-1.0);
    if base_min < 0.0 {
        skipped.push(format!("{}: sentinel_null '{table}.{col}' has negative non-sentinel values", beat.id));
        return out;
    }

    let raw_where = format!("{col} IS NOT NULL");
    let concept = humanize_table_name(table);
    let col_phrase = humanize_column_name(col);
    let gold_src =
        MonthlySource { cte: "", from: table, ts_col: time_col, expr: col, where_clause: &clean_where };
    let naive_src =
        MonthlySource { cte: "", from: table, ts_col: time_col, expr: col, where_clause: &raw_where };
    match ctx.emit_monthly_agg(
        format!("sentinel_null:monthly_avg:{table}:{col}"),
        AggOp::Avg,
        &concept,
        &col_phrase,
        "",
        0.05,
        &gold_src,
        &naive_src,
        &beat.id,
        "sentinel_null_incident",
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("{}: sentinel_null '{table}.{col}' ({e})", beat.id)),
    }
    if let Ok(item) = ctx.emit_extremum_month(
        format!("sentinel_null:lowest_month_avg:{table}:{col}"),
        &format!("average {col_phrase}"),
        &concept,
        false,
        &format!("AVG({col})"),
        &format!("AVG({col})"),
        &gold_src,
        &naive_src,
        &beat.id,
        "sentinel_null_incident",
    ) {
        out.push(item);
    }
    out
}

fn compile_tz_offset_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    table: &str,
    aux_time_col: &str,
    offset_hours: f64,
    duration_days: f64,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((_, time_col)) = ctx.live_timed_table(table) else { return out };
    let (beat_start, beat_end) = ctx.beat_window(beat, duration_days);
    let offset_int = offset_hours.round() as i64;
    let adjusted = format!(
        "CASE WHEN {time_col} >= TIMESTAMPTZ '{beat_start}' AND {time_col} < TIMESTAMPTZ '{beat_end}' \
              THEN {aux_time_col} - INTERVAL '{offset_int} hours' ELSE {aux_time_col} END"
    );
    let gold = format!(
        "SELECT date_trunc('month', {time_col})::DATE AS month, \
                ROUND(AVG(epoch({time_col} - ({adjusted})) / 3600.0), 2) AS avg_lag_hours \
         FROM {table} WHERE {aux_time_col} IS NOT NULL GROUP BY 1 ORDER BY 1"
    );
    let naive = format!(
        "SELECT date_trunc('month', {time_col})::DATE AS month, \
                ROUND(AVG(epoch({time_col} - {aux_time_col}) / 3600.0), 2) AS avg_lag_hours \
         FROM {table} WHERE {aux_time_col} IS NOT NULL GROUP BY 1 ORDER BY 1"
    );
    let concept = humanize_table_name(table);
    let aux_phrase = humanize_column_name(aux_time_col);
    match ctx.try_emit(
        format!("tz_offset:monthly_hours:{table}:{aux_time_col}"),
        format!(
            "What was the monthly average elapsed time in hours between {aux_phrase} and creation \
             time for {concept} from {} through {} (UTC)?",
            ctx.start_day, ctx.anchor_day
        ),
        gold,
        &[&naive],
        monthly_float_contract("avg_lag_hours", "monthly average elapsed hours", 1e-2, 0.25),
        vec![beat.id.clone()],
        vec!["timezone_offset_bug".to_owned()],
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("{}: tz_offset '{table}.{aux_time_col}' ({e})", beat.id)),
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn compile_category_rename_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    table: &str,
    col: &str,
    old_label: &str,
    new_label: &str,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    if !ctx.has_table(table) {
        return out;
    }
    let old_esc = old_label.replace('\'', "''");
    let new_esc = new_label.replace('\'', "''");
    let gold = format!(
        "SELECT CASE WHEN {col} = '{new_esc}' THEN '{old_esc}' ELSE {col} END AS segment, \
                COUNT(*) AS record_count \
         FROM {table} WHERE {col} IS NOT NULL GROUP BY 1 ORDER BY 1"
    );
    let naive = format!(
        "SELECT {col} AS segment, COUNT(*) AS record_count \
         FROM {table} WHERE {col} IS NOT NULL GROUP BY 1 ORDER BY 1"
    );
    let concept = humanize_table_name(table);
    let col_phrase = humanize_column_name(col);
    match ctx.try_emit(
        format!("cat_rename:segment_count:{table}:{col}"),
        format!(
            "From {} through {} (UTC), how many total {concept} records belong to each \
             {col_phrase}?",
            ctx.start_day, ctx.anchor_day
        ),
        gold,
        &[&naive],
        segment_int_contract(&col_phrase, "record_count", "total records per segment"),
        vec![beat.id.clone()],
        vec!["category_rename".to_owned()],
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("{}: category_rename '{table}.{col}' ({e})", beat.id)),
    }
    let top_gold = format!(
        "SELECT CASE WHEN {col} = '{new_esc}' THEN '{old_esc}' ELSE {col} END AS segment \
         FROM {table} WHERE {col} IS NOT NULL GROUP BY 1 ORDER BY COUNT(*) DESC, 1 ASC LIMIT 1"
    );
    let top_tie = format!(
        "SELECT CASE WHEN {col} = '{new_esc}' THEN '{old_esc}' ELSE {col} END AS segment, \
                COUNT(*)::DOUBLE AS metric_val \
         FROM {table} WHERE {col} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1 ASC LIMIT 2"
    );
    let top_naive = format!(
        "SELECT {col} AS segment FROM {table} WHERE {col} IS NOT NULL \
         GROUP BY 1 ORDER BY COUNT(*) DESC, 1 ASC LIMIT 1"
    );
    if let Ok(item) = ctx.try_emit_investigative(
        format!("cat_rename:top_segment:{table}:{col}"),
        format!("Which {col_phrase} had the highest total number of {concept} records?"),
        top_gold,
        &top_tie,
        &[&top_naive],
        single_winner_contract("segment", "string", &format!("winning {col_phrase}")),
        vec![beat.id.clone()],
        vec!["category_rename".to_owned()],
    ) {
        out.push(item);
    }
    out
}

fn compile_test_account_leak_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    table: &str,
    name_col: &str,
    prefix: &str,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((_, time_col)) = ctx.live_timed_table(table) else { return out };
    let pref_esc = prefix.replace('\'', "''");
    let clean_where = format!("{name_col} IS NULL OR {name_col} NOT LIKE '{pref_esc}_%'");
    let noun = format!("new production {}", humanize_table_name(table));
    let gold_src =
        MonthlySource { cte: "", from: table, ts_col: time_col, expr: "*", where_clause: &clean_where };
    let naive_src = MonthlySource { cte: "", from: table, ts_col: time_col, expr: "*", where_clause: "" };
    match ctx.emit_monthly_count(
        format!("test_leak:monthly_count:{table}:{name_col}"),
        monthly_count_question(&noun, &ctx.start_day, &ctx.anchor_day),
        "monthly production record count",
        &gold_src,
        &naive_src,
        &beat.id,
        "test_account_leak",
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("{}: test_account_leak '{table}.{name_col}' ({e})", beat.id)),
    }
    if let Ok(item) = ctx.emit_extremum_month(
        format!("test_leak:peak_month:{table}:{name_col}"),
        "total volume",
        &noun,
        true,
        "COUNT(*)",
        "COUNT(*)",
        &gold_src,
        &naive_src,
        &beat.id,
        "test_account_leak",
    ) {
        out.push(item);
    }
    out
}

fn compile_fk_outage_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    table: &str,
    fk_col: &str,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((tbl, _)) = ctx.live_timed_table(table) else { return out };
    let Some(fk) = tbl.foreign_keys.iter().find(|f| f.column == fk_col) else { return out };
    if !ctx.has_table(&fk.references) {
        return out;
    }
    let Some(parent) = ctx.find_table(&fk.references) else { return out };
    let Some(cat_col) = first_category_col(parent) else { return out };
    let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { return out };

    // If `view` stitched a migration pair, verify `fk_col` is present on both sides.
    if let Some(mig) = traps_by_table.get(table).and_then(|tr| tr.migration.as_ref())
        && let Some(from_tbl) = ctx.find_table(&mig.from_table)
        && let Some(to_tbl) = ctx.find_table(&mig.to_table)
        && !(from_tbl.columns.iter().any(|c| c.name == fk_col)
            && to_tbl.columns.iter().any(|c| c.name == fk_col))
    {
        return out;
    }

    let (p_name, p_pk) = (&parent.name, &parent.pkey);
    let concept = humanize_table_name(table);
    let parent_concept = humanize_table_name(p_name);
    let cat_phrase = humanize_column_name(cat_col);
    let prefix = if view.cte_sql.is_empty() { String::new() } else { format!("{} ", view.cte_sql) };
    let from_v = &view.from_name;

    let mut beat_ids = view.elicited_beat_ids;
    let mut iv_types = view.intervention_types;
    push_provenance(&mut beat_ids, &mut iv_types, &beat.id, "fk_outage");

    // Segment breakdown preserving unattributed rows as 'Unassigned' (LEFT JOIN vs naive INNER JOIN).
    let gold_seg = format!(
        "{prefix}SELECT COALESCE(p.{cat_col}, 'Unassigned') AS segment, COUNT(*) AS record_count \
         FROM {from_v} c LEFT JOIN {p_name} p ON p.{p_pk} = c.{fk_col} GROUP BY 1 ORDER BY 1"
    );
    let naive_seg = format!(
        "SELECT p.{cat_col} AS segment, COUNT(*) AS record_count \
         FROM {table} c JOIN {p_name} p ON p.{p_pk} = c.{fk_col} \
         WHERE p.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY 1"
    );
    match ctx.try_emit(
        format!("fk_outage:by_segment:{table}:{fk_col}:{cat_col}"),
        format!(
            "From {} through {} (UTC), how many total {concept} occurred for each {parent_concept} \
             {cat_phrase} (labeling unattributed records as 'Unassigned')?",
            ctx.start_day, ctx.anchor_day
        ),
        gold_seg,
        &[&naive_seg],
        segment_int_contract(&cat_phrase, "record_count", "total records"),
        beat_ids,
        iv_types,
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("{}: fk_outage by_segment ({e})", beat.id)),
    }
    out
}

fn compile_backfill_timestamp_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    table: &str,
    target_col: &str,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((_, time_col)) = ctx.live_timed_table(table) else { return out };
    let concept = humanize_table_name(table);
    let gold_src = MonthlySource { cte: "", from: table, ts_col: time_col, expr: "*", where_clause: "" };
    let naive_where = format!("{target_col} IS NOT NULL");
    let naive_src =
        MonthlySource { cte: "", from: table, ts_col: target_col, expr: "*", where_clause: &naive_where };

    match ctx.emit_monthly_count(
        format!("backfill_ts:monthly_count:{table}:{target_col}"),
        monthly_count_question(&concept, &ctx.start_day, &ctx.anchor_day),
        "monthly record count by creation time",
        &gold_src,
        &naive_src,
        &beat.id,
        "backfill_timestamp_bug",
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("{}: backfill_timestamp_bug '{table}.{target_col}' ({e})", beat.id)),
    }
    if let Ok(item) = ctx.emit_extremum_month(
        format!("backfill_ts:peak_month:{table}:{target_col}"),
        "total volume",
        &concept,
        true,
        "COUNT(*)",
        "COUNT(*)",
        &gold_src,
        &naive_src,
        &beat.id,
        "backfill_timestamp_bug",
    ) {
        out.push(item);
    }
    out
}

fn compile_reversal_burst_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    table: &str,
    amount_col: &str,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((_, time_col)) = ctx.live_timed_table(table) else { return out };
    let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { return out };
    let concept = humanize_table_name(table);
    let col_phrase = humanize_column_name(amount_col);
    let prefix = if view.cte_sql.is_empty() { String::new() } else { format!("{} ", view.cte_sql) };
    let from_v = &view.from_name;
    let v_time = &view.time_col;

    // Monthly count across the cleaned (and, if migrated, unified) view vs raw table.
    let gold_cnt = format!(
        "{prefix}SELECT date_trunc('month', {v_time})::DATE AS month, COUNT(*) AS record_count \
         FROM {from_v} GROUP BY 1 ORDER BY 1"
    );
    let naive_cnt = format!(
        "SELECT date_trunc('month', {time_col})::DATE AS month, COUNT(*) AS record_count \
         FROM {table} GROUP BY 1 ORDER BY 1"
    );
    match ctx.try_emit(
        format!("reversal:gross_monthly_count:{table}:{amount_col}"),
        monthly_count_question(&concept, &ctx.start_day, &ctx.anchor_day),
        gold_cnt,
        &[&naive_cnt],
        monthly_int_contract("record_count", "monthly record count"),
        view.elicited_beat_ids.clone(),
        view.intervention_types.clone(),
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("{}: reversal_burst '{table}.{amount_col}' ({e})", beat.id)),
    }

    // Investigative peak month.
    let tie_peak = format!(
        "{prefix}SELECT date_trunc('month', {v_time})::DATE AS month, COUNT(*)::DOUBLE AS m \
         FROM {from_v} GROUP BY 1 ORDER BY m DESC LIMIT 2"
    );
    let gold_peak = format!(
        "{prefix}SELECT date_trunc('month', {v_time})::DATE AS month \
         FROM {from_v} GROUP BY 1 ORDER BY COUNT(*) DESC, 1 ASC LIMIT 1"
    );
    let naive_peak = format!(
        "SELECT date_trunc('month', {time_col})::DATE AS month \
         FROM {table} GROUP BY 1 ORDER BY COUNT(*) DESC, 1 ASC LIMIT 1"
    );
    if let Ok(item) = ctx.try_emit_investigative(
        format!("reversal:peak_month:{table}:{amount_col}"),
        format!("Which calendar month had the highest volume for {concept}?"),
        gold_peak,
        &tie_peak,
        &[&naive_peak],
        single_winner_contract("month", "date", "first day of the winning UTC calendar month"),
        view.elicited_beat_ids.clone(),
        view.intervention_types.clone(),
    ) {
        out.push(item);
    }

    // Monthly average of `amount_col` — only emit if `amount_col` survives migration (when migrated).
    let amount_in_view = match traps_by_table.get(table).and_then(|tr| tr.migration.as_ref()) {
        Some(mig) => {
            ctx.find_table(&mig.to_table).is_some_and(|t| t.columns.iter().any(|c| c.name == amount_col))
        }
        None => true,
    };
    if amount_in_view {
        let gold_avg = format!(
            "{prefix}SELECT date_trunc('month', {v_time})::DATE AS month, \
             ROUND(AVG({amount_col})::DOUBLE, 4) AS avg_value \
             FROM {from_v} WHERE {amount_col} IS NOT NULL GROUP BY 1 ORDER BY 1"
        );
        let naive_avg = format!(
            "SELECT date_trunc('month', {time_col})::DATE AS month, \
             ROUND(AVG({amount_col})::DOUBLE, 4) AS avg_value \
             FROM {table} WHERE {amount_col} IS NOT NULL GROUP BY 1 ORDER BY 1"
        );
        if let Ok(item) = ctx.try_emit(
            format!("reversal:gross_monthly_avg:{table}:{amount_col}"),
            format!(
                "What was the monthly average {col_phrase} for {concept} from {} through {} (UTC)?",
                ctx.start_day, ctx.anchor_day
            ),
            gold_avg,
            &[&naive_avg],
            monthly_float_contract("avg_value", &format!("monthly average {col_phrase}"), 0.05, 1e-6),
            view.elicited_beat_ids,
            view.intervention_types,
        ) {
            out.push(item);
        }
    }
    out
}

/// Tier 1 + Tier 2 (`ScdChurnBurst`) SCD-2 version fan-out family.
fn compile_scd2_fanout_for_table(
    ctx: &IrCtx<'_>,
    dim_name: &str,
    beat_id: Option<&str>,
    iv_type: &str,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    if !ctx.has_table(dim_name) {
        return out;
    }
    let Some(dim_tbl) = ctx.find_table(dim_name) else { return out };
    let is_scd2 = dim_tbl.columns.iter().any(|c| c.name == "is_current")
        && dim_tbl.columns.iter().any(|c| c.name == "entity_key");
    if !is_scd2 {
        return out;
    }
    // Require actual multi-version history so fan-out truly corrupts naive joins.
    let extra_versions = query_scalar_f64(
        ctx.sql,
        ctx.snapshots,
        &format!("SELECT (COUNT(*) - COUNT(DISTINCT entity_key))::DOUBLE FROM {dim_name}"),
    )
    .unwrap_or(0.0);
    if extra_versions < 1.0 {
        return out;
    }
    let Some(cat_col) = first_category_col(dim_tbl) else { return out };

    let beat_ids: Vec<String> = beat_id.into_iter().map(str::to_owned).collect();
    let iv_types = vec![iv_type.to_owned()];
    let dim_pk = &dim_tbl.pkey;
    let dim_concept = humanize_table_name(dim_name);
    let cat_phrase = humanize_column_name(cat_col);

    // Find a live child fact table referencing this SCD-2 dimension.
    for child in &ctx.world.schema.tables {
        if child.name == dim_name || !ctx.has_table(&child.name) {
            continue;
        }
        let Some(fk) = child.foreign_keys.iter().find(|f| f.references == dim_name) else {
            continue;
        };
        let c_name = &child.name;
        let fk_col = &fk.column;
        let child_concept = humanize_table_name(c_name);

        // Gold: map each fact's surrogate FK -> entity_key -> current version (`is_current = TRUE`).
        // Naive: join on entity_key without `is_current = TRUE`, causing SCD-2 version fan-out.
        let gold = format!(
            "SELECT cur.{cat_col} AS segment, COUNT(*) AS record_count \
             FROM {c_name} f \
             JOIN {dim_name} ver ON ver.{dim_pk} = f.{fk_col} \
             JOIN {dim_name} cur ON cur.entity_key = ver.entity_key AND cur.is_current = TRUE \
             WHERE cur.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY 1"
        );
        let naive_fanout = format!(
            "SELECT d.{cat_col} AS segment, COUNT(*) AS record_count \
             FROM {c_name} f \
             JOIN {dim_name} ver ON ver.{dim_pk} = f.{fk_col} \
             JOIN {dim_name} d ON d.entity_key = ver.entity_key \
             WHERE d.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY 1"
        );
        if let Ok(item) = ctx.try_emit(
            format!("scd2_fanout:by_current_segment:{dim_name}:{c_name}:{cat_col}"),
            format!(
                "How many total {child_concept} belong to each current {dim_concept} {cat_phrase}?"
            ),
            gold,
            &[&naive_fanout],
            segment_int_contract(&cat_phrase, "record_count", "total records"),
            beat_ids.clone(),
            iv_types.clone(),
        ) {
            out.push(item);
        }

        // Investigative winner variant: which current segment has the most child records?
        let top_gold = format!(
            "SELECT cur.{cat_col} AS segment \
             FROM {c_name} f \
             JOIN {dim_name} ver ON ver.{dim_pk} = f.{fk_col} \
             JOIN {dim_name} cur ON cur.entity_key = ver.entity_key AND cur.is_current = TRUE \
             WHERE cur.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY COUNT(*) DESC, 1 ASC LIMIT 1"
        );
        let top_tie = format!(
            "SELECT cur.{cat_col} AS segment, COUNT(*)::DOUBLE AS metric_val \
             FROM {c_name} f \
             JOIN {dim_name} ver ON ver.{dim_pk} = f.{fk_col} \
             JOIN {dim_name} cur ON cur.entity_key = ver.entity_key AND cur.is_current = TRUE \
             WHERE cur.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1 ASC LIMIT 2"
        );
        let top_naive = format!(
            "SELECT d.{cat_col} AS segment \
             FROM {c_name} f \
             JOIN {dim_name} ver ON ver.{dim_pk} = f.{fk_col} \
             JOIN {dim_name} d ON d.entity_key = ver.entity_key \
             WHERE d.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY COUNT(*) DESC, 1 ASC LIMIT 1"
        );
        if let Ok(item) = ctx.try_emit_investigative(
            format!("scd2_fanout:top_segment:{dim_name}:{c_name}:{cat_col}"),
            format!("Which current {dim_concept} {cat_phrase} has the highest total {child_concept}?"),
            top_gold,
            &top_tie,
            &[&top_naive],
            single_winner_contract("segment", "string", &format!("winning {cat_phrase}")),
            beat_ids.clone(),
            iv_types.clone(),
        ) {
            out.push(item);
        }
        break;
    }
    out
}

/// Tier 1 schema-driven relational and maturation-lag tasks (no special narrative beat required).
fn compile_schema_relational_tasks(ctx: &IrCtx<'_>) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();

    // 1. SCD-2 version fan-out tasks.
    for tbl in &ctx.world.schema.tables {
        out.extend(compile_scd2_fanout_for_table(ctx, &tbl.name, None, "scd2_fanout"));
    }

    // 2. Nullable-FK INNER JOIN drop-off tasks.
    for tbl in &ctx.world.schema.tables {
        let Some((_, time_col)) = ctx.live_timed_table(&tbl.name) else { continue };
        for fk in &tbl.foreign_keys {
            let is_nullable = tbl.columns.iter().find(|c| c.name == fk.column).is_some_and(|c| c.nullable);
            if !is_nullable || !ctx.has_table(&fk.references) {
                continue;
            }
            let null_count = query_scalar_f64(
                ctx.sql,
                ctx.snapshots,
                &format!("SELECT COUNT(*)::DOUBLE FROM {} WHERE {} IS NULL", tbl.name, fk.column),
            )
            .unwrap_or(0.0);
            if null_count < 3.0 {
                continue;
            }
            let Some(parent) = ctx.find_table(&fk.references) else { continue };
            let Some(cat_col) = first_category_col(parent) else { continue };
            let (t_name, fk_col, p_name, p_pk) = (&tbl.name, &fk.column, &parent.name, &parent.pkey);
            let concept = humanize_table_name(t_name);
            let parent_concept = humanize_table_name(p_name);
            let cat_phrase = humanize_column_name(cat_col);

            let gold_seg = format!(
                "SELECT COALESCE(p.{cat_col}, 'Unassigned') AS segment, COUNT(*) AS record_count \
                 FROM {t_name} c LEFT JOIN {p_name} p ON p.{p_pk} = c.{fk_col} GROUP BY 1 ORDER BY 1"
            );
            let naive_seg = format!(
                "SELECT p.{cat_col} AS segment, COUNT(*) AS record_count \
                 FROM {t_name} c JOIN {p_name} p ON p.{p_pk} = c.{fk_col} \
                 WHERE p.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY 1"
            );
            if let Ok(item) = ctx.try_emit(
                format!("nullable_fk:by_segment:{t_name}:{fk_col}:{cat_col}"),
                format!(
                    "From {} through {} (UTC), how many total {concept} occurred for each \
                     {parent_concept} {cat_phrase} (including unattributed records as \
                     'Unassigned')?",
                    ctx.start_day, ctx.anchor_day
                ),
                gold_seg,
                &[&naive_seg],
                segment_int_contract(&cat_phrase, "record_count", "total records"),
                Vec::new(),
                vec!["nullable_fk".to_owned()],
            ) {
                out.push(item);
            }
            let _ = time_col;
            break;
        }
    }

    // 3. Right-censoring / maturation lag on unresolved `pending` activity tables.
    for tbl in &ctx.world.schema.tables {
        let Some((_, time_col)) = ctx.live_timed_table(&tbl.name) else { continue };
        if !tbl.columns.iter().any(|c| c.name == "status" && c.dtype == ColumnType::String) {
            continue;
        }
        let Some((pending_st, done_st)) = detect_pending_and_done_statuses(ctx.sql, ctx.snapshots, &tbl.name)
        else {
            continue;
        };
        let t_name = &tbl.name;
        let concept = humanize_table_name(t_name);
        let p_esc = pending_st.replace('\'', "''");
        let d_esc = done_st.replace('\'', "''");

        let gold = format!(
            "SELECT date_trunc('month', {time_col})::DATE AS month, \
                    ROUND(AVG(CASE WHEN status = '{d_esc}' THEN 1.0 ELSE 0.0 END), 4) AS completion_rate \
             FROM {t_name} WHERE status IS NOT NULL AND status <> '{p_esc}' GROUP BY 1 ORDER BY 1"
        );
        let naive = format!(
            "SELECT date_trunc('month', {time_col})::DATE AS month, \
                    ROUND(AVG(CASE WHEN status = '{d_esc}' THEN 1.0 ELSE 0.0 END), 4) AS completion_rate \
             FROM {t_name} WHERE status IS NOT NULL GROUP BY 1 ORDER BY 1"
        );
        if let Ok(item) = ctx.try_emit(
            format!("maturation_lag:monthly_rate:{t_name}"),
            format!(
                "What was the monthly '{done_st}' rate among resolved {concept} from {} through {} (UTC)?",
                ctx.start_day, ctx.anchor_day
            ),
            gold,
            &[&naive],
            OutputContract {
                grain: "one row per UTC calendar month".to_owned(),
                columns: vec![
                    col_spec("month", "date", "first day of UTC calendar month"),
                    col_spec("completion_rate", "float", "resolved completion rate"),
                ],
                ordered: true,
                order_by_roles: vec!["month".to_owned()],
                rtol: 2e-2,
                atol: 0.01,
                allow_percent_scale: true,
            },
            Vec::new(),
            vec!["maturation_lag".to_owned()],
        ) {
            out.push(item);
        }

        // Investigative winner: which month had the lowest resolved completion rate?
        let low_gold = format!(
            "SELECT date_trunc('month', {time_col})::DATE AS month \
             FROM {t_name} WHERE status IS NOT NULL AND status <> '{p_esc}' \
             GROUP BY 1 ORDER BY AVG(CASE WHEN status = '{d_esc}' THEN 1.0 ELSE 0.0 END) ASC, 1 ASC LIMIT 1"
        );
        let low_tie = format!(
            "SELECT date_trunc('month', {time_col})::DATE AS month, \
                    AVG(CASE WHEN status = '{d_esc}' THEN 1.0 ELSE 0.0 END)::DOUBLE AS metric_val \
             FROM {t_name} WHERE status IS NOT NULL AND status <> '{p_esc}' \
             GROUP BY 1 ORDER BY 2 ASC, 1 ASC LIMIT 2"
        );
        let low_naive = format!(
            "SELECT date_trunc('month', {time_col})::DATE AS month \
             FROM {t_name} WHERE status IS NOT NULL \
             GROUP BY 1 ORDER BY AVG(CASE WHEN status = '{d_esc}' THEN 1.0 ELSE 0.0 END) ASC, 1 ASC LIMIT 1"
        );
        if let Ok(item) = ctx.try_emit_investigative(
            format!("maturation_lag:lowest_month:{t_name}"),
            format!("Which calendar month had the lowest '{done_st}' rate among resolved {concept}?"),
            low_gold,
            &low_tie,
            &[&low_naive],
            single_winner_contract("month", "date", "first day of the winning UTC calendar month"),
            Vec::new(),
            vec!["maturation_lag".to_owned()],
        ) {
            out.push(item);
        }
    }

    out
}

/// Detect `(pending_status, done_status)` on an activity table that has >= 3 statuses including a
/// recognizable pending/unresolved status and a dominant resolved/success status.
fn detect_pending_and_done_statuses(
    sql: &dyn SqlExecutor,
    snapshots: &[SnapshotMount],
    table: &str,
) -> Option<(String, String)> {
    let df = sql
        .execute(
            snapshots,
            &format!(
                "SELECT status, COUNT(*) AS n FROM {table} WHERE status IS NOT NULL GROUP BY 1 ORDER BY 2 DESC"
            ),
            20,
        )
        .ok()?;
    let rows: Vec<(&str, i64)> =
        df.rows.iter().filter_map(|r| Some((r.first()?.as_str()?, r.get(1)?.as_i64()?))).collect();
    if rows.len() < 3 {
        return None;
    }
    let pending_needles = ["pend", "open", "progress", "queue", "schedul", "wait", "submit", "review"];
    let fail_needles = ["fail", "cancel", "reject", "deni", "declin", "void", "error", "no_show", "miss"];
    let pending = rows
        .iter()
        .find(|(s, n)| *n >= 3 && pending_needles.iter().any(|p| s.to_ascii_lowercase().contains(p)))?;
    let done = rows
        .iter()
        .find(|(s, _)| *s != pending.0 && !fail_needles.iter().any(|f| s.to_ascii_lowercase().contains(f)))?;
    Some((pending.0.to_owned(), done.0.to_owned()))
}

fn monthly_count_question(noun: &str, start_day: &str, anchor_day: &str) -> String {
    format!("What was the monthly count of {noun} from {start_day} through {anchor_day} (UTC)?")
}

fn window_rescale_expr(
    alias: &str,
    time_col: &str,
    col: &str,
    start_iso: &str,
    end_iso: &str,
    mult: f64,
) -> String {
    format!(
        "CASE WHEN {alias}{time_col} >= TIMESTAMPTZ '{start_iso}' AND {alias}{time_col} < TIMESTAMPTZ '{end_iso}' \
              THEN {alias}{col} / ({mult}) ELSE {alias}{col} END"
    )
}

// =============================================================================
// Composed multi-trap tasks (tables hit by >= 2 distinct warehouse traps)
// =============================================================================

fn sql_escape(s: &str) -> String {
    s.replace('\'', "''")
}

fn pick_numeric_col(tbl: &Table) -> Option<&str> {
    first_metric_col(tbl, ColumnType::Float)
        .or_else(|| first_metric_col(tbl, ColumnType::Int))
        .map(|c| c.name.as_str())
}

fn compile_composed_multitrap_tasks(
    ctx: &IrCtx<'_>,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    for (table, traps) in traps_by_table {
        // Avoid emitting duplicate composed tasks for both ends of a live migration.
        if traps
            .migration
            .as_ref()
            .is_some_and(|m| m.from_table == *table && ctx.has_table(&m.to_table))
        {
            continue;
        }
        let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { continue };
        if view.intervention_types.len() < 2 || traps.distinct_trap_count() == 0 {
            continue;
        }
        let Some((tbl, time_col)) = ctx.live_timed_table(table) else { continue };
        let tbl_label = humanize_table_name(table);
        let prefix = if view.cte_sql.is_empty() { String::new() } else { format!("{} ", view.cte_sql) };
        let from_t = &view.from_name;
        let v_time = &view.time_col;

        // 1. Composed monthly numeric KPI (if any numeric column exists and survives migration).
        if let Some(col) = traps
            .scales
            .first()
            .map(|s| s.col.as_str())
            .or_else(|| traps.sentinels.first().map(|s| s.col.as_str()))
            .or_else(|| pick_numeric_col(tbl))
            .filter(|c| match &traps.migration {
                Some(mig) => {
                    ctx.find_table(&mig.from_table).is_some_and(|t| t.columns.iter().any(|tc| tc.name == *c))
                        && ctx
                            .find_table(&mig.to_table)
                            .is_some_and(|t| t.columns.iter().any(|tc| tc.name == *c))
                }
                None => true,
            })
        {
            let col_label = humanize_column_name(col);
            let use_avg = !traps.sentinels.is_empty() && traps.scales.is_empty();
            let (agg, role, desc, phrase) = if use_avg {
                ("AVG", "avg_value", format!("monthly average {col_label}"), format!("average {col_label}"))
            } else {
                ("SUM", "total_value", format!("monthly total {col_label}"), format!("total {col_label}"))
            };
            let gold = format!(
                "{prefix}SELECT CAST(DATE_TRUNC('month', {v_time}) AS DATE) AS month, \
                 ROUND({agg}({col})::DOUBLE, 2) AS {role} \
                 FROM {from_t} WHERE {col} IS NOT NULL GROUP BY 1 ORDER BY 1"
            );
            let naive = format!(
                "SELECT CAST(DATE_TRUNC('month', {time_col}) AS DATE) AS month, \
                 ROUND({agg}({col})::DOUBLE, 2) AS {role} \
                 FROM {table} WHERE {col} IS NOT NULL GROUP BY 1 ORDER BY 1"
            );
            match ctx.try_emit(
                format!("composed_multitrap:{table}:{col}"),
                format!(
                    "What is the monthly {phrase} for {tbl_label} (UTC)?"
                ),
                gold,
                &[&naive],
                monthly_float_contract(role, &desc, 1e-2, 1e-2),
                view.elicited_beat_ids.clone(),
                view.intervention_types.clone(),
            ) {
                Ok(item) => out.push(item),
                Err(e) => skipped.push(format!("composed_multitrap:{table}:{col}: {e}")),
            }
        }

        // 2. Composed monthly row count (catches duplicates + migrations + reversals + test leaks + inactive-parent ghosts).
        let gold_cnt = format!(
            "{prefix}SELECT CAST(DATE_TRUNC('month', {v_time}) AS DATE) AS month, \
             COUNT(*)::BIGINT AS record_count FROM {from_t} GROUP BY 1 ORDER BY 1"
        );
        let naive_cnt = format!(
            "SELECT CAST(DATE_TRUNC('month', {time_col}) AS DATE) AS month, \
             COUNT(*)::BIGINT AS record_count FROM {table} GROUP BY 1 ORDER BY 1"
        );
        match ctx.try_emit(
            format!("composed_multitrap_count:{table}"),
            format!("What is the monthly count of {tbl_label} (UTC)?"),
            gold_cnt,
            &[&naive_cnt],
            monthly_int_contract("record_count", &format!("monthly {tbl_label} count")),
            view.elicited_beat_ids.clone(),
            view.intervention_types.clone(),
        ) {
            Ok(item) => out.push(item),
            Err(e) => skipped.push(format!("composed_multitrap_count:{table}: {e}")),
        }
    }
    out
}

/// Join zero or more `WITH ...` CTE strings (stripping any leading `"WITH "`) and return the
/// prefix for subsequent CTEs (`"WITH "` if none, or `"WITH a, b, "` if non-empty).
fn join_cte_prefix(parts: &[&str]) -> String {
    let bodies: Vec<&str> = parts
        .iter()
        .filter_map(|p| {
            let trimmed = p.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.strip_prefix("WITH ").unwrap_or(trimmed))
            }
        })
        .collect();
    if bodies.is_empty() { "WITH ".to_owned() } else { format!("WITH {}, ", bodies.join(", ")) }
}

fn col_survives_migration(ctx: &IrCtx<'_>, traps: Option<&TableTraps>, col: &str) -> bool {
    match traps.and_then(|tr| tr.migration.as_ref()) {
        Some(mig) => {
            ctx.find_table(&mig.from_table).is_some_and(|t| t.columns.iter().any(|tc| tc.name == col))
                && ctx.find_table(&mig.to_table).is_some_and(|t| t.columns.iter().any(|tc| tc.name == col))
        }
        None => true,
    }
}

fn is_migrated_old_table(ctx: &IrCtx<'_>, traps_by_table: &BTreeMap<String, TableTraps>, table: &str) -> bool {
    traps_by_table
        .get(table)
        .and_then(|tr| tr.migration.as_ref())
        .is_some_and(|m| m.from_table == table && ctx.has_table(&m.to_table))
}

fn merge_provenance(
    a_beats: &[String],
    a_ivs: &[String],
    b_beats: &[String],
    b_ivs: &[String],
) -> (Vec<String>, Vec<String>) {
    let mut beats = a_beats.to_vec();
    let mut ivs = a_ivs.to_vec();
    for b in b_beats {
        if !beats.iter().any(|x| x == b) {
            beats.push(b.clone());
        }
    }
    for iv in b_ivs {
        if !ivs.iter().any(|x| x == iv) {
            ivs.push(iv.clone());
        }
    }
    (beats, ivs)
}

/// Compositional analytical query shapes built directly over [`build_cleaned_table_view_tagged`]:
/// 1. Cross-table ratios / funnels (2 fact tables sharing a parent FK).
/// 2. Per-entity intensity (`COUNT(*) / COUNT(DISTINCT parent_fk)`).
/// 3. Period-over-period `MoM` % drop & H1/H2 segment share shift.
/// 4. Point-in-time (`AS OF` event time) SCD-2 dimension joins.
/// 5. Cohort 30-day repeat-activity retention.
/// 6. Top-K concentration / Pareto share.
/// 7. Threshold breach rate / SLA compliance.
/// 8. Inter-event latency (`LAG` per entity).
/// 9. Trailing 3-month baseline anomaly.
/// 10. Multi-hop star-schema grandparent rollups.
/// 11. First-touch attribution.
/// 12. Mean-to-median skew ratio.
///
/// Every emitted task is verified in `DuckDB` so the exact same query against raw table(s) fails.
fn compile_shape_library(
    ctx: &IrCtx<'_>,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    out.extend(compile_cross_table_ratio_shapes(ctx, traps_by_table, skipped));
    out.extend(compile_cross_table_metric_shapes(ctx, traps_by_table, skipped));
    out.extend(compile_per_entity_intensity_shapes(ctx, traps_by_table, skipped));
    out.extend(compile_period_and_share_shift_shapes(ctx, traps_by_table, skipped));
    out.extend(compile_scd2_pit_shapes(ctx, traps_by_table, skipped));
    out.extend(compile_cohort_retention_shapes(ctx, traps_by_table, skipped));
    out.extend(compile_concentration_shapes(ctx, traps_by_table, skipped));
    out.extend(compile_threshold_breach_shapes(ctx, traps_by_table, skipped));
    out.extend(compile_inter_event_latency_shapes(ctx, traps_by_table, skipped));
    out.extend(compile_trailing_anomaly_shapes(ctx, traps_by_table, skipped));
    out.extend(compile_grandparent_rollup_shapes(ctx, traps_by_table, skipped));
    out.extend(compile_first_touch_shapes(ctx, traps_by_table, skipped));
    out.extend(compile_skew_ratio_shapes(ctx, traps_by_table, skipped));
    out
}

/// Shape 1: Cross-table monthly conversion/ratio & top-segment ratio across two fact tables.
fn compile_cross_table_ratio_shapes(
    ctx: &IrCtx<'_>,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let live_facts: Vec<(&Table, &str)> = ctx
        .world
        .schema
        .tables
        .iter()
        .filter(|t| !t.name.starts_with("dim_") && !t.foreign_keys.is_empty())
        .filter(|t| !is_migrated_old_table(ctx, traps_by_table, &t.name))
        .filter_map(|t| ctx.live_timed_table(&t.name))
        .collect();

    for (i, (num_tbl, num_raw_time)) in live_facts.iter().enumerate() {
        for (j, (den_tbl, den_raw_time)) in live_facts.iter().enumerate() {
            if i == j {
                continue;
            }
            let num_traps = traps_by_table.get(&num_tbl.name);
            let den_traps = traps_by_table.get(&den_tbl.name);
            let has_any_trap = num_traps.is_some_and(|tr| tr.distinct_trap_count() > 0)
                || den_traps.is_some_and(|tr| tr.distinct_trap_count() > 0);
            if !has_any_trap {
                continue;
            }
            // Only pair fact tables that share a parent dimension (natural funnel/ratio relationship).
            let Some((parent, num_fk, den_fk, cat_col)) = find_shared_parent_category(ctx, num_tbl, den_tbl)
            else {
                continue;
            };
            if !col_survives_migration(ctx, num_traps, num_fk)
                || !col_survives_migration(ctx, den_traps, den_fk)
            {
                continue;
            }
            let Some(num_view) = build_cleaned_table_view_tagged(ctx, &num_tbl.name, traps_by_table, "_num")
            else {
                continue;
            };
            let Some(den_view) = build_cleaned_table_view_tagged(ctx, &den_tbl.name, traps_by_table, "_den")
            else {
                continue;
            };
            let (beats, ivs) = merge_provenance(
                &num_view.elicited_beat_ids,
                &num_view.intervention_types,
                &den_view.elicited_beat_ids,
                &den_view.intervention_types,
            );
            if ivs.is_empty() {
                continue;
            }

            let num_label = humanize_table_name(&num_tbl.name);
            let den_label = humanize_table_name(&den_tbl.name);
            let cte_head = join_cte_prefix(&[&num_view.cte_sql, &den_view.cte_sql]);

            // 1a. Monthly ratio of `num_tbl` to `den_tbl`.
            let gold_monthly = format!(
                "{cte_head}__nm AS (SELECT CAST(DATE_TRUNC('month', {}) AS DATE) AS month, COUNT(*)::DOUBLE AS n \
                 FROM {} GROUP BY 1), \
                 __dm AS (SELECT CAST(DATE_TRUNC('month', {}) AS DATE) AS month, COUNT(*)::DOUBLE AS d \
                 FROM {} GROUP BY 1) \
                 SELECT n.month, ROUND(n.n / d.d, 4) AS ratio \
                 FROM __nm n JOIN __dm d ON d.month = n.month \
                 WHERE d.d > 0 ORDER BY 1",
                num_view.time_col, num_view.from_name, den_view.time_col, den_view.from_name
            );
            let naive_monthly = format!(
                "WITH __nm AS (SELECT CAST(DATE_TRUNC('month', {num_raw_time}) AS DATE) AS month, COUNT(*)::DOUBLE AS n \
                 FROM {} GROUP BY 1), \
                 __dm AS (SELECT CAST(DATE_TRUNC('month', {den_raw_time}) AS DATE) AS month, COUNT(*)::DOUBLE AS d \
                 FROM {} GROUP BY 1) \
                 SELECT n.month, ROUND(n.n / d.d, 4) AS ratio \
                 FROM __nm n JOIN __dm d ON d.month = n.month \
                 WHERE d.d > 0 ORDER BY 1",
                num_tbl.name, den_tbl.name
            );
            match ctx.try_emit(
                format!("shape:ratio_monthly:{}:{}", num_tbl.name, den_tbl.name),
                format!(
                    "From {} through {} (UTC), what was the monthly ratio of {num_label} to \
                     {den_label} (count of {num_label} divided by count of {den_label})?",
                    ctx.start_day, ctx.anchor_day
                ),
                gold_monthly,
                &[&naive_monthly],
                monthly_float_contract(
                    "ratio",
                    &format!("monthly ratio of {num_label} to {den_label}"),
                    1e-2,
                    1e-3,
                ),
                beats.clone(),
                ivs.clone(),
            ) {
                Ok(item) => out.push(item),
                Err(e) => skipped.push(format!("shape:ratio_monthly:{}:{}: {e}", num_tbl.name, den_tbl.name)),
            }

            // 1b. Investigative: which shared-parent segment had the highest ratio?
            let p_name = &parent.name;
            let p_pk = &parent.pkey;
            let parent_label = humanize_table_name(p_name);
            let cat_label = humanize_column_name(cat_col);
            let tie_seg = format!(
                "{cte_head}__ns AS (SELECT p.{cat_col} AS segment, COUNT(*)::DOUBLE AS n \
                 FROM {} c JOIN {p_name} p ON p.{p_pk} = c.{num_fk} WHERE p.{cat_col} IS NOT NULL GROUP BY 1), \
                 __ds AS (SELECT p.{cat_col} AS segment, COUNT(*)::DOUBLE AS d \
                 FROM {} c JOIN {p_name} p ON p.{p_pk} = c.{den_fk} WHERE p.{cat_col} IS NOT NULL GROUP BY 1) \
                 SELECT n.segment, (n.n / d.d) AS ratio \
                 FROM __ns n JOIN __ds d ON d.segment = n.segment \
                 WHERE d.d >= 5 ORDER BY ratio DESC, n.segment ASC LIMIT 2",
                num_view.from_name, den_view.from_name
            );
            let gold_seg = format!(
                "{cte_head}__ns AS (SELECT p.{cat_col} AS segment, COUNT(*)::DOUBLE AS n \
                 FROM {} c JOIN {p_name} p ON p.{p_pk} = c.{num_fk} WHERE p.{cat_col} IS NOT NULL GROUP BY 1), \
                 __ds AS (SELECT p.{cat_col} AS segment, COUNT(*)::DOUBLE AS d \
                 FROM {} c JOIN {p_name} p ON p.{p_pk} = c.{den_fk} WHERE p.{cat_col} IS NOT NULL GROUP BY 1) \
                 SELECT n.segment FROM __ns n JOIN __ds d ON d.segment = n.segment \
                 WHERE d.d >= 5 ORDER BY (n.n / d.d) DESC, n.segment ASC LIMIT 1",
                num_view.from_name, den_view.from_name
            );
            let naive_seg = format!(
                "WITH __ns AS (SELECT p.{cat_col} AS segment, COUNT(*)::DOUBLE AS n \
                 FROM {} c JOIN {p_name} p ON p.{p_pk} = c.{num_fk} WHERE p.{cat_col} IS NOT NULL GROUP BY 1), \
                 __ds AS (SELECT p.{cat_col} AS segment, COUNT(*)::DOUBLE AS d \
                 FROM {} c JOIN {p_name} p ON p.{p_pk} = c.{den_fk} WHERE p.{cat_col} IS NOT NULL GROUP BY 1) \
                 SELECT n.segment FROM __ns n JOIN __ds d ON d.segment = n.segment \
                 WHERE d.d >= 5 ORDER BY (n.n / d.d) DESC, n.segment ASC LIMIT 1",
                num_tbl.name, den_tbl.name
            );
            if let Ok(item) = ctx.try_emit_investigative(
                format!("shape:ratio_top_segment:{}:{}:{cat_col}", num_tbl.name, den_tbl.name),
                format!(
                    "Which {parent_label} {cat_label} had the highest ratio of {num_label} to {den_label}?"
                ),
                gold_seg,
                &tie_seg,
                &[&naive_seg],
                single_winner_contract("segment", "string", &format!("{cat_label} with highest ratio")),
                beats,
                ivs,
            ) {
                out.push(item);
            }
            // Emit at most one ratio pair per numerator table to avoid combinatorial blow-up.
            break;
        }
    }
    out
}

/// Cross-table metric shapes spanning two *distinct* trapped tables `(A, B)`, with strict
/// leave-one-out verification: `naive_both` (raw A + raw B), `partial_a_only` (clean A + raw B),
/// and `partial_b_only` (raw A + clean B) must ALL fail to match `gold_df`.
fn compile_cross_table_metric_shapes(
    ctx: &IrCtx<'_>,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    struct TableMetric {
        agg_expr: String,
        where_sql: String,
        phrase: String,
        col_tag: String,
    }

    let pick_metric = |tbl: &Table, traps: &TableTraps| -> TableMetric {
        if let Some(sc) =
            traps.scales.first().filter(|s| col_survives_migration(ctx, Some(traps), &s.col))
        {
            let col = &sc.col;
            TableMetric {
                agg_expr: format!("SUM({col}::DOUBLE)"),
                where_sql: format!(" WHERE {col} IS NOT NULL"),
                phrase: format!("total {} ({})", humanize_column_name(col), humanize_table_name(&tbl.name)),
                col_tag: col.clone(),
            }
        } else if let Some(sn) =
            traps.sentinels.first().filter(|s| col_survives_migration(ctx, Some(traps), &s.col))
        {
            let col = &sn.col;
            TableMetric {
                agg_expr: format!("SUM({col}::DOUBLE)"),
                where_sql: format!(" WHERE {col} IS NOT NULL"),
                phrase: format!("total {} ({})", humanize_column_name(col), humanize_table_name(&tbl.name)),
                col_tag: col.clone(),
            }
        } else {
            TableMetric {
                agg_expr: "COUNT(*)::DOUBLE".to_owned(),
                where_sql: String::new(),
                phrase: format!("{} count", humanize_table_name(&tbl.name)),
                col_tag: "count".to_owned(),
            }
        }
    };

    let mut trapped_tables: Vec<(&Table, &str, &TableTraps)> = ctx
        .world
        .schema
        .tables
        .iter()
        .filter(|t| !t.name.starts_with("dim_"))
        .filter(|t| !is_migrated_old_table(ctx, traps_by_table, &t.name))
        .filter_map(|t| {
            let traps = traps_by_table.get(&t.name)?;
            if traps.distinct_trap_count() == 0 {
                return None;
            }
            let (tbl, raw_time) = ctx.live_timed_table(&t.name)?;
            Some((tbl, raw_time, traps))
        })
        .collect();
    trapped_tables.sort_by_key(|a| std::cmp::Reverse(a.2.distinct_trap_count()));

    let mut out = Vec::new();
    for i in 0..trapped_tables.len() {
        for j in (i + 1)..trapped_tables.len() {
            let (tbl_a, raw_a_time, traps_a) = trapped_tables[i];
            let (tbl_b, raw_b_time, traps_b) = trapped_tables[j];

            // Only pair tables that are relationally connected (share a parent dimension or
            // reference one another) so the resulting cross-table ratio is a coherent business KPI.
            let related = tbl_a.foreign_keys.iter().any(|fa| {
                fa.references == tbl_b.name
                    || tbl_b.foreign_keys.iter().any(|fb| fb.references == fa.references)
            }) || tbl_b.foreign_keys.iter().any(|fb| fb.references == tbl_a.name);
            if !related {
                continue;
            }

            let Some(view_a) = build_cleaned_table_view_tagged(ctx, &tbl_a.name, traps_by_table, "_xa") else {
                continue;
            };
            let Some(view_b) = build_cleaned_table_view_tagged(ctx, &tbl_b.name, traps_by_table, "_xb") else {
                continue;
            };
            if view_a.intervention_types.is_empty() || view_b.intervention_types.is_empty() {
                continue;
            }

            let met_a = pick_metric(tbl_a, traps_a);
            let met_b = pick_metric(tbl_b, traps_b);
            let (beats, ivs) = merge_provenance(
                &view_a.elicited_beat_ids,
                &view_a.intervention_types,
                &view_b.elicited_beat_ids,
                &view_b.intervention_types,
            );

            // Helper to build monthly ratio SQL for any (A_src, B_src) combination.
            let build_monthly = |cte_parts: &[&str], a_from: &str, a_t: &str, b_from: &str, b_t: &str| {
                let head = join_cte_prefix(cte_parts);
                format!(
                    "{head}__ma AS (SELECT CAST(DATE_TRUNC('month', {a_t}) AS DATE) AS month, \
                     {} AS va FROM {a_from}{} GROUP BY 1), \
                     __mb AS (SELECT CAST(DATE_TRUNC('month', {b_t}) AS DATE) AS month, \
                     {} AS vb FROM {b_from}{} GROUP BY 1) \
                     SELECT a.month, ROUND(a.va / b.vb, 4) AS ratio \
                     FROM __ma a JOIN __mb b ON b.month = a.month \
                     WHERE b.vb > 0 ORDER BY 1",
                    met_a.agg_expr, met_a.where_sql, met_b.agg_expr, met_b.where_sql
                )
            };

            let gold_m = build_monthly(
                &[&view_a.cte_sql, &view_b.cte_sql],
                &view_a.from_name,
                &view_a.time_col,
                &view_b.from_name,
                &view_b.time_col,
            );
            let naive_both_m = build_monthly(&[], &tbl_a.name, raw_a_time, &tbl_b.name, raw_b_time);
            let partial_a_m = build_monthly(
                &[&view_a.cte_sql],
                &view_a.from_name,
                &view_a.time_col,
                &tbl_b.name,
                raw_b_time,
            );
            let partial_b_m = build_monthly(
                &[&view_b.cte_sql],
                &tbl_a.name,
                raw_a_time,
                &view_b.from_name,
                &view_b.time_col,
            );

            match ctx.try_emit(
                format!("shape:xtable_monthly_ratio:{}:{}:{}:{}", tbl_a.name, met_a.col_tag, tbl_b.name, met_b.col_tag),
                format!(
                    "From {} through {} (UTC), what was the monthly ratio of {} divided by {}?",
                    ctx.start_day, ctx.anchor_day, met_a.phrase, met_b.phrase
                ),
                gold_m,
                &[&naive_both_m, &partial_a_m, &partial_b_m],
                monthly_float_contract(
                    "ratio",
                    &format!("monthly ratio of {} to {}", met_a.phrase, met_b.phrase),
                    1e-2,
                    1e-3,
                ),
                beats.clone(),
                ivs.clone(),
            ) {
                Ok(item) => out.push(item),
                Err(e) => skipped.push(format!("shape:xtable_monthly_ratio:{}:{}: {e}", tbl_a.name, tbl_b.name)),
            }

            // If both trapped tables share a parent dimension with a category column, also emit a
            // segment-level cross-table ratio with strict 3-way leave-one-out verification.
            if let Some((parent, fk_a, fk_b, cat_col)) = find_shared_parent_category(ctx, tbl_a, tbl_b)
                && col_survives_migration(ctx, Some(traps_a), fk_a)
                && col_survives_migration(ctx, Some(traps_b), fk_b)
            {
                let p_name = &parent.name;
                let p_pk = &parent.pkey;
                let parent_label = humanize_table_name(p_name);
                let cat_label = humanize_column_name(cat_col);

                let build_seg = |cte_parts: &[&str], a_from: &str, b_from: &str| {
                    let head = join_cte_prefix(cte_parts);
                    let wa = if met_a.where_sql.is_empty() {
                        format!(" WHERE p.{cat_col} IS NOT NULL")
                    } else {
                        format!("{} AND p.{cat_col} IS NOT NULL", met_a.where_sql)
                    };
                    let wb = if met_b.where_sql.is_empty() {
                        format!(" WHERE p.{cat_col} IS NOT NULL")
                    } else {
                        format!("{} AND p.{cat_col} IS NOT NULL", met_b.where_sql)
                    };
                    format!(
                        "{head}__sa AS (SELECT p.{cat_col} AS segment, {} AS va \
                         FROM {a_from} c JOIN {p_name} p ON p.{p_pk} = c.{fk_a}{wa} GROUP BY 1), \
                         __sb AS (SELECT p.{cat_col} AS segment, {} AS vb \
                         FROM {b_from} c JOIN {p_name} p ON p.{p_pk} = c.{fk_b}{wb} GROUP BY 1) \
                         SELECT a.segment, ROUND(a.va / b.vb, 4) AS ratio \
                         FROM __sa a JOIN __sb b ON b.segment = a.segment \
                         WHERE b.vb > 0 ORDER BY 1",
                        met_a.agg_expr, met_b.agg_expr
                    )
                };

                let gold_s = build_seg(&[&view_a.cte_sql, &view_b.cte_sql], &view_a.from_name, &view_b.from_name);
                let naive_both_s = build_seg(&[], &tbl_a.name, &tbl_b.name);
                let partial_a_s = build_seg(&[&view_a.cte_sql], &view_a.from_name, &tbl_b.name);
                let partial_b_s = build_seg(&[&view_b.cte_sql], &tbl_a.name, &view_b.from_name);

                let contract = OutputContract {
                    grain: format!("one row per {cat_label}"),
                    columns: vec![
                        col_spec("segment", "string", &format!("{cat_label} value")),
                        col_spec("ratio", "float", &format!("ratio of {} to {}", met_a.phrase, met_b.phrase)),
                    ],
                    ordered: true,
                    order_by_roles: vec!["segment".to_owned()],
                    rtol: 1e-2,
                    atol: 1e-3,
                    allow_percent_scale: false,
                };
                match ctx.try_emit(
                    format!("shape:xtable_seg_ratio:{}:{}:{cat_col}", tbl_a.name, tbl_b.name),
                    format!(
                        "From {} through {} (UTC), for each {parent_label} {cat_label}, what was \
                         the ratio of {} divided by {}?",
                        ctx.start_day, ctx.anchor_day, met_a.phrase, met_b.phrase
                    ),
                    gold_s,
                    &[&naive_both_s, &partial_a_s, &partial_b_s],
                    contract,
                    beats,
                    ivs,
                ) {
                    Ok(item) => out.push(item),
                    Err(e) => skipped.push(format!("shape:xtable_seg_ratio:{}:{}: {e}", tbl_a.name, tbl_b.name)),
                }
            }
        }
    }
    out
}

/// Shape 2: Monthly per-entity intensity (`COUNT(*) / COUNT(DISTINCT parent_fk)`).
fn compile_per_entity_intensity_shapes(
    ctx: &IrCtx<'_>,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    for (table, traps) in traps_by_table {
        if traps.distinct_trap_count() == 0 || is_migrated_old_table(ctx, traps_by_table, table) {
            continue;
        }
        let Some((tbl, raw_time)) = ctx.live_timed_table(table) else { continue };
        let Some(fk) = tbl
            .foreign_keys
            .iter()
            .find(|f| ctx.has_table(&f.references) && col_survives_migration(ctx, Some(traps), &f.column))
        else {
            continue;
        };
        let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { continue };
        if view.intervention_types.is_empty() {
            continue;
        }

        let tbl_label = humanize_table_name(table);
        let parent_label = humanize_table_name(&fk.references);
        let fk_col = &fk.column;
        let prefix = if view.cte_sql.is_empty() { String::new() } else { format!("{} ", view.cte_sql) };

        let gold = format!(
            "{prefix}SELECT CAST(DATE_TRUNC('month', {}) AS DATE) AS month, \
             ROUND(COUNT(*)::DOUBLE / NULLIF(COUNT(DISTINCT {fk_col}), 0), 2) AS avg_per_entity \
             FROM {} WHERE {fk_col} IS NOT NULL GROUP BY 1 ORDER BY 1",
            view.time_col, view.from_name
        );
        let naive = format!(
            "SELECT CAST(DATE_TRUNC('month', {raw_time}) AS DATE) AS month, \
             ROUND(COUNT(*)::DOUBLE / NULLIF(COUNT(DISTINCT {fk_col}), 0), 2) AS avg_per_entity \
             FROM {table} WHERE {fk_col} IS NOT NULL GROUP BY 1 ORDER BY 1"
        );
        match ctx.try_emit(
            format!("shape:intensity_monthly:{table}:{fk_col}"),
            format!(
                "What was the monthly average number of {tbl_label} per active {parent_label} \
                 from {} through {} (UTC)?",
                ctx.start_day, ctx.anchor_day
            ),
            gold,
            &[&naive],
            monthly_float_contract(
                "avg_per_entity",
                &format!("monthly average {tbl_label} per active {parent_label}"),
                1e-2,
                1e-2,
            ),
            view.elicited_beat_ids,
            view.intervention_types,
        ) {
            Ok(item) => out.push(item),
            Err(e) => skipped.push(format!("shape:intensity_monthly:{table}:{fk_col}: {e}")),
        }
    }
    out
}

/// Shape 3: Sharpest `MoM` % decrease on a trapped metric + H1 vs. H2 segment share shift.
fn compile_period_and_share_shift_shapes(
    ctx: &IrCtx<'_>,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let total_days = (ctx.anchor - ctx.world.start()).as_days();
    let mid_day = iso_date(ctx.world.start().plus_days(total_days * 0.5));

    for (table, traps) in traps_by_table {
        if traps.distinct_trap_count() == 0 || is_migrated_old_table(ctx, traps_by_table, table) {
            continue;
        }
        let Some((tbl, raw_time)) = ctx.live_timed_table(table) else { continue };
        let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { continue };
        if view.intervention_types.is_empty() {
            continue;
        }

        let tbl_label = humanize_table_name(table);
        let cte_head = join_cte_prefix(&[&view.cte_sql]);

        // 3a. Investigative: sharpest MoM % decrease in average numeric metric.
        if let Some(col) = traps
            .scales
            .first()
            .map(|s| s.col.as_str())
            .filter(|c| col_survives_migration(ctx, Some(traps), c))
            .or_else(|| {
                traps
                    .sentinels
                    .first()
                    .map(|s| s.col.as_str())
                    .filter(|c| col_survives_migration(ctx, Some(traps), c))
            })
            .or_else(|| pick_numeric_col(tbl).filter(|c| col_survives_migration(ctx, Some(traps), c)))
        {
            let col_label = humanize_column_name(col);
            let tie_sql = format!(
                "{cte_head}__m AS (SELECT CAST(DATE_TRUNC('month', {}) AS DATE) AS month, \
                 AVG({col}::DOUBLE) AS v FROM {} WHERE {col} IS NOT NULL GROUP BY 1), \
                 __d AS (SELECT month, (v - LAG(v) OVER (ORDER BY month)) / NULLIF(LAG(v) OVER (ORDER BY month), 0) AS pct \
                 FROM __m) \
                 SELECT month, pct FROM __d WHERE pct IS NOT NULL ORDER BY pct ASC, month ASC LIMIT 2",
                view.time_col, view.from_name
            );
            let gold = format!(
                "{cte_head}__m AS (SELECT CAST(DATE_TRUNC('month', {}) AS DATE) AS month, \
                 AVG({col}::DOUBLE) AS v FROM {} WHERE {col} IS NOT NULL GROUP BY 1), \
                 __d AS (SELECT month, (v - LAG(v) OVER (ORDER BY month)) / NULLIF(LAG(v) OVER (ORDER BY month), 0) AS pct \
                 FROM __m) \
                 SELECT month FROM __d WHERE pct IS NOT NULL ORDER BY pct ASC, month ASC LIMIT 1",
                view.time_col, view.from_name
            );
            let naive = format!(
                "WITH __m AS (SELECT CAST(DATE_TRUNC('month', {raw_time}) AS DATE) AS month, \
                 AVG({col}::DOUBLE) AS v FROM {table} WHERE {col} IS NOT NULL GROUP BY 1), \
                 __d AS (SELECT month, (v - LAG(v) OVER (ORDER BY month)) / NULLIF(LAG(v) OVER (ORDER BY month), 0) AS pct \
                 FROM __m) \
                 SELECT month FROM __d WHERE pct IS NOT NULL ORDER BY pct ASC, month ASC LIMIT 1"
            );
            match ctx.try_emit_investigative(
                format!("shape:mom_pct_drop:{table}:{col}"),
                format!(
                    "Which UTC calendar month experienced the largest month-over-month percentage \
                     decrease in average {col_label} for {tbl_label}?"
                ),
                gold,
                &tie_sql,
                &[&naive],
                single_winner_contract(
                    "month",
                    "date",
                    "first day of UTC calendar month with largest MoM % decrease",
                ),
                view.elicited_beat_ids.clone(),
                view.intervention_types.clone(),
            ) {
                Ok(item) => out.push(item),
                Err(e) => skipped.push(format!("shape:mom_pct_drop:{table}:{col}: {e}")),
            }
        }

        // 3b. Investigative: H1 vs H2 segment share shift (hits rename_category, migrations, etc.).
        if let Some(cat_col) = traps
            .cat_renames
            .first()
            .map(|c| c.col.as_str())
            .filter(|c| col_survives_migration(ctx, Some(traps), c))
            .or_else(|| first_category_col(tbl).filter(|c| col_survives_migration(ctx, Some(traps), c)))
        {
            let cat_label = humanize_column_name(cat_col);
            let tie_sql = format!(
                "{cte_head}__b AS (SELECT {cat_col} AS segment, COUNT(*)::DOUBLE AS n FROM {} \
                 WHERE {} < DATE '{mid_day}' AND {cat_col} IS NOT NULL GROUP BY 1), \
                 __a AS (SELECT {cat_col} AS segment, COUNT(*)::DOUBLE AS n FROM {} \
                 WHERE {} >= DATE '{mid_day}' AND {cat_col} IS NOT NULL GROUP BY 1), \
                 __tb AS (SELECT SUM(n) AS tot FROM __b), \
                 __ta AS (SELECT SUM(n) AS tot FROM __a), \
                 __s AS (SELECT COALESCE(a.segment, b.segment) AS segment, \
                   COALESCE(a.n, 0.0) / NULLIF(ta.tot, 0.0) - COALESCE(b.n, 0.0) / NULLIF(tb.tot, 0.0) AS delta \
                   FROM __a a FULL OUTER JOIN __b b ON a.segment = b.segment, __ta ta, __tb tb) \
                 SELECT segment, delta FROM __s WHERE delta IS NOT NULL ORDER BY delta DESC, segment ASC LIMIT 2",
                view.from_name, view.time_col, view.from_name, view.time_col
            );
            let gold = format!(
                "{cte_head}__b AS (SELECT {cat_col} AS segment, COUNT(*)::DOUBLE AS n FROM {} \
                 WHERE {} < DATE '{mid_day}' AND {cat_col} IS NOT NULL GROUP BY 1), \
                 __a AS (SELECT {cat_col} AS segment, COUNT(*)::DOUBLE AS n FROM {} \
                 WHERE {} >= DATE '{mid_day}' AND {cat_col} IS NOT NULL GROUP BY 1), \
                 __tb AS (SELECT SUM(n) AS tot FROM __b), \
                 __ta AS (SELECT SUM(n) AS tot FROM __a), \
                 __s AS (SELECT COALESCE(a.segment, b.segment) AS segment, \
                   COALESCE(a.n, 0.0) / NULLIF(ta.tot, 0.0) - COALESCE(b.n, 0.0) / NULLIF(tb.tot, 0.0) AS delta \
                   FROM __a a FULL OUTER JOIN __b b ON a.segment = b.segment, __ta ta, __tb tb) \
                 SELECT segment FROM __s WHERE delta IS NOT NULL ORDER BY delta DESC, segment ASC LIMIT 1",
                view.from_name, view.time_col, view.from_name, view.time_col
            );
            let naive = format!(
                "WITH __b AS (SELECT {cat_col} AS segment, COUNT(*)::DOUBLE AS n FROM {table} \
                 WHERE {raw_time} < DATE '{mid_day}' AND {cat_col} IS NOT NULL GROUP BY 1), \
                 __a AS (SELECT {cat_col} AS segment, COUNT(*)::DOUBLE AS n FROM {table} \
                 WHERE {raw_time} >= DATE '{mid_day}' AND {cat_col} IS NOT NULL GROUP BY 1), \
                 __tb AS (SELECT SUM(n) AS tot FROM __b), \
                 __ta AS (SELECT SUM(n) AS tot FROM __a), \
                 __s AS (SELECT COALESCE(a.segment, b.segment) AS segment, \
                   COALESCE(a.n, 0.0) / NULLIF(ta.tot, 0.0) - COALESCE(b.n, 0.0) / NULLIF(tb.tot, 0.0) AS delta \
                   FROM __a a FULL OUTER JOIN __b b ON a.segment = b.segment, __ta ta, __tb tb) \
                 SELECT segment FROM __s WHERE delta IS NOT NULL ORDER BY delta DESC, segment ASC LIMIT 1"
            );
            if let Ok(item) = ctx.try_emit_investigative(
                format!("shape:share_shift:{table}:{cat_col}"),
                format!(
                    "Comparing the period before {mid_day} versus on or after {mid_day} (UTC), \
                     which {cat_label} gained the largest share of total {tbl_label}?"
                ),
                gold,
                &tie_sql,
                &[&naive],
                single_winner_contract("segment", "string", &format!("{cat_label} with largest share gain")),
                view.elicited_beat_ids,
                view.intervention_types,
            ) {
                out.push(item);
            }
        }
    }
    out
}

/// Shape 4: Point-in-time (`AS OF` event time) SCD-2 join verified against BOTH naive fan-out
/// AND naive `is_current = TRUE` joins (and composed with any active traps on the child fact).
fn compile_scd2_pit_shapes(
    ctx: &IrCtx<'_>,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    for dim_tbl in &ctx.world.schema.tables {
        let dim_name = &dim_tbl.name;
        if !ctx.has_table(dim_name) {
            continue;
        }
        let is_scd2 = dim_tbl.columns.iter().any(|c| c.name == "is_current")
            && dim_tbl.columns.iter().any(|c| c.name == "entity_key")
            && dim_tbl.columns.iter().any(|c| c.name == "valid_from")
            && dim_tbl.columns.iter().any(|c| c.name == "valid_to");
        if !is_scd2 {
            continue;
        }
        let extra_versions = query_scalar_f64(
            ctx.sql,
            ctx.snapshots,
            &format!("SELECT (COUNT(*) - COUNT(DISTINCT entity_key))::DOUBLE FROM {dim_name}"),
        )
        .unwrap_or(0.0);
        if extra_versions < 1.0 {
            continue;
        }
        let Some(cat_col) = first_category_col(dim_tbl) else { continue };
        let dim_pk = &dim_tbl.pkey;
        let dim_label = humanize_table_name(dim_name);
        let cat_label = humanize_column_name(cat_col);

        for child in &ctx.world.schema.tables {
            if child.name == *dim_name || is_migrated_old_table(ctx, traps_by_table, &child.name) {
                continue;
            }
            let Some((_, _)) = ctx.live_timed_table(&child.name) else { continue };
            let Some(fk) = child.foreign_keys.iter().find(|f| f.references == *dim_name) else {
                continue;
            };
            let child_traps = traps_by_table.get(&child.name);
            if !col_survives_migration(ctx, child_traps, &fk.column) {
                continue;
            }
            let Some(view) = build_cleaned_table_view_tagged(ctx, &child.name, traps_by_table, "_pit")
            else {
                continue;
            };

            let fk_col = &fk.column;
            let child_label = humanize_table_name(&child.name);
            let prefix = if view.cte_sql.is_empty() { String::new() } else { format!("{} ", view.cte_sql) };
            let from_c = &view.from_name;
            let v_time = &view.time_col;

            let gold = format!(
                "{prefix}SELECT pit.{cat_col} AS segment, COUNT(*) AS record_count \
                 FROM {from_c} f \
                 JOIN {dim_name} ver ON ver.{dim_pk} = f.{fk_col} \
                 JOIN {dim_name} pit ON pit.entity_key = ver.entity_key \
                   AND f.{v_time} >= pit.valid_from \
                   AND (pit.valid_to IS NULL OR f.{v_time} < pit.valid_to) \
                 WHERE pit.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY 1"
            );
            let naive_fanout = format!(
                "SELECT d.{cat_col} AS segment, COUNT(*) AS record_count \
                 FROM {} f \
                 JOIN {dim_name} ver ON ver.{dim_pk} = f.{fk_col} \
                 JOIN {dim_name} d ON d.entity_key = ver.entity_key \
                 WHERE d.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY 1",
                child.name
            );
            let naive_current = format!(
                "SELECT cur.{cat_col} AS segment, COUNT(*) AS record_count \
                 FROM {} f \
                 JOIN {dim_name} ver ON ver.{dim_pk} = f.{fk_col} \
                 JOIN {dim_name} cur ON cur.entity_key = ver.entity_key AND cur.is_current = TRUE \
                 WHERE cur.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY 1",
                child.name
            );

            let beats = view.elicited_beat_ids;
            let mut ivs = view.intervention_types;
            if !ivs.iter().any(|k| k == "scd2_point_in_time") {
                ivs.push("scd2_point_in_time".to_owned());
            }

            match ctx.try_emit(
                format!("shape:scd2_pit_segment:{dim_name}:{}:{cat_col}", child.name),
                format!(
                    "From {} through {} (UTC), how many {child_label} occurred for each \
                     {dim_label} {cat_label} as recorded at the time of the event (point-in-time)?",
                    ctx.start_day, ctx.anchor_day
                ),
                gold,
                &[&naive_fanout, &naive_current],
                segment_int_contract(&cat_label, "record_count", "total point-in-time records"),
                beats,
                ivs,
            ) {
                Ok(item) => {
                    out.push(item);
                    break;
                }
                Err(e) => skipped.push(format!("shape:scd2_pit_segment:{dim_name}:{}: {e}", child.name)),
            }
        }
    }
    out
}

fn pick_trapped_numeric_col<'a>(
    ctx: &IrCtx<'_>,
    tbl: &'a Table,
    traps: &'a TableTraps,
) -> Option<&'a str> {
    traps
        .scales
        .first()
        .map(|s| s.col.as_str())
        .filter(|c| col_survives_migration(ctx, Some(traps), c))
        .or_else(|| {
            traps
                .sentinels
                .first()
                .map(|s| s.col.as_str())
                .filter(|c| col_survives_migration(ctx, Some(traps), c))
        })
        .or_else(|| pick_numeric_col(tbl).filter(|c| col_survives_migration(ctx, Some(traps), c)))
}

/// Shape 5: Cohort 30-day repeat-activity retention per parent entity.
fn compile_cohort_retention_shapes(
    ctx: &IrCtx<'_>,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let maturity_cutoff = iso_date(ctx.anchor.plus_days(-30.0));
    for (table, traps) in traps_by_table {
        if traps.distinct_trap_count() == 0 || is_migrated_old_table(ctx, traps_by_table, table) {
            continue;
        }
        let Some((tbl, raw_time)) = ctx.live_timed_table(table) else { continue };
        let Some(fk) = tbl
            .foreign_keys
            .iter()
            .find(|f| ctx.has_table(&f.references) && col_survives_migration(ctx, Some(traps), &f.column))
        else {
            continue;
        };
        let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { continue };
        if view.intervention_types.is_empty() {
            continue;
        }

        let fk_col = &fk.column;
        let tbl_label = humanize_table_name(table);
        let parent_label = humanize_table_name(&fk.references);
        let cte_head = join_cte_prefix(&[&view.cte_sql]);
        let from_v = &view.from_name;
        let v_time = &view.time_col;

        let gold = format!(
            "{cte_head}__first AS (SELECT {fk_col} AS eid, MIN({v_time}) AS first_ts FROM {from_v} \
             WHERE {fk_col} IS NOT NULL GROUP BY 1), \
             __ret AS (SELECT CAST(DATE_TRUNC('month', f.first_ts) AS DATE) AS cohort_month, \
               CASE WHEN EXISTS (SELECT 1 FROM {from_v} e WHERE e.{fk_col} = f.eid \
                 AND e.{v_time} > f.first_ts AND e.{v_time} <= f.first_ts + INTERVAL '30 days') \
               THEN 1.0 ELSE 0.0 END AS retained \
               FROM __first f WHERE f.first_ts < DATE '{maturity_cutoff}') \
             SELECT cohort_month, ROUND(AVG(retained), 4) AS retention_rate \
             FROM __ret GROUP BY 1 ORDER BY 1"
        );
        let naive = format!(
            "WITH __first AS (SELECT {fk_col} AS eid, MIN({raw_time}) AS first_ts FROM {table} \
             WHERE {fk_col} IS NOT NULL GROUP BY 1), \
             __ret AS (SELECT CAST(DATE_TRUNC('month', f.first_ts) AS DATE) AS cohort_month, \
               CASE WHEN EXISTS (SELECT 1 FROM {table} e WHERE e.{fk_col} = f.eid \
                 AND e.{raw_time} > f.first_ts AND e.{raw_time} <= f.first_ts + INTERVAL '30 days') \
               THEN 1.0 ELSE 0.0 END AS retained \
               FROM __first f WHERE f.first_ts < DATE '{maturity_cutoff}') \
             SELECT cohort_month, ROUND(AVG(retained), 4) AS retention_rate \
             FROM __ret GROUP BY 1 ORDER BY 1"
        );

        match ctx.try_emit(
            format!("shape:cohort_retention:{table}:{fk_col}"),
            format!(
                "For each UTC calendar month before {maturity_cutoff}, of {parent_label} entities \
                 whose first {tbl_label} record occurred in that month, what fraction had a \
                 subsequent {tbl_label} record within 30 days?"
            ),
            gold,
            &[&naive],
            monthly_float_contract("retention_rate", "30-day repeat-activity retention rate", 1e-2, 1e-3),
            view.elicited_beat_ids,
            view.intervention_types,
        ) {
            Ok(item) => out.push(item),
            Err(e) => skipped.push(format!("shape:cohort_retention:{table}:{fk_col}: {e}")),
        }
    }
    out
}

/// Shape 6: Top-5 entity concentration / Pareto share (investigative peak concentration month).
fn compile_concentration_shapes(
    ctx: &IrCtx<'_>,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    for (table, traps) in traps_by_table {
        if traps.distinct_trap_count() == 0 || is_migrated_old_table(ctx, traps_by_table, table) {
            continue;
        }
        let Some((tbl, raw_time)) = ctx.live_timed_table(table) else { continue };
        let Some(fk) = tbl
            .foreign_keys
            .iter()
            .find(|f| ctx.has_table(&f.references) && col_survives_migration(ctx, Some(traps), &f.column))
        else {
            continue;
        };
        let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { continue };
        if view.intervention_types.is_empty() {
            continue;
        }

        let fk_col = &fk.column;
        let tbl_label = humanize_table_name(table);
        let parent_label = humanize_table_name(&fk.references);
        let cte_head = join_cte_prefix(&[&view.cte_sql]);
        let from_v = &view.from_name;
        let v_time = &view.time_col;

        let (agg_expr, where_extra, metric_phrase) =
            if let Some(col) = pick_trapped_numeric_col(ctx, tbl, traps) {
                (
                    format!("SUM({col}::DOUBLE)"),
                    format!(" AND {col} IS NOT NULL AND {col} > 0"),
                    format!("total {}", humanize_column_name(col)),
                )
            } else {
                ("COUNT(*)::DOUBLE".to_owned(), String::new(), "total volume".to_owned())
            };

        let tie_sql = format!(
            "{cte_head}__e AS (SELECT CAST(DATE_TRUNC('month', {v_time}) AS DATE) AS month, {fk_col} AS eid, \
             {agg_expr} AS v FROM {from_v} WHERE {fk_col} IS NOT NULL{where_extra} GROUP BY 1, 2), \
             __r AS (SELECT month, v, ROW_NUMBER() OVER (PARTITION BY month ORDER BY v DESC, eid ASC) AS rn, \
             SUM(v) OVER (PARTITION BY month) AS tot FROM __e) \
             SELECT month, SUM(CASE WHEN rn <= 5 THEN v ELSE 0.0 END) / NULLIF(MAX(tot), 0.0) AS top5_share \
             FROM __r GROUP BY 1 HAVING COUNT(*) >= 10 ORDER BY top5_share DESC, month ASC LIMIT 2"
        );
        let gold = format!(
            "{cte_head}__e AS (SELECT CAST(DATE_TRUNC('month', {v_time}) AS DATE) AS month, {fk_col} AS eid, \
             {agg_expr} AS v FROM {from_v} WHERE {fk_col} IS NOT NULL{where_extra} GROUP BY 1, 2), \
             __r AS (SELECT month, v, ROW_NUMBER() OVER (PARTITION BY month ORDER BY v DESC, eid ASC) AS rn, \
             SUM(v) OVER (PARTITION BY month) AS tot FROM __e) \
             SELECT month FROM ( \
               SELECT month, SUM(CASE WHEN rn <= 5 THEN v ELSE 0.0 END) / NULLIF(MAX(tot), 0.0) AS top5_share \
               FROM __r GROUP BY 1 HAVING COUNT(*) >= 10 \
             ) ORDER BY top5_share DESC, month ASC LIMIT 1"
        );
        let naive = format!(
            "WITH __e AS (SELECT CAST(DATE_TRUNC('month', {raw_time}) AS DATE) AS month, {fk_col} AS eid, \
             {agg_expr} AS v FROM {table} WHERE {fk_col} IS NOT NULL{where_extra} GROUP BY 1, 2), \
             __r AS (SELECT month, v, ROW_NUMBER() OVER (PARTITION BY month ORDER BY v DESC, eid ASC) AS rn, \
             SUM(v) OVER (PARTITION BY month) AS tot FROM __e) \
             SELECT month FROM ( \
               SELECT month, SUM(CASE WHEN rn <= 5 THEN v ELSE 0.0 END) / NULLIF(MAX(tot), 0.0) AS top5_share \
               FROM __r GROUP BY 1 HAVING COUNT(*) >= 10 \
             ) ORDER BY top5_share DESC, month ASC LIMIT 1"
        );

        match ctx.try_emit_investigative(
            format!("shape:top5_concentration:{table}:{fk_col}"),
            format!(
                "Among UTC calendar months with at least 10 active {parent_label} entities, which \
                 month had the highest share of {tbl_label} {metric_phrase} concentrated in the \
                 top 5 {parent_label} entities?"
            ),
            gold,
            &tie_sql,
            &[&naive],
            single_winner_contract("month", "date", "month with highest top-5 entity concentration"),
            view.elicited_beat_ids,
            view.intervention_types,
        ) {
            Ok(item) => out.push(item),
            Err(e) => skipped.push(format!("shape:top5_concentration:{table}:{fk_col}: {e}")),
        }
    }
    out
}

/// Shape 7: Monthly threshold breach rate / SLA compliance above a clean baseline P75 threshold.
fn compile_threshold_breach_shapes(
    ctx: &IrCtx<'_>,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    for (table, traps) in traps_by_table {
        if traps.distinct_trap_count() == 0 || is_migrated_old_table(ctx, traps_by_table, table) {
            continue;
        }
        let Some((tbl, raw_time)) = ctx.live_timed_table(table) else { continue };
        let Some(col) = pick_trapped_numeric_col(ctx, tbl, traps) else { continue };
        let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { continue };
        if view.intervention_types.is_empty() {
            continue;
        }

        let prefix = if view.cte_sql.is_empty() { String::new() } else { format!("{} ", view.cte_sql) };
        let from_v = &view.from_name;
        let v_time = &view.time_col;
        let Some(p75) = query_scalar_f64(
            ctx.sql,
            ctx.snapshots,
            &format!(
                "{prefix}SELECT PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY {col}::DOUBLE) \
                 FROM {from_v} WHERE {col} IS NOT NULL"
            ),
        ) else {
            continue;
        };
        let threshold = (p75 * 10.0).round() / 10.0;
        if !threshold.is_finite() || threshold <= 0.0 {
            continue;
        }
        let thresh_str = if (threshold - threshold.round()).abs() < 1e-6 {
            format!("{threshold:.0}")
        } else {
            format!("{threshold:.1}")
        };

        let tbl_label = humanize_table_name(table);
        let col_label = humanize_column_name(col);
        let gold = format!(
            "{prefix}SELECT CAST(DATE_TRUNC('month', {v_time}) AS DATE) AS month, \
             ROUND(AVG(CASE WHEN {col}::DOUBLE > {thresh_str} THEN 1.0 ELSE 0.0 END), 4) AS breach_rate \
             FROM {from_v} WHERE {col} IS NOT NULL GROUP BY 1 ORDER BY 1"
        );
        let naive = format!(
            "SELECT CAST(DATE_TRUNC('month', {raw_time}) AS DATE) AS month, \
             ROUND(AVG(CASE WHEN {col}::DOUBLE > {thresh_str} THEN 1.0 ELSE 0.0 END), 4) AS breach_rate \
             FROM {table} WHERE {col} IS NOT NULL GROUP BY 1 ORDER BY 1"
        );

        match ctx.try_emit(
            format!("shape:threshold_breach:{table}:{col}"),
            format!(
                "What was the monthly share of {tbl_label} records (excluding NULLs) where \
                 {col_label} exceeded {thresh_str} from {} through {} (UTC)?",
                ctx.start_day, ctx.anchor_day
            ),
            gold,
            &[&naive],
            monthly_float_contract(
                "breach_rate",
                &format!("monthly share of {tbl_label} with {col_label} > {thresh_str}"),
                1e-2,
                1e-3,
            ),
            view.elicited_beat_ids,
            view.intervention_types,
        ) {
            Ok(item) => out.push(item),
            Err(e) => skipped.push(format!("shape:threshold_breach:{table}:{col}: {e}")),
        }
    }
    out
}

/// Shape 8: Monthly average inter-event latency (`LAG` per entity) in days.
fn compile_inter_event_latency_shapes(
    ctx: &IrCtx<'_>,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    for (table, traps) in traps_by_table {
        if traps.distinct_trap_count() == 0 || is_migrated_old_table(ctx, traps_by_table, table) {
            continue;
        }
        let Some((tbl, raw_time)) = ctx.live_timed_table(table) else { continue };
        let Some(fk) = tbl
            .foreign_keys
            .iter()
            .find(|f| ctx.has_table(&f.references) && col_survives_migration(ctx, Some(traps), &f.column))
        else {
            continue;
        };
        let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { continue };
        if view.intervention_types.is_empty() {
            continue;
        }

        let fk_col = &fk.column;
        let tbl_label = humanize_table_name(table);
        let parent_label = humanize_table_name(&fk.references);
        let cte_head = join_cte_prefix(&[&view.cte_sql]);
        let from_v = &view.from_name;
        let v_time = &view.time_col;

        let gold = format!(
            "{cte_head}__g AS (SELECT CAST(DATE_TRUNC('month', {v_time}) AS DATE) AS month, \
             EXTRACT(EPOCH FROM ({v_time} - LAG({v_time}) OVER (PARTITION BY {fk_col} ORDER BY {v_time}))) / 86400.0 AS gap_days \
             FROM {from_v} WHERE {fk_col} IS NOT NULL) \
             SELECT month, ROUND(AVG(gap_days), 2) AS avg_gap_days \
             FROM __g WHERE gap_days IS NOT NULL GROUP BY 1 ORDER BY 1"
        );
        let naive = format!(
            "WITH __g AS (SELECT CAST(DATE_TRUNC('month', {raw_time}) AS DATE) AS month, \
             EXTRACT(EPOCH FROM ({raw_time} - LAG({raw_time}) OVER (PARTITION BY {fk_col} ORDER BY {raw_time}))) / 86400.0 AS gap_days \
             FROM {table} WHERE {fk_col} IS NOT NULL) \
             SELECT month, ROUND(AVG(gap_days), 2) AS avg_gap_days \
             FROM __g WHERE gap_days IS NOT NULL GROUP BY 1 ORDER BY 1"
        );

        match ctx.try_emit(
            format!("shape:inter_event_latency:{table}:{fk_col}"),
            format!(
                "For each UTC calendar month from {} through {}, what was the average number of \
                 days between consecutive {tbl_label} records for the same {parent_label} (grouped \
                 by the later record's month)?",
                ctx.start_day, ctx.anchor_day
            ),
            gold,
            &[&naive],
            monthly_float_contract("avg_gap_days", "average days between consecutive events", 2e-2, 5e-2),
            view.elicited_beat_ids,
            view.intervention_types,
        ) {
            Ok(item) => out.push(item),
            Err(e) => skipped.push(format!("shape:inter_event_latency:{table}:{fk_col}: {e}")),
        }
    }
    out
}

/// Shape 9: Trailing 3-month baseline anomaly (investigative month with largest positive gap
/// above the trailing 3-month average).
fn compile_trailing_anomaly_shapes(
    ctx: &IrCtx<'_>,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    for (table, traps) in traps_by_table {
        if traps.distinct_trap_count() == 0 || is_migrated_old_table(ctx, traps_by_table, table) {
            continue;
        }
        let Some((tbl, raw_time)) = ctx.live_timed_table(table) else { continue };
        let Some(col) = pick_trapped_numeric_col(ctx, tbl, traps) else { continue };
        let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { continue };
        if view.intervention_types.is_empty() {
            continue;
        }

        let tbl_label = humanize_table_name(table);
        let col_label = humanize_column_name(col);
        let cte_head = join_cte_prefix(&[&view.cte_sql]);
        let from_v = &view.from_name;
        let v_time = &view.time_col;

        let tie_sql = format!(
            "{cte_head}__m AS (SELECT CAST(DATE_TRUNC('month', {v_time}) AS DATE) AS month, \
             AVG({col}::DOUBLE) AS v FROM {from_v} WHERE {col} IS NOT NULL GROUP BY 1), \
             __w AS (SELECT month, v - AVG(v) OVER (ORDER BY month ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) AS gap, \
             COUNT(v) OVER (ORDER BY month ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) AS prev_n FROM __m) \
             SELECT month, gap FROM __w WHERE prev_n = 3 ORDER BY gap DESC, month ASC LIMIT 2"
        );
        let gold = format!(
            "{cte_head}__m AS (SELECT CAST(DATE_TRUNC('month', {v_time}) AS DATE) AS month, \
             AVG({col}::DOUBLE) AS v FROM {from_v} WHERE {col} IS NOT NULL GROUP BY 1), \
             __w AS (SELECT month, v - AVG(v) OVER (ORDER BY month ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) AS gap, \
             COUNT(v) OVER (ORDER BY month ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) AS prev_n FROM __m) \
             SELECT month FROM __w WHERE prev_n = 3 ORDER BY gap DESC, month ASC LIMIT 1"
        );
        let naive = format!(
            "WITH __m AS (SELECT CAST(DATE_TRUNC('month', {raw_time}) AS DATE) AS month, \
             AVG({col}::DOUBLE) AS v FROM {table} WHERE {col} IS NOT NULL GROUP BY 1), \
             __w AS (SELECT month, v - AVG(v) OVER (ORDER BY month ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) AS gap, \
             COUNT(v) OVER (ORDER BY month ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) AS prev_n FROM __m) \
             SELECT month FROM __w WHERE prev_n = 3 ORDER BY gap DESC, month ASC LIMIT 1"
        );

        match ctx.try_emit_investigative(
            format!("shape:trailing_3m_anomaly:{table}:{col}"),
            format!(
                "Among UTC calendar months with at least 3 preceding months, which month had the \
                 largest positive gap between its average {col_label} for {tbl_label} and the \
                 trailing 3-month average?"
            ),
            gold,
            &tie_sql,
            &[&naive],
            single_winner_contract("month", "date", "month with largest gap above trailing 3-month avg"),
            view.elicited_beat_ids,
            view.intervention_types,
        ) {
            Ok(item) => out.push(item),
            Err(e) => skipped.push(format!("shape:trailing_3m_anomaly:{table}:{col}: {e}")),
        }
    }
    out
}

/// Shape 10: Multi-hop star-schema grandparent attribution (`fact -> mid_dim -> grand_dim`).
fn compile_grandparent_rollup_shapes(
    ctx: &IrCtx<'_>,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    for (table, traps) in traps_by_table {
        if traps.distinct_trap_count() == 0 || is_migrated_old_table(ctx, traps_by_table, table) {
            continue;
        }
        let Some((tbl, _)) = ctx.live_timed_table(table) else { continue };
        let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { continue };
        if view.intervention_types.is_empty() {
            continue;
        }

        // Look for a 2-hop chain `tbl -> mid -> grand` where `grand` is not directly referenced by `tbl`.
        let chain = tbl.foreign_keys.iter().find_map(|fk1| {
            if !col_survives_migration(ctx, Some(traps), &fk1.column) || !ctx.has_table(&fk1.references) {
                return None;
            }
            let mid = ctx.find_table(&fk1.references)?;
            mid.foreign_keys.iter().find_map(|fk2| {
                if fk2.references == *table
                    || fk2.references == mid.name
                    || !ctx.has_table(&fk2.references)
                {
                    return None;
                }
                let grand = ctx.find_table(&fk2.references)?;
                let cat_col = first_category_col(grand)?;
                Some((fk1.column.as_str(), mid, fk2.column.as_str(), grand, cat_col))
            })
        });
        let Some((fk1_col, mid, fk2_col, grand, cat_col)) = chain else { continue };

        let prefix = if view.cte_sql.is_empty() { String::new() } else { format!("{} ", view.cte_sql) };
        let from_v = &view.from_name;
        let tbl_label = humanize_table_name(table);
        let grand_label = humanize_table_name(&grand.name);
        let cat_label = humanize_column_name(cat_col);

        let gold = format!(
            "{prefix}SELECT g.{cat_col} AS segment, COUNT(*) AS record_count \
             FROM {from_v} f \
             JOIN {} m ON m.{} = f.{fk1_col} \
             JOIN {} g ON g.{} = m.{fk2_col} \
             WHERE g.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY 1",
            mid.name, mid.pkey, grand.name, grand.pkey
        );
        let naive = format!(
            "SELECT g.{cat_col} AS segment, COUNT(*) AS record_count \
             FROM {table} f \
             JOIN {} m ON m.{} = f.{fk1_col} \
             JOIN {} g ON g.{} = m.{fk2_col} \
             WHERE g.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY 1",
            mid.name, mid.pkey, grand.name, grand.pkey
        );

        match ctx.try_emit(
            format!("shape:grandparent_rollup:{table}:{}:{cat_col}", grand.name),
            format!(
                "From {} through {} (UTC), how many {tbl_label} occurred for each {grand_label} \
                 {cat_label}?",
                ctx.start_day, ctx.anchor_day
            ),
            gold,
            &[&naive],
            segment_int_contract(&cat_label, "record_count", "total grandparent-attributed records"),
            view.elicited_beat_ids,
            view.intervention_types,
        ) {
            Ok(item) => out.push(item),
            Err(e) => skipped.push(format!("shape:grandparent_rollup:{table}:{}: {e}", grand.name)),
        }
    }
    out
}

/// Shape 11: First-touch attribution (average lifetime numeric total per entity grouped by
/// each entity's first-ever category).
fn compile_first_touch_shapes(
    ctx: &IrCtx<'_>,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    for (table, traps) in traps_by_table {
        if traps.distinct_trap_count() == 0 || is_migrated_old_table(ctx, traps_by_table, table) {
            continue;
        }
        let Some((tbl, raw_time)) = ctx.live_timed_table(table) else { continue };
        let Some(fk) = tbl
            .foreign_keys
            .iter()
            .find(|f| ctx.has_table(&f.references) && col_survives_migration(ctx, Some(traps), &f.column))
        else {
            continue;
        };
        let Some(cat_col) = traps
            .cat_renames
            .first()
            .map(|c| c.col.as_str())
            .filter(|c| col_survives_migration(ctx, Some(traps), c))
            .or_else(|| first_category_col(tbl).filter(|c| col_survives_migration(ctx, Some(traps), c)))
        else {
            continue;
        };
        let Some(num_col) = pick_trapped_numeric_col(ctx, tbl, traps) else { continue };
        let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { continue };
        if view.intervention_types.is_empty() {
            continue;
        }

        let fk_col = &fk.column;
        let tbl_label = humanize_table_name(table);
        let parent_label = humanize_table_name(&fk.references);
        let cat_label = humanize_column_name(cat_col);
        let col_label = humanize_column_name(num_col);
        let cte_head = join_cte_prefix(&[&view.cte_sql]);
        let from_v = &view.from_name;
        let v_time = &view.time_col;

        let gold = format!(
            "{cte_head}__ft AS (SELECT {fk_col} AS eid, ARG_MIN({cat_col}, {v_time}) AS first_cat, \
             SUM({num_col}::DOUBLE) AS ltv FROM {from_v} \
             WHERE {fk_col} IS NOT NULL AND {cat_col} IS NOT NULL AND {num_col} IS NOT NULL GROUP BY 1) \
             SELECT first_cat AS segment, ROUND(AVG(ltv), 2) AS avg_value \
             FROM __ft GROUP BY 1 ORDER BY 1"
        );
        let naive = format!(
            "WITH __ft AS (SELECT {fk_col} AS eid, ARG_MIN({cat_col}, {raw_time}) AS first_cat, \
             SUM({num_col}::DOUBLE) AS ltv FROM {table} \
             WHERE {fk_col} IS NOT NULL AND {cat_col} IS NOT NULL AND {num_col} IS NOT NULL GROUP BY 1) \
             SELECT first_cat AS segment, ROUND(AVG(ltv), 2) AS avg_value \
             FROM __ft GROUP BY 1 ORDER BY 1"
        );

        let contract = OutputContract {
            grain: format!("one row per first-touch {cat_label}"),
            columns: vec![
                col_spec("segment", "string", &format!("first-touch {cat_label}")),
                col_spec("avg_value", "float", &format!("average lifetime {col_label} per {parent_label}")),
            ],
            ordered: true,
            order_by_roles: vec!["segment".to_owned()],
            rtol: 2e-2,
            atol: 5e-2,
            allow_percent_scale: false,
        };
        match ctx.try_emit(
            format!("shape:first_touch:{table}:{cat_col}:{num_col}"),
            format!(
                "Grouping each {parent_label} by the {cat_label} of its earliest {tbl_label} \
                 record, what was the average cumulative {col_label} per {parent_label} from {} \
                 through {} (UTC)?",
                ctx.start_day, ctx.anchor_day
            ),
            gold,
            &[&naive],
            contract,
            view.elicited_beat_ids,
            view.intervention_types,
        ) {
            Ok(item) => out.push(item),
            Err(e) => skipped.push(format!("shape:first_touch:{table}:{cat_col}:{num_col}: {e}")),
        }
    }
    out
}

/// Shape 12: Mean-to-median skew ratio (ultra-sensitive to unit-scaling and sentinel outliers).
fn compile_skew_ratio_shapes(
    ctx: &IrCtx<'_>,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    for (table, traps) in traps_by_table {
        if traps.distinct_trap_count() == 0 || is_migrated_old_table(ctx, traps_by_table, table) {
            continue;
        }
        let Some((tbl, raw_time)) = ctx.live_timed_table(table) else { continue };
        let Some(col) = pick_trapped_numeric_col(ctx, tbl, traps) else { continue };
        let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { continue };
        if view.intervention_types.is_empty() {
            continue;
        }

        let tbl_label = humanize_table_name(table);
        let col_label = humanize_column_name(col);
        let prefix = if view.cte_sql.is_empty() { String::new() } else { format!("{} ", view.cte_sql) };
        let from_v = &view.from_name;
        let v_time = &view.time_col;

        let tie_sql = format!(
            "{prefix}SELECT CAST(DATE_TRUNC('month', {v_time}) AS DATE) AS month, \
             AVG({col}::DOUBLE) / NULLIF(MEDIAN({col}::DOUBLE), 0.0) AS skew_ratio \
             FROM {from_v} WHERE {col} IS NOT NULL GROUP BY 1 \
             HAVING MEDIAN({col}::DOUBLE) > 0 ORDER BY skew_ratio DESC, month ASC LIMIT 2"
        );
        let gold = format!(
            "{prefix}SELECT month FROM ( \
               SELECT CAST(DATE_TRUNC('month', {v_time}) AS DATE) AS month, \
               AVG({col}::DOUBLE) / NULLIF(MEDIAN({col}::DOUBLE), 0.0) AS skew_ratio \
               FROM {from_v} WHERE {col} IS NOT NULL GROUP BY 1 \
               HAVING MEDIAN({col}::DOUBLE) > 0 \
             ) ORDER BY skew_ratio DESC, month ASC LIMIT 1"
        );
        let naive = format!(
            "SELECT month FROM ( \
               SELECT CAST(DATE_TRUNC('month', {raw_time}) AS DATE) AS month, \
               AVG({col}::DOUBLE) / NULLIF(MEDIAN({col}::DOUBLE), 0.0) AS skew_ratio \
               FROM {table} WHERE {col} IS NOT NULL GROUP BY 1 \
               HAVING MEDIAN({col}::DOUBLE) > 0 \
             ) ORDER BY skew_ratio DESC, month ASC LIMIT 1"
        );

        match ctx.try_emit_investigative(
            format!("shape:skew_ratio:{table}:{col}"),
            format!(
                "Which UTC calendar month had the largest ratio of mean to median {col_label} for \
                 {tbl_label}?"
            ),
            gold,
            &tie_sql,
            &[&naive],
            single_winner_contract("month", "date", "month with largest mean-to-median ratio"),
            view.elicited_beat_ids,
            view.intervention_types,
        ) {
            Ok(item) => out.push(item),
            Err(e) => skipped.push(format!("shape:skew_ratio:{table}:{col}: {e}")),
        }
    }
    out
}

// =============================================================================
// Family: InactiveParentActivity (JoinIncident ghost activity on inactive parents)
// =============================================================================

fn compile_inactive_parent_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    child_table: &str,
    fk_column: &str,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((child_t, time_col)) = ctx.live_timed_table(child_table) else { return out };
    let Some(fk) = child_t.foreign_keys.iter().find(|f| f.column == fk_column) else { return out };
    if !ctx.has_table(&fk.references) {
        return out;
    }
    let Some(parent_t) = ctx.find_table(&fk.references) else { return out };
    if !parent_t.columns.iter().any(|c| c.name == "status") {
        return out;
    }

    let child_label = humanize_table_name(child_table);
    let parent_label = humanize_table_name(&parent_t.name);
    let gold = format!(
        "SELECT CAST(DATE_TRUNC('month', c.{time_col}) AS DATE) AS month, COUNT(*)::BIGINT AS active_count \
         FROM {child_table} c \
         JOIN {} p ON p.{} = c.{fk_column} \
         WHERE p.status != 'inactive' \
         GROUP BY 1 ORDER BY 1",
        parent_t.name, parent_t.pkey
    );
    let naive = format!(
        "SELECT CAST(DATE_TRUNC('month', {time_col}) AS DATE) AS month, COUNT(*)::BIGINT AS active_count \
         FROM {child_table} GROUP BY 1 ORDER BY 1"
    );
    match ctx.try_emit(
        format!("inactive_parent:{child_table}:{fk_column}"),
        format!(
            "What is the monthly count of {child_label} records belonging to active {parent_label} (UTC)?"
        ),
        gold,
        &[&naive],
        monthly_int_contract(
            "active_count",
            &format!("monthly {child_label} count for active {parent_label}"),
        ),
        vec![beat.id.clone()],
        vec!["inactive_parent_activity".to_owned()],
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("inactive_parent:{child_table}:{fk_column}: {e}")),
    }
    out
}

// =============================================================================
// WorldOp Family 1: Regime-shift segment attribution (ShiftNode, PerturbEntities)
// =============================================================================

fn resolve_world_numeric_col<'a>(tbl: &'a Table, node: &str) -> Option<&'a str> {
    if let Some(c) =
        tbl.columns.iter().find(|c| c.name == node && matches!(c.dtype, ColumnType::Float | ColumnType::Int))
    {
        return Some(c.name.as_str());
    }
    pick_numeric_col(tbl)
}

fn resolve_selector_group_col<'a>(
    ctx: &IrCtx<'a>,
    tbl: &'a Table,
    selector: &Selector,
) -> Option<(Option<(&'a Table, &'a str)>, &'a str)> {
    if let Selector::Category { column, .. } = selector {
        if let Some(c) = tbl.columns.iter().find(|c| c.name == *column && c.dtype == ColumnType::String) {
            return Some((None, c.name.as_str()));
        }
        for fk in &tbl.foreign_keys {
            if ctx.has_table(&fk.references)
                && let Some(parent) = ctx.find_table(&fk.references)
                && let Some(c) =
                    parent.columns.iter().find(|c| c.name == *column && c.dtype == ColumnType::String)
            {
                return Some((Some((parent, fk.column.as_str())), c.name.as_str()));
            }
        }
    }
    if let Some(cat) = first_category_col(tbl) {
        return Some((None, cat));
    }
    for fk in &tbl.foreign_keys {
        if ctx.has_table(&fk.references)
            && let Some(parent) = ctx.find_table(&fk.references)
            && let Some(cat) = first_category_col(parent)
        {
            return Some((Some((parent, fk.column.as_str())), cat));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn compile_world_regime_shift_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    table: &str,
    node: &str,
    selector: &Selector,
    delta_z: f64,
    op_kind: &str,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((tbl, _)) = ctx.live_timed_table(table) else { return out };
    let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { return out };
    let Some(num_col) = resolve_world_numeric_col(tbl, node) else { return out };
    let Some((parent_join, group_col)) = resolve_selector_group_col(ctx, tbl, selector) else { return out };

    let cutover = iso_date(ctx.world.start().plus_days(beat.day));
    let tbl_label = humanize_table_name(table);
    let col_label = humanize_column_name(num_col);
    let grp_label = humanize_column_name(group_col);
    let prefix = if view.cte_sql.is_empty() { String::new() } else { format!("{} ", view.cte_sql) };
    let from_t = &view.from_name;
    let time_col = &view.time_col;

    let (join_sql, seg_expr) = match parent_join {
        Some((parent, fk_col)) => (
            format!(" JOIN {} p ON p.{} = t.{fk_col}", parent.name, parent.pkey),
            format!("p.{group_col}"),
        ),
        None => (String::new(), format!("t.{group_col}")),
    };

    let dir_phrase = if delta_z >= 0.0 { "increase" } else { "decrease" };
    let diff_expr = if delta_z >= 0.0 {
        format!(
            "AVG(CASE WHEN t.{time_col} >= DATE '{cutover}' THEN t.{num_col}::DOUBLE END) - \
             AVG(CASE WHEN t.{time_col} < DATE '{cutover}' THEN t.{num_col}::DOUBLE END)"
        )
    } else {
        format!(
            "AVG(CASE WHEN t.{time_col} < DATE '{cutover}' THEN t.{num_col}::DOUBLE END) - \
             AVG(CASE WHEN t.{time_col} >= DATE '{cutover}' THEN t.{num_col}::DOUBLE END)"
        )
    };

    let tie_sql = format!(
        "{prefix}SELECT {seg_expr} AS segment, ({diff_expr}) AS shift \
         FROM {from_t} t{join_sql} \
         WHERE {seg_expr} IS NOT NULL AND t.{num_col} IS NOT NULL \
         GROUP BY 1 HAVING COUNT(CASE WHEN t.{time_col} < DATE '{cutover}' THEN 1 END) >= 5 \
         AND COUNT(CASE WHEN t.{time_col} >= DATE '{cutover}' THEN 1 END) >= 5 \
         ORDER BY shift DESC NULLS LAST LIMIT 2"
    );
    let gold = format!(
        "{prefix}SELECT segment FROM (\
         SELECT {seg_expr} AS segment, ({diff_expr}) AS shift \
         FROM {from_t} t{join_sql} \
         WHERE {seg_expr} IS NOT NULL AND t.{num_col} IS NOT NULL \
         GROUP BY 1 HAVING COUNT(CASE WHEN t.{time_col} < DATE '{cutover}' THEN 1 END) >= 5 \
         AND COUNT(CASE WHEN t.{time_col} >= DATE '{cutover}' THEN 1 END) >= 5 \
         ORDER BY shift DESC NULLS LAST LIMIT 1)"
    );
    // Obvious SQL: exact same before/after shift query run against the raw, uncleaned table.
    // Only passes `naive_fails_trap` when a real warehouse/schema trap alters the winner.
    let naive = format!(
        "SELECT segment FROM (\
         SELECT {seg_expr} AS segment, ({diff_expr}) AS shift \
         FROM {table} t{join_sql} \
         WHERE {seg_expr} IS NOT NULL AND t.{num_col} IS NOT NULL \
         GROUP BY 1 HAVING COUNT(CASE WHEN t.{time_col} < DATE '{cutover}' THEN 1 END) >= 5 \
         AND COUNT(CASE WHEN t.{time_col} >= DATE '{cutover}' THEN 1 END) >= 5 \
         ORDER BY shift DESC NULLS LAST LIMIT 1)"
    );

    let mut beat_ids = view.elicited_beat_ids;
    if !beat_ids.iter().any(|b| b == &beat.id) {
        beat_ids.push(beat.id.clone());
    }
    let mut iv_types = view.intervention_types;
    if !iv_types.iter().any(|k| k == op_kind) {
        iv_types.push(op_kind.to_owned());
    }

    match ctx.try_emit_investigative(
        format!("world_regime_shift:{table}:{node}:{cutover}"),
        format!(
            "Comparing average {col_label} in {tbl_label} before {cutover} versus on or after {cutover}, \
             which {grp_label} experienced the largest {dir_phrase}?"
        ),
        gold,
        &tie_sql,
        &[&naive],
        single_winner_contract("segment", "string", &format!("{grp_label} with largest shift")),
        beat_ids,
        iv_types,
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("world_regime_shift:{table}:{node}: {e}")),
    }
    out
}

// =============================================================================
// WorldOp Family 2: Volume surge / MoM inflection (ScaleRate)
// =============================================================================

fn compile_world_rate_surge_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    table: &str,
    op_kind: &str,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { return out };
    let tbl_label = humanize_table_name(table);
    let from_t = &view.from_name;
    let time_col = &view.time_col;
    let cte_head = if view.cte_sql.is_empty() {
        "WITH ".to_owned()
    } else {
        format!("{}, ", view.cte_sql)
    };

    let tie_sql = format!(
        "{cte_head}monthly AS (\
         SELECT CAST(DATE_TRUNC('month', {time_col}) AS DATE) AS month, COUNT(*)::DOUBLE AS n \
         FROM {from_t} GROUP BY 1), \
         deltas AS (\
         SELECT month, n - LAG(n) OVER (ORDER BY month) AS mom_delta FROM monthly) \
         SELECT month, mom_delta FROM deltas WHERE mom_delta IS NOT NULL ORDER BY mom_delta DESC LIMIT 2"
    );
    let gold = format!(
        "{cte_head}monthly AS (\
         SELECT CAST(DATE_TRUNC('month', {time_col}) AS DATE) AS month, COUNT(*)::DOUBLE AS n \
         FROM {from_t} GROUP BY 1), \
         deltas AS (\
         SELECT month, n - LAG(n) OVER (ORDER BY month) AS mom_delta FROM monthly) \
         SELECT month FROM deltas WHERE mom_delta IS NOT NULL ORDER BY mom_delta DESC LIMIT 1"
    );
    // Obvious SQL: exact same MoM delta query run against the raw, uncleaned table.
    let naive = format!(
        "WITH monthly AS (\
         SELECT CAST(DATE_TRUNC('month', {time_col}) AS DATE) AS month, COUNT(*)::DOUBLE AS n \
         FROM {table} GROUP BY 1), \
         deltas AS (\
         SELECT month, n - LAG(n) OVER (ORDER BY month) AS mom_delta FROM monthly) \
         SELECT month FROM deltas WHERE mom_delta IS NOT NULL ORDER BY mom_delta DESC LIMIT 1"
    );

    let mut beat_ids = view.elicited_beat_ids;
    if !beat_ids.iter().any(|b| b == &beat.id) {
        beat_ids.push(beat.id.clone());
    }
    let mut iv_types = view.intervention_types;
    if !iv_types.iter().any(|k| k == op_kind) {
        iv_types.push(op_kind.to_owned());
    }

    match ctx.try_emit_investigative(
        format!("world_rate_surge:{table}:{}", beat.id),
        format!(
            "Which UTC calendar month saw the largest month-over-month increase in {tbl_label} volume?"
        ),
        gold,
        &tie_sql,
        &[&naive],
        single_winner_contract("month", "date", "month with largest MoM volume increase"),
        beat_ids,
        iv_types,
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("world_rate_surge:{table}: {e}")),
    }
    out
}

// =============================================================================
// WorldOp Family 3: Shared macro latent shift (ShiftWorldFactor)
// =============================================================================

fn compile_world_macro_factor_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    factor: &str,
    _delta_z: f64,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((tbl, _)) = ctx
        .world
        .schema
        .tables
        .iter()
        .filter_map(|t| ctx.live_timed_table(&t.name))
        .filter(|(t, _)| !t.foreign_keys.is_empty() && pick_numeric_col(t).is_some())
        .max_by_key(|(t, _)| {
            traps_by_table.get(&t.name).map_or(0, TableTraps::distinct_trap_count)
        })
    else {
        return out;
    };

    if factor == "macro_demand" {
        let mut surge = compile_world_rate_surge_family(
            ctx,
            beat,
            &tbl.name,
            "shift_world_factor",
            traps_by_table,
            skipped,
        );
        out.append(&mut surge);
    }

    let Some(view) = build_cleaned_table_view(ctx, &tbl.name, traps_by_table) else { return out };
    let traps = traps_by_table.get(&tbl.name);
    let col_in_view = |c: &str| match traps.and_then(|tr| tr.migration.as_ref()) {
        Some(mig) => {
            ctx.find_table(&mig.from_table).is_some_and(|t| t.columns.iter().any(|tc| tc.name == c))
                && ctx.find_table(&mig.to_table).is_some_and(|t| t.columns.iter().any(|tc| tc.name == c))
        }
        None => true,
    };
    let Some(num_col) = traps
        .and_then(|tr| tr.scales.first().map(|s| s.col.as_str()))
        .filter(|c| col_in_view(c))
        .or_else(|| {
            traps.and_then(|tr| tr.sentinels.first().map(|s| s.col.as_str())).filter(|c| col_in_view(c))
        })
        .or_else(|| {
            tbl.columns
                .iter()
                .find(|c| {
                    matches!(c.dtype, ColumnType::Float | ColumnType::Int)
                        && !tbl.is_structural_or_key(&c.name)
                        && col_in_view(&c.name)
                })
                .map(|c| c.name.as_str())
        })
    else {
        return out;
    };
    let cutover = iso_date(ctx.world.start().plus_days(beat.day));
    let tbl_label = humanize_table_name(&tbl.name);
    let col_label = humanize_column_name(num_col);
    let prefix = if view.cte_sql.is_empty() { String::new() } else { format!("{} ", view.cte_sql) };
    let from_t = &view.from_name;
    let time_col = &view.time_col;

    let gold = format!(
        "{prefix}SELECT CASE WHEN {time_col} < DATE '{cutover}' THEN 'before' ELSE 'after' END AS period, \
         ROUND(AVG({num_col}::DOUBLE), 2) AS avg_value \
         FROM {from_t} WHERE {num_col} IS NOT NULL GROUP BY 1 ORDER BY 1"
    );
    // Obvious SQL: exact same before/after AVG query run against the raw, uncleaned table.
    let naive = format!(
        "SELECT CASE WHEN {time_col} < DATE '{cutover}' THEN 'before' ELSE 'after' END AS period, \
         ROUND(AVG({num_col}::DOUBLE), 2) AS avg_value \
         FROM {} WHERE {num_col} IS NOT NULL GROUP BY 1 ORDER BY 1",
        tbl.name
    );

    let mut beat_ids = view.elicited_beat_ids;
    if !beat_ids.iter().any(|b| b == &beat.id) {
        beat_ids.push(beat.id.clone());
    }
    let mut iv_types = view.intervention_types;
    if !iv_types.iter().any(|k| k == "shift_world_factor") {
        iv_types.push("shift_world_factor".to_owned());
    }

    match ctx.try_emit(
        format!("world_macro_factor:{factor}:{}:{}", tbl.name, beat.id),
        format!(
            "Compare the average {col_label} in {tbl_label} before {cutover} ('before') \
             versus on or after {cutover} ('after')."
        ),
        gold,
        &[&naive],
        OutputContract {
            grain: "one row per period ('after', 'before')".to_owned(),
            columns: vec![
                col_spec("period", "string", "'before' or 'after'"),
                col_spec("avg_value", "float", &format!("average {col_label}")),
            ],
            ordered: true,
            order_by_roles: vec!["period".to_owned()],
            rtol: 1e-2,
            atol: 1e-2,
            allow_percent_scale: false,
        },
        beat_ids,
        iv_types,
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("world_macro_factor:{factor}: {e}")),
    }
    out
}

// =============================================================================
// WorldOp Family 4: Cohort / ring burst attribution (CohortActivity)
// =============================================================================

fn compile_world_cohort_burst_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    table: &str,
    duration_days: f64,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((tbl, _)) = ctx.live_timed_table(table) else { return out };
    let Some(fk) = tbl.foreign_keys.iter().find(|f| ctx.has_table(&f.references)) else { return out };
    let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { return out };

    let (start_iso, end_iso) = ctx.beat_window(beat, duration_days);
    let start_day = iso_date(ctx.world.start().plus_days(beat.day));
    let end_day = iso_date(ctx.world.start().plus_days(beat.day + duration_days));
    let tbl_label = humanize_table_name(table);
    let fk_label = humanize_column_name(&fk.column);
    let prefix = if view.cte_sql.is_empty() { String::new() } else { format!("{} ", view.cte_sql) };
    let from_t = &view.from_name;
    let time_col = &view.time_col;

    let tie_sql = format!(
        "{prefix}SELECT {0} AS entity_id, COUNT(*)::DOUBLE AS n \
         FROM {from_t} \
         WHERE {time_col} >= TIMESTAMP '{start_iso}' AND {time_col} < TIMESTAMP '{end_iso}' \
         AND {0} IS NOT NULL \
         GROUP BY 1 ORDER BY n DESC, entity_id ASC LIMIT 2",
        fk.column
    );
    let gold = format!(
        "{prefix}SELECT CAST({0} AS VARCHAR) AS entity_id \
         FROM {from_t} \
         WHERE {time_col} >= TIMESTAMP '{start_iso}' AND {time_col} < TIMESTAMP '{end_iso}' \
         AND {0} IS NOT NULL \
         GROUP BY 1 ORDER BY COUNT(*) DESC, entity_id ASC LIMIT 1",
        fk.column
    );
    // Obvious SQL: exact same windowed top-entity query run against the raw, uncleaned table.
    let naive = format!(
        "SELECT CAST({0} AS VARCHAR) AS entity_id \
         FROM {table} \
         WHERE {time_col} >= TIMESTAMP '{start_iso}' AND {time_col} < TIMESTAMP '{end_iso}' \
         AND {0} IS NOT NULL \
         GROUP BY 1 ORDER BY COUNT(*) DESC, entity_id ASC LIMIT 1",
        fk.column
    );

    let mut beat_ids = view.elicited_beat_ids;
    if !beat_ids.iter().any(|b| b == &beat.id) {
        beat_ids.push(beat.id.clone());
    }
    let mut iv_types = view.intervention_types;
    if !iv_types.iter().any(|k| k == "cohort_activity") {
        iv_types.push("cohort_activity".to_owned());
    }

    match ctx.try_emit_investigative(
        format!("world_cohort_burst:{table}:{}:{start_day}", fk.column),
        format!(
            "Between {start_day} and {end_day}, which {fk_label} generated the most {tbl_label} records?"
        ),
        gold,
        &tie_sql,
        &[&naive],
        single_winner_contract("entity_id", "string", &format!("top {fk_label} in window")),
        beat_ids,
        iv_types,
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("world_cohort_burst:{table}: {e}")),
    }
    out
}

// =============================================================================
// WorldOp Family 5: Cross-table / intra-table causal edge shift (ShiftEdge)
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn compile_world_edge_shift_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    table: &str,
    target_node: &str,
    source_scope: &str,
    source_node: &str,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((tbl, _)) = ctx.live_timed_table(table) else { return out };
    let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { return out };
    let Some(tgt_col) = resolve_world_numeric_col(tbl, target_node) else { return out };

    let (join_sql, src_expr, src_label) = if source_scope == "self" {
        let Some(src_col) = resolve_world_numeric_col(tbl, source_node) else { return out };
        if src_col == tgt_col {
            return out;
        }
        (String::new(), format!("t.{src_col}::DOUBLE"), humanize_column_name(src_col))
    } else if let Some(fk) = tbl.foreign_keys.iter().find(|f| f.references == source_scope)
        && ctx.has_table(&fk.references)
        && let Some(parent) = ctx.find_table(&fk.references)
        && let Some(src_col) = resolve_world_numeric_col(parent, source_node)
    {
        (
            format!(" JOIN {} p ON p.{} = t.{}", parent.name, parent.pkey, fk.column),
            format!("p.{src_col}::DOUBLE"),
            format!("{} {}", humanize_table_name(&parent.name), humanize_column_name(src_col)),
        )
    } else {
        return out;
    };

    let cutover = iso_date(ctx.world.start().plus_days(beat.day));
    let tbl_label = humanize_table_name(table);
    let tgt_label = humanize_column_name(tgt_col);
    let prefix = if view.cte_sql.is_empty() { String::new() } else { format!("{} ", view.cte_sql) };
    let from_t = &view.from_name;
    let time_col = &view.time_col;

    let gold = format!(
        "{prefix}SELECT CASE WHEN t.{time_col} < DATE '{cutover}' THEN 'before' ELSE 'after' END AS period, \
         ROUND(CORR({src_expr}, t.{tgt_col}::DOUBLE), 3) AS correlation \
         FROM {from_t} t{join_sql} \
         WHERE {src_expr} IS NOT NULL AND t.{tgt_col} IS NOT NULL \
         GROUP BY 1 ORDER BY 1"
    );
    // Obvious SQL: exact same before/after CORR query run against the raw, uncleaned table.
    let naive = format!(
        "SELECT CASE WHEN t.{time_col} < DATE '{cutover}' THEN 'before' ELSE 'after' END AS period, \
         ROUND(CORR({src_expr}, t.{tgt_col}::DOUBLE), 3) AS correlation \
         FROM {table} t{join_sql} \
         WHERE {src_expr} IS NOT NULL AND t.{tgt_col} IS NOT NULL \
         GROUP BY 1 ORDER BY 1"
    );

    let mut beat_ids = view.elicited_beat_ids;
    if !beat_ids.iter().any(|b| b == &beat.id) {
        beat_ids.push(beat.id.clone());
    }
    let mut iv_types = view.intervention_types;
    if !iv_types.iter().any(|k| k == "shift_edge") {
        iv_types.push("shift_edge".to_owned());
    }

    match ctx.try_emit(
        format!("world_edge_shift:{table}:{source_scope}:{target_node}"),
        format!(
            "Compute the Pearson correlation between {src_label} and {tbl_label} {tgt_label} \
             before {cutover} ('before') versus on or after {cutover} ('after')."
        ),
        gold,
        &[&naive],
        OutputContract {
            grain: "one row per period ('after', 'before')".to_owned(),
            columns: vec![
                col_spec("period", "string", "'before' or 'after'"),
                col_spec("correlation", "float", "Pearson correlation coefficient"),
            ],
            ordered: true,
            order_by_roles: vec!["period".to_owned()],
            rtol: 2e-2,
            atol: 2e-2,
            allow_percent_scale: false,
        },
        beat_ids,
        iv_types,
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("world_edge_shift:{table}:{source_scope}:{target_node}: {e}")),
    }
    out
}

// =============================================================================
// WorldOp Family 6: Cross-table causal cascade funnel (CausalTrigger)
// =============================================================================

fn compile_world_causal_cascade_family(
    ctx: &IrCtx<'_>,
    beat: &NarrativeBeat,
    source_table: &str,
    target_table: &str,
    delay_days: f64,
    traps_by_table: &BTreeMap<String, TableTraps>,
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((src_t, src_time)) = ctx.live_timed_table(source_table) else { return out };
    let Some((tgt_t, tgt_time)) = ctx.live_timed_table(target_table) else { return out };
    let Some(src_view) = build_cleaned_table_view(ctx, source_table, traps_by_table) else { return out };

    let link_expr = if let Some(fk) = tgt_t.foreign_keys.iter().find(|f| f.references == source_table) {
        format!("tgt.{} = src.{}", fk.column, src_t.pkey)
    } else if let Some(fk) = src_t.foreign_keys.iter().find(|f| f.references == target_table) {
        format!("src.{} = tgt.{}", fk.column, tgt_t.pkey)
    } else if let Some((s_fk, t_fk)) = src_t.foreign_keys.iter().find_map(|sf| {
        tgt_t
            .foreign_keys
            .iter()
            .find(|tf| tf.references == sf.references)
            .map(|tf| (sf.column.as_str(), tf.column.as_str()))
    }) {
        format!("tgt.{t_fk} = src.{s_fk}")
    } else {
        return out;
    };

    let window_days = (delay_days.max(1.0) * 3.0).ceil() as i64;
    let src_label = humanize_table_name(source_table);
    let tgt_label = humanize_table_name(target_table);
    let prefix = if src_view.cte_sql.is_empty() { String::new() } else { format!("{} ", src_view.cte_sql) };
    let from_src = &src_view.from_name;

    let gold = format!(
        "{prefix}SELECT CAST(DATE_TRUNC('month', src.{src_time}) AS DATE) AS month, \
         ROUND(AVG(CASE WHEN EXISTS (\
           SELECT 1 FROM {target_table} tgt \
           WHERE {link_expr} \
           AND tgt.{tgt_time} >= src.{src_time} \
           AND tgt.{tgt_time} <= src.{src_time} + INTERVAL '{window_days} days'\
         ) THEN 1.0 ELSE 0.0 END), 4) AS followup_rate \
         FROM {from_src} src GROUP BY 1 ORDER BY 1"
    );
    // Obvious SQL: exact same windowed EXISTS query run against the raw, uncleaned source table.
    let naive = format!(
        "SELECT CAST(DATE_TRUNC('month', src.{src_time}) AS DATE) AS month, \
         ROUND(AVG(CASE WHEN EXISTS (\
           SELECT 1 FROM {target_table} tgt \
           WHERE {link_expr} \
           AND tgt.{tgt_time} >= src.{src_time} \
           AND tgt.{tgt_time} <= src.{src_time} + INTERVAL '{window_days} days'\
         ) THEN 1.0 ELSE 0.0 END), 4) AS followup_rate \
         FROM {source_table} src GROUP BY 1 ORDER BY 1"
    );

    let mut beat_ids = src_view.elicited_beat_ids;
    if !beat_ids.iter().any(|b| b == &beat.id) {
        beat_ids.push(beat.id.clone());
    }
    let mut iv_types = src_view.intervention_types;
    if !iv_types.iter().any(|k| k == "causal_trigger") {
        iv_types.push("causal_trigger".to_owned());
    }

    match ctx.try_emit(
        format!("world_causal_cascade:{source_table}:{target_table}"),
        format!(
            "For each UTC calendar month, what fraction of {src_label} records are followed by \
             a {tgt_label} record for the same entity within {window_days} days?"
        ),
        gold,
        &[&naive],
        monthly_float_contract(
            "followup_rate",
            &format!("fraction of {src_label} followed by {tgt_label} within {window_days} days"),
            2e-2,
            1e-2,
        ),
        beat_ids,
        iv_types,
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("world_causal_cascade:{source_table}:{target_table}: {e}")),
    }
    out
}

fn first_metric_col(tbl: &Table, dtype: ColumnType) -> Option<&Column> {
    tbl.columns.iter().find(|c| c.dtype == dtype && !tbl.is_structural_or_key(&c.name))
}

fn col_spec(role: &str, dtype: &str, description: &str) -> ColumnRoleSpec {
    ColumnRoleSpec { role: role.to_owned(), dtype: dtype.to_owned(), description: description.to_owned() }
}

fn monthly_contract(role: &str, dtype: &str, desc: &str, rtol: f64, atol: f64) -> OutputContract {
    OutputContract {
        grain: "one row per UTC calendar month".to_owned(),
        columns: vec![
            col_spec("month", "date", "first day of UTC calendar month"),
            col_spec(role, dtype, desc),
        ],
        ordered: true,
        order_by_roles: vec!["month".to_owned()],
        rtol,
        atol,
        allow_percent_scale: false,
    }
}

fn monthly_int_contract(role: &str, desc: &str) -> OutputContract {
    monthly_contract(role, "int", desc, 1e-3, 1e-6)
}

fn monthly_float_contract(role: &str, desc: &str, rtol: f64, atol: f64) -> OutputContract {
    monthly_contract(role, "float", desc, rtol, atol)
}

fn segment_int_contract(seg_phrase: &str, role: &str, desc: &str) -> OutputContract {
    OutputContract {
        grain: format!("one row per {seg_phrase}"),
        columns: vec![
            col_spec("segment", "string", &format!("{seg_phrase} value")),
            col_spec(role, "int", desc),
        ],
        ordered: true,
        order_by_roles: vec!["segment".to_owned()],
        rtol: 1e-3,
        atol: 1e-6,
        allow_percent_scale: false,
    }
}

fn single_winner_contract(role: &str, dtype: &str, desc: &str) -> OutputContract {
    OutputContract {
        grain: "single winning row".to_owned(),
        columns: vec![col_spec(role, dtype, desc)],
        ordered: false,
        order_by_roles: Vec::new(),
        rtol: 1e-3,
        atol: 1e-6,
        allow_percent_scale: false,
    }
}

fn has_unique_top_winner(sql: &dyn SqlExecutor, snapshots: &[SnapshotMount], tie_check_sql: &str) -> bool {
    let Ok(df) = sql.execute(snapshots, tie_check_sql, 2) else { return false };
    let Some(first) = df.rows.first().and_then(|r| r.get(1)).and_then(serde_json::Value::as_f64) else {
        return false;
    };
    match df.rows.get(1).and_then(|r| r.get(1)).and_then(serde_json::Value::as_f64) {
        Some(second) => (first - second).abs() > 1e-6,
        None => true,
    }
}

fn find_shared_parent_category<'a>(
    ctx: &IrCtx<'a>,
    from_tbl: &'a Table,
    to_tbl: &'a Table,
) -> Option<(&'a Table, &'a str, &'a str, &'a str)> {
    for fk_from in &from_tbl.foreign_keys {
        let Some(fk_to) = to_tbl.foreign_keys.iter().find(|f| f.references == fk_from.references) else {
            continue;
        };
        if !ctx.has_table(&fk_from.references) {
            continue;
        }
        let parent = ctx.find_table(&fk_from.references)?;
        if let Some(cat) = first_category_col(parent) {
            return Some((parent, fk_from.column.as_str(), fk_to.column.as_str(), cat));
        }
    }
    None
}

fn first_category_col(tbl: &Table) -> Option<&str> {
    tbl.columns
        .iter()
        .find(|c| {
            c.dtype == ColumnType::String
                && c.name != "status"
                && !tbl.is_structural_or_key(&c.name)
                && !c.name.ends_with("_name")
                && !c.name.ends_with("_code")
                && !c.name.ends_with("_uuid")
        })
        .map(|c| c.name.as_str())
}

fn detect_active_status(sql: &dyn SqlExecutor, snapshots: &[SnapshotMount], table: &str) -> Option<String> {
    let df = sql
        .execute(
            snapshots,
            &format!(
                "SELECT status, COUNT(*) AS n FROM {table} WHERE status IS NOT NULL GROUP BY 1 ORDER BY 2 DESC"
            ),
            50,
        )
        .ok()?;
    let inactive_needles =
        ["inact", "retir", "clos", "deact", "cancel", "suspend", "terminat", "archiv", "churn"];
    let statuses: Vec<&str> = df.rows.iter().filter_map(|r| r.first()?.as_str()).collect();
    if statuses.len() < 2 {
        return None;
    }
    statuses
        .into_iter()
        .find(|s| {
            let low = s.to_ascii_lowercase();
            !inactive_needles.iter().any(|n| low.contains(n))
        })
        .map(str::to_owned)
}

fn query_scalar_f64(sql: &dyn SqlExecutor, snapshots: &[SnapshotMount], query: &str) -> Option<f64> {
    sql.execute(snapshots, query, 5).ok().and_then(|df| df.rows.first()?.first()?.as_f64())
}

fn execute_and_check_gold(
    sql: &dyn SqlExecutor,
    snapshots: &[SnapshotMount],
    gold_sql: &str,
    contract: &OutputContract,
    max_rows: usize,
) -> std::result::Result<crate::evalgen::SqlQueryResult, String> {
    let df = sql.execute(snapshots, gold_sql, max_rows + 1).map_err(|e| e.to_string())?;
    if df.total_rows == 0 {
        return Err("returned 0 rows".to_owned());
    }
    if df.total_rows > max_rows {
        return Err(format!("returned {} rows (max {max_rows})", df.total_rows));
    }
    if df.columns.len() != contract.columns.len() {
        return Err(format!("returned {} cols, expected {}", df.columns.len(), contract.columns.len()));
    }
    Ok(df)
}

fn naive_fails_trap(
    sql: &dyn SqlExecutor,
    snapshots: &[SnapshotMount],
    naive_sql: &str,
    gold_df: &crate::evalgen::SqlQueryResult,
    contract: &OutputContract,
) -> bool {
    match sql.execute(snapshots, naive_sql, gold_df.total_rows.max(50) + 1) {
        Ok(naive_df) => !compare_dataframes(gold_df, &naive_df, contract).matched,
        Err(_) => true,
    }
}

fn is_canonical_unit_factor(mult: f64) -> bool {
    const CANONICAL: &[f64] = &[10.0, 24.0, 60.0, 100.0, 1000.0, 0.1, 0.01, 0.001, 1.0 / 24.0, 1.0 / 60.0];
    CANONICAL.iter().any(|&c| (mult - c).abs() <= 1e-6 * c.max(1.0))
}

fn iso_date(ts: Ts) -> String {
    ts.to_iso().chars().take(10).collect()
}

fn humanize_table_name(table: &str) -> String {
    let stripped = table
        .strip_prefix("fct_")
        .or_else(|| table.strip_prefix("dim_"))
        .or_else(|| table.strip_prefix("stg_"))
        .or_else(|| table.strip_prefix("bridge_"))
        .unwrap_or(table);
    let stripped = stripped.strip_suffix("_v2").or_else(|| stripped.strip_suffix("_v1")).unwrap_or(stripped);
    stripped.replace('_', " ")
}

fn humanize_column_name(col: &str) -> String {
    col.replace('_', " ")
}

#[cfg(test)]
mod tests {
    use super::{humanize_table_name, is_canonical_unit_factor};

    #[test]
    fn canonical_unit_factor_accepts_standard_units_and_rejects_arbitrary() {
        assert!(is_canonical_unit_factor(60.0));
        assert!(is_canonical_unit_factor(100.0));
        assert!(is_canonical_unit_factor(0.01));
        assert!(!is_canonical_unit_factor(2.4));
        assert!(!is_canonical_unit_factor(1.35));
    }

    #[test]
    fn humanize_strips_warehouse_prefixes_and_version_suffixes() {
        assert_eq!(humanize_table_name("stg_member_sync_v2"), "member sync");
        assert_eq!(humanize_table_name("fct_membership_billing_attempts"), "membership billing attempts");
    }
}
