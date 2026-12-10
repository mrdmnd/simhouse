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
        let question = format!(
            "What was the monthly {word} {col_phrase} for {concept} from {} through {} (UTC)? \
             {extra_clause}Return one row per calendar month (first day of month) and the {word} \
             rounded to 2 decimal places, ordered chronologically.",
            self.start_day, self.anchor_day
        );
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

/// Per-table index of all fired warehouse management traps for multi-trap composition.
#[derive(Clone, Debug, Default)]
struct TableTraps {
    scales: Vec<ScaleIncidentInfo>,
    sentinels: Vec<SentinelInfo>,
    cat_renames: Vec<CatRenameInfo>,
    dup_beat_id: Option<String>,
    test_leaks: Vec<TestLeakInfo>,
    inactive_parent_fks: Vec<InactiveParentFkInfo>,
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

fn build_cleaned_table_view(
    ctx: &IrCtx<'_>,
    table: &str,
    traps_by_table: &BTreeMap<String, TableTraps>,
) -> Option<CleanedTableView> {
    let (tbl, time_col) = ctx.live_timed_table(table)?;
    let traps = traps_by_table.get(table);
    let mut beat_ids: Vec<String> = Vec::new();
    let mut iv_types: Vec<String> = Vec::new();
    let mut push_prov = |bid: &str, kind: &str| {
        if !beat_ids.iter().any(|b| b == bid) {
            beat_ids.push(bid.to_owned());
        }
        if !iv_types.iter().any(|k| k == kind) {
            iv_types.push(kind.to_owned());
        }
    };

    let non_pk_cols: Vec<&str> = tbl
        .columns
        .iter()
        .filter(|c| c.name != tbl.pkey)
        .map(|c| c.name.as_str())
        .collect();
    let mut ctes: Vec<String> = Vec::new();
    let mut cur_src = table.to_owned();

    if let Some(dup_bid) = traps.and_then(|tr| tr.dup_beat_id.as_deref())
        && !non_pk_cols.is_empty()
    {
        push_prov(dup_bid, "duplicate_row");
        let part = non_pk_cols.join(", ");
        ctes.push(format!(
            "__dedup AS (SELECT * FROM {cur_src} QUALIFY ROW_NUMBER() OVER (PARTITION BY {part} ORDER BY {}) = 1)",
            tbl.pkey
        ));
        "__dedup".clone_into(&mut cur_src);
    }

    let mut col_exprs: Vec<String> = Vec::new();
    let mut needs_norm = false;
    for col in &tbl.columns {
        let mut expr = format!("src.{}", col.name);
        if let Some(tr) = traps {
            for sc in tr.scales.iter().filter(|s| s.col == col.name) {
                needs_norm = true;
                let kind = if (sc.multiplier + 1.0).abs() < 1e-6 { "sign_flip" } else { "scale_value" };
                push_prov(&sc.beat_id, kind);
                expr = format!(
                    "CASE WHEN src.{time_col} >= TIMESTAMP '{}' AND src.{time_col} < TIMESTAMP '{}' THEN ({expr})::DOUBLE / {} ELSE ({expr})::DOUBLE END",
                    sc.start_iso, sc.end_iso, sc.multiplier
                );
            }
            for sn in tr.sentinels.iter().filter(|s| s.col == col.name) {
                needs_norm = true;
                push_prov(&sn.beat_id, "sentinel_null");
                expr = format!("NULLIF({expr}, {})", sn.sentinel_value);
            }
            for cr in tr.cat_renames.iter().filter(|c| c.col == col.name) {
                needs_norm = true;
                push_prov(&cr.beat_id, "rename_category");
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
        for tl in &tr.test_leaks {
            push_prov(&tl.beat_id, "leak_test_accounts");
            wheres.push(format!(
                "(src.{} IS NULL OR src.{} NOT LIKE '{}\\_%' ESCAPE '\\')",
                tl.col,
                tl.col,
                sql_escape(&tl.prefix)
            ));
        }
        for (i, ip) in tr.inactive_parent_fks.iter().enumerate() {
            if ctx.has_table(&ip.parent_table) {
                push_prov(&ip.beat_id, "inactive_parent_activity");
                let alias = format!("__ip{i}");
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
            let alias = format!("__ptl{i}");
            joins.push(format!(
                "LEFT JOIN {} {alias} ON {alias}.{} = src.{}",
                parent.name, parent.pkey, fk.column
            ));
            for tl in &p_traps.test_leaks {
                push_prov(&tl.beat_id, "leak_test_accounts");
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
        ctes.push(format!(
            "__cleaned AS (SELECT {} FROM {cur_src} src{join_sql}{where_sql})",
            col_exprs.join(", ")
        ));
        "__cleaned".clone_into(&mut cur_src);
    }

    let cte_sql = if ctes.is_empty() { String::new() } else { format!("WITH {}", ctes.join(", ")) };
    Some(CleanedTableView {
        cte_sql,
        from_name: cur_src,
        time_col: time_col.to_owned(),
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
                    traps_by_table.entry(to_table.clone()).or_default().migration = Some(info);
                }
                _ => {}
            }
        }
    }

    let mut tasks = Vec::new();
    let mut skipped_reasons = Vec::new();
    let mut seen_keys: BTreeSet<String> = BTreeSet::new();

    // 1. Composed multi-trap tasks (tables hit by >= 2 distinct warehouse traps simultaneously).
    for (key, mut task) in compile_composed_multitrap_tasks(&ctx, &traps_by_table, &mut skipped_reasons) {
        if tasks.len() >= config.max_tasks {
            break;
        }
        if seen_keys.insert(key) {
            task.task_id = format!("ir_{:03}", tasks.len() + 1);
            tasks.push(task);
        }
    }

    // 2. Per-beat World and Warehouse task families.
    for beat in &timeline.beats {
        if world.start().plus_days(beat.day) > ctx.anchor {
            continue;
        }
        for iv in &beat.interventions {
            if tasks.len() >= config.max_tasks {
                break;
            }
            let batch = compile_intervention(
                &ctx,
                beat,
                iv,
                &scale_by_table,
                &migrations_by_table,
                &traps_by_table,
                &mut skipped_reasons,
            );
            for (key, mut task) in batch {
                if tasks.len() >= config.max_tasks {
                    break;
                }
                if seen_keys.insert(key) {
                    task.task_id = format!("ir_{:03}", tasks.len() + 1);
                    tasks.push(task);
                }
            }
        }
    }

    // Tier 1 schema-driven relational & maturation tasks (SCD-2 fan-out, nullable-FK drop-off,
    // and right-censoring on unresolved pending activities).
    if tasks.len() < config.max_tasks {
        for (key, mut task) in compile_schema_relational_tasks(&ctx) {
            if tasks.len() >= config.max_tasks {
                break;
            }
            if seen_keys.insert(key) {
                task.task_id = format!("ir_{:03}", tasks.len() + 1);
                tasks.push(task);
            }
        }
    }

    Ok(IrTaskGenOutcome { tasks, skipped_reasons })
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
            compile_migrate_family(ctx, beat, from_table, to_table, skipped)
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
                if is_fk { compile_fk_outage_family(ctx, beat, table, column, skipped) } else { Vec::new() }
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
                compile_fk_outage_family(ctx, beat, child_table, fk_column, skipped)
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
                compile_reversal_burst_family(ctx, beat, table, amount_col, skipped)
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

    let concept = humanize_table_name(to_table);
    let count_cte = format!(
        "WITH cutover AS (SELECT MIN({to_time}) AS t FROM {to_table}), \
         combined AS (SELECT {from_time} AS ts FROM {from_table}, cutover WHERE {from_time} < cutover.t \
                      UNION ALL SELECT {to_time} AS ts FROM {to_table})"
    );
    let gold_count_src =
        MonthlySource { cte: &count_cte, from: "combined", ts_col: "ts", expr: "*", where_clause: "" };
    let naive_count_src =
        MonthlySource { cte: "", from: to_table, ts_col: to_time, expr: "*", where_clause: "" };
    if let Ok(item) = ctx.emit_monthly_count(
        format!("migrate:monthly_count:{from_table}:{to_table}"),
        monthly_count_question(&concept, &ctx.start_day, &ctx.anchor_day),
        "total records in that month",
        &gold_count_src,
        &naive_count_src,
        &beat.id,
        "migrate_table",
    ) {
        out.push(item);
    }
    if let Ok(item) = ctx.emit_extremum_month(
        format!("migrate:peak_month:{from_table}:{to_table}"),
        "total volume",
        &concept,
        true,
        "COUNT(*)",
        "COUNT(*)",
        &gold_count_src,
        &naive_count_src,
        &beat.id,
        "migrate_table",
    ) {
        out.push(item);
    }

    if let Some((parent, from_fk, to_fk, cat_col)) = find_shared_parent_category(ctx, from_tbl, to_tbl) {
        let (p_name, p_pk) = (&parent.name, &parent.pkey);
        let cat_phrase = humanize_column_name(cat_col);
        let parent_concept = humanize_table_name(p_name);
        let gold = format!(
            "WITH cutover AS (SELECT MIN({to_time}) AS t FROM {to_table}), \
             combined AS (SELECT {from_fk} AS pid FROM {from_table}, cutover WHERE {from_time} < cutover.t \
                          UNION ALL SELECT {to_fk} AS pid FROM {to_table}) \
             SELECT p.{cat_col} AS segment, COUNT(*) AS record_count \
             FROM combined c JOIN {p_name} p ON p.{p_pk} = c.pid \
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
                 {parent_concept} {cat_phrase}? Return one row per {cat_phrase} (ordered \
                 alphabetically) and its total count.",
                ctx.start_day, ctx.anchor_day
            ),
            gold,
            &[&naive_v2, &naive_union],
            segment_int_contract(&cat_phrase, "record_count", "total records"),
            vec![beat.id.clone()],
            vec!["migrate_table".to_owned()],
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
        let avg_cte = format!(
            "WITH cutover AS (SELECT MIN({to_time}) AS t FROM {to_table}), \
             combined AS (SELECT {from_time} AS ts, {cname} AS val FROM {from_table}, cutover WHERE {from_time} < cutover.t \
                          UNION ALL SELECT {to_time} AS ts, {cname} AS val FROM {to_table})"
        );
        let naive_where = format!("{cname} IS NOT NULL");
        if let Ok(item) = ctx.emit_monthly_agg(
            format!("migrate:monthly_avg:{from_table}:{to_table}:{cname}"),
            AggOp::Avg,
            &concept,
            &col_phrase,
            &format!("Exclude records with a missing {col_phrase}. "),
            0.02,
            &MonthlySource {
                cte: &avg_cte,
                from: "combined",
                ts_col: "ts",
                expr: "val",
                where_clause: "val IS NOT NULL",
            },
            &MonthlySource {
                cte: "",
                from: to_table,
                ts_col: to_time,
                expr: cname,
                where_clause: &naive_where,
            },
            &beat.id,
            "migrate_table",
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
                 {concept} by {parent_concept} {cat_phrase}? Return one row per {cat_phrase} \
                 (ordered alphabetically) with total and average {col_phrase} rounded to 2 \
                 decimal places.",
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
                 {g_phrase}? Return one row per {g_phrase} (ordered alphabetically) with the count \
                 and average {col_phrase} rounded to 2 decimal places.",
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
                 {g_phrase}? Return one row per {g_phrase} (ordered alphabetically) and its total \
                 {col_phrase}.",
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
         from {} through {} (UTC)? Return one row per calendar month (first day of month) \
         with the successful count and total {col_phrase} rounded to 2 decimal places, \
         ordered chronologically.",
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
            "What was the monthly organic {concept} volume from {} through {} (UTC)? Return one \
             row per active calendar month (first day of month) and its count, ordered \
             chronologically.",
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
             time for {concept} from {} through {} (UTC)? Return one row per calendar month \
             (first day of month) and the average hours rounded to 2 decimal places, ordered \
             chronologically.",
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
             {col_phrase}? Return one row per {col_phrase} (ordered alphabetically) and its \
             total count.",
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
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((tbl, time_col)) = ctx.live_timed_table(table) else { return out };
    let Some(fk) = tbl.foreign_keys.iter().find(|f| f.column == fk_col) else { return out };
    if !ctx.has_table(&fk.references) {
        return out;
    }
    let Some(parent) = ctx.find_table(&fk.references) else { return out };
    let Some(cat_col) = first_category_col(parent) else { return out };

    let (p_name, p_pk) = (&parent.name, &parent.pkey);
    let concept = humanize_table_name(table);
    let parent_concept = humanize_table_name(p_name);
    let cat_phrase = humanize_column_name(cat_col);

    // Monthly total count including unattributed records (LEFT JOIN vs naive INNER JOIN).
    let gold_monthly = format!(
        "SELECT date_trunc('month', c.{time_col})::DATE AS month, COUNT(*) AS record_count \
         FROM {table} c LEFT JOIN {p_name} p ON p.{p_pk} = c.{fk_col} GROUP BY 1 ORDER BY 1"
    );
    let naive_monthly = format!(
        "SELECT date_trunc('month', c.{time_col})::DATE AS month, COUNT(*) AS record_count \
         FROM {table} c JOIN {p_name} p ON p.{p_pk} = c.{fk_col} GROUP BY 1 ORDER BY 1"
    );
    match ctx.try_emit(
        format!("fk_outage:monthly_count:{table}:{fk_col}"),
        monthly_count_question(&concept, &ctx.start_day, &ctx.anchor_day),
        gold_monthly,
        &[&naive_monthly],
        monthly_int_contract("record_count", "monthly record count"),
        vec![beat.id.clone()],
        vec!["fk_outage".to_owned()],
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("{}: fk_outage monthly_count ({e})", beat.id)),
    }

    // Segment breakdown preserving unattributed rows as 'Unassigned'.
    let gold_seg = format!(
        "SELECT COALESCE(p.{cat_col}, 'Unassigned') AS segment, COUNT(*) AS record_count \
         FROM {table} c LEFT JOIN {p_name} p ON p.{p_pk} = c.{fk_col} GROUP BY 1 ORDER BY 1"
    );
    let naive_seg = format!(
        "SELECT p.{cat_col} AS segment, COUNT(*) AS record_count \
         FROM {table} c JOIN {p_name} p ON p.{p_pk} = c.{fk_col} \
         WHERE p.{cat_col} IS NOT NULL GROUP BY 1 ORDER BY 1"
    );
    if let Ok(item) = ctx.try_emit(
        format!("fk_outage:by_segment:{table}:{fk_col}:{cat_col}"),
        format!(
            "From {} through {} (UTC), how many total {concept} occurred for each {parent_concept} \
             {cat_phrase} (labeling unattributed records as 'Unassigned')? Return one row per \
             category ordered alphabetically and its total count.",
            ctx.start_day, ctx.anchor_day
        ),
        gold_seg,
        &[&naive_seg],
        segment_int_contract(&cat_phrase, "record_count", "total records"),
        vec![beat.id.clone()],
        vec!["fk_outage".to_owned()],
    ) {
        out.push(item);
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
    skipped: &mut Vec<String>,
) -> Vec<(String, AnalyticalTaskProposal)> {
    let mut out = Vec::new();
    let Some((_, time_col)) = ctx.live_timed_table(table) else { return out };
    let concept = humanize_table_name(table);
    let col_phrase = humanize_column_name(amount_col);

    // Gross order count (excluding negative reversal/credit-memo rows).
    let pos_where = format!("{amount_col} IS NOT NULL AND {amount_col} > 0");
    let gold_cnt =
        MonthlySource { cte: "", from: table, ts_col: time_col, expr: "*", where_clause: &pos_where };
    let naive_cnt = MonthlySource { cte: "", from: table, ts_col: time_col, expr: "*", where_clause: "" };
    match ctx.emit_monthly_count(
        format!("reversal:gross_monthly_count:{table}:{amount_col}"),
        format!(
            "What was the monthly count of gross (non-reversal) {concept} from {} through {} \
             (UTC)? Return one row per calendar month (first day of month) and its count, ordered \
             chronologically.",
            ctx.start_day, ctx.anchor_day
        ),
        "monthly non-reversal record count",
        &gold_cnt,
        &naive_cnt,
        &beat.id,
        "reversal_burst",
    ) {
        Ok(item) => out.push(item),
        Err(e) => skipped.push(format!("{}: reversal_burst '{table}.{amount_col}' ({e})", beat.id)),
    }

    if let Ok(item) = ctx.emit_extremum_month(
        format!("reversal:peak_month:{table}:{amount_col}"),
        "gross volume",
        &concept,
        true,
        "COUNT(*)",
        "COUNT(*)",
        &gold_cnt,
        &naive_cnt,
        &beat.id,
        "reversal_burst",
    ) {
        out.push(item);
    }

    // Monthly average positive order value (naive AVG includes negative reversal rows).
    let non_null = format!("{amount_col} IS NOT NULL");
    let gold_avg =
        MonthlySource { cte: "", from: table, ts_col: time_col, expr: amount_col, where_clause: &pos_where };
    let naive_avg =
        MonthlySource { cte: "", from: table, ts_col: time_col, expr: amount_col, where_clause: &non_null };
    if let Ok(item) = ctx.emit_monthly_agg(
        format!("reversal:gross_monthly_avg:{table}:{amount_col}"),
        AggOp::Avg,
        &format!("non-reversal {concept}"),
        &col_phrase,
        "",
        0.05,
        &gold_avg,
        &naive_avg,
        &beat.id,
        "reversal_burst",
    ) {
        out.push(item);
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
                "How many total {child_concept} belong to each current {dim_concept} {cat_phrase}? \
                 Return one row per {cat_phrase} (ordered alphabetically) and its total count."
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
                     'Unassigned')? Return one row per category ordered alphabetically and its \
                     total count.",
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
                "What was the monthly '{done_st}' rate among resolved {concept} from {} through {} \
                 (UTC)? Return one row per calendar month (first day of month) and the resolved \
                 completion rate, ordered chronologically.",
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
    format!(
        "What was the monthly count of {noun} from {start_day} through {anchor_day} (UTC)? \
         Return one row per calendar month (first day of month) and its count, ordered chronologically."
    )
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
        let Some(view) = build_cleaned_table_view(ctx, table, traps_by_table) else { continue };
        if view.intervention_types.len() < 2 || traps.distinct_trap_count() == 0 {
            continue;
        }
        let Some((tbl, time_col)) = ctx.live_timed_table(table) else { continue };
        let tbl_label = humanize_table_name(table);
        let prefix = if view.cte_sql.is_empty() { String::new() } else { format!("{} ", view.cte_sql) };
        let from_t = &view.from_name;

        // 1. Composed monthly numeric KPI (if any numeric column exists).
        if let Some(col) = traps
            .scales
            .first()
            .map(|s| s.col.as_str())
            .or_else(|| traps.sentinels.first().map(|s| s.col.as_str()))
            .or_else(|| pick_numeric_col(tbl))
        {
            let col_label = humanize_column_name(col);
            let use_avg = !traps.sentinels.is_empty() && traps.scales.is_empty();
            let (agg, role, desc, phrase) = if use_avg {
                ("AVG", "avg_value", format!("monthly average {col_label}"), format!("average {col_label}"))
            } else {
                ("SUM", "total_value", format!("monthly total {col_label}"), format!("total {col_label}"))
            };
            let gold = format!(
                "{prefix}SELECT CAST(DATE_TRUNC('month', {time_col}) AS DATE) AS month, \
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
                    "What is the monthly {phrase} across clean {tbl_label} records, \
                     ordered by UTC calendar month?"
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

        // 2. Composed monthly clean row count (catches duplicates + test leaks + inactive-parent ghosts).
        let gold_cnt = format!(
            "{prefix}SELECT CAST(DATE_TRUNC('month', {time_col}) AS DATE) AS month, \
             COUNT(*)::BIGINT AS record_count FROM {from_t} GROUP BY 1 ORDER BY 1"
        );
        let naive_cnt = format!(
            "SELECT CAST(DATE_TRUNC('month', {time_col}) AS DATE) AS month, \
             COUNT(*)::BIGINT AS record_count FROM {table} GROUP BY 1 ORDER BY 1"
        );
        match ctx.try_emit(
            format!("composed_multitrap_count:{table}"),
            format!(
                "What is the monthly count of valid {tbl_label} records, \
                 ordered by UTC calendar month?"
            ),
            gold_cnt,
            &[&naive_cnt],
            monthly_int_contract("record_count", &format!("monthly valid {tbl_label} count")),
            view.elicited_beat_ids.clone(),
            view.intervention_types.clone(),
        ) {
            Ok(item) => out.push(item),
            Err(e) => skipped.push(format!("composed_multitrap_count:{table}: {e}")),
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
            "What is the monthly count of {child_label} records belonging to active {parent_label}, \
             ordered by UTC calendar month?"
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
    // Naive mistake: picks the segment with highest overall average across the entire horizon.
    let naive = format!(
        "SELECT segment FROM (\
         SELECT {seg_expr} AS segment, AVG(t.{num_col}::DOUBLE) AS overall_avg \
         FROM {table} t{join_sql} \
         WHERE {seg_expr} IS NOT NULL AND t.{num_col} IS NOT NULL \
         GROUP BY 1 ORDER BY overall_avg DESC NULLS LAST LIMIT 1)"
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
    // Naive mistake: picks the month with highest absolute volume instead of largest MoM jump.
    let naive = format!(
        "SELECT CAST(DATE_TRUNC('month', {time_col}) AS DATE) AS month \
         FROM {table} GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 1"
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
        .find(|(t, _)| !t.foreign_keys.is_empty() && pick_numeric_col(t).is_some())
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
    let Some(num_col) = pick_numeric_col(tbl) else { return out };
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
    let naive = format!(
        "SELECT CASE WHEN {time_col} < DATE '{cutover}' THEN 'before' ELSE 'after' END AS period, \
         ROUND((SELECT AVG({num_col}::DOUBLE) FROM {0} WHERE {num_col} IS NOT NULL), 2) AS avg_value \
         FROM {0} WHERE {num_col} IS NOT NULL GROUP BY 1 ORDER BY 1",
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
    // Naive mistake: ranks across the entire table horizon instead of the burst window.
    let naive = format!(
        "SELECT CAST({0} AS VARCHAR) AS entity_id \
         FROM {table} WHERE {0} IS NOT NULL \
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
    let join_sql2 = join_sql.replace("= t.", "= t2.");
    let src_expr2 = src_expr.replace("t.", "t2.");
    let naive = format!(
        "SELECT CASE WHEN t.{time_col} < DATE '{cutover}' THEN 'before' ELSE 'after' END AS period, \
         ROUND((SELECT CORR({src_expr2}, t2.{tgt_col}::DOUBLE) FROM {table} t2{join_sql2} \
         WHERE {src_expr2} IS NOT NULL AND t2.{tgt_col} IS NOT NULL), 3) AS correlation \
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
    let naive = format!(
        "SELECT CAST(DATE_TRUNC('month', src.{src_time}) AS DATE) AS month, \
         ROUND(AVG(CASE WHEN EXISTS (\
           SELECT 1 FROM {target_table} tgt WHERE {link_expr}\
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
