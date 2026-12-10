//! Loose `DataFrame` comparator for Track 2 analytical evaluation.
//!
//! Grades a candidate [`SqlQueryResult`] against a ground-truth `gold_sql` [`SqlQueryResult`]
//! under an [`OutputContract`]:
//! - Tolerates extra columns in `pred` as long as every `gold` column is present as an injective
//!   subset, regardless of left-to-right column order or column names.
//! - Tolerates row reordering unless `contract.ordered` is true.
//! - When `contract.ordered` is true and `contract.order_by_roles` is set, preserves exact order
//!   across distinct sort keys while allowing ties on those keys to appear in any order.
//! - Applies numeric tolerances (`rtol`, `atol`, optional `allow_percent_scale`) and treats
//!   `NULL`/`NaN` as equal missing values.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};
use serde_json::Value as Json;

use super::OutputContract;
use crate::evalgen::harness::SqlQueryResult;

const MAX_BACKTRACK_NODES: usize = 50_000;

/// Structured outcome of comparing a predicted `DataFrame` against `gold_df`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompareResult {
    pub matched: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// Mapping `column_mapping[gold_col_idx] = pred_col_idx` when matched.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub column_mapping: Option<Vec<usize>>,
}

impl CompareResult {
    fn ok(mapping: Vec<usize>) -> Self {
        CompareResult { matched: true, failure_kind: None, detail: None, column_mapping: Some(mapping) }
    }

    fn fail(kind: &str, detail: impl Into<String>) -> Self {
        CompareResult {
            matched: false,
            failure_kind: Some(kind.to_owned()),
            detail: Some(detail.into()),
            column_mapping: None,
        }
    }
}

#[derive(Clone, Debug)]
enum CanonCell {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
}

impl CanonCell {
    fn from_json(v: &Json) -> Self {
        match v {
            Json::Null => CanonCell::Null,
            Json::Bool(b) => CanonCell::Bool(*b),
            Json::Number(n) => match n.as_f64() {
                Some(x) if x.is_finite() => CanonCell::Num(x),
                _ => CanonCell::Null,
            },
            Json::String(s) => {
                let trimmed = s.trim();
                if trimmed.eq_ignore_ascii_case("nan") {
                    CanonCell::Null
                } else {
                    CanonCell::Str(trimmed.to_owned())
                }
            }
            other => CanonCell::Str(other.to_string()),
        }
    }

    fn eq_tol(&self, other: &Self, rtol: f64, atol: f64, allow_percent_scale: bool) -> bool {
        match (self, other) {
            (CanonCell::Null, CanonCell::Null) => true,
            (CanonCell::Bool(a), CanonCell::Bool(b)) => a == b,
            (CanonCell::Num(a), CanonCell::Num(b)) => {
                if approx_eq(*a, *b, rtol, atol) {
                    return true;
                }
                if allow_percent_scale {
                    return approx_eq(*a * 100.0, *b, rtol, atol) || approx_eq(*a, *b * 100.0, rtol, atol);
                }
                false
            }
            (CanonCell::Str(a), CanonCell::Str(b)) => a == b,
            _ => false,
        }
    }

    fn type_rank(&self) -> u8 {
        match self {
            CanonCell::Null => 0,
            CanonCell::Bool(_) => 1,
            CanonCell::Num(_) => 2,
            CanonCell::Str(_) => 3,
        }
    }

    fn cmp_total(&self, other: &Self) -> Ordering {
        self.type_rank().cmp(&other.type_rank()).then_with(|| match (self, other) {
            (CanonCell::Bool(a), CanonCell::Bool(b)) => a.cmp(b),
            (CanonCell::Num(a), CanonCell::Num(b)) => a.total_cmp(b),
            (CanonCell::Str(a), CanonCell::Str(b)) => a.cmp(b),
            _ => Ordering::Equal,
        })
    }
}

fn approx_eq(a: f64, b: f64, rtol: f64, atol: f64) -> bool {
    (a - b).abs() <= atol + rtol * a.abs().max(b.abs())
}

/// Loosely compare `pred` against `gold` under `contract`.
#[must_use]
pub fn compare_dataframes(
    pred: &SqlQueryResult,
    gold: &SqlQueryResult,
    contract: &OutputContract,
) -> CompareResult {
    if pred.total_rows != gold.total_rows || pred.rows.len() != gold.rows.len() {
        return CompareResult::fail(
            "row_count_mismatch",
            format!("expected {} row(s), got {}", gold.total_rows, pred.total_rows),
        );
    }
    let gold_ncols = gold.columns.len();
    let pred_ncols = pred.columns.len();
    if pred_ncols < gold_ncols {
        return CompareResult::fail(
            "column_count_mismatch",
            format!("expected at least {gold_ncols} column(s), got {pred_ncols}"),
        );
    }
    if gold.rows.is_empty() {
        return CompareResult::ok((0..gold_ncols).collect());
    }

    let nrows = gold.rows.len();
    let to_canon = |df: &SqlQueryResult| -> Vec<Vec<CanonCell>> {
        df.rows.iter().map(|r| r.iter().map(CanonCell::from_json).collect()).collect()
    };
    let sorted_cols = |rows: &[Vec<CanonCell>], ncols: usize| -> Vec<Vec<CanonCell>> {
        (0..ncols)
            .map(|c| {
                let mut col: Vec<CanonCell> = rows.iter().map(|r| r[c].clone()).collect();
                col.sort_by(CanonCell::cmp_total);
                col
            })
            .collect()
    };
    let gold_rows = to_canon(gold);
    let pred_rows = to_canon(pred);
    let gold_cols_sorted = sorted_cols(&gold_rows, gold_ncols);
    let pred_cols_sorted = sorted_cols(&pred_rows, pred_ncols);

    let rtol = contract.rtol.max(0.0);
    let atol = contract.atol.max(0.0);
    let pct = contract.allow_percent_scale;

    let mut candidates: Vec<Vec<usize>> = Vec::with_capacity(gold_ncols);
    for (gc, gold_col) in gold_cols_sorted.iter().enumerate() {
        let mut compat: Vec<usize> = pred_cols_sorted
            .iter()
            .enumerate()
            .filter_map(|(pc, pred_col)| {
                (0..nrows).all(|r| gold_col[r].eq_tol(&pred_col[r], rtol, atol, pct)).then_some(pc)
            })
            .collect();
        if compat.is_empty() {
            return CompareResult::fail(
                "column_alignment_failed",
                format!(
                    "no predicted column matches values of gold column '{}' (index {gc})",
                    gold.columns[gc]
                ),
            );
        }
        // Prefer exact (case-insensitive) column name match first for faster search.
        let gname = gold.columns[gc].to_ascii_lowercase();
        compat.sort_by_key(|&pc| usize::from(pred.columns[pc].to_ascii_lowercase() != gname));
        candidates.push(compat);
    }

    let order_by_cols = resolve_order_by_cols(gold, contract);
    let mut used = vec![false; pred_ncols];
    let mut mapping = vec![0usize; gold_ncols];
    let mut visited = 0usize;

    let found = search_injection(
        0,
        &candidates,
        &mut used,
        &mut mapping,
        &mut visited,
        &gold_rows,
        &pred_rows,
        &order_by_cols,
        contract,
    );

    if found {
        CompareResult::ok(mapping)
    } else {
        CompareResult::fail(
            "value_mismatch",
            "column multisets matched individually, but no column selection aligned all rows",
        )
    }
}

/// Resolve `contract.order_by_roles` into gold column indices (matching either
/// `contract.columns[i].role` or `gold.columns[i]`, case-insensitively).
fn resolve_order_by_cols(gold: &SqlQueryResult, contract: &OutputContract) -> Vec<usize> {
    let mut cols = Vec::new();
    for role in &contract.order_by_roles {
        let needle = role.trim().to_ascii_lowercase();
        let idx = contract
            .columns
            .iter()
            .position(|c| c.role.trim().to_ascii_lowercase() == needle)
            .filter(|&i| i < gold.columns.len())
            .or_else(|| gold.columns.iter().position(|name| name.trim().to_ascii_lowercase() == needle));
        if let Some(i) = idx
            && !cols.contains(&i)
        {
            cols.push(i);
        }
    }
    cols
}

#[allow(clippy::too_many_arguments)]
fn search_injection(
    depth: usize,
    candidates: &[Vec<usize>],
    used: &mut [bool],
    mapping: &mut [usize],
    visited: &mut usize,
    gold_rows: &[Vec<CanonCell>],
    pred_rows: &[Vec<CanonCell>],
    order_by_cols: &[usize],
    contract: &OutputContract,
) -> bool {
    if *visited >= MAX_BACKTRACK_NODES {
        return false;
    }
    *visited += 1;

    if depth == candidates.len() {
        return rows_match(gold_rows, pred_rows, mapping, order_by_cols, contract);
    }
    for &pc in &candidates[depth] {
        if used[pc] {
            continue;
        }
        used[pc] = true;
        mapping[depth] = pc;
        if search_injection(
            depth + 1,
            candidates,
            used,
            mapping,
            visited,
            gold_rows,
            pred_rows,
            order_by_cols,
            contract,
        ) {
            return true;
        }
        used[pc] = false;
    }
    false
}

fn rows_match(
    gold_rows: &[Vec<CanonCell>],
    pred_rows: &[Vec<CanonCell>],
    mapping: &[usize],
    order_by_cols: &[usize],
    contract: &OutputContract,
) -> bool {
    let rtol = contract.rtol.max(0.0);
    let atol = contract.atol.max(0.0);
    let pct = contract.allow_percent_scale;

    if contract.ordered {
        if order_by_cols.is_empty() {
            return gold_rows.iter().zip(pred_rows).all(|(g, p)| row_eq(g, p, mapping, rtol, atol, pct));
        }
        // Partition `gold_rows` into contiguous tie groups on `order_by_cols`.
        // Each tie group `[start..end)` must match `pred_rows[start..end]` as an unordered set.
        let mut start = 0usize;
        while start < gold_rows.len() {
            let mut end = start + 1;
            while end < gold_rows.len()
                && order_by_cols
                    .iter()
                    .all(|&c| gold_rows[start][c].eq_tol(&gold_rows[end][c], rtol, atol, pct))
            {
                end += 1;
            }
            if !unordered_rows_match(&gold_rows[start..end], &pred_rows[start..end], mapping, rtol, atol, pct)
            {
                return false;
            }
            start = end;
        }
        return true;
    }

    unordered_rows_match(gold_rows, pred_rows, mapping, rtol, atol, pct)
}

fn row_eq(g: &[CanonCell], p: &[CanonCell], mapping: &[usize], rtol: f64, atol: f64, pct: bool) -> bool {
    g.iter().enumerate().all(|(gc, gv)| gv.eq_tol(&p[mapping[gc]], rtol, atol, pct))
}

fn unordered_rows_match(
    gold_rows: &[Vec<CanonCell>],
    pred_rows: &[Vec<CanonCell>],
    mapping: &[usize],
    rtol: f64,
    atol: f64,
    pct: bool,
) -> bool {
    if gold_rows.len() == 1 {
        return row_eq(&gold_rows[0], &pred_rows[0], mapping, rtol, atol, pct);
    }

    // Fast path: sort both row slices by canonical key and compare pairwise.
    let mut g_idx: Vec<usize> = (0..gold_rows.len()).collect();
    let mut p_idx: Vec<usize> = (0..pred_rows.len()).collect();
    g_idx.sort_by(|&a, &b| cmp_rows(&gold_rows[a], &gold_rows[b]));
    p_idx.sort_by(|&a, &b| cmp_mapped_rows(&pred_rows[a], &pred_rows[b], mapping));

    if g_idx
        .iter()
        .zip(&p_idx)
        .all(|(&gi, &pi)| row_eq(&gold_rows[gi], &pred_rows[pi], mapping, rtol, atol, pct))
    {
        return true;
    }

    // Fallback for float tie/rounding boundary cases on compact tables.
    if gold_rows.len() <= 250 {
        let mut matched_pred = vec![false; pred_rows.len()];
        for g in gold_rows {
            if let Some(pi) = (0..pred_rows.len())
                .find(|&pi| !matched_pred[pi] && row_eq(g, &pred_rows[pi], mapping, rtol, atol, pct))
            {
                matched_pred[pi] = true;
            } else {
                return false;
            }
        }
        return true;
    }

    false
}

fn cmp_cell_pairs<'a>(pairs: impl IntoIterator<Item = (&'a CanonCell, &'a CanonCell)>) -> Ordering {
    for (x, y) in pairs {
        let ord = x.cmp_total(y);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

fn cmp_rows(a: &[CanonCell], b: &[CanonCell]) -> Ordering {
    cmp_cell_pairs(a.iter().zip(b))
}

fn cmp_mapped_rows(a: &[CanonCell], b: &[CanonCell], mapping: &[usize]) -> Ordering {
    cmp_cell_pairs(mapping.iter().map(|&c| (&a[c], &b[c])))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::evalgen::analytical::ColumnRoleSpec;

    fn contract(ordered: bool, order_by_roles: &[&str]) -> OutputContract {
        OutputContract {
            grain: "one row per segment".to_owned(),
            columns: vec![
                ColumnRoleSpec {
                    role: "segment".to_owned(),
                    dtype: "string".to_owned(),
                    description: String::new(),
                },
                ColumnRoleSpec {
                    role: "revenue".to_owned(),
                    dtype: "float".to_owned(),
                    description: String::new(),
                },
            ],
            ordered,
            order_by_roles: order_by_roles.iter().map(|s| (*s).to_owned()).collect(),
            rtol: 1e-3,
            atol: 1e-6,
            allow_percent_scale: false,
        }
    }

    #[test]
    fn matches_renamed_reordered_columns_and_extra_columns() {
        let gold = SqlQueryResult {
            columns: vec!["segment".to_owned(), "net_revenue".to_owned()],
            rows: vec![vec![json!("enterprise"), json!(1200.0)], vec![json!("smb"), json!(450.5)]],
            truncated: false,
            total_rows: 2,
        };
        // Extra helper columns (`rank`, `notes`), renamed gold columns, reversed left-to-right order.
        let pred = SqlQueryResult {
            columns: vec!["rank".to_owned(), "rev".to_owned(), "notes".to_owned(), "tier".to_owned()],
            rows: vec![
                vec![json!(2), json!(450.5002), json!("ok"), json!("smb")],
                vec![json!(1), json!(1200.5), json!("ok"), json!("enterprise")],
            ],
            truncated: false,
            total_rows: 2,
        };
        let res = compare_dataframes(&pred, &gold, &contract(false, &[]));
        assert!(res.matched, "expected match, got {res:?}");
        assert_eq!(res.column_mapping, Some(vec![3, 1]));
    }

    #[test]
    fn enforces_row_order_when_ordered_is_true() {
        let gold = SqlQueryResult {
            columns: vec!["segment".to_owned(), "net_revenue".to_owned()],
            rows: vec![vec![json!("enterprise"), json!(1200.0)], vec![json!("smb"), json!(450.5)]],
            truncated: false,
            total_rows: 2,
        };
        let pred = SqlQueryResult {
            columns: vec!["segment".to_owned(), "net_revenue".to_owned()],
            rows: vec![vec![json!("smb"), json!(450.5)], vec![json!("enterprise"), json!(1200.0)]],
            truncated: false,
            total_rows: 2,
        };
        let res = compare_dataframes(&pred, &gold, &contract(true, &[]));
        assert!(!res.matched);
        assert_eq!(res.failure_kind.as_deref(), Some("value_mismatch"));
    }

    #[test]
    fn ordered_with_order_by_roles_allows_tie_permutations_but_not_rank_swaps() {
        let gold = SqlQueryResult {
            columns: vec!["segment".to_owned(), "net_revenue".to_owned()],
            rows: vec![
                vec![json!("enterprise"), json!(1200.0)],
                vec![json!("midmarket"), json!(500.0)],
                vec![json!("smb"), json!(500.0)],
                vec![json!("starter"), json!(100.0)],
            ],
            truncated: false,
            total_rows: 4,
        };
        // Rows 1 & 2 tie on revenue=500.0 and are swapped -> allowed when order_by_roles=["revenue"].
        let pred_tied_swap = SqlQueryResult {
            columns: vec!["tier".to_owned(), "rev".to_owned(), "extra_rank".to_owned()],
            rows: vec![
                vec![json!("enterprise"), json!(1200.0), json!(1)],
                vec![json!("smb"), json!(500.0), json!(2)],
                vec![json!("midmarket"), json!(500.0), json!(3)],
                vec![json!("starter"), json!(100.0), json!(4)],
            ],
            truncated: false,
            total_rows: 4,
        };
        assert!(compare_dataframes(&pred_tied_swap, &gold, &contract(true, &["revenue"])).matched);

        // If explicit tie-breaker `segment` is ALSO in order_by_roles, swapping them must fail.
        assert!(
            !compare_dataframes(&pred_tied_swap, &gold, &contract(true, &["revenue", "segment"])).matched
        );

        // Swapping non-tied rows (enterprise vs midmarket) must fail even with order_by_roles=["revenue"].
        let pred_rank_swap = SqlQueryResult {
            columns: vec!["segment".to_owned(), "net_revenue".to_owned()],
            rows: vec![
                vec![json!("midmarket"), json!(500.0)],
                vec![json!("enterprise"), json!(1200.0)],
                vec![json!("smb"), json!(500.0)],
                vec![json!("starter"), json!(100.0)],
            ],
            truncated: false,
            total_rows: 4,
        };
        assert!(!compare_dataframes(&pred_rank_swap, &gold, &contract(true, &["revenue"])).matched);
    }

    #[test]
    fn rejects_swapped_column_associations() {
        let gold = SqlQueryResult {
            columns: vec!["segment".to_owned(), "net_revenue".to_owned()],
            rows: vec![vec![json!("enterprise"), json!(1200.0)], vec![json!("smb"), json!(450.5)]],
            truncated: false,
            total_rows: 2,
        };
        // Same column multisets, but paired to the wrong segments!
        let pred = SqlQueryResult {
            columns: vec!["segment".to_owned(), "net_revenue".to_owned()],
            rows: vec![vec![json!("enterprise"), json!(450.5)], vec![json!("smb"), json!(1200.0)]],
            truncated: false,
            total_rows: 2,
        };
        let res = compare_dataframes(&pred, &gold, &contract(false, &[]));
        assert!(!res.matched);
        assert_eq!(res.failure_kind.as_deref(), Some("value_mismatch"));
    }
}
