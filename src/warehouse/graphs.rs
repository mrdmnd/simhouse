//! Random structure, after `PluRel` (arXiv 2602.04029): schema graphs and block-structured linking.
//!
//! Schema graphs are DAGs over table indices `0..n` with edges `(parent, child)`, `parent < child`,
//! so index order is a topological (generation) order. A child table holds one foreign key per
//! parent. Five priors give qualitatively different schemas:
//!
//! - `barabasi_albert`: preferential attachment, so a few hub tables are referenced by many others.
//! - `random_tree`: every non-root table has exactly one parent (a strict snowflake hierarchy).
//! - `reverse_random_tree`: every table but the last has exactly one child (a fact-table funnel).
//! - `watts_strogatz`: a rewired ring lattice, i.e. local clusters of related tables.
//! - `star_snowflake`: a small core of central hub entities referenced by most satellite tables,
//!   with occasional 2-hop snowflake chains (typical of analytical data warehouses).
//!
//! Row-level linking uses a two-level hierarchical block model: rows live in (top, sub) blocks,
//! and a new row looks for a parent in its target top block with probability `stay_top`, then
//! (if it stayed) in its target sub-block with probability `stay_sub`, otherwise uniformly.

use std::collections::{BTreeSet, HashMap};
use std::fmt;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::error::{Result, invalid};
use crate::rng::Rng;

pub type Edge = (usize, usize);
pub type BlockPath = (usize, usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum GraphPrior {
    BarabasiAlbert,
    RandomTree,
    ReverseRandomTree,
    WattsStrogatz,
    StarSnowflake,
}

impl GraphPrior {
    pub const ALL: [GraphPrior; 5] = [
        GraphPrior::BarabasiAlbert,
        GraphPrior::RandomTree,
        GraphPrior::ReverseRandomTree,
        GraphPrior::WattsStrogatz,
        GraphPrior::StarSnowflake,
    ];

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            GraphPrior::BarabasiAlbert => "barabasi_albert",
            GraphPrior::RandomTree => "random_tree",
            GraphPrior::ReverseRandomTree => "reverse_random_tree",
            GraphPrior::WattsStrogatz => "watts_strogatz",
            GraphPrior::StarSnowflake => "star_snowflake",
        }
    }
}

impl fmt::Display for GraphPrior {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Sample DAG edges `(parent, child)` with `parent < child` and at most `max_parents` each.
pub fn sample_schema_graph(
    rng: &mut Rng,
    n_tables: usize,
    prior: GraphPrior,
    max_parents: usize,
) -> Result<Vec<Edge>> {
    if n_tables < 1 {
        return invalid("A schema needs at least one table");
    }
    if max_parents < 1 {
        return invalid("max_parents must be positive");
    }
    let edges = match prior {
        GraphPrior::BarabasiAlbert => barabasi_albert(rng, n_tables, max_parents),
        GraphPrior::RandomTree => (1..n_tables).map(|child| (rng.below(child), child)).collect(),
        GraphPrior::ReverseRandomTree => reverse_tree(rng, n_tables, max_parents),
        GraphPrior::WattsStrogatz => watts_strogatz(rng, n_tables, max_parents),
        GraphPrior::StarSnowflake => star_snowflake(rng, n_tables, max_parents),
    };
    Ok(sorted(edges))
}

#[must_use]
pub fn parents_of(edges: &[Edge], node: usize) -> Vec<usize> {
    let mut out: Vec<usize> = edges.iter().filter(|e| e.1 == node).map(|e| e.0).collect();
    out.sort_unstable();
    out
}

#[must_use]
pub fn children_of(edges: &[Edge], node: usize) -> Vec<usize> {
    let mut out: Vec<usize> = edges.iter().filter(|e| e.0 == node).map(|e| e.1).collect();
    out.sort_unstable();
    out
}

fn sorted(edges: impl IntoIterator<Item = Edge>) -> Vec<Edge> {
    let mut out: Vec<Edge> = edges.into_iter().collect::<BTreeSet<_>>().into_iter().collect();
    out.sort_by_key(|&(p, c)| (c, p));
    out
}

fn barabasi_albert(rng: &mut Rng, n: usize, max_parents: usize) -> BTreeSet<Edge> {
    let mut edges = BTreeSet::new();
    let mut out_degree = vec![0.0; n];
    for child in 1..n {
        let extra = rng.binomial(1, 0.4) + rng.binomial(1, 0.15);
        let m = child.min(max_parents).min(1 + extra as usize);
        let weights: Vec<f64> = out_degree[..child].iter().map(|d| d + 1.0).collect();
        for parent in rng.weighted_sample(&weights, m) {
            edges.insert((parent, child));
            out_degree[parent] += 1.0;
        }
    }
    edges
}

fn reverse_tree(rng: &mut Rng, n: usize, max_parents: usize) -> BTreeSet<Edge> {
    let mut edges = BTreeSet::new();
    let mut in_degree = vec![0; n];
    for parent in (0..n.saturating_sub(1)).rev() {
        let open: Vec<usize> = (parent + 1..n).filter(|&c| in_degree[c] < max_parents).collect();
        let child = *rng.pick(&open);
        edges.insert((parent, child));
        in_degree[child] += 1;
    }
    edges
}

fn watts_strogatz(rng: &mut Rng, n: usize, max_parents: usize) -> BTreeSet<Edge> {
    let mut edges = BTreeSet::new();
    if n < 2 {
        return edges;
    }
    let half_k = if n < 5 { 1 } else { 2 };
    let rewire = rng.uniform(0.05, 0.4);
    let mut undirected = BTreeSet::new();
    for a in 0..n {
        for step in 1..=half_k {
            let mut b = (a + step) % n;
            if rng.random() < rewire {
                b = rng.below(n);
            }
            if a != b {
                undirected.insert((a.min(b), a.max(b)));
            }
        }
    }
    for child in 1..n {
        let mut parents: Vec<usize> = undirected.iter().filter(|e| e.1 == child).map(|e| e.0).collect();
        if parents.len() > max_parents {
            let keep = rng.sample_indices(parents.len(), max_parents);
            let mut chosen: Vec<usize> = keep.into_iter().map(|i| parents[i]).collect();
            chosen.sort_unstable();
            parents = chosen;
        }
        edges.extend(parents.into_iter().map(|p| (p, child)));
    }
    edges
}

/// Hub-and-spoke / star-snowflake warehouse topology: a small core of hub entities (`0..n_hubs`)
/// referenced by most satellite tables, with occasional 2-hop snowflake links off non-hubs.
fn star_snowflake(rng: &mut Rng, n: usize, max_parents: usize) -> BTreeSet<Edge> {
    let mut edges = BTreeSet::new();
    if n < 2 {
        return edges;
    }
    let n_hubs = (n / 3).clamp(1, 3).min(n - 1);
    // Secondary hubs occasionally hang off an earlier root hub (e.g. account -> org).
    for hub in 1..n_hubs {
        if rng.random() < 0.35 {
            edges.insert((rng.below(hub), hub));
        }
    }
    for child in n_hubs..n {
        let extra = rng.binomial(max_parents.saturating_sub(1) as u64, 0.35) as usize;
        let m = child.min(max_parents).min(1 + extra);
        let weights: Vec<f64> = (0..child).map(|p| if p < n_hubs { 4.0 } else { 1.0 }).collect();
        for parent in rng.weighted_sample(&weights, m) {
            edges.insert((parent, child));
        }
    }
    edges
}

/// Live rows of one table, bucketed by block, with O(1) add/remove and block-biased sampling.
#[derive(Clone, Debug)]
pub struct BlockPool {
    pub n_top: usize,
    pub n_sub: usize,
    rows: Vec<i64>,
    position: HashMap<i64, usize>,
    blocks: HashMap<BlockPath, Vec<i64>>,
    block_position: HashMap<i64, (BlockPath, usize)>,
}

impl BlockPool {
    #[must_use]
    pub fn new(n_top: usize, n_sub: usize) -> Self {
        BlockPool {
            n_top,
            n_sub,
            rows: Vec::new(),
            position: HashMap::new(),
            blocks: HashMap::new(),
            block_position: HashMap::new(),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    #[must_use]
    pub fn contains(&self, row_id: i64) -> bool {
        self.position.contains_key(&row_id)
    }

    #[must_use]
    pub fn ids(&self) -> &[i64] {
        &self.rows
    }

    pub fn add(&mut self, row_id: i64, path: BlockPath) -> Result<()> {
        if self.contains(row_id) {
            return invalid(format!("Row {row_id} is already in the pool"));
        }
        self.position.insert(row_id, self.rows.len());
        self.rows.push(row_id);
        let bucket = self.blocks.entry(path).or_default();
        self.block_position.insert(row_id, (path, bucket.len()));
        bucket.push(row_id);
        Ok(())
    }

    pub fn remove(&mut self, row_id: i64) -> Result<()> {
        let Some(index) = self.position.remove(&row_id) else {
            return invalid(format!("Row {row_id} is not in the pool"));
        };
        let last = self.rows.pop().expect("non-empty pool");
        if index < self.rows.len() {
            self.rows[index] = last;
            self.position.insert(last, index);
        }
        let (path, index) = self.block_position.remove(&row_id).expect("row has a block");
        let bucket = self.blocks.get_mut(&path).expect("block exists");
        let last = bucket.pop().expect("non-empty block");
        if index < bucket.len() {
            bucket[index] = last;
            self.block_position.insert(last, (path, index));
        }
        Ok(())
    }

    /// Pick a row by the block model around `home`, then accept it with probability `accept(row)`.
    ///
    /// Falls back to uniform proposals if the block proposals keep missing (empty blocks or low
    /// acceptance), and returns `None` if nothing is accepted.
    pub fn choose(
        &self,
        rng: &mut Rng,
        home: BlockPath,
        stay_top: f64,
        stay_sub: f64,
        mut accept: impl FnMut(i64) -> f64,
        attempts: usize,
    ) -> Option<i64> {
        if self.rows.is_empty() {
            return None;
        }
        for _ in 0..attempts {
            let top = if rng.random() < stay_top { home.0 } else { rng.below(self.n_top) };
            let stayed = top == home.0 && rng.random() < stay_sub;
            let sub = if stayed { home.1 } else { rng.below(self.n_sub) };
            if let Some(bucket) = self.blocks.get(&(top, sub)).filter(|b| !b.is_empty()) {
                let row = *rng.pick(bucket);
                if rng.random() < accept(row) {
                    return Some(row);
                }
            }
        }
        for _ in 0..attempts {
            let row = *rng.pick(&self.rows);
            if rng.random() < accept(row) {
                return Some(row);
            }
        }
        None
    }
}
