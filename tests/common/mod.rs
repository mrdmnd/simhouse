//! Shared fixtures and checks for the integration tests.
#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use simhouse::generate::{GenerateOptions, generate};
use simhouse::rng::{Rng, Stream};
use simhouse::store::event::{Event, Op};
use simhouse::store::result::SimulationResult;
use simhouse::store::schema::{Schema, Value};
use simhouse::store::world::{World, write_world};
use simhouse::time::{Span, Ts};

pub const RANDOM_SEED: u64 = 3;
pub const DAYS: f64 = 150.0;
pub const SHORT_DAYS: f64 = 60.0;

#[must_use]
pub fn start() -> Ts {
    Ts::from_ymd(2024, 1, 1)
}

#[must_use]
pub fn day(d: f64) -> Ts {
    start() + Span::days(d)
}

#[must_use]
pub fn far_future() -> Ts {
    Ts::from_ymd(2100, 1, 1)
}

pub fn generate_world(seed: u64, days: f64) -> SimulationResult {
    let options = GenerateOptions { start: start(), days, ..GenerateOptions::default() };
    generate(seed, &options).expect("generation succeeds")
}

/// A generated world, written under the cargo test scratch directory.
pub struct WorldFixture {
    pub seed: u64,
    pub result: SimulationResult,
    pub world: World,
    pub dir: PathBuf,
}

impl WorldFixture {
    pub fn build(seed: u64) -> WorldFixture {
        let result = generate_world(seed, DAYS);
        let dir = scratch_dir().join(format!("random-{seed}"));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let world = write_world(&result, &dir.join("world"), true).expect("world written");
        WorldFixture { seed, result, world, dir }
    }

    pub fn events(&self) -> &[Event] {
        &self.result.events
    }

    pub fn schema(&self) -> &Schema {
        &self.world.schema
    }
}

fn scratch_dir() -> PathBuf {
    option_env!("CARGO_TARGET_TMPDIR").map_or_else(std::env::temp_dir, PathBuf::from).join("simhouse-tests")
}

/// Rows of `table` keyed by primary key in a replay at `as_of`.
pub fn rows_by_key(events: &[Event], schema: &Schema, table: usize, as_of: Ts) -> BTreeMap<i64, Vec<Value>> {
    let pkey = schema.tables[table].pkey_index();
    simhouse::store::snapshot::replay(events, schema, as_of)
        .swap_remove(table)
        .into_iter()
        .map(|row| (row[pkey].as_i64().expect("integer key"), row))
        .collect()
}

/// An event with the columns it changed relative to the row's previous event (every column for
/// an insert, none for a delete).
pub struct Change<'a> {
    pub event: &'a Event,
    pub changed: Vec<usize>,
}

impl Change<'_> {
    pub fn changes(&self, col: usize) -> bool {
        self.changed.contains(&col)
    }
}

pub fn changes(events: &[Event]) -> Vec<Change<'_>> {
    let mut previous: HashMap<(usize, i64), &[Value]> = HashMap::new();
    events
        .iter()
        .map(|event| {
            let before = previous.insert((event.table, event.row_id), &event.row);
            let changed = match (event.op, before) {
                (Op::Delete, _) => Vec::new(),
                (_, Some(before)) => (0..event.row.len()).filter(|&c| before[c] != event.row[c]).collect(),
                (_, None) => (0..event.row.len()).collect(),
            };
            Change { event, changed }
        })
        .collect()
}

pub fn is_late_insert(e: &Event) -> bool {
    e.op == Op::Insert && e.recorded_at > e.occurred_at
}

/// An update that changes an immutable column (a refund or restatement), with time to observe it.
pub fn is_correction(schema: &Schema, c: &Change<'_>) -> bool {
    let columns = &schema.tables[c.event.table].columns;
    c.event.op == Op::Update
        && c.changed.iter().any(|&col| !columns[col].mutable)
        && c.event.occurred_at < day(DAYS - 1.0)
}

/// For each announced column of the event's table: (column, scheduled col, effective col).
pub fn announced_columns(schema: &Schema, table: usize) -> Vec<(usize, usize, usize)> {
    let t = &schema.tables[table];
    (0..t.columns.len()).filter_map(|c| t.announcement_indices(c).map(|(s, e)| (c, s, e))).collect()
}

/// An update announcing a change that takes effect within the horizon: (column, effective time).
pub fn announcement(schema: &Schema, c: &Change<'_>) -> Option<(usize, Ts)> {
    if c.event.op != Op::Update {
        return None;
    }
    announced_columns(schema, c.event.table).into_iter().find_map(|(col, _, eff)| {
        let at = c.event.row[eff].as_ts().filter(|_| c.changes(eff))?;
        (at < day(DAYS)).then_some((col, at))
    })
}

/// An update applying an announced change (its effective column is cleared).
pub fn is_applied_announcement(schema: &Schema, c: &Change<'_>) -> bool {
    c.event.op == Op::Update
        && announced_columns(schema, c.event.table)
            .iter()
            .any(|&(_, _, eff)| c.changes(eff) && c.event.row[eff] == Value::Null)
}

pub fn is_point_in_time(e: &Event, op: Op) -> bool {
    e.op == op && e.recorded_at == e.occurred_at
}

/// Which mechanisms the world-invariant tests need are missing from `events` (empty = all there).
pub fn missing_mechanisms(events: &[Event], schema: &Schema) -> Vec<&'static str> {
    type Check<'a> = &'a dyn Fn(&Change<'_>) -> bool;
    let changes = changes(events);
    let checks: [(&str, Check); 10] = [
        ("insert", &|c| c.event.op == Op::Insert),
        ("update", &|c| c.event.op == Op::Update),
        ("delete", &|c| c.event.op == Op::Delete),
        ("recorded late", &|c| c.event.recorded_at > c.event.occurred_at),
        ("late insert", &|c| is_late_insert(c.event)),
        ("correction", &|c| is_correction(schema, c)),
        ("announcement", &|c| announcement(schema, c).is_some()),
        ("applied announcement", &|c| is_applied_announcement(schema, c)),
        ("point-in-time update", &|c| is_point_in_time(c.event, Op::Update)),
        ("point-in-time delete", &|c| is_point_in_time(c.event, Op::Delete)),
    ];
    checks.into_iter().filter(|(_, check)| !changes.iter().any(check)).map(|(name, _)| name).collect()
}

/// For tables with two foreign keys: how much more often the second parent's top block equals
/// the block the key maps the first parent's block to, compared with randomly re-paired parents.
/// Returns the best lift over tables with at least 200 inserts.
pub fn best_block_map_lift(result: &SimulationResult) -> Option<f64> {
    let spec = &result.config["spec"];
    let tables = spec["tables"].as_array()?;
    let mut top: HashMap<(&str, i64), i64> = HashMap::new();
    for (name, latent) in &result.latents.0 {
        let (Some(key), Some(block)) = (latent.index(&format!("{name}_id")), latent.index("top_block"))
        else {
            continue;
        };
        for row in &latent.rows {
            top.insert((name.as_str(), row[key].as_i64()?), row[block].as_i64()?);
        }
    }
    let n_blocks: HashMap<&str, usize> = tables
        .iter()
        .map(|t| (t["name"].as_str().unwrap_or_default(), t["top_weights"].as_array().map_or(0, Vec::len)))
        .collect();
    let mut best: Option<f64> = None;
    for (index, t) in tables.iter().enumerate() {
        let links: Vec<&serde_json::Value> =
            t["links"].as_array()?.iter().filter(|l| !l["self_ref"].as_bool().unwrap_or(false)).collect();
        if links.len() < 2 {
            continue;
        }
        let (a, b) = (links[0]["parent"].as_str()?, links[1]["parent"].as_str()?);
        if n_blocks[b] < 2 {
            continue;
        }
        let col_name_a = links[0]["column"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map_or_else(|| format!("{a}_id"), str::to_owned);
        let col_name_b = links[1]["column"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map_or_else(|| format!("{b}_id"), str::to_owned);
        let table = &result.schema.tables[index];
        let (col_a, col_b) = (table.index(&col_name_a).ok()?, table.index(&col_name_b).ok()?);
        let pairs: Vec<(i64, i64)> = result
            .events
            .iter()
            .filter(|e| e.op == Op::Insert && e.table == index)
            .filter_map(|e| {
                Some((top.get(&(a, e.row[col_a].as_i64()?))?, top.get(&(b, e.row[col_b].as_i64()?))?))
            })
            .map(|(&x, &y)| (x, y))
            .collect();
        if pairs.len() < 200 {
            continue;
        }
        let map: Vec<i64> =
            links[1]["top_map"].as_array()?.iter().filter_map(serde_json::Value::as_i64).collect();
        let order = Rng::new(0, Stream::Events).permutation(pairs.len());
        let n = pairs.len() as f64;
        let hit = pairs.iter().filter(|(x, y)| map[*x as usize] == *y).count() as f64 / n;
        let base = pairs.iter().zip(&order).filter(|((x, _), k)| map[*x as usize] == pairs[**k].1).count()
            as f64
            / n;
        best = Some(best.map_or(hit - base, |b: f64| b.max(hit - base)));
    }
    best
}
