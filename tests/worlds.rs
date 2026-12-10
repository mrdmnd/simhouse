//! End-to-end invariants of one generated world per generator (same checks for both).

mod common;

use std::collections::{BTreeSet, HashMap};
use std::fs;

use arrow_schema::{DataType, TimeUnit};
use common::{DAYS, SHORT_DAYS, WorldFixture, day, far_future};
use simhouse::store::columnar::file_columns;
use simhouse::store::event::{Event, Op};
use simhouse::store::schema::{ColumnType, Schema, Value};
use simhouse::store::snapshot::{materialize_events, materialize_snapshot, read_parquet_rows, replay};
use simhouse::store::world::META_COLUMNS;
use simhouse::time::{Span, Ts};

fn probe_times() -> Vec<Ts> {
    let mut probes = [0.0, 1.0, 13.5, 47.25, 90.0, DAYS].map(day).to_vec();
    probes.push(far_future());
    probes
}

fn parquet_columns(path: &std::path::Path) -> Vec<String> {
    file_columns(path).unwrap().into_iter().map(|(name, _)| name).collect()
}

pub fn schema_roundtrip(f: &WorldFixture) {
    let schema = &f.result.schema;
    assert_eq!(&Schema::from_json(&schema.to_json()).unwrap(), schema);
    assert_eq!(f.world.manifest.generator, f.result.generator);
    assert_eq!(f.world.manifest.config, f.result.config);
    assert_eq!(f.world.manifest.n_events, f.result.events.len());
    assert_eq!(f.schema(), schema);
}

pub fn events_roundtrip_through_disk(f: &WorldFixture) {
    assert_eq!(f.world.read_events().unwrap(), f.events());
}

/// The log is in causal order, nothing is recorded before it occurs, and each row's events are
/// recorded in the order they occurred.
pub fn event_invariants(f: &WorldFixture) {
    let ids: Vec<u64> = f.events().iter().map(|e| e.event_id).collect();
    assert_eq!(ids, (1..=ids.len() as u64).collect::<Vec<_>>());
    assert!(f.events().windows(2).all(|w| w[0].occurred_at <= w[1].occurred_at));
    assert!(f.events().iter().all(|e| e.recorded_at >= e.occurred_at));
    let mut last_recorded: HashMap<(usize, i64), Ts> = HashMap::new();
    for e in f.events() {
        if let Some(previous) = last_recorded.insert((e.table, e.row_id), e.recorded_at) {
            assert!(
                previous <= e.recorded_at,
                "event {} recorded before its row's previous event",
                e.event_id
            );
        }
    }
}

pub fn world_exercises_every_mechanism(f: &WorldFixture) {
    assert_eq!(common::missing_mechanisms(f.events(), f.schema()), Vec::<&str>::new());
}

pub fn snapshot_files_roundtrip_at_every_probe(f: &WorldFixture) {
    for (k, as_of) in probe_times().into_iter().enumerate() {
        let expected = replay(f.events(), f.schema(), as_of);
        let out = f.dir.join(format!("probe-{k}"));
        materialize_events(f.events(), f.schema(), as_of, &out, true).unwrap();
        for (i, table) in f.schema().tables.iter().enumerate() {
            let path = out.join(format!("{}.parquet", table.name));
            assert_eq!(read_parquet_rows(&path, table).unwrap(), expected[i], "as_of={as_of} {}", table.name);
        }
    }
}

pub fn parquet_types_match_the_schema(f: &WorldFixture) {
    let utc = DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()));
    for table in &f.schema().tables {
        let columns = file_columns(&f.world.history_path(&table.name).unwrap()).unwrap();
        let by_name: HashMap<&str, &DataType> = columns.iter().map(|(n, t)| (n.as_str(), t)).collect();
        for meta in &META_COLUMNS[1..3] {
            assert_eq!(by_name[meta], &utc);
        }
        for column in &table.columns {
            let expected = match column.dtype {
                ColumnType::Int => DataType::Int64,
                ColumnType::Float => DataType::Float64,
                ColumnType::String => DataType::Utf8,
                ColumnType::Bool => DataType::Boolean,
                ColumnType::Timestamp => utc.clone(),
            };
            assert_eq!(by_name[column.name.as_str()], &expected, "{}.{}", table.name, column.name);
        }
    }
}

/// Simulating less time must not change anything that occurred before the shorter end.
pub fn prefix_invariance_across_horizons(f: &WorldFixture) {
    let short = common::generate_world(f.seed, SHORT_DAYS);
    let cutoff = day(SHORT_DAYS);
    assert_eq!(short.schema, f.result.schema);
    assert_eq!(short.config, f.result.config);
    let prefix: Vec<&Event> = f.events().iter().filter(|e| e.occurred_at <= cutoff).collect();
    assert_eq!(short.events.iter().collect::<Vec<_>>(), prefix);
    for as_of in [10.0, 33.3, SHORT_DAYS].map(day) {
        assert_eq!(replay(&short.events, f.schema(), as_of), replay(f.events(), f.schema(), as_of));
    }
}

pub fn late_arrivals_are_invisible_until_recorded(f: &WorldFixture) {
    let late = f.events().iter().find(|e| common::is_late_insert(e)).expect("a late insert");
    let between = late.occurred_at + Span((late.recorded_at - late.occurred_at).0 / 2);
    let before = common::rows_by_key(f.events(), f.schema(), late.table, between);
    let after = common::rows_by_key(f.events(), f.schema(), late.table, late.recorded_at);
    assert!(!before.contains_key(&late.row_id));
    assert!(after.contains_key(&late.row_id));
}

/// A correction (refund, restatement) is an ordinary change: invisible before it is recorded,
/// visible from then on.
pub fn corrections_are_visible_once_recorded(f: &WorldFixture) {
    let changes = common::changes(f.events());
    let fix = changes.iter().find(|c| common::is_correction(f.schema(), c)).expect("a correction");
    let (e, columns) = (fix.event, &f.schema().tables[fix.event.table].columns);
    let col = *fix.changed.iter().find(|&&c| !columns[c].mutable).expect("an immutable column");
    let cell =
        |as_of: Ts| common::rows_by_key(f.events(), f.schema(), e.table, as_of)[&e.row_id][col].clone();
    assert_ne!(cell(e.recorded_at + Span(-1)), e.row[col]);
    assert_eq!(cell(e.recorded_at), e.row[col]);
}

/// Every announcement is visible from when it is recorded, and is applied exactly at its
/// effective time unless the row is deleted or a newer announcement replaces it first.
pub fn announcements_are_visible_then_applied(f: &WorldFixture) {
    let changes = common::changes(f.events());
    let mut applied = 0;
    for (k, c) in changes.iter().enumerate() {
        let Some((col, effective)) = common::announcement(f.schema(), c) else { continue };
        let e = c.event;
        let (_, scheduled, eff) = common::announced_columns(f.schema(), e.table)
            .into_iter()
            .find(|&(base, _, _)| base == col)
            .expect("announced column");
        let visible = &common::rows_by_key(f.events(), f.schema(), e.table, e.recorded_at)[&e.row_id];
        assert_eq!(visible[eff], Value::Ts(effective));
        let outcome = changes[k + 1..]
            .iter()
            .find(|later| {
                later.event.table == e.table
                    && later.event.row_id == e.row_id
                    && (later.event.op == Op::Delete || later.changes(eff))
            })
            .expect("an announcement within the horizon is resolved");
        if outcome.event.op == Op::Delete || outcome.event.row[eff] != Value::Null {
            assert!(outcome.event.occurred_at <= effective, "superseded only before taking effect");
            continue;
        }
        assert_eq!(outcome.event.occurred_at, effective);
        assert_eq!(outcome.event.row[col], e.row[scheduled]);
        assert_eq!(outcome.event.row[scheduled], Value::Null);
        applied += 1;
    }
    assert!(applied > 0, "no announcement was applied");
}

pub fn point_in_time_updates_and_deletes(f: &WorldFixture) {
    for op in [Op::Update, Op::Delete] {
        let event =
            f.events().iter().find(|e| common::is_point_in_time(e, op)).expect("a point-in-time change");
        let before = common::rows_by_key(f.events(), f.schema(), event.table, event.occurred_at + Span(-1));
        let after = common::rows_by_key(f.events(), f.schema(), event.table, event.occurred_at);
        assert!(before.contains_key(&event.row_id), "{op}");
        if op == Op::Delete {
            assert!(!after.contains_key(&event.row_id));
        } else {
            assert_eq!(after[&event.row_id], event.row);
        }
    }
}

pub fn materialized_snapshot_is_safe_to_expose(f: &WorldFixture) {
    let at = day(45.0);
    let out = materialize_snapshot(&f.world, at, &f.dir.join("snap"), true).unwrap();
    let meta: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out.join("snapshot.json")).unwrap()).unwrap();
    assert_eq!(meta, serde_json::json!({"as_of": at.to_iso()}));
    assert_eq!(
        &Schema::from_json(&fs::read_to_string(out.join("schema.json")).unwrap()).unwrap(),
        f.schema()
    );

    let listing: BTreeSet<String> =
        fs::read_dir(&out).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    let mut expected_files: BTreeSet<String> =
        f.schema().tables.iter().map(|t| format!("{}.parquet", t.name)).collect();
    expected_files.extend(["schema.json", "snapshot.json"].map(str::to_owned));
    assert_eq!(listing, expected_files);

    let expected = replay(f.events(), f.schema(), at);
    let mut visible: HashMap<&str, BTreeSet<i64>> = HashMap::new();
    for (i, table) in f.schema().tables.iter().enumerate() {
        let path = out.join(format!("{}.parquet", table.name));
        let rows = read_parquet_rows(&path, table).unwrap();
        assert_eq!(rows, expected[i], "{}", table.name);
        let names: Vec<String> = table.columns.iter().map(|c| c.name.clone()).collect();
        assert_eq!(parquet_columns(&path), names);
        if let Some(t) = table.time_index() {
            assert!(rows.iter().all(|r| r[t].as_ts().unwrap() <= at));
        }
        for (_, _, eff) in common::announced_columns(f.schema(), i) {
            assert!(rows.iter().all(|r| r[eff].as_ts().is_none_or(|t| t > at)), "stale announcement");
        }
        let pkey = table.pkey_index();
        visible.insert(&table.name, rows.iter().map(|r| r[pkey].as_i64().unwrap()).collect());
    }
    for (i, table) in f.schema().tables.iter().enumerate() {
        for fk in &table.foreign_keys {
            let col = table.index(&fk.column).unwrap();
            let referenced: BTreeSet<i64> = expected[i].iter().filter_map(|r| r[col].as_i64()).collect();
            assert!(referenced.is_subset(&visible[fk.references.as_str()]), "{}.{}", table.name, fk.column);
        }
    }
}

macro_rules! world_tests {
    ($module:ident, $seed:expr) => {
        mod $module {
            use std::sync::OnceLock;

            use super::common::WorldFixture;

            pub fn fixture() -> &'static WorldFixture {
                static FIXTURE: OnceLock<WorldFixture> = OnceLock::new();
                FIXTURE.get_or_init(|| WorldFixture::build($seed))
            }

            world_tests!(@tests
                schema_roundtrip,
                events_roundtrip_through_disk,
                event_invariants,
                world_exercises_every_mechanism,
                snapshot_files_roundtrip_at_every_probe,
                parquet_types_match_the_schema,
                prefix_invariance_across_horizons,
                late_arrivals_are_invisible_until_recorded,
                corrections_are_visible_once_recorded,
                announcements_are_visible_then_applied,
                point_in_time_updates_and_deletes,
                materialized_snapshot_is_safe_to_expose,
            );
        }
    };
    (@tests $($name:ident),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                super::$name(fixture());
            }
        )*
    };
}

world_tests!(random, crate::common::RANDOM_SEED);

/// The random fixture is a warehouse-style random structure with multiple roles and wide tables.
#[test]
fn random_world_is_a_random_structure() {
    let spec = &random::fixture().result.config["spec"];
    let valid_priors: Vec<&str> =
        simhouse::warehouse::graphs::GraphPrior::ALL.iter().map(|p| p.as_str()).collect();
    assert!(valid_priors.contains(&spec["graph_prior"].as_str().unwrap()));
    let roles: Vec<&str> =
        spec["tables"].as_array().unwrap().iter().map(|t| t["role"].as_str().unwrap()).collect();
    assert!(roles.contains(&"activity"));
    assert!(roles.contains(&"entity"));
    assert!(
        spec["tables"].as_array().unwrap().iter().any(|t| !t["noise_columns"].as_array().unwrap().is_empty()),
        "default warehouse prior should include realistic noise columns"
    );
}

/// A row's second parent lands in the block its key maps the first parent's block to, much more
/// often than when the two parents are paired at random.
#[test]
fn random_world_second_parent_follows_the_block_map() {
    let lift = common::best_block_map_lift(&random::fixture().result).expect("a table with two parents");
    assert!(lift > 0.08, "lift {lift}");
}
