mod common;

use std::path::PathBuf;
use std::sync::Mutex;

use common::{day, generate_world, start};
use simhouse::batch::{BatchOptions, generate_many, snapshot_dir, world_dir};
use simhouse::generate::GenerateOptions;
use simhouse::store::snapshot::{read_parquet_rows, replay};
use simhouse::store::world::World;

#[test]
fn parallel_batch_matches_serial_generation() {
    let out = option_env!("CARGO_TARGET_TMPDIR")
        .map_or_else(std::env::temp_dir, PathBuf::from)
        .join("simhouse-tests")
        .join("batch");
    let seeds = [3, 4, 5, 6];
    let options = BatchOptions {
        generate: GenerateOptions { start: start(), days: 30.0, ..GenerateOptions::default() },
        snapshots: vec![day(10.0), day(20.0)],
        overwrite: true,
        jobs: Some(3),
    };
    let seen = Mutex::new(Vec::new());
    let outcomes =
        generate_many(&seeds, &out, &options, |done, o| seen.lock().unwrap().push((done, o.seed))).unwrap();

    assert_eq!(outcomes.iter().map(|o| o.seed).collect::<Vec<_>>(), seeds);
    let mut done: Vec<usize> = seen.into_inner().unwrap().into_iter().map(|(d, _)| d).collect();
    done.sort_unstable();
    assert_eq!(done, [1, 2, 3, 4]);

    for outcome in &outcomes {
        assert_eq!(outcome.error, None);
        let summary = outcome.summary.as_ref().unwrap();
        let serial = generate_world(outcome.seed, 30.0);
        let world = World::open(&world_dir(&out, outcome.seed)).unwrap();
        assert_eq!(world.read_events().unwrap(), serial.events);
        assert_eq!(summary.n_events, serial.events.len());
        assert_eq!(summary.snapshots.len(), 2);
        for at in [day(10.0), day(20.0)] {
            let dir = snapshot_dir(&out, outcome.seed, at);
            let expected = replay(&serial.events, &serial.schema, at);
            for (i, table) in serial.schema.tables.iter().enumerate() {
                let rows = read_parquet_rows(&dir.join(format!("{}.parquet", table.name)), table).unwrap();
                assert_eq!(rows, expected[i]);
            }
        }
    }
    let index: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("batch.json")).unwrap()).unwrap();
    assert_eq!(index["seeds"].as_array().unwrap().len(), seeds.len());
    assert_eq!(index["seeds"][0]["seed"], 3);
    assert!(index["seeds"][0]["n_events"].as_u64().unwrap() > 0);
}
