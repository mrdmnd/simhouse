//! Random structure: graph priors, block pools, causal graphs, and generator plumbing.

mod common;

use std::collections::{BTreeSet, HashMap};

use common::start;
use simhouse::causal::scm::{
    Activation, CausalEdge, CausalNode, NodeRole, SELF, Source, TableScm, sample_table_scm,
};
use simhouse::generate::{GenerateOptions, generate};
use simhouse::rng::{Rng, Stream};
use simhouse::store::event::Op;
use simhouse::store::schema::{ColumnType, Value};
use simhouse::store::snapshot::replay;
use simhouse::warehouse::graphs::{BlockPool, GraphPrior, children_of, parents_of, sample_schema_graph};
use simhouse::warehouse::prior::WorldPrior;
use simhouse::warehouse::{
    ENTITY_KEY_COL, IS_CURRENT_COL, LinkCardinality, Role, UPDATED_AT_COL, VALID_FROM_COL, VALID_TO_COL,
};

fn node(name: &str, inputs: Vec<CausalEdge>, bias: f64, noise: f64, activation: Activation) -> CausalNode {
    CausalNode {
        name: name.into(),
        role: NodeRole::Feature,
        inputs,
        bias,
        noise,
        activation,
        mean: 0.0,
        std: 1.0,
    }
}

fn edge(scope: &str, node: &str, weight: f64) -> CausalEdge {
    CausalEdge { source: Source::new(scope, node), weight }
}

#[test]
fn graph_priors_produce_bounded_dags() {
    let mut rng = Rng::new(0, Stream::Structure);
    for prior in GraphPrior::ALL {
        for n in [1, 2, 5, 12] {
            let edges = sample_schema_graph(&mut rng, n, prior, 3).unwrap();
            assert_eq!(edges.iter().collect::<BTreeSet<_>>().len(), edges.len(), "{prior} n={n}");
            assert!(edges.iter().all(|&(p, c)| p < c && c < n), "{prior} n={n}");
            for node in 0..n {
                assert!(parents_of(&edges, node).len() <= 3, "{prior} n={n}");
            }
        }
    }
    let tree = sample_schema_graph(&mut rng, 12, GraphPrior::RandomTree, 3).unwrap();
    assert!((1..12).all(|c| parents_of(&tree, c).len() == 1));
    let funnel = sample_schema_graph(&mut rng, 12, GraphPrior::ReverseRandomTree, 3).unwrap();
    assert!((0..11).all(|p| children_of(&funnel, p).len() == 1));
}

#[test]
fn block_pool_respects_blocks_and_removal() {
    let mut rng = Rng::new(1, Stream::Structure);
    let mut pool = BlockPool::new(3, 2);
    for row_id in 0..60_i64 {
        pool.add(row_id, ((row_id % 3) as usize, ((row_id / 3) % 2) as usize)).unwrap();
    }
    for row_id in (0..60).step_by(6) {
        pool.remove(row_id).unwrap();
    }
    assert!(pool.remove(0).is_err());
    assert_eq!(pool.len(), 50);
    for _ in 0..200 {
        let pick = pool.choose(&mut rng, (1, 0), 1.0, 1.0, |_| 1.0, 32).unwrap();
        assert!(pick % 3 == 1 && (pick / 3) % 2 == 0, "{pick}");
    }
    assert!((0..50).all(|_| pool.choose(&mut rng, (0, 0), 1.0, 1.0, |_| 1.0, 32) != Some(0)));
    assert_eq!(pool.choose(&mut rng, (0, 0), 0.5, 0.5, |_| 0.0, 32), None);
}

#[test]
fn edge_sign_is_the_direction_of_the_effect() {
    let scm = TableScm {
        nodes: vec![
            node("x", vec![edge("parent", "a", 1.2)], 0.1, 0.0, Activation::Elu),
            node("y", vec![edge(SELF, "x", -0.7), edge("parent", "b", 0.4)], 0.0, 0.0, Activation::Softsign),
        ],
    };
    let mut rng = Rng::new(0, Stream::Events);
    let grid: Vec<f64> = (0..25).map(|i| -3.0 + 0.25 * f64::from(i)).collect();
    for fixed in [-1.0, 0.0, 2.0] {
        let mut y =
            |a: f64, b: f64| scm.evaluate(&mut rng, |src: &Source| if src.node == "a" { a } else { b })[1];
        let ys_a: Vec<f64> = grid.iter().map(|v| y(*v, fixed)).collect();
        let ys_b: Vec<f64> = grid.iter().map(|v| y(fixed, *v)).collect();
        assert!(ys_a.windows(2).all(|w| w[1] - w[0] <= 1e-12));
        assert!(ys_b.windows(2).all(|w| w[1] - w[0] >= -1e-12));
        assert!(ys_a[24] < ys_a[0]);
        assert!(ys_b[24] > ys_b[0]);
    }
}

#[test]
fn calibration_standardizes_every_node() {
    let mut rng = Rng::new(1, Stream::Calibration);
    let ordered: Vec<(String, NodeRole)> = [
        ("h", NodeRole::Hidden),
        ("f", NodeRole::Feature),
        ("g", NodeRole::Feature),
        ("@propensity", NodeRole::Behavior),
    ]
    .map(|(n, r)| (n.to_owned(), r))
    .to_vec();
    let z = Source::new("parent", "z");
    let n = 4000;
    for _ in 0..5 {
        let scm = sample_table_scm(
            &mut rng,
            &ordered,
            std::slice::from_ref(&z),
            &["parent".to_owned()],
            &Activation::ALL,
            3,
        );
        assert!(scm.nodes.iter().flat_map(|n| &n.inputs).any(|e| e.source == z));
        assert!(!scm.node("@propensity").unwrap().inputs.is_empty());
        let samples: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
        let (fitted, _) = scm.calibrate(&mut rng, &HashMap::from([(z.key(), samples)]), n);
        let rows: Vec<Vec<f64>> = (0..n)
            .map(|_| {
                let input = rng.standard_normal();
                fitted.evaluate(&mut rng, |_| input)
            })
            .collect();
        for (k, node) in fitted.nodes.iter().enumerate() {
            let values: Vec<f64> = rows.iter().map(|r| r[k]).collect();
            let mean = values.iter().sum::<f64>() / n as f64;
            let std = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
            assert!(mean.abs() < 0.1, "{} mean {mean}", node.name);
            assert!((std - 1.0).abs() < 0.1, "{} std {std}", node.name);
        }
    }
}

#[test]
fn generation_is_deterministic_and_sized() {
    let options =
        GenerateOptions { n_tables: Some(6), start: start(), days: 30.0, ..GenerateOptions::default() };
    let a = generate(3, &options).unwrap();
    let b = generate(3, &options).unwrap();
    assert_eq!(a.events, b.events);
    assert_eq!(a.schema.tables.len(), 6);
    let bad = GenerateOptions { days: -1.0, ..GenerateOptions::default() };
    assert!(generate(3, &bad).is_err());
}

#[test]
fn every_graph_prior_simulates() {
    for prior in GraphPrior::ALL {
        let options = GenerateOptions {
            prior: Some(WorldPrior { graph_priors: vec![prior], ..WorldPrior::default() }),
            start: start(),
            days: 20.0,
            ..GenerateOptions::default()
        };
        let result = generate(0, &options).unwrap();
        assert_eq!(result.config["spec"]["graph_prior"], prior.as_str());
        assert!(!result.events.is_empty());
        let mut ids: Vec<BTreeSet<i64>> = vec![BTreeSet::new(); result.schema.tables.len()];
        for e in result.events.iter().filter(|e| e.op == Op::Insert) {
            ids[e.table].insert(e.row_id);
            let table = &result.schema.tables[e.table];
            for fk in &table.foreign_keys {
                let parent = result.schema.table_index(&fk.references).unwrap();
                if let Some(value) = e.row[table.index(&fk.column).unwrap()].as_i64() {
                    assert!(ids[parent].contains(&value), "{prior}: {}.{}", table.name, fk.column);
                }
            }
        }
    }
}

#[test]
fn warehouse_prior_exercises_all_roles_fk_shapes_and_noise_columns() {
    let mut seen_roles: BTreeSet<String> = BTreeSet::new();
    let mut seen_nullable_fk_null = false;
    let mut seen_parallel_fk = false;
    let mut seen_self_fk_nonnull = false;
    let mut seen_one_to_one = false;
    let mut seen_wide_table = false;
    let mut seen_noise_null = false;
    let mut seen_aux_timestamp = false;

    let prior = WorldPrior::default();
    for seed in 0..12_u64 {
        let options = GenerateOptions {
            prior: Some(prior.clone()),
            start: start(),
            days: 45.0,
            ..GenerateOptions::default()
        };
        let result = generate(seed, &options).unwrap();
        let spec_tables = result.config["spec"]["tables"].as_array().unwrap();
        let mut seen_ids: Vec<BTreeSet<i64>> = vec![BTreeSet::new(); result.schema.tables.len()];
        let mut one_to_one_used: HashMap<(usize, usize), HashMap<i64, i64>> = HashMap::new();

        for (t_idx, (t_spec, schema_tbl)) in spec_tables.iter().zip(&result.schema.tables).enumerate() {
            let role = t_spec["role"].as_str().unwrap();
            seen_roles.insert(role.to_owned());
            let expected_dn = matches!(role, "lookup" | "entity");
            assert_eq!(
                t_spec["has_display_name"].as_bool(),
                Some(expected_dn),
                "unexpected has_display_name for role {role}"
            );
            assert_eq!(
                schema_tbl.index("display_name").is_ok(),
                expected_dn,
                "schema display_name column mismatch for role {role}"
            );
            if schema_tbl.columns.len() >= 15 {
                seen_wide_table = true;
            }
            if role == Role::Staging.as_str() {
                assert!(schema_tbl.foreign_keys.is_empty(), "staging table should have no FKs");
            }
            if role == Role::Bridge.as_str() {
                assert!(schema_tbl.foreign_keys.len() >= 2, "bridge table should have >=2 FKs");
            }
            let mut parent_counts: HashMap<&str, usize> = HashMap::new();
            for fk in &schema_tbl.foreign_keys {
                *parent_counts.entry(fk.references.as_str()).or_default() += 1;
            }
            if parent_counts.values().any(|&c| c >= 2) {
                seen_parallel_fk = true;
            }
            for (link_idx, link) in t_spec["links"].as_array().unwrap().iter().enumerate() {
                if link["cardinality"].as_str() == Some("one_to_one") {
                    seen_one_to_one = true;
                    one_to_one_used.insert((t_idx, link_idx), HashMap::new());
                }
            }
        }

        for e in &result.events {
            let schema_tbl = &result.schema.tables[e.table];
            let t_spec = &spec_tables[e.table];
            let role = t_spec["role"].as_str().unwrap();
            if e.op == Op::Insert {
                if role == Role::Lookup.as_str() {
                    assert_eq!(e.occurred_at, start(), "lookup tables are static after bootstrap");
                }
                for (link_idx, link) in t_spec["links"].as_array().unwrap().iter().enumerate() {
                    let col_name = link["column"].as_str().unwrap();
                    let col = schema_tbl.index(col_name).unwrap();
                    let parent_idx = result.schema.table_index(link["parent"].as_str().unwrap()).unwrap();
                    let is_self = link["self_ref"].as_bool().unwrap_or(false);
                    match e.row[col] {
                        Value::Null => {
                            assert!(
                                schema_tbl.columns[col].nullable,
                                "unexpected NULL in non-nullable FK {}.{}",
                                schema_tbl.name, col_name
                            );
                            seen_nullable_fk_null = true;
                        }
                        Value::Int(pid) => {
                            assert!(
                                seen_ids[parent_idx].contains(&pid),
                                "dangling FK {}.{} = {pid}",
                                schema_tbl.name,
                                col_name
                            );
                            if is_self {
                                assert!(pid < e.row_id, "self-FK must reference an earlier row");
                                seen_self_fk_nonnull = true;
                            }
                            if let Some(used) = one_to_one_used.get_mut(&(e.table, link_idx)) {
                                let child_key = schema_tbl
                                    .index(ENTITY_KEY_COL)
                                    .ok()
                                    .and_then(|c| e.row[c].as_i64())
                                    .unwrap_or(e.row_id);
                                if let Some(&prev_child) = used.get(&pid) {
                                    assert_eq!(
                                        prev_child, child_key,
                                        "1:1 FK {}.{} reused parent {pid} across distinct entities ({prev_child} vs {child_key})",
                                        schema_tbl.name, col_name
                                    );
                                } else {
                                    used.insert(pid, child_key);
                                }
                            }
                        }
                        _ => panic!("unexpected FK value type"),
                    }
                }
                seen_ids[e.table].insert(e.row_id);

                let created_at = e.row[schema_tbl.time_index().unwrap()].as_ts().unwrap();
                for nc in t_spec["noise_columns"].as_array().unwrap() {
                    let col_name = nc["name"].as_str().unwrap();
                    let col = schema_tbl.index(col_name).unwrap();
                    if e.row[col] == Value::Null {
                        assert!(schema_tbl.columns[col].nullable);
                        seen_noise_null = true;
                    } else if schema_tbl.columns[col].dtype == ColumnType::Timestamp {
                        let ts = e.row[col].as_ts().unwrap();
                        assert!(ts <= created_at, "auxiliary timestamp should not exceed created_at");
                        seen_aux_timestamp = true;
                    }
                }
            } else if role == Role::EventStream.as_str() || role == Role::Snapshot.as_str() {
                panic!("{role} tables must be append-only, got {:?}", e.op);
            }
        }
    }

    for role in Role::ALL {
        assert!(seen_roles.contains(role.as_str()), "role {} never generated", role.as_str());
    }
    assert!(seen_nullable_fk_null, "expected at least one NULL value in a nullable FK");
    assert!(seen_parallel_fk, "expected at least one parallel FK pair");
    assert!(seen_self_fk_nonnull, "expected at least one non-null self-referential FK");
    assert!(seen_one_to_one, "expected at least one 1:1 FK ({:?})", LinkCardinality::OneToOne);
    assert!(seen_wide_table, "expected at least one realistic wide table (>=15 columns)");
    assert!(seen_noise_null, "expected at least one NULL value in a noise column");
    assert!(seen_aux_timestamp, "expected at least one auxiliary timestamp noise column");
}

#[test]
fn scd_type1_and_type2_dimensions_maintain_validity_and_version_invariants() {
    let prior = WorldPrior::default();
    let mut seen_scd1_update = false;
    let mut seen_scd2_multi_version = false;

    for seed in 1..=10 {
        let options = GenerateOptions {
            prior: Some(prior.clone()),
            start: start(),
            days: 180.0,
            ..GenerateOptions::default()
        };
        let result = generate(seed, &options).unwrap();
        let spec_tables = result.config["spec"]["tables"].as_array().unwrap();

        for probe_day in [60.0, 120.0, 180.0] {
            let as_of = start().plus_days(probe_day);
            let snap = replay(&result.events, &result.schema, as_of);

            for (t_idx, (t_spec, schema_tbl)) in spec_tables.iter().zip(&result.schema.tables).enumerate() {
                match t_spec["scd_type"].as_str().unwrap() {
                    "type1" => {
                        let created_idx = schema_tbl.time_index().unwrap();
                        let updated_idx = schema_tbl.index(UPDATED_AT_COL).unwrap();
                        for row in &snap[t_idx] {
                            let c = row[created_idx].as_ts().unwrap();
                            let u = row[updated_idx].as_ts().unwrap();
                            assert!(u >= c, "SCD-1 updated_at {u} < created_at {c}");
                            if u > c {
                                seen_scd1_update = true;
                            }
                        }
                    }
                    "type2" => {
                        let key_idx = schema_tbl.index(ENTITY_KEY_COL).unwrap();
                        let vf_idx = schema_tbl.index(VALID_FROM_COL).unwrap();
                        let vt_idx = schema_tbl.index(VALID_TO_COL).unwrap();
                        let cur_idx = schema_tbl.index(IS_CURRENT_COL).unwrap();
                        let dn_idx = schema_tbl.index("display_name").unwrap();

                        let mut by_key: HashMap<i64, Vec<&Vec<Value>>> = HashMap::new();
                        for row in &snap[t_idx] {
                            let key = row[key_idx].as_i64().unwrap();
                            by_key.entry(key).or_default().push(row);
                        }
                        for (key, mut versions) in by_key {
                            versions.sort_by_key(|r| r[vf_idx].as_ts().unwrap());
                            let n_cur = versions.iter().filter(|r| r[cur_idx] == Value::Bool(true)).count();
                            assert_eq!(
                                n_cur, 1,
                                "entity_key {key} in {} has {n_cur} current rows",
                                schema_tbl.name
                            );

                            let first_dn = &versions[0][dn_idx];
                            for (i, ver) in versions.iter().enumerate() {
                                assert_eq!(
                                    &ver[dn_idx], first_dn,
                                    "display_name drifted across SCD-2 versions"
                                );
                                let is_last = i + 1 == versions.len();
                                assert_eq!(ver[cur_idx], Value::Bool(is_last));
                                if is_last {
                                    assert_eq!(ver[vt_idx], Value::Null);
                                } else {
                                    let vt = ver[vt_idx].as_ts().unwrap();
                                    let next_vf = versions[i + 1][vf_idx].as_ts().unwrap();
                                    assert_eq!(
                                        vt, next_vf,
                                        "SCD-2 validity gap/overlap for entity_key {key}"
                                    );
                                }
                            }
                            if versions.len() > 1 {
                                seen_scd2_multi_version = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    assert!(seen_scd1_update, "expected at least one SCD-1 updated_at > created_at");
    assert!(seen_scd2_multi_version, "expected at least one SCD-2 entity with multiple versions");
}
