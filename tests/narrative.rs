//! Integration tests for narrative mode: hand-crafted multi-act arcs and cached LLM planner.

mod common;

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value as Json, json};
use simhouse::causal::readout::FeatureKind;
use simhouse::causal::scm::SELF;
use simhouse::generate::{GenerateOptions, generate};
use simhouse::naming::{ChatModel, NameMode, Namer, NamingOutcome};
use simhouse::narrative::{
    BeatKind, Envelope, IngestOp, Intervention, JoinOp, LifecycleOp, LlmNarrativePlanner, NarrativeArc,
    NarrativeBeat, NarrativeMode, NarrativeTimeline, Selector, WarehouseOp, WorldOp,
};
use simhouse::rng::{Rng, Stream};
use simhouse::sim::simulate_random_with_timeline;
use simhouse::store::event::Op;
use simhouse::store::snapshot::replay;
use simhouse::warehouse::prior::WorldPrior;
use simhouse::warehouse::{FAILURE, RandomWorldSpec, Role, sample_random_spec};

fn calibrated_spec(seed: u64, prior: &WorldPrior) -> RandomWorldSpec {
    let mut s_rng = Rng::new(seed, Stream::Structure);
    let mut p_rng = Rng::new(seed, Stream::Params);
    let mut c_rng = Rng::new(seed, Stream::Calibration);
    sample_random_spec(&mut s_rng, &mut p_rng, prior, Some(6))
        .expect("sample spec")
        .calibrate(&mut c_rng, prior.calibration_samples)
        .expect("calibrate spec")
}

fn check_two_clock_invariants(result: &simhouse::store::result::SimulationResult) {
    let mut last_recorded: HashMap<(usize, i64), _> = HashMap::new();
    let mut prev_occurred = result.start;
    for ev in &result.events {
        assert!(ev.occurred_at >= prev_occurred, "events must be in non-decreasing occurred_at order");
        prev_occurred = ev.occurred_at;
        assert!(
            ev.recorded_at >= ev.occurred_at,
            "recorded_at {} < occurred_at {}",
            ev.recorded_at,
            ev.occurred_at
        );
        if let Some(prev) = last_recorded.insert((ev.table, ev.row_id), ev.recorded_at) {
            assert!(
                ev.recorded_at >= prev,
                "per-row recorded_at regressed on table={} row={}",
                ev.table,
                ev.row_id
            );
        }
    }
    // Replay at several probe points must never expose rows recorded in the future.
    let total_days = result.end.days_since(result.start);
    for frac in [0.1, 0.35, 0.65, 0.9, 1.0] {
        let probe = result.start.plus_days(total_days * frac);
        let snap = replay(&result.events, &result.schema, probe);
        assert_eq!(snap.len(), result.schema.tables.len());
    }
}

#[test]
fn fraud_ring_three_act_arc_causes_detectable_distribution_shift() {
    let prior = WorldPrior::default();
    let (seed, spec) = (0..50_u64)
        .map(|s| (s, calibrated_spec(s, &prior)))
        .find(|(_, sp)| {
            sp.tables.iter().any(|t| {
                t.role == Role::Activity
                    && t.has_status
                    && !t.links.is_empty()
                    && sp.table(&t.links[0].parent).is_ok_and(|p| p.role == Role::Entity && p.has_status)
            })
        })
        .expect("seed with activity table linked to entity with status");
    let act_idx = spec
        .tables
        .iter()
        .position(|t| {
            t.role == Role::Activity
                && t.has_status
                && !t.links.is_empty()
                && spec.table(&t.links[0].parent).is_ok_and(|p| p.role == Role::Entity && p.has_status)
        })
        .expect("activity table with status");
    let act = &spec.tables[act_idx];
    let ent_name = act.links[0].parent.clone();
    let ent_idx = spec.table_index(&ent_name).expect("parent table");
    let restate_col = act
        .features
        .iter()
        .find(|f| matches!(f.kind, FeatureKind::Amount | FeatureKind::Numeric))
        .map(|f| f.name.clone());

    let mut burst_offsets = BTreeMap::new();
    if let Some(ref c) = restate_col {
        burst_offsets.insert(c.clone(), 1.8);
    }

    let mut act3_ivs = vec![Intervention::World(WorldOp::ShiftNode {
        table: act.name.clone(),
        node: FAILURE.to_owned(),
        selector: Selector::Global,
        delta_z: 1.8,
        envelope: Envelope::Step,
    })];
    if let Some(ref c) = restate_col {
        act3_ivs.push(Intervention::World(WorldOp::ShiftEdge {
            table: act.name.clone(),
            target_node: FAILURE.to_owned(),
            source_scope: SELF.to_owned(),
            source_node: c.clone(),
            selector: Selector::Global,
            delta_weight: 1.5,
            envelope: Envelope::Step,
        }));
    }

    let timeline = NarrativeTimeline {
        arcs: vec![NarrativeArc {
            id: "arc_fraud".to_owned(),
            title: "Fraud ring discovered".to_owned(),
            theme: "fraud_ring".to_owned(),
            summary: "Coordinated ring infiltrates, gets banned with chargebacks, and tightens rules."
                .to_owned(),
        }],
        beats: vec![
            NarrativeBeat {
                id: "fraud_act1".to_owned(),
                arc_id: "arc_fraud".to_owned(),
                day: 50.0,
                title: "Fraud ring infiltrates".to_owned(),
                description: "10 colluding entities spawn and burst activity.".to_owned(),
                kind: BeatKind::Foreshadowing,
                interventions: vec![
                    Intervention::World(WorldOp::SpawnCohort {
                        cohort_id: "fraud_ring".to_owned(),
                        table: ent_name.clone(),
                        count: 10,
                        pin_block: Some((0, 0)),
                        node_offsets: BTreeMap::new(),
                        category_overrides: BTreeMap::new(),
                        spread_days: 2.0,
                    }),
                    Intervention::World(WorldOp::CohortActivity {
                        table: act.name.clone(),
                        source_cohort: "fraud_ring".to_owned(),
                        target_cohort: None,
                        extra_rows_per_day: 6.0,
                        duration_days: 20.0,
                        node_offsets: burst_offsets,
                    }),
                ],
            },
            NarrativeBeat {
                id: "fraud_act2".to_owned(),
                arc_id: "arc_fraud".to_owned(),
                day: 75.0,
                title: "Fraud ring banned & charged back".to_owned(),
                description: "All ring entities suspended and recent orders corrected.".to_owned(),
                kind: BeatKind::Crisis,
                interventions: vec![
                    Intervention::World(WorldOp::MassLifecycle {
                        table: ent_name.clone(),
                        selector: Selector::Cohort { cohort_id: "fraud_ring".to_owned() },
                        action: LifecycleOp::Deactivate,
                        fraction: 1.0,
                    }),
                    Intervention::World(WorldOp::MassLifecycle {
                        table: act.name.clone(),
                        selector: Selector::Cohort { cohort_id: "fraud_ring".to_owned() },
                        action: LifecycleOp::RestateRecent {
                            lookback_days: 30.0,
                            column: restate_col.clone(),
                            factor: Some(0.05),
                            new_status: Some("failed".to_owned()),
                            spread_days: 2.0,
                        },
                        fraction: 1.0,
                    }),
                ],
            },
            NarrativeBeat {
                id: "fraud_act3".to_owned(),
                arc_id: "arc_fraud".to_owned(),
                day: 80.0,
                title: "Permanent fraud controls tightened".to_owned(),
                description: "Global failure sensitivity jumps after the incident.".to_owned(),
                kind: BeatKind::Aftermath,
                interventions: act3_ivs,
            },
        ],
    };

    let result = simulate_random_with_timeline(
        spec.clone(),
        seed,
        common::start(),
        common::day(200.0),
        &timeline,
        None,
    )
    .expect("simulate with timeline");
    check_two_clock_invariants(&result);

    // 1. Private narrative latent tables recorded all 3 beats and 10 cohort members.
    let beats_latent = result.latents.0.get("_narrative_beats").expect("_narrative_beats latent");
    assert_eq!(beats_latent.rows.len(), 3);
    let cohorts_latent = result.latents.0.get("_narrative_cohorts").expect("_narrative_cohorts latent");
    assert_eq!(cohorts_latent.rows.len(), 10);

    // 2. Act 2 deactivated the spawned cohort members around day 75.
    let ent_status_col = result.schema.tables[ent_idx].index("status").expect("entity status");
    let cohort_row_ids: Vec<i64> = cohorts_latent.rows.iter().filter_map(|r| r[2].as_i64()).collect();
    let snap_after_ban = common::rows_by_key(&result.events, &result.schema, ent_idx, common::day(76.0));
    let banned = cohort_row_ids
        .iter()
        .filter(|id| snap_after_ban.get(id).and_then(|r| r[ent_status_col].as_str()) == Some("inactive"))
        .count();
    assert_eq!(banned, 10, "every fraud ring entity should be deactivated on crackdown");

    // 3. Act 3 caused a large, unmistakable post-day-80 failure rate shift vs pre-day-50 baseline.
    let act_status_col = result.schema.tables[act_idx].index("status").expect("activity status");
    let act_time_col = result.schema.tables[act_idx].time_index().expect("activity time");
    let final_rows = common::rows_by_key(&result.events, &result.schema, act_idx, common::far_future());
    let (mut pre_fail, mut pre_tot, mut post_fail, mut post_tot) = (0usize, 0usize, 0usize, 0usize);
    for row in final_rows.values() {
        let Some(created) = row[act_time_col].as_ts() else { continue };
        let Some(st) = row[act_status_col].as_str() else { continue };
        if st != "done" && st != "failed" {
            continue;
        }
        let d = created.days_since(common::start());
        if d < 45.0 {
            pre_tot += 1;
            if st == "failed" {
                pre_fail += 1;
            }
        } else if d > 90.0 {
            post_tot += 1;
            if st == "failed" {
                post_fail += 1;
            }
        }
    }
    let pre_rate = pre_fail as f64 / pre_tot.max(1) as f64;
    let post_rate = post_fail as f64 / post_tot.max(1) as f64;
    assert!(
        post_rate > pre_rate + 0.25,
        "expected large failure-rate shift after Act 3 (pre={pre_rate:.3} over {pre_tot}, post={post_rate:.3} over {post_tot})"
    );
}

#[test]
fn plumbing_incident_delays_recording_and_preserves_snapshot_invariants() {
    let prior = WorldPrior::default();
    let spec = calibrated_spec(11, &prior);
    let act_idx = spec
        .tables
        .iter()
        .position(|t| t.role == Role::Activity && t.rows_per_day > 0.0)
        .expect("activity table");
    let act = &spec.tables[act_idx];

    let timeline = NarrativeTimeline {
        arcs: vec![],
        beats: vec![NarrativeBeat {
            id: "etl_outage".to_owned(),
            arc_id: "arc_ops".to_owned(),
            day: 50.0,
            title: "ETL collector outage".to_owned(),
            description: "Recording lag spikes by ~7 days for 15 days.".to_owned(),
            kind: BeatKind::Incident,
            interventions: vec![Intervention::Warehouse(WarehouseOp::IngestIncident {
                table: act.name.clone(),
                duration_days: Some(15.0),
                op: IngestOp::ExtraLag { mean_days: 7.0 },
            })],
        }],
    };

    let result =
        simulate_random_with_timeline(spec, 11, common::start(), common::day(120.0), &timeline, None)
            .expect("simulate");
    check_two_clock_invariants(&result);

    let (mut in_lag, mut in_n, mut out_lag, mut out_n) = (0.0, 0usize, 0.0, 0usize);
    for ev in &result.events {
        if ev.table != act_idx || ev.op != Op::Insert {
            continue;
        }
        let d = ev.occurred_at.days_since(common::start());
        let lag = ev.recorded_at.days_since(ev.occurred_at);
        if (50.0..=65.0).contains(&d) {
            in_lag += lag;
            in_n += 1;
        } else if d < 45.0 || d > 70.0 {
            out_lag += lag;
            out_n += 1;
        }
    }
    let mean_in = in_lag / in_n.max(1) as f64;
    let mean_out = out_lag / out_n.max(1) as f64;
    assert!(
        mean_in > mean_out + 2.5,
        "expected recording lag spike during incident (in={mean_in:.2}d over {in_n}, out={mean_out:.2}d over {out_n})"
    );
}

#[test]
fn scale_rate_window_multiplies_arrivals_and_reverts() {
    let prior = WorldPrior::default();
    let spec = calibrated_spec(13, &prior);
    let act_idx = spec
        .tables
        .iter()
        .position(|t| t.role == Role::Activity && t.rows_per_day > 0.0)
        .expect("activity table");
    let act_name = spec.tables[act_idx].name.clone();

    let timeline = NarrativeTimeline {
        arcs: vec![],
        beats: vec![NarrativeBeat {
            id: "promo_surge".to_owned(),
            arc_id: "arc_promo".to_owned(),
            day: 60.0,
            title: "Holiday promo surge".to_owned(),
            description: "4x arrival rate for 30 days.".to_owned(),
            kind: BeatKind::Intervention,
            interventions: vec![Intervention::World(WorldOp::ScaleRate {
                table: act_name,
                multiplier: 4.0,
                envelope: Envelope::Window { duration_days: 30.0 },
            })],
        }],
    };

    let base_res = simulate_random_with_timeline(
        spec.clone(),
        13,
        common::start(),
        common::day(150.0),
        &NarrativeTimeline::default(),
        None,
    )
    .expect("base");
    let surge_res =
        simulate_random_with_timeline(spec, 13, common::start(), common::day(150.0), &timeline, None)
            .expect("surge");

    let count_window = |res: &simhouse::store::result::SimulationResult, lo: f64, hi: f64| -> usize {
        res.events
            .iter()
            .filter(|e| {
                e.table == act_idx
                    && e.op == Op::Insert
                    && (lo..hi).contains(&e.occurred_at.days_since(common::start()))
            })
            .count()
    };

    let base_in = count_window(&base_res, 60.0, 90.0);
    let surge_in = count_window(&surge_res, 60.0, 90.0);
    assert!(
        surge_in as f64 > base_in as f64 * 2.2,
        "expected surge window to strongly elevate arrivals (surge={surge_in}, base={base_in})"
    );
}

/// Mock chat model that returns canned replies in sequence and records prompts received.
struct ScriptedChat {
    replies: Vec<Json>,
    calls: AtomicUsize,
    prompts: Mutex<Vec<String>>,
}

impl ScriptedChat {
    fn new(replies: Vec<Json>) -> Self {
        ScriptedChat { replies, calls: AtomicUsize::new(0), prompts: Mutex::new(Vec::new()) }
    }
}

impl ChatModel for ScriptedChat {
    fn identity(&self) -> String {
        "mock|scripted".to_owned()
    }

    fn complete_json(&self, _system: &str, user: &str) -> simhouse::Result<Json> {
        self.prompts.lock().expect("lock").push(user.to_owned());
        let idx = self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(self.replies[idx.min(self.replies.len() - 1)].clone())
    }
}

/// Minimal deterministic namer that renames tables (`entity_1` -> `dim_customers`, etc.) without HTTP.
struct StubNamer;

impl Namer for StubNamer {
    fn name(&self, spec: &RandomWorldSpec, hint: &str) -> simhouse::Result<NamingOutcome> {
        use simhouse::naming::{ColumnNaming, Consistency, Naming, TableNaming};
        let mut tables = BTreeMap::new();
        for (i, t) in spec.tables.iter().enumerate() {
            let mut cols = BTreeMap::new();
            for (j, f) in t.features.iter().enumerate() {
                cols.insert(
                    f.name.clone(),
                    ColumnNaming {
                        name: format!("feat_{i}_{j}"),
                        description: "d".to_owned(),
                        range: None,
                        labels: Vec::new(),
                        true_rate: None,
                        generator: None,
                    },
                );
            }
            if t.has_level() {
                cols.insert(
                    "level".to_owned(),
                    ColumnNaming {
                        name: format!("price_{i}"),
                        description: "d".to_owned(),
                        range: None,
                        labels: Vec::new(),
                        true_rate: None,
                        generator: None,
                    },
                );
            }
            let mut noise_columns = BTreeMap::new();
            for (k, nc) in t.noise_columns.iter().enumerate() {
                noise_columns.insert(
                    nc.name.clone(),
                    ColumnNaming {
                        name: format!("noise_{i}_{k}"),
                        description: "d".to_owned(),
                        range: None,
                        labels: Vec::new(),
                        true_rate: None,
                        generator: None,
                    },
                );
            }
            let display_name = t.has_display_name.then(|| ColumnNaming {
                name: format!("label_{i}"),
                description: "d".to_owned(),
                range: None,
                labels: Vec::new(),
                true_rate: None,
                generator: None,
            });
            tables.insert(
                t.name.clone(),
                TableNaming {
                    name: format!("tbl_{}_{i}", t.role.as_str()),
                    description: "d".to_owned(),
                    columns: cols,
                    display_name,
                    lookup_roster: Vec::new(),
                    noise_columns,
                    fk_columns: BTreeMap::new(),
                    status_labels: Vec::new(),
                    hidden_factors: BTreeMap::new(),
                },
            );
        }
        Ok(NamingOutcome {
            naming: Naming { domain: "stub_retail".to_owned(), description: "stub".to_owned(), tables },
            consistency: Consistency { n_pairs: 0, answered: 0, correct: 0, disagreements: Vec::new() },
            model: "stub".to_owned(),
            hint: hint.to_owned(),
            attempts: 1,
        })
    }
}

#[test]
fn llm_planned_narrative_compiles_public_names_retries_caches_and_shares_events_across_renderings() {
    let prior = WorldPrior::default();
    let mut s_rng = Rng::new(5, Stream::Structure);
    let mut p_rng = Rng::new(5, Stream::Params);
    let mut c_rng = Rng::new(5, Stream::Calibration);
    let spec =
        simhouse::warehouse::sample_random_spec_with_evolution(&mut s_rng, &mut p_rng, &prior, Some(6), true)
            .expect("sample evolution spec")
            .calibrate(&mut c_rng, prior.calibration_samples)
            .expect("calibrate spec");
    assert_eq!(spec.tables.len(), 6);
    let stub = StubNamer;
    let naming_outcome = stub.name(&spec, "online retail").expect("stub naming");
    let pub_names = simhouse::naming::named_map(&spec, &naming_outcome.naming).expect("named map");

    // Identify the reserved evolution candidate and a non-candidate rate table.
    let evo_tbl = spec
        .tables
        .iter()
        .find(|t| t.evolution_hint.is_some())
        .expect("expected at least 1 evolution candidate in 6-table planned world");
    let evo_pub = pub_names.tables[&evo_tbl.name].clone();
    let evo_iv = match evo_tbl.evolution_hint.as_ref().expect("hint") {
        simhouse::warehouse::TableEvolutionHint::LaunchCandidate => {
            json!({"type": "launch_table", "table": evo_pub, "seed_rows": 3})
        }
        simhouse::warehouse::TableEvolutionHint::SuccessorOf { replaces } => {
            let from_pub = pub_names.tables[replaces].clone();
            json!({
                "type": "migrate_table",
                "from_table": from_pub,
                "to_table": evo_pub,
                "overlap_days": 15.0,
                "drop_old": true,
                "drop_after_days": 10.0,
                "seed_rows": 3,
            })
        }
    };

    let rate_tbl = spec
        .tables
        .iter()
        .find(|t| t.evolution_hint.is_none() && t.rows_per_day > 0.0)
        .expect("day-0 arrival table");
    let rate_pub = pub_names.tables[&rate_tbl.name].clone();

    // Reply 0: valid intervention, but omits the required schema-evolution candidate -> must trigger retry!
    let missing_evo_reply = json!({
        "arcs": [{"id": "a1", "title": "Surge", "theme": "policy_shift", "summary": "Demand spike."}],
        "beats": [{
            "id": "b1",
            "arc_id": "a1",
            "day": 40.0,
            "title": "Missing evolution op",
            "description": "Should fail candidate coverage validation",
            "kind": "crisis",
            "interventions": [{"type": "scale_rate", "table": rate_pub, "multiplier": 2.0}]
        }]
    });
    // Reply 1: valid public-named narrative covering both demand shift and schema evolution.
    let good_reply = json!({
        "arcs": [{"id": "a1", "title": "Modernization & surge", "theme": "schema_evolution", "summary": "Demand spike + v2 table rollout."}],
        "beats": [{
            "id": "b1",
            "arc_id": "a1",
            "day": 45.0,
            "title": "Volume surge and schema cutover",
            "description": "Traffic jumps 2x and new table launches.",
            "kind": "intervention",
            "interventions": [
                {"type": "scale_rate", "table": rate_pub, "multiplier": 2.0, "envelope": {"type": "window", "duration_days": 20.0}},
                evo_iv,
            ]
        }]
    });

    let cache_dir = std::env::temp_dir().join("simhouse-narrative-test-cache-planned");
    let _ = std::fs::remove_dir_all(&cache_dir);
    let planner = LlmNarrativePlanner::new(
        ScriptedChat::new(vec![missing_evo_reply, good_reply]),
        Some(cache_dir.clone()),
    );

    let run = |mode: NameMode| {
        generate(
            5,
            &GenerateOptions {
                n_tables: Some(6),
                prior: Some(prior.clone()),
                namer: Some(&stub),
                names: mode,
                narrative_mode: NarrativeMode::Planned,
                narrative_planner: Some(&planner),
                start: common::start(),
                days: 120.0,
                ..GenerateOptions::default()
            },
        )
        .expect("generate planned")
    };

    let named = run(NameMode::Named);
    assert_eq!(planner.chat.calls.load(Ordering::SeqCst), 2, "expected 1 retry after missing evolution op");
    assert_eq!(named.config["narrative"]["attempts"], 2);
    assert_eq!(named.config["narrative"]["stats"]["beats_fired"], 1);
    assert_eq!(named.config["narrative"]["stats"]["tables_launched"], 1);

    // A Neutral rendering must hit the disk cache (still 2 total LLM calls) and execute identical
    // underlying events and table lifecycle timestamps.
    let neutral = run(NameMode::Neutral);
    assert_eq!(planner.chat.calls.load(Ordering::SeqCst), 2, "cache must answer repeat calls");
    assert_eq!(named.events.len(), neutral.events.len());
    for (a, b) in named.events.iter().zip(&neutral.events) {
        assert_eq!(
            (a.event_id, a.occurred_at, a.recorded_at, a.op, a.table, a.row_id),
            (b.event_id, b.occurred_at, b.recorded_at, b.op, b.table, b.row_id)
        );
    }
    for (a, b) in named.schema.tables.iter().zip(&neutral.schema.tables) {
        assert_eq!(
            (a.created_at, a.deprecated_at, a.dropped_at),
            (b.created_at, b.deprecated_at, b.dropped_at)
        );
    }
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn named_narrative_renders_public_cohorts_restate_and_parent_category_selectors() {
    let prior = WorldPrior::default();
    let stub = StubNamer;
    let (seed, spec, pub_names, ent_spec, ent_cat_pub, act_pub, act_num_pub) = (1u64..40)
        .find_map(|s| {
            let spec = calibrated_spec(s, &prior);
            let naming_outcome = stub.name(&spec, "online retail").ok()?;
            let pub_names = simhouse::naming::named_map(&spec, &naming_outcome.naming).ok()?;
            for ent in spec.tables.iter().filter(|t| t.role == Role::Entity) {
                let Some(ent_cat) =
                    ent.features.iter().find(|f| f.kind == simhouse::causal::readout::FeatureKind::Category)
                else {
                    continue;
                };
                for act in spec
                    .tables
                    .iter()
                    .filter(|t| t.role == Role::Activity && t.links.iter().any(|l| l.parent == ent.name))
                {
                    let num_col = act
                        .features
                        .iter()
                        .find(|f| {
                            matches!(
                                f.kind,
                                simhouse::causal::readout::FeatureKind::Numeric
                                    | simhouse::causal::readout::FeatureKind::Amount
                            )
                        })
                        .map(|f| f.name.as_str());
                    if let Some(num_int) = num_col {
                        let ent_cat_pub = pub_names.columns[&ent.name][&ent_cat.name].clone();
                        let act_pub = pub_names.tables[&act.name].clone();
                        let act_num_pub = pub_names.columns[&act.name][num_int].clone();
                        return Some((
                            s,
                            spec.clone(),
                            pub_names,
                            ent.clone(),
                            ent_cat_pub,
                            act_pub,
                            act_num_pub,
                        ));
                    }
                }
            }
            None
        })
        .expect("found seed with entity category + linked activity numeric column");
    let _ = spec;
    let ent_pub = pub_names.tables[&ent_spec.name].clone();

    let custom_tl = NarrativeTimeline {
        arcs: vec![NarrativeArc {
            id: "a1".to_owned(),
            title: "Public name test".to_owned(),
            theme: "test".to_owned(),
            summary: "Verifies public names in manifest and _narrative_cohorts.".to_owned(),
        }],
        beats: vec![
            NarrativeBeat {
                id: "b1".to_owned(),
                arc_id: "a1".to_owned(),
                day: 20.0,
                title: "Spawn cohort".to_owned(),
                description: "Spawn 4 entities".to_owned(),
                kind: BeatKind::Foreshadowing,
                interventions: vec![Intervention::World(WorldOp::SpawnCohort {
                    cohort_id: "ring_pub".to_owned(),
                    table: ent_pub.clone(),
                    count: 4,
                    pin_block: None,
                    node_offsets: BTreeMap::new(),
                    category_overrides: BTreeMap::new(),
                    spread_days: 2.0,
                })],
            },
            NarrativeBeat {
                id: "b2".to_owned(),
                arc_id: "a1".to_owned(),
                day: 45.0,
                title: "Parent category shift and restate".to_owned(),
                description: "Targets parent category and restates activity column".to_owned(),
                kind: BeatKind::Crisis,
                interventions: vec![
                    Intervention::World(WorldOp::ShiftNode {
                        table: act_pub.clone(),
                        node: act_num_pub.clone(),
                        selector: Selector::Category { column: ent_cat_pub.clone(), label: "A".to_owned() },
                        delta_z: 1.0,
                        envelope: Envelope::Step,
                    }),
                    Intervention::World(WorldOp::MassLifecycle {
                        table: act_pub.clone(),
                        selector: Selector::Global,
                        action: LifecycleOp::RestateRecent {
                            lookback_days: 15.0,
                            column: Some(act_num_pub.clone()),
                            factor: Some(0.5),
                            new_status: None,
                            spread_days: 2.0,
                        },
                        fraction: 1.0,
                    }),
                ],
            },
        ],
    };

    let result = generate(
        seed,
        &GenerateOptions {
            n_tables: Some(6),
            prior: Some(prior),
            namer: Some(&stub),
            names: NameMode::Named,
            narrative_timeline: Some(custom_tl),
            start: common::start(),
            days: 90.0,
            ..GenerateOptions::default()
        },
    )
    .expect("generate with public custom timeline");

    // 1. _narrative_cohorts latent must record the public table name, not internal `entity_1`.
    let cohorts = result.latents.0.get("_narrative_cohorts").expect("_narrative_cohorts latent");
    let tbl_col = cohorts.index("table").expect("table column");
    assert!(!cohorts.rows.is_empty());
    for row in &cohorts.rows {
        assert_eq!(row[tbl_col].as_str(), Some(ent_pub.as_str()));
    }

    // 2. Rendered narrative beats in manifest must expose public names for parent category selectors
    //    and RestateRecent columns.
    let b2_ivs = result.config["narrative"]["beats"][1]["interventions"].as_array().expect("b2 ivs");
    assert_eq!(b2_ivs[0]["selector"]["column"], ent_cat_pub);
    assert_eq!(b2_ivs[1]["action"]["column"], act_num_pub);
}

#[test]
fn launch_and_deprecate_table_enforce_leak_free_snapshots_and_event_bounds() {
    let prior = WorldPrior::default();
    let mut s_rng = Rng::new(77, Stream::Structure);
    let mut p_rng = Rng::new(77, Stream::Params);
    let mut c_rng = Rng::new(77, Stream::Calibration);
    let spec = sample_random_spec(&mut s_rng, &mut p_rng, &prior, Some(8))
        .expect("sample spec")
        .calibrate(&mut c_rng, prior.calibration_samples)
        .expect("calibrate spec");
    // Pick two distinct leaf tables (no other table has an FK referencing them) with arrivals.
    let referenced: std::collections::HashSet<&str> =
        spec.tables.iter().flat_map(|t| t.links.iter().map(|l| l.parent.as_str())).collect();
    let leaves: Vec<usize> = spec
        .tables
        .iter()
        .enumerate()
        .filter(|(_, t)| !referenced.contains(t.name.as_str()) && t.rows_per_day > 0.0)
        .map(|(i, _)| i)
        .collect();
    assert!(leaves.len() >= 2, "expected at least 2 active leaf tables in 8-table spec");
    let launch_idx = leaves[0];
    let deprecate_idx = leaves[1];
    let launch_name = spec.tables[launch_idx].name.clone();
    let deprecate_name = spec.tables[deprecate_idx].name.clone();

    let timeline = NarrativeTimeline {
        arcs: vec![NarrativeArc {
            id: "arc_schema".to_owned(),
            title: "Platform Evolution".to_owned(),
            theme: "schema_evolution".to_owned(),
            summary: "Retire legacy stream and launch new product table".to_owned(),
        }],
        beats: vec![
            NarrativeBeat {
                id: "b_deprecate".to_owned(),
                arc_id: "arc_schema".to_owned(),
                day: 40.0,
                title: "Deprecate legacy table".to_owned(),
                description: "Freeze at day 40 and drop 25 days later".to_owned(),
                kind: BeatKind::Intervention,
                interventions: vec![Intervention::Warehouse(WarehouseOp::DeprecateTable {
                    table: deprecate_name.clone(),
                    drop: true,
                    drop_after_days: Some(25.0),
                })],
            },
            NarrativeBeat {
                id: "b_launch".to_owned(),
                arc_id: "arc_schema".to_owned(),
                day: 50.0,
                title: "Launch new table".to_owned(),
                description: "Introduce dormant table with 4 seed rows".to_owned(),
                kind: BeatKind::Intervention,
                interventions: vec![Intervention::Warehouse(WarehouseOp::LaunchTable {
                    table: launch_name.clone(),
                    seed_rows: Some(4),
                })],
            },
        ],
    };

    let res = simulate_random_with_timeline(spec, 77, common::start(), common::day(120.0), &timeline, None)
        .expect("simulate schema evolution");

    // 1. Event-level invariants.
    let launch_before =
        res.events.iter().filter(|e| e.table == launch_idx && e.occurred_at < common::day(50.0)).count();
    let launch_after = res
        .events
        .iter()
        .filter(|e| e.table == launch_idx && e.op == Op::Insert && e.occurred_at >= common::day(50.0))
        .count();
    assert_eq!(launch_before, 0, "dormant table must emit zero events before launch");
    assert!(launch_after >= 4, "launched table must seed and accumulate rows (got {launch_after})");

    let dep_inserts_after_freeze = res
        .events
        .iter()
        .filter(|e| e.table == deprecate_idx && e.op == Op::Insert && e.occurred_at >= common::day(40.0))
        .count();
    let dep_events_after_drop =
        res.events.iter().filter(|e| e.table == deprecate_idx && e.occurred_at >= common::day(65.0)).count();
    assert_eq!(dep_inserts_after_freeze, 0, "frozen table must have zero inserts after deprecation");
    assert_eq!(dep_events_after_drop, 0, "dropped table must have zero events after drop");

    // 2. Materialized snapshots must be completely leak-free at Day 30, Day 55, and Day 90.
    let dir = std::env::temp_dir().join(format!("simhouse-schema-lifecycle-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create dir");

    // Day 30: launch_name absent, deprecate_name present with NO future deprecated_at/dropped_at.
    let snap30 = dir.join("snap30");
    simhouse::store::snapshot::materialize_events(&res.events, &res.schema, common::day(30.0), &snap30, true)
        .expect("snap30");
    let s30 = simhouse::store::schema::Schema::from_json(
        &std::fs::read_to_string(snap30.join("schema.json")).expect("read s30"),
    )
    .expect("parse s30");
    assert!(s30.table(&launch_name).is_err(), "dormant table must not appear in pre-launch schema.json");
    assert!(!snap30.join(format!("{launch_name}.parquet")).exists());
    let d30 = s30.table(&deprecate_name).expect("deprecate_name visible at day 30");
    assert!(d30.deprecated_at.is_none(), "must not leak future deprecated_at");
    assert!(d30.dropped_at.is_none(), "must not leak future dropped_at");

    // Day 55: both tables present; launched table has created_at; deprecated table has
    // deprecated_at == day 40 and STILL no future dropped_at!
    let snap55 = dir.join("snap55");
    simhouse::store::snapshot::materialize_events(&res.events, &res.schema, common::day(55.0), &snap55, true)
        .expect("snap55");
    let s55 = simhouse::store::schema::Schema::from_json(
        &std::fs::read_to_string(snap55.join("schema.json")).expect("read s55"),
    )
    .expect("parse s55");
    let l55 = s55.table(&launch_name).expect("launch_name visible at day 55");
    assert_eq!(l55.created_at, Some(common::day(50.0)));
    assert!(snap55.join(format!("{launch_name}.parquet")).exists());
    let d55 = s55.table(&deprecate_name).expect("deprecate_name visible during grace period");
    assert_eq!(d55.deprecated_at, Some(common::day(40.0)));
    assert!(d55.dropped_at.is_none(), "must not leak future dropped_at during grace period");

    // Day 90: deprecate_name dropped (absent from schema.json and no Parquet file).
    let snap90 = dir.join("snap90");
    simhouse::store::snapshot::materialize_events(&res.events, &res.schema, common::day(90.0), &snap90, true)
        .expect("snap90");
    let s90 = simhouse::store::schema::Schema::from_json(
        &std::fs::read_to_string(snap90.join("schema.json")).expect("read s90"),
    )
    .expect("parse s90");
    assert!(s90.table(&launch_name).is_ok());
    assert!(s90.table(&deprecate_name).is_err(), "dropped table must not appear in post-drop schema.json");
    assert!(!snap90.join(format!("{deprecate_name}.parquet")).exists());

    // 3. Replay returns empty rows for tables not existing at as_of.
    let r30 = replay(&res.events, &res.schema, common::day(30.0));
    assert!(r30[launch_idx].is_empty());
    let r90 = replay(&res.events, &res.schema, common::day(90.0));
    assert!(r90[deprecate_idx].is_empty());
    assert!(!r90[launch_idx].is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn migrate_table_supports_overlap_dual_write_cutover_and_public_rendering() {
    let seed = 88;
    let prior = WorldPrior::default();
    let mut s_rng = Rng::new(seed, Stream::Structure);
    let mut p_rng = Rng::new(seed, Stream::Params);
    let mut c_rng = Rng::new(seed, Stream::Calibration);
    let spec = sample_random_spec(&mut s_rng, &mut p_rng, &prior, Some(8))
        .expect("sample spec")
        .calibrate(&mut c_rng, prior.calibration_samples)
        .expect("calibrate spec");
    let stub = StubNamer;
    let naming = stub.name(&spec, "test").expect("stub naming");
    let names = simhouse::naming::named_map(&spec, &naming.naming).expect("name map");

    let referenced: std::collections::HashSet<&str> =
        spec.tables.iter().flat_map(|t| t.links.iter().map(|l| l.parent.as_str())).collect();
    let leaves: Vec<usize> = spec
        .tables
        .iter()
        .enumerate()
        .filter(|(_, t)| !referenced.contains(t.name.as_str()) && t.rows_per_day > 0.0)
        .map(|(i, _)| i)
        .collect();
    assert!(leaves.len() >= 2, "expected at least 2 active leaf tables");
    let from_idx = leaves[0];
    let to_idx = leaves[1];
    let from_pub = names.tables[&spec.tables[from_idx].name].clone();
    let to_pub = names.tables[&spec.tables[to_idx].name].clone();

    let custom_tl = NarrativeTimeline {
        arcs: vec![NarrativeArc {
            id: "arc_mig".to_owned(),
            title: "v1 to v2 cutover".to_owned(),
            theme: "migration".to_owned(),
            summary: "Dual-write cutover then decommission v1".to_owned(),
        }],
        beats: vec![NarrativeBeat {
            id: "b_mig".to_owned(),
            arc_id: "arc_mig".to_owned(),
            day: 40.0,
            title: "Launch v2 with 20d overlap".to_owned(),
            description: "Dual-write days 40-60, freeze at day 60, drop at day 75".to_owned(),
            kind: BeatKind::Intervention,
            interventions: vec![Intervention::Warehouse(WarehouseOp::MigrateTable {
                from_table: from_pub.clone(),
                to_table: to_pub.clone(),
                overlap_days: 20.0,
                dual_write_dup_rate: 0.5,
                drop_old: true,
                drop_after_days: Some(15.0),
                seed_rows: Some(3),
            })],
        }],
    };

    let result = generate(
        seed,
        &GenerateOptions {
            n_tables: Some(8),
            prior: Some(prior),
            namer: Some(&stub),
            names: NameMode::Named,
            narrative_timeline: Some(custom_tl),
            start: common::start(),
            days: 110.0,
            ..GenerateOptions::default()
        },
    )
    .expect("generate migration world");

    let from_t = result.schema.table(&from_pub).expect("from_pub in schema");
    let to_t = result.schema.table(&to_pub).expect("to_pub in schema");
    assert_eq!(to_t.created_at, Some(common::day(40.0)));
    assert_eq!(from_t.deprecated_at, Some(common::day(60.0)));
    assert_eq!(from_t.dropped_at, Some(common::day(75.0)));

    // Overlap window [40, 60): both tables receive inserts.
    let from_overlap = result
        .events
        .iter()
        .filter(|e| {
            e.table == from_idx
                && e.op == Op::Insert
                && (40.0..60.0).contains(&e.occurred_at.days_since(common::start()))
        })
        .count();
    let to_overlap = result
        .events
        .iter()
        .filter(|e| {
            e.table == to_idx
                && e.op == Op::Insert
                && (40.0..60.0).contains(&e.occurred_at.days_since(common::start()))
        })
        .count();
    assert!(from_overlap > 0, "from_table should still receive inserts during overlap window");
    assert!(to_overlap >= 3, "to_table should seed and receive inserts during overlap window");

    // After freeze (day 60), from_table stops receiving inserts.
    let from_after_freeze = result
        .events
        .iter()
        .filter(|e| e.table == from_idx && e.op == Op::Insert && e.occurred_at >= common::day(60.0))
        .count();
    assert_eq!(from_after_freeze, 0);

    // _narrative_schema_events latent uses public table names only.
    let se = result.latents.0.get("_narrative_schema_events").expect("_narrative_schema_events");
    let tbl_col = se.index("table").expect("table col");
    let ev_col = se.index("event").expect("event col");
    let recorded: Vec<(&str, &str)> = se
        .rows
        .iter()
        .map(|r| (r[ev_col].as_str().expect("ev"), r[tbl_col].as_str().expect("tbl")))
        .collect();
    assert!(recorded.contains(&("launch_table", to_pub.as_str())));
    assert!(recorded.contains(&("deprecate_table", from_pub.as_str())));
    assert!(recorded.contains(&("drop_table", from_pub.as_str())));

    // Manifest renders public names, explicit domain, and tracks lifecycle stats.
    let iv0 = &result.config["narrative"]["beats"][0]["interventions"][0];
    assert_eq!(iv0["domain"], "warehouse");
    assert_eq!(iv0["type"], "migrate_table");
    assert_eq!(iv0["from_table"], from_pub);
    assert_eq!(iv0["to_table"], to_pub);
    assert_eq!(result.config["narrative"]["stats"]["tables_launched"], 1);
    assert_eq!(result.config["narrative"]["stats"]["tables_deprecated"], 1);
    assert_eq!(result.config["narrative"]["stats"]["tables_dropped"], 1);
}

#[test]
fn schema_lifecycle_validator_rejects_unsafe_fk_launch_and_drop() {
    let prior = WorldPrior::default();
    let spec = calibrated_spec(91, &prior);
    let names = simhouse::naming::neutral_map(&spec).expect("neutral map");

    // Find a parent table referenced by at least one child.
    let parent_name =
        spec.tables.iter().find_map(|t| t.links.first().map(|l| l.parent.clone())).expect("parent table");
    let referenced: std::collections::HashSet<&str> =
        spec.tables.iter().flat_map(|t| t.links.iter().map(|l| l.parent.as_str())).collect();
    let leaf_name = spec
        .tables
        .iter()
        .find(|t| !referenced.contains(t.name.as_str()) && t.rows_per_day > 0.0)
        .expect("leaf")
        .name
        .clone();

    // 1. Launching a parent table while its child is active from day 0 must fail.
    let bad_launch = NarrativeTimeline {
        arcs: vec![],
        beats: vec![NarrativeBeat {
            id: "b1".to_owned(),
            arc_id: "a1".to_owned(),
            day: 30.0,
            title: "Bad parent launch".to_owned(),
            description: "Parent launches after active child".to_owned(),
            kind: BeatKind::Intervention,
            interventions: vec![Intervention::Warehouse(WarehouseOp::LaunchTable {
                table: parent_name.clone(),
                seed_rows: None,
            })],
        }],
    };
    assert!(simhouse::narrative::compile_timeline_from_public(&bad_launch, &spec, &names, 120.0).is_err());

    // 2. Dropping a parent table while its child survives must fail.
    let bad_drop = NarrativeTimeline {
        arcs: vec![],
        beats: vec![NarrativeBeat {
            id: "b1".to_owned(),
            arc_id: "a1".to_owned(),
            day: 50.0,
            title: "Bad parent drop".to_owned(),
            description: "Parent drops while child stays active".to_owned(),
            kind: BeatKind::Intervention,
            interventions: vec![Intervention::Warehouse(WarehouseOp::DeprecateTable {
                table: parent_name,
                drop: true,
                drop_after_days: None,
            })],
        }],
    };
    assert!(simhouse::narrative::compile_timeline_from_public(&bad_drop, &spec, &names, 120.0).is_err());

    // 3. Intervening on a table before its LaunchTable day must fail.
    let bad_pre_launch = NarrativeTimeline {
        arcs: vec![],
        beats: vec![
            NarrativeBeat {
                id: "b1".to_owned(),
                arc_id: "a1".to_owned(),
                day: 20.0,
                title: "Too early".to_owned(),
                description: "ScaleRate before launch".to_owned(),
                kind: BeatKind::Foreshadowing,
                interventions: vec![Intervention::World(WorldOp::ScaleRate {
                    table: leaf_name.clone(),
                    multiplier: 2.0,
                    envelope: Envelope::Step,
                })],
            },
            NarrativeBeat {
                id: "b2".to_owned(),
                arc_id: "a1".to_owned(),
                day: 50.0,
                title: "Launch".to_owned(),
                description: "Launch later".to_owned(),
                kind: BeatKind::Intervention,
                interventions: vec![Intervention::Warehouse(WarehouseOp::LaunchTable {
                    table: leaf_name,
                    seed_rows: None,
                })],
            },
        ],
    };
    assert!(
        simhouse::narrative::compile_timeline_from_public(&bad_pre_launch, &spec, &names, 120.0).is_err()
    );
}

#[test]
fn multitable_world_and_warehouse_join_ops_execute_cleanly() {
    let seed = 101;
    let prior = WorldPrior::default();
    let spec = calibrated_spec(seed, &prior);
    let names = simhouse::naming::neutral_map(&spec).expect("neutral map");

    // Pick a (child, parent) edge where child has arrivals and parent is an entity with status.
    let (child_idx, link_idx, parent_idx) = spec
        .tables
        .iter()
        .enumerate()
        .find_map(|(ci, child)| {
            if child.rows_per_day <= 0.0 {
                return None;
            }
            child.links.iter().enumerate().find_map(|(li, link)| {
                let pi = spec.tables.iter().position(|t| t.name == link.parent)?;
                let p = &spec.tables[pi];
                (p.role == Role::Entity && p.has_status && !p.scm.nodes.is_empty()).then_some((ci, li, pi))
            })
        })
        .expect("child->entity edge");

    let child_name = spec.tables[child_idx].name.clone();
    let fk_col = spec.tables[child_idx].links[link_idx].column_name();
    let parent_name = spec.tables[parent_idx].name.clone();
    let parent_node = spec.tables[parent_idx].scm.nodes[0].name.clone();

    let mut offsets = BTreeMap::new();
    offsets.insert(parent_node, 1.5);

    let timeline = NarrativeTimeline {
        arcs: vec![NarrativeArc {
            id: "arc_multi".to_owned(),
            title: "Cross-table world & join ops".to_owned(),
            theme: "multitable".to_owned(),
            summary: "Perturb parents, shift linking, deactivate parents, and inject join incidents."
                .to_owned(),
        }],
        beats: vec![
            NarrativeBeat {
                id: "b_world_multi".to_owned(),
                arc_id: "arc_multi".to_owned(),
                day: 25.0,
                title: "Parent shock & linking shift".to_owned(),
                description: "Perturb live parents and weaken block homophily on the join edge.".to_owned(),
                kind: BeatKind::Intervention,
                interventions: vec![
                    Intervention::World(WorldOp::PerturbEntities {
                        table: parent_name.clone(),
                        selector: Selector::Global,
                        node_offsets: offsets,
                        fraction: 0.5,
                    }),
                    Intervention::World(WorldOp::ShiftLinking {
                        child_table: child_name.clone(),
                        fk_column: fk_col.clone(),
                        delta_stay_top: -0.4,
                        delta_stay_sub: -0.4,
                        envelope: Envelope::Step,
                    }),
                    Intervention::World(WorldOp::MassLifecycle {
                        table: parent_name.clone(),
                        selector: Selector::Global,
                        action: LifecycleOp::Deactivate,
                        fraction: 0.3,
                    }),
                ],
            },
            NarrativeBeat {
                id: "b_join_orphan".to_owned(),
                arc_id: "arc_multi".to_owned(),
                day: 40.0,
                title: "Orphan FK & ghost activity on inactive parents".to_owned(),
                description: "Inject unmatched FKs and activity attached to deactivated parents.".to_owned(),
                kind: BeatKind::Incident,
                interventions: vec![
                    Intervention::Warehouse(WarehouseOp::JoinIncident {
                        child_table: child_name.clone(),
                        fk_column: fk_col.clone(),
                        duration_days: Some(25.0),
                        op: JoinOp::OrphanFk { rate: 0.5 },
                    }),
                    Intervention::Warehouse(WarehouseOp::JoinIncident {
                        child_table: child_name.clone(),
                        fk_column: fk_col.clone(),
                        duration_days: Some(25.0),
                        op: JoinOp::InactiveParentActivity { rate: 0.5 },
                    }),
                ],
            },
            NarrativeBeat {
                id: "b_join_hard_delete".to_owned(),
                arc_id: "arc_multi".to_owned(),
                day: 70.0,
                title: "Parent hard-delete purge without cascade".to_owned(),
                description: "Hard-delete a slice of live parents leaving existing children dangling."
                    .to_owned(),
                kind: BeatKind::Incident,
                interventions: vec![Intervention::Warehouse(WarehouseOp::JoinIncident {
                    child_table: child_name.clone(),
                    fk_column: fk_col.clone(),
                    duration_days: None,
                    op: JoinOp::HardDeleteParent { selector: Selector::Global, fraction: 0.25 },
                })],
            },
        ],
    };

    let compiled =
        simhouse::narrative::compile_timeline_from_public(&timeline, &spec, &names, 120.0).expect("compile");
    let res = simulate_random_with_timeline(spec, seed, common::start(), common::day(120.0), &compiled, None)
        .expect("simulate multitable ops");
    check_two_clock_invariants(&res);

    let fk_col_idx = res.schema.tables[child_idx].index(&fk_col).expect("fk col idx");

    // 1. OrphanFk produced `-1` FK values during [40, 65).
    let orphan_inserts = res
        .events
        .iter()
        .filter(|e| {
            e.table == child_idx
                && e.op == Op::Insert
                && (40.0..65.0).contains(&e.occurred_at.days_since(common::start()))
                && e.row[fk_col_idx].as_i64() == Some(-1)
        })
        .count();
    assert!(orphan_inserts > 0, "expected OrphanFk to emit -1 foreign keys during incident window");

    // 2. HardDeleteParent emitted Delete events on parent_idx at day 70.
    let parent_deletes = res
        .events
        .iter()
        .filter(|e| e.table == parent_idx && e.op == Op::Delete && e.occurred_at >= common::day(70.0))
        .count();
    assert!(parent_deletes > 0, "expected HardDeleteParent to emit Delete events on parent table");

    // 3. InactiveParentActivity attached child rows to deactivated parents.
    let status_idx = res.schema.tables[parent_idx].index("status").expect("parent status");
    let pkey_idx = res.schema.tables[parent_idx].pkey_index();
    let final_state = replay(&res.events, &res.schema, common::day(120.0));
    let inactive_parent_ids: std::collections::HashSet<i64> = final_state[parent_idx]
        .iter()
        .filter(|r| r[status_idx].as_str() == Some("inactive"))
        .filter_map(|r| r[pkey_idx].as_i64())
        .collect();
    let ghost_children = res
        .events
        .iter()
        .filter(|e| {
            e.table == child_idx
                && e.op == Op::Insert
                && (40.0..65.0).contains(&e.occurred_at.days_since(common::start()))
                && e.row[fk_col_idx].as_i64().is_some_and(|fk| inactive_parent_ids.contains(&fk))
        })
        .count();
    assert!(
        ghost_children > 0,
        "expected InactiveParentActivity to attach child rows to inactive parents"
    );
}

#[test]
fn world_factor_and_causal_trigger_propagate_across_tables() {
    let seed = 109;
    let prior = WorldPrior::default();
    let spec = calibrated_spec(seed, &prior);
    let names = simhouse::naming::neutral_map(&spec).expect("neutral map");

    // Find a valid (source_table, target_table) pair for CausalTrigger: either direct FK or shared parent.
    let (src_idx, tgt_idx) = spec
        .tables
        .iter()
        .enumerate()
        .find_map(|(si, src)| {
            if src.rows_per_day <= 0.0 {
                return None;
            }
            spec.tables.iter().enumerate().find_map(|(ti, tgt)| {
                if ti == si || !matches!(tgt.role, Role::Activity | Role::EventStream | Role::Bridge) {
                    return None;
                }
                let direct = tgt.links.iter().any(|l| l.parent == src.name);
                let shared = src.links.iter().any(|sl| tgt.links.iter().any(|tl| tl.parent == sl.parent));
                (direct || shared).then_some((si, ti))
            })
        })
        .expect("causal trigger pair");

    let src_name = spec.tables[src_idx].name.clone();
    let tgt_name = spec.tables[tgt_idx].name.clone();

    let timeline = NarrativeTimeline {
        arcs: vec![NarrativeArc {
            id: "arc_macro".to_owned(),
            title: "Macro surge & downstream cascade".to_owned(),
            theme: "macro_cascade".to_owned(),
            summary: "Shared macro demand lifts arrivals and triggers cross-table follow-ups.".to_owned(),
        }],
        beats: vec![
            NarrativeBeat {
                id: "b_macro".to_owned(),
                arc_id: "arc_macro".to_owned(),
                day: 40.0,
                title: "Macro demand boom".to_owned(),
                description: "Global macro_demand jumps +2.0z for 30 days.".to_owned(),
                kind: BeatKind::Intervention,
                interventions: vec![Intervention::World(WorldOp::ShiftWorldFactor {
                    factor: "macro_demand".to_owned(),
                    delta_z: 2.0,
                    envelope: Envelope::Window { duration_days: 30.0 },
                })],
            },
            NarrativeBeat {
                id: "b_cascade".to_owned(),
                arc_id: "arc_macro".to_owned(),
                day: 50.0,
                title: "Cross-table causal cascade".to_owned(),
                description: "Arrivals in source_table trigger follow-up rows in target_table.".to_owned(),
                kind: BeatKind::Crisis,
                interventions: vec![Intervention::World(WorldOp::CausalTrigger {
                    source_table: src_name,
                    when: Selector::Global,
                    target_table: tgt_name,
                    prob: 0.8,
                    delay_days: 1.0,
                    node_offsets: BTreeMap::new(),
                    envelope: Envelope::Window { duration_days: 30.0 },
                })],
            },
        ],
    };

    let compiled =
        simhouse::narrative::compile_timeline_from_public(&timeline, &spec, &names, 120.0).expect("compile");
    let base_res = simulate_random_with_timeline(
        spec.clone(),
        seed,
        common::start(),
        common::day(120.0),
        &NarrativeTimeline::default(),
        None,
    )
    .expect("base");
    let res = simulate_random_with_timeline(spec, seed, common::start(), common::day(120.0), &compiled, None)
        .expect("simulate macro + cascade");
    check_two_clock_invariants(&res);

    let base_tgt = base_res
        .events
        .iter()
        .filter(|e| {
            e.table == tgt_idx
                && e.op == Op::Insert
                && (40.0..85.0).contains(&e.occurred_at.days_since(common::start()))
        })
        .count();
    let shifted_tgt = res
        .events
        .iter()
        .filter(|e| {
            e.table == tgt_idx
                && e.op == Op::Insert
                && (40.0..85.0).contains(&e.occurred_at.days_since(common::start()))
        })
        .count();
    assert!(
        shifted_tgt > base_tgt + 5,
        "expected macro_demand + causal_trigger to substantially increase target_table volume (base={base_tgt}, shifted={shifted_tgt})"
    );
}
