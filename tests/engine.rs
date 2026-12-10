mod common;

use std::collections::{BTreeMap, HashMap};

use common::{day, far_future, start};
use simhouse::rng::{Rng, Stream};
use simhouse::sim::engine::Engine;
use simhouse::store::event::{Event, Op};
use simhouse::store::schema::{Column, ColumnType, Schema, Table, Value};
use simhouse::store::snapshot::replay;
use simhouse::time::{Span, Ts};

const THING: usize = 0;
const CREATED: usize = 1;
const STATUS: usize = 2;
const PRICE: usize = 3;
const SCHEDULED_PRICE: usize = 4;
const PRICE_EFFECTIVE_AT: usize = 5;
const AMOUNT: usize = 6;

fn tiny_schema() -> Schema {
    let mut columns = vec![
        Column::new("thing_id", ColumnType::Int, ""),
        Column::new("created_at", ColumnType::Timestamp, ""),
        Column::new("status", ColumnType::String, "").mutable(),
    ];
    columns.extend(Column::new("price", ColumnType::Float, "").mutable().with_announcements());
    columns.push(Column::new("amount", ColumnType::Float, ""));
    let table = Table {
        name: "thing".into(),
        description: String::new(),
        pkey: "thing_id".into(),
        time_col: Some("created_at".into()),
        columns,
        foreign_keys: Vec::new(),
        created_at: None,
        deprecated_at: None,
        dropped_at: None,
    };
    Schema::new("test", vec![table]).unwrap()
}

fn engine<A>() -> Engine<A> {
    Engine::new(tiny_schema(), start())
}

fn thing<A>(engine: &mut Engine<A>, status: &str, lag: Span) -> i64 {
    let row = vec![
        Value::Null,
        Value::Ts(engine.now()),
        Value::from(status),
        Value::Float(10.0),
        Value::Null,
        Value::Null,
        Value::Float(100.0),
    ];
    engine.insert(THING, row, lag).unwrap()
}

/// Drain every action due by `until`, discarding them.
fn advance(engine: &mut Engine<()>, until: Ts) {
    while engine.pop_due(until).is_some() {}
}

fn snapshot_row(events: &[Event], as_of: Ts) -> Option<Vec<Value>> {
    replay(events, &tiny_schema(), as_of)[THING].first().cloned()
}

#[test]
fn rejects_scheduling_into_the_past() {
    let mut engine = engine::<()>();
    engine.schedule(day(2.0), ()).unwrap();
    advance(&mut engine, day(3.0));
    assert!(engine.schedule(day(1.0), ()).is_err());
}

#[test]
fn rejects_illegal_changes() {
    let mut engine = engine::<()>();
    let row_id = thing(&mut engine, "new", Span::ZERO);
    assert!(engine.update(THING, row_id, &[(AMOUNT, Value::Float(5.0))], Span::ZERO).is_err());
    assert!(engine.correct(THING, row_id, &[(CREATED, Value::Ts(day(1.0)))], Span::ZERO).is_err());
    assert!(engine.announce(THING, row_id, STATUS, Value::from("x"), day(3.0), Span::ZERO).is_err());
    assert!(engine.announce(THING, row_id, AMOUNT, Value::Float(1.0), day(3.0), Span::ZERO).is_err());
    assert!(engine.announce(THING, row_id, PRICE, Value::from("x"), day(3.0), Span::ZERO).is_err());
    let mut early = engine.get(THING, row_id).unwrap().to_vec();
    early[CREATED] = Value::Ts(day(-1.0));
    assert!(engine.insert(THING, early, Span::ZERO).is_err());
    let mut wrong_type = engine.get(THING, row_id).unwrap().to_vec();
    wrong_type[STATUS] = Value::Int(3);
    assert!(engine.insert(THING, wrong_type, Span::ZERO).is_err());
    engine.delete(THING, row_id, Span::ZERO).unwrap();
    assert!(engine.update(THING, row_id, &[(STATUS, Value::from("x"))], Span::ZERO).is_err());
    assert!(engine.delete(THING, row_id, Span::ZERO).is_err());
}

#[test]
fn change_is_never_recorded_before_its_row_is() {
    let mut engine = engine::<()>();
    let row_id = thing(&mut engine, "new", Span::days(5.0));
    engine.update(THING, row_id, &[(STATUS, Value::from("done"))], Span::ZERO).unwrap();
    let [insert, update] = engine.events() else { panic!("expected two events") };
    assert_eq!(update.occurred_at, start());
    assert_eq!(update.recorded_at, insert.recorded_at);
}

#[test]
fn announcement_is_visible_then_applied_on_time() {
    let mut engine = engine::<()>();
    let row_id = thing(&mut engine, "new", Span::ZERO);
    engine.announce(THING, row_id, PRICE, Value::Float(12.0), day(10.0), Span::ZERO).unwrap();
    let row = engine.get(THING, row_id).unwrap();
    assert_eq!(
        (&row[PRICE], &row[SCHEDULED_PRICE], &row[PRICE_EFFECTIVE_AT]),
        (&Value::Float(10.0), &Value::Float(12.0), &Value::Ts(day(10.0)))
    );
    advance(&mut engine, day(20.0));
    let row = engine.get(THING, row_id).unwrap();
    assert_eq!(
        (&row[PRICE], &row[SCHEDULED_PRICE], &row[PRICE_EFFECTIVE_AT]),
        (&Value::Float(12.0), &Value::Null, &Value::Null)
    );
    let events = engine.events();
    assert_eq!(events.len(), 3);
    assert_eq!(
        (events[2].op, events[2].occurred_at, events[2].recorded_at),
        (Op::Update, day(10.0), day(10.0))
    );
    assert_eq!(snapshot_row(events, day(5.0)).unwrap()[SCHEDULED_PRICE], Value::Float(12.0));
    assert_eq!(snapshot_row(events, day(10.0)).unwrap()[PRICE], Value::Float(12.0));
}

#[test]
fn announcement_applies_before_actions_at_the_same_time() {
    let mut engine = engine::<()>();
    let row_id = thing(&mut engine, "new", Span::ZERO);
    engine.announce(THING, row_id, PRICE, Value::Float(12.0), day(10.0), Span::ZERO).unwrap();
    engine.schedule(day(10.0), ()).unwrap();
    assert!(engine.pop_due(day(10.0)).is_some());
    assert_eq!(engine.get(THING, row_id).unwrap()[PRICE], Value::Float(12.0));
}

#[test]
fn announcement_beyond_the_horizon_is_not_applied() {
    let mut engine = engine::<()>();
    let row_id = thing(&mut engine, "new", Span::ZERO);
    engine.announce(THING, row_id, PRICE, Value::Float(12.0), day(10.0), Span::ZERO).unwrap();
    advance(&mut engine, day(9.0));
    assert_eq!(engine.events().len(), 2);
    assert_eq!(engine.get(THING, row_id).unwrap()[PRICE], Value::Float(10.0));
}

#[test]
fn newer_announcement_replaces_a_pending_one() {
    let mut engine = engine::<()>();
    let row_id = thing(&mut engine, "new", Span::ZERO);
    engine.announce(THING, row_id, PRICE, Value::Float(12.0), day(10.0), Span::ZERO).unwrap();
    engine.schedule(day(3.0), ()).unwrap();
    advance(&mut engine, day(3.0));
    engine.announce(THING, row_id, PRICE, Value::Float(13.0), day(8.0), Span::ZERO).unwrap();
    advance(&mut engine, day(20.0));
    let applied: Vec<(Ts, Value)> = engine
        .events()
        .iter()
        .filter(|e| e.row[PRICE_EFFECTIVE_AT] == Value::Null && e.op == Op::Update)
        .map(|e| (e.occurred_at, e.row[PRICE].clone()))
        .collect();
    assert_eq!(applied, [(day(8.0), Value::Float(13.0))]);
}

#[test]
fn announcement_on_a_deleted_row_is_dropped() {
    let mut engine = engine::<()>();
    let row_id = thing(&mut engine, "new", Span::ZERO);
    engine.announce(THING, row_id, PRICE, Value::Float(12.0), day(10.0), Span::ZERO).unwrap();
    engine.delete(THING, row_id, Span::ZERO).unwrap();
    advance(&mut engine, day(20.0));
    assert_eq!(engine.events().len(), 3);
}

#[test]
fn correction_is_visible_only_once_it_happens() {
    enum Action {
        Finish(i64),
        Refund(i64),
    }
    let mut engine = engine::<Action>();
    let row_id = thing(&mut engine, "new", Span::ZERO);
    engine.schedule(day(5.0), Action::Finish(row_id)).unwrap();
    engine.schedule(day(20.0), Action::Refund(row_id)).unwrap();
    while let Some(action) = engine.pop_due(day(30.0)) {
        match action {
            Action::Finish(id) => engine.update(THING, id, &[(STATUS, Value::from("done"))], Span::ZERO),
            Action::Refund(id) => engine.correct(THING, id, &[(AMOUNT, Value::Float(60.0))], Span::ZERO),
        }
        .unwrap();
    }
    let events = engine.events();
    assert_eq!(snapshot_row(events, day(19.0)).unwrap()[AMOUNT], Value::Float(100.0));
    let last = snapshot_row(events, day(20.0)).unwrap();
    assert_eq!((&last[STATUS], &last[AMOUNT]), (&Value::from("done"), &Value::Float(60.0)));
}

/// Random inserts, updates, announcements, corrections and deletes (with late recording) keep
/// the log and the engine equal, and every snapshot row is a true past state of its row.
#[test]
fn engine_state_matches_replay() {
    let mut rng = Rng::new(0, Stream::Events);
    let mut engine = engine::<()>();
    for i in 0..400 {
        engine.schedule(start() + Span::days(0.25 * f64::from(i)), ()).unwrap();
    }
    let lags = [0.0, 0.0, 0.5, 3.0];
    let mut mismatches = Vec::new();
    while engine.pop_due(day(200.0)).is_some() {
        let ids: Vec<i64> = engine.rows(THING).map(|(id, _)| id).collect();
        let action = rng.random();
        let lag = Span::days(*rng.pick(&lags));
        let price = Value::Float((rng.uniform(1.0, 20.0) * 100.0).round() / 100.0);
        if ids.is_empty() || action < 0.25 {
            thing(&mut engine, "new", lag);
        } else if action < 0.45 {
            let status = Value::from(*rng.pick(&["a", "b", "c"]));
            engine.update(THING, *rng.pick(&ids), &[(STATUS, status)], lag).unwrap();
        } else if action < 0.65 {
            let effective = engine.now() + Span::days(*rng.pick(&[0.0, 0.1, 2.0, 7.5]));
            engine.announce(THING, *rng.pick(&ids), PRICE, price, effective, lag).unwrap();
        } else if action < 0.85 {
            let value = Value::Float((rng.uniform(1.0, 99.0) * 100.0).round() / 100.0);
            engine.correct(THING, *rng.pick(&ids), &[(AMOUNT, value)], lag).unwrap();
        } else {
            engine.delete(THING, *rng.pick(&ids), lag).unwrap();
        }
        let expected: BTreeMap<i64, Vec<Value>> = replay(engine.events(), &tiny_schema(), far_future())
            [THING]
            .iter()
            .map(|row| (row[0].as_i64().unwrap(), row.clone()))
            .collect();
        let actual: BTreeMap<i64, Vec<Value>> =
            engine.rows(THING).map(|(id, row)| (id, row.to_vec())).collect();
        if expected != actual {
            mismatches.push((engine.now(), engine.events().len()));
        }
    }
    assert_eq!(mismatches, Vec::new());

    let events = engine.events();
    assert!(events.iter().any(|e| e.recorded_at > e.occurred_at));
    let mut states: HashMap<i64, Vec<&[Value]>> = HashMap::new();
    for e in events.iter().filter(|e| e.op != Op::Delete) {
        states.entry(e.row_id).or_default().push(&e.row);
    }
    for as_of in (0..40).map(|d| day(5.0 * f64::from(d))) {
        for row in &replay(events, &tiny_schema(), as_of)[THING] {
            assert!(states[&row[0].as_i64().unwrap()].contains(&row.as_slice()));
        }
    }
}
