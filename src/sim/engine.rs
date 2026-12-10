//! The causal discrete-event engine that produces the event log ([`crate::store::event`]).
//!
//! Every mutation is logged with `occurred_at = now`, so the log is in causal order. A change
//! announced ahead of time is two events: the announcement, which fills the column's
//! `scheduled_<col>` / `<col>_effective_at` companions now, and the change itself, which the
//! engine applies when the effective time comes (clearing the companions).
//!
//! The engine is generic over the simulator's action type `A`: simulators schedule actions and
//! drain them with [`Engine::pop_due`], which advances `now` (applying due announcements first).

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use crate::error::{Result, invalid};
use crate::store::event::{Event, Op};
use crate::store::schema::{Schema, Value};
use crate::time::{Span, Ts};

/// A queue entry ordered by (time, insertion sequence).
struct Queued<T> {
    at: Ts,
    seq: u64,
    item: T,
}

impl<T> PartialEq for Queued<T> {
    fn eq(&self, other: &Self) -> bool {
        (self.at, self.seq) == (other.at, other.seq)
    }
}

impl<T> Eq for Queued<T> {}

impl<T> PartialOrd for Queued<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for Queued<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.at, self.seq).cmp(&(other.at, other.seq))
    }
}

type Queue<T> = BinaryHeap<Reverse<Queued<T>>>;

#[derive(Clone, Copy, Debug)]
struct Announced {
    table: usize,
    row_id: i64,
    col: usize,
}

#[derive(Clone, Debug)]
struct RowState {
    row: Option<Vec<Value>>,
    recorded_at: Ts,
}

/// Discrete-event queue plus an in-memory database that logs every mutation.
pub struct Engine<A> {
    schema: Schema,
    now: Ts,
    events: Vec<Event>,
    actions: Queue<A>,
    announced: Queue<Announced>,
    seq: u64,
    /// `rows[table][row_id - 1]`.
    rows: Vec<Vec<RowState>>,
}

impl<A> Engine<A> {
    #[must_use]
    pub fn new(schema: Schema, start: Ts) -> Self {
        let rows = schema.tables.iter().map(|_| Vec::new()).collect();
        Engine {
            schema,
            now: start,
            events: Vec::new(),
            actions: BinaryHeap::new(),
            announced: BinaryHeap::new(),
            seq: 0,
            rows,
        }
    }

    #[must_use]
    pub fn now(&self) -> Ts {
        self.now
    }

    #[must_use]
    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    /// Record when `table` was created/introduced.
    pub fn set_table_created_at(&mut self, table: usize, at: Ts) {
        self.schema.tables[table].created_at = Some(at);
    }

    /// Record when `table` was deprecated/frozen (no new writes).
    pub fn set_table_deprecated_at(&mut self, table: usize, at: Ts) {
        self.schema.tables[table].deprecated_at = Some(at);
    }

    /// Mark `table` as dropped at `at` (no further events or announcements will apply to it).
    pub fn drop_table(&mut self, table: usize, at: Ts) {
        if self.schema.tables[table].deprecated_at.is_none() {
            self.schema.tables[table].deprecated_at = Some(at);
        }
        self.schema.tables[table].dropped_at = Some(at);
    }

    #[must_use]
    pub fn events(&self) -> &[Event] {
        &self.events
    }

    #[must_use]
    pub fn into_parts(self) -> (Schema, Vec<Event>) {
        (self.schema, self.events)
    }

    pub fn schedule(&mut self, at: Ts, action: A) -> Result<()> {
        if at < self.now {
            return invalid(format!("Cannot schedule into the past: {at} < now={}", self.now));
        }
        let seq = self.next_seq();
        self.actions.push(Reverse(Queued { at, seq, item: action }));
        Ok(())
    }

    /// The next action due at or before `until` (advancing `now` to its time), if any.
    /// Announced changes due by then are applied first, including at equal times.
    pub fn pop_due(&mut self, until: Ts) -> Option<A> {
        let next_action = self.actions.peek().map_or(Ts(i64::MAX), |Reverse(q)| q.at);
        let horizon = next_action.min(until);
        while let Some(Reverse(next)) = self.announced.peek()
            && next.at <= horizon
        {
            let Reverse(Queued { at, item, .. }) = self.announced.pop().expect("peeked");
            if self.schema.tables[item.table].dropped_at.is_some() {
                continue;
            }
            self.now = at;
            self.apply_announced(item);
        }
        if next_action > until {
            return None;
        }
        let Reverse(next) = self.actions.pop()?;
        self.now = next.at;
        Some(next.item)
    }

    /// Current state of a row, if it exists.
    #[must_use]
    pub fn get(&self, table: usize, row_id: i64) -> Option<&[Value]> {
        self.state(table, row_id)?.row.as_deref()
    }

    /// Every existing row, by ascending row id.
    pub fn rows(&self, table: usize) -> impl Iterator<Item = (i64, &[Value])> {
        self.rows[table].iter().zip(1..).filter_map(|(state, row_id)| Some((row_id, state.row.as_deref()?)))
    }

    /// Primary-key value that the next [`Engine::insert`] into `table` will assign.
    #[must_use]
    pub fn next_row_id(&self, table: usize) -> i64 {
        self.rows[table].len() as i64 + 1
    }

    /// Insert a row now (the primary-key cell is assigned here). The table's time column must
    /// equal `now`.
    pub fn insert(&mut self, table: usize, mut row: Vec<Value>, lag: Span) -> Result<i64> {
        let spec = &self.schema.tables[table];
        if row.len() != spec.columns.len() {
            return invalid(format!(
                "Insert into {}: expected {} cells, got {}",
                spec.name,
                spec.columns.len(),
                row.len()
            ));
        }
        let row_id = self.rows[table].len() as i64 + 1;
        row[spec.pkey_index()] = Value::Int(row_id);
        for (cell, column) in row.iter().zip(&spec.columns) {
            if !cell.fits(column.dtype) || (*cell == Value::Null && !column.nullable) {
                return invalid(format!(
                    "Insert into {}: bad value {cell:?} for column {}",
                    spec.name, column.name
                ));
            }
        }
        if let Some(t) = spec.time_index()
            && row[t] != Value::Ts(self.now)
        {
            return invalid(format!("Insert into {}: time column must equal now", spec.name));
        }
        let recorded = self.recorded(lag)?;
        self.rows[table].push(RowState { row: Some(row.clone()), recorded_at: recorded });
        self.log(Op::Insert, table, row_id, recorded, row);
        Ok(row_id)
    }

    /// Change mutable columns now.
    pub fn update(&mut self, table: usize, row_id: i64, changes: &[(usize, Value)], lag: Span) -> Result<()> {
        let spec = &self.schema.tables[table];
        for (col, _) in changes {
            let column = &spec.columns[*col];
            if !column.mutable {
                return invalid(format!("Column {}.{} is immutable; use correct()", spec.name, column.name));
            }
        }
        self.change(table, row_id, changes, lag)
    }

    /// Correct any non-key, non-time, non-foreign-key column now (e.g. a refund).
    pub fn correct(
        &mut self,
        table: usize,
        row_id: i64,
        changes: &[(usize, Value)],
        lag: Span,
    ) -> Result<()> {
        let spec = &self.schema.tables[table];
        for (col, _) in changes {
            let name = &spec.columns[*col].name;
            if *name == spec.pkey || spec.time_col.as_ref() == Some(name) || spec.is_foreign_key(name) {
                return invalid(format!("Column {}.{name} cannot be corrected", spec.name));
            }
        }
        self.change(table, row_id, changes, lag)
    }

    /// Announce now that mutable column `col` will become `value` at `effective_at`: fills the
    /// column's `scheduled_*` / `*_effective_at` companions now, and the engine applies the change
    /// (clearing them) when `effective_at` comes. A new announcement replaces a pending one; an
    /// `effective_at` that is not after `now` makes this a plain [`Engine::update`].
    pub fn announce(
        &mut self,
        table: usize,
        row_id: i64,
        col: usize,
        value: Value,
        effective_at: Ts,
        lag: Span,
    ) -> Result<()> {
        let spec = &self.schema.tables[table];
        let name = &spec.columns[col].name;
        if !spec.columns[col].mutable {
            return invalid(format!("Column {}.{name} is immutable", spec.name));
        }
        let Some((scheduled, effective)) = spec.announcement_indices(col) else {
            return invalid(format!("Column {}.{name} has no announcement columns", spec.name));
        };
        if effective_at <= self.now {
            return self.update(table, row_id, &[(col, value)], lag);
        }
        self.update(table, row_id, &[(scheduled, value), (effective, Value::Ts(effective_at))], lag)?;
        let seq = self.next_seq();
        self.announced.push(Reverse(Queued {
            at: effective_at,
            seq,
            item: Announced { table, row_id, col },
        }));
        Ok(())
    }

    /// Delete a row now.
    pub fn delete(&mut self, table: usize, row_id: i64, lag: Span) -> Result<()> {
        let recorded = self.recorded(lag)?;
        let name = self.schema.tables[table].name.clone();
        let Some(state) = self.state_mut(table, row_id) else {
            return invalid(format!("Delete of missing row {name}[{row_id}]"));
        };
        let Some(row) = state.row.take() else {
            return invalid(format!("Cannot delete {name}[{row_id}]: already deleted"));
        };
        state.recorded_at = recorded.max(state.recorded_at);
        let recorded = state.recorded_at;
        self.log(Op::Delete, table, row_id, recorded, row);
        Ok(())
    }

    /// Apply a due announcement, unless the row is gone or the announcement was replaced.
    fn apply_announced(&mut self, Announced { table, row_id, col }: Announced) {
        let (scheduled, effective) =
            self.schema.tables[table].announcement_indices(col).expect("checked when announced");
        let Some(row) = self.get(table, row_id) else { return };
        if row[effective] != Value::Ts(self.now) {
            return;
        }
        let changes = [(col, row[scheduled].clone()), (scheduled, Value::Null), (effective, Value::Null)];
        self.change(table, row_id, &changes, Span::ZERO).expect("announced changes were validated");
    }

    fn change(&mut self, table: usize, row_id: i64, changes: &[(usize, Value)], lag: Span) -> Result<()> {
        let recorded = self.recorded(lag)?;
        let spec = &self.schema.tables[table];
        for (col, value) in changes {
            let column = &spec.columns[*col];
            if !value.fits(column.dtype) || (*value == Value::Null && !column.nullable) {
                return invalid(format!(
                    "Change of {}[{row_id}]: bad value {value:?} for column {}",
                    spec.name, column.name
                ));
            }
        }
        let name = spec.name.clone();
        let Some(state) = self.state_mut(table, row_id) else {
            return invalid(format!("Change of missing row {name}[{row_id}]"));
        };
        let Some(row) = state.row.as_mut() else {
            return invalid(format!("Change of deleted row {name}[{row_id}]"));
        };
        for (col, value) in changes {
            row[*col] = value.clone();
        }
        let row = row.clone();
        state.recorded_at = recorded.max(state.recorded_at);
        let recorded = state.recorded_at;
        self.log(Op::Update, table, row_id, recorded, row);
        Ok(())
    }

    fn state(&self, table: usize, row_id: i64) -> Option<&RowState> {
        self.rows[table].get(usize::try_from(row_id - 1).ok()?)
    }

    fn state_mut(&mut self, table: usize, row_id: i64) -> Option<&mut RowState> {
        self.rows[table].get_mut(usize::try_from(row_id - 1).ok()?)
    }

    fn next_seq(&mut self) -> u64 {
        self.seq += 1;
        self.seq
    }

    fn recorded(&self, lag: Span) -> Result<Ts> {
        if lag < Span::ZERO {
            return invalid("Recording lag must be non-negative");
        }
        Ok(self.now + lag)
    }

    fn log(&mut self, op: Op, table: usize, row_id: i64, recorded_at: Ts, row: Vec<Value>) {
        self.events.push(Event {
            event_id: self.events.len() as u64 + 1,
            occurred_at: self.now,
            recorded_at,
            op,
            table,
            row_id,
            row,
        });
    }
}
