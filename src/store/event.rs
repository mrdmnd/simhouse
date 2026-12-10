//! The append-only event log: every database mutation is an [`Event`] carrying the full
//! post-image of one row, stamped with two times:
//!
//! - `occurred_at`: when the change happened in the simulated world. Always the engine's `now`,
//!   so the log is in causal order: an event can only depend on events that occurred earlier.
//! - `recorded_at`: when the database learned about it (`>= occurred_at`; later for late
//!   arrivals).
//!
//! There is no separate "effective" time. A change takes effect when it occurs. Corrections
//! (refunds, restatements) are ordinary changes made at the time of the correction.
//!
//! Leakage invariant: an event is never recorded before the row's previous event, so each row's
//! events are recorded in the order they occurred, and the rows known at any time are each a
//! true past state of that row.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{Result, invalid};
use crate::store::schema::Value;
use crate::time::Ts;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Op {
    Insert,
    Update,
    Delete,
}

impl Op {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Op::Insert => "insert",
            Op::Update => "update",
            Op::Delete => "delete",
        }
    }

    pub fn parse(text: &str) -> Result<Op> {
        match text {
            "insert" => Ok(Op::Insert),
            "update" => Ok(Op::Update),
            "delete" => Ok(Op::Delete),
            other => invalid(format!("Unknown op {other:?}")),
        }
    }
}

impl fmt::Display for Op {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One row version. `table` indexes the schema; `row` is aligned with that table's columns (for
/// a delete, the last state of the row).
#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub event_id: u64,
    pub occurred_at: Ts,
    pub recorded_at: Ts,
    pub op: Op,
    pub table: usize,
    pub row_id: i64,
    pub row: Vec<Value>,
}
