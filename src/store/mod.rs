//! What a world *is*, independent of how it was made: the public schema, the event log, typed
//! Parquet I/O, the on-disk full-history format, and leak-free point-in-time snapshots.

pub mod columnar;
pub mod event;
pub mod result;
pub mod schema;
pub mod snapshot;
pub mod world;
