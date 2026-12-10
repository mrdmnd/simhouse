//! Agent-safe point-in-time snapshots on disk: discovery and single-pass materialization.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value as Json;

use crate::error::{Error, Result};
use crate::store::snapshot::materialize_events;
use crate::store::world::World;
use crate::time::Ts;

/// One materialized, agent-safe point-in-time snapshot mounted into `DuckDB` as schema `snap_id`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotMount {
    pub snap_id: String,
    pub as_of: Ts,
    pub dir: PathBuf,
}

/// Discover pre-materialized snapshots under `<world_dir>/snapshots/*` (sorted by `as_of`).
pub fn discover_snapshots(world_dir: &Path) -> Result<Vec<SnapshotMount>> {
    let snap_root = world_dir.join("snapshots");
    if !snap_root.is_dir() {
        return Ok(Vec::new());
    }
    let mut mounts = Vec::new();
    for entry in fs::read_dir(&snap_root)? {
        let entry = entry?;
        let path = entry.path();
        let meta_path = path.join("snapshot.json");
        if !path.is_dir() || !meta_path.is_file() {
            continue;
        }
        let meta: Json = serde_json::from_str(&fs::read_to_string(&meta_path)?)?;
        let Some(as_of_str) = meta.get("as_of").and_then(Json::as_str) else {
            return Err(Error::EvalGen(format!("snapshot metadata {} missing 'as_of'", meta_path.display())));
        };
        let as_of = Ts::parse(as_of_str)?;
        let raw_name = entry.file_name().to_string_lossy().into_owned();
        mounts.push(SnapshotMount { snap_id: sanitize_schema_id(&raw_name), as_of, dir: path });
    }
    mounts.sort_by_key(|m| m.as_of);
    // Ensure unique schema identifiers (`snap_01`, `snap_02`, ... if names collide or aren't SQL-safe).
    for (idx, mount) in mounts.iter_mut().enumerate() {
        if mount.snap_id.is_empty() {
            mount.snap_id = format!("snap_{:02}", idx + 1);
        }
    }
    Ok(mounts)
}

/// Materialize an ordered sequence of point-in-time snapshots for `world` in a single read of
/// `events.parquet`, writing `snap_01/`, `snap_02/`, ... under `out_dir`.
pub fn materialize_snapshot_sequence(
    world: &World,
    times: &[Ts],
    out_dir: &Path,
    overwrite: bool,
) -> Result<Vec<SnapshotMount>> {
    if times.is_empty() {
        return Err(Error::EvalGen("snapshot sequence must contain at least one timestamp".to_owned()));
    }
    let mut sorted: Vec<Ts> = times.to_vec();
    sorted.sort();
    sorted.dedup();

    let events = world.read_events()?;
    fs::create_dir_all(out_dir)?;
    let mut mounts = Vec::with_capacity(sorted.len());
    for (idx, &as_of) in sorted.iter().enumerate() {
        let snap_id = format!("snap_{:02}", idx + 1);
        let dir = out_dir.join(&snap_id);
        materialize_events(&events, &world.schema, as_of, &dir, overwrite)?;
        mounts.push(SnapshotMount { snap_id, as_of, dir });
    }
    Ok(mounts)
}

fn sanitize_schema_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for (i, ch) in raw.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if i == 0 && ch.is_ascii_digit() {
                out.push_str("snap_");
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('_');
        }
    }
    out
}
