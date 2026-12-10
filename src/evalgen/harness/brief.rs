//! Schema briefings and narrative beat dossiers for agentic task proposal.

use serde_json::{Value as Json, json};

use crate::store::world::World;
use crate::time::Ts;

use super::SnapshotMount;

/// Render the public warehouse schema at the current production snapshot (`anchor`) as compact
/// JSON for an agent.
///
/// Only includes tables present in the current snapshot; never exposes historical snapshot
/// archives, private simulation latents, or post-anchor table launches/drops.
#[must_use]
pub fn schema_brief_json(world: &World, snapshots: &[SnapshotMount]) -> Json {
    let anchor = snapshots.last().map_or(world.manifest.end, |s| s.as_of);
    let visible = world.schema.at(anchor);
    let tables: Vec<Json> = visible
        .tables
        .iter()
        .map(|t| {
            json!({
                "name": t.name,
                "description": t.description,
                "pkey": t.pkey,
                "time_col": t.time_col,
                "foreign_keys": t.foreign_keys,
                "columns": t.columns,
            })
        })
        .collect();

    json!({
        "domain": world.manifest.domain,
        "as_of": anchor.to_iso(),
        "tables": tables,
    })
}

/// Extract the privileged public-named **Beat Dossier** from `world.manifest.config["narrative"]`,
/// filtering to beats that occurred at or before `anchor`.
///
/// Used exclusively by Track 2's Beat-Seeded Author Agent to craft analytical questions whose
/// exact answer quietly requires discovering planted narrative beats. Returns `None` if the world
/// was simulated with `narrative = off`.
#[must_use]
pub fn beat_dossier_json(world: &World, anchor: Ts) -> Option<Json> {
    let narr = world.manifest.config.get("narrative").filter(|n| n.is_object())?;
    let arcs = narr.get("arcs").cloned().unwrap_or_else(|| json!([]));
    let beats_arr = narr.get("beats").and_then(Json::as_array)?;

    let live_tables: std::collections::HashSet<&str> =
        world.schema.tables.iter().filter(|t| t.exists_at(anchor)).map(|t| t.name.as_str()).collect();

    let visible_beats: Vec<Json> = beats_arr
        .iter()
        .filter(|b| {
            let occurred_ok = b
                .get("occurred_at")
                .and_then(Json::as_str)
                .and_then(|s| Ts::parse(s).ok())
                .is_none_or(|ts| ts <= anchor);
            if !occurred_ok {
                return false;
            }
            // Exclude beats whose interventions exclusively target tables already dropped before
            // `anchor` (so proposers only see beats observable in the single-snapshot `main` DB).
            if let Some(ivs) = b.get("interventions").and_then(Json::as_array) {
                let referenced: Vec<&str> = ivs
                    .iter()
                    .flat_map(|iv| {
                        ["table", "from_table", "to_table"]
                            .into_iter()
                            .filter_map(move |k| iv.get(k).and_then(Json::as_str))
                    })
                    .collect();
                if !referenced.is_empty() && referenced.iter().all(|t| !live_tables.contains(t)) {
                    return false;
                }
            }
            true
        })
        .cloned()
        .collect();

    if visible_beats.is_empty() {
        return None;
    }

    Some(json!({
        "arcs": arcs,
        "beats": visible_beats,
    }))
}
