//! World commands: `generate`, `generate-many`, `snapshot`, `info`.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::time::Instant;

use clap::Args;

use simhouse::batch::{BatchOptions, generate_many};
use simhouse::error::invalid;
use simhouse::generate::{GenerateOptions, default_start, generate};
use simhouse::llm::{OpenRouterChat, has_api_key};
use simhouse::naming::{LlmNamer, NameMode, Namer, default_cache_dir};
use simhouse::narrative::{
    LlmNarrativePlanner, NarrativeMode, NarrativePlanner, default_narrative_cache_dir,
};
use simhouse::store::schema::Value;
use simhouse::store::snapshot::{materialize_snapshot, replay};
use simhouse::store::world::{World, write_world};
use simhouse::time::{Span, Ts};
use simhouse::{Error, Result};

use super::parse_time;

#[derive(Clone, Debug)]
struct Seeds(Vec<u64>);

/// Seeds as `7`, `0..100` (end exclusive), or `1,5,9`.
fn parse_seeds(text: &str) -> std::result::Result<Seeds, String> {
    let int = |s: &str| s.trim().parse::<u64>().map_err(|e| format!("bad seed {s:?}: {e}"));
    if let Some((low, high)) = text.split_once("..") {
        let (low, high) = (int(low)?, int(high)?);
        if low >= high {
            return Err(format!("empty seed range {text}"));
        }
        return Ok(Seeds((low..high).collect()));
    }
    text.split(',').map(int).collect::<std::result::Result<_, _>>().map(Seeds)
}

/// Options shared by `generate` and `generate-many`.
#[derive(Args)]
struct WorldArgs {
    /// Number of tables to sample (default: sampled from warehouse prior).
    #[arg(long)]
    tables: Option<usize>,
    /// `OpenRouter` model slug for schema naming and planned narrative (default: $`SIMHOUSE_LLM_MODEL`
    /// or openai/gpt-6-luna). LLM naming activates automatically when set or when $`OPENROUTER_API_KEY`
    /// is present in the environment.
    #[arg(long)]
    llm_model: Option<String>,
    /// Narrative distribution-shift mode (off, planned).
    #[arg(long, value_enum, default_value_t = NarrativeMode::Off)]
    narrative: NarrativeMode,
    /// Simulation start timestamp (ISO-8601 UTC).
    #[arg(long, value_parser = parse_time)]
    start: Option<Ts>,
    /// Number of days to simulate.
    #[arg(long, default_value_t = 365.0)]
    days: f64,
    #[arg(long)]
    overwrite: bool,
}

struct LlmClients {
    namer: Option<LlmNamer<OpenRouterChat>>,
    planner: Option<LlmNarrativePlanner<OpenRouterChat>>,
}

impl WorldArgs {
    fn build_clients(&self) -> Result<LlmClients> {
        let use_llm_naming = self.llm_model.is_some() || has_api_key();
        let namer = if use_llm_naming {
            Some(LlmNamer::new(OpenRouterChat::new(self.llm_model.clone())?, Some(default_cache_dir())))
        } else {
            None
        };
        let planner = if self.narrative == NarrativeMode::Planned {
            Some(LlmNarrativePlanner::new(
                OpenRouterChat::new(self.llm_model.clone())?,
                Some(default_narrative_cache_dir()),
            ))
        } else {
            None
        };
        Ok(LlmClients { namer, planner })
    }

    fn generate_options<'a>(&self, clients: &'a LlmClients) -> GenerateOptions<'a> {
        GenerateOptions {
            n_tables: self.tables,
            prior: None,
            namer: clients.namer.as_ref().map(|n| n as &dyn Namer),
            names: if clients.namer.is_some() { NameMode::Named } else { NameMode::Neutral },
            narrative_mode: self.narrative,
            narrative_planner: clients.planner.as_ref().map(|p| p as &dyn NarrativePlanner),
            narrative_timeline: None,
            start: self.start(),
            days: self.days,
        }
    }

    fn start(&self) -> Ts {
        self.start.unwrap_or_else(default_start)
    }
}

#[derive(Args)]
pub(super) struct GenerateArgs {
    #[arg(long)]
    seed: u64,
    #[arg(long)]
    out: PathBuf,
    #[command(flatten)]
    world: WorldArgs,
}

#[derive(Args)]
pub(super) struct GenerateManyArgs {
    /// `7`, `0..100` (end exclusive), or `1,5,9`.
    #[arg(long, value_parser = parse_seeds)]
    seeds: Seeds,
    /// Output root: `worlds/`, `snapshots/`, `batch.json`.
    #[arg(long)]
    out: PathBuf,
    #[command(flatten)]
    world: WorldArgs,
    /// Snapshot every world as of this time (repeatable).
    #[arg(long = "snapshot-at", value_parser = parse_time)]
    snapshot_at: Vec<Ts>,
    /// Also snapshot every N days after the start (up to the end).
    #[arg(long)]
    snapshot_every_days: Option<f64>,
    /// Worker threads (default: all cores).
    #[arg(long)]
    jobs: Option<usize>,
}

#[derive(Args)]
pub(super) struct SnapshotArgs {
    world: PathBuf,
    /// The database as it was at this time.
    #[arg(long, value_parser = parse_time)]
    at: Ts,
    #[arg(long)]
    out: PathBuf,
    #[arg(long)]
    overwrite: bool,
}

#[derive(Args)]
pub(super) struct InfoArgs {
    world: PathBuf,
    #[arg(long, value_parser = parse_time)]
    at: Option<Ts>,
}

pub(super) fn cmd_generate(args: &GenerateArgs) -> Result<()> {
    let clients = args.world.build_clients()?;
    let options = args.world.generate_options(&clients);
    let result = generate(args.seed, &options)?;
    let world = write_world(&result, &args.out, args.world.overwrite)?;
    println!(
        "Wrote {} events ({}/{}, {} tables) to {}",
        world.manifest.n_events,
        result.generator,
        result.domain(),
        result.schema.tables.len(),
        world.path.display()
    );
    if let Some(naming) = result.config.get("naming").filter(|n| !n.is_null()) {
        let c = &naming["consistency"];
        println!(
            "Naming: hint={} blind-check accuracy={:.2} coverage={:.2} over {} effects, {} attempt(s)",
            naming["hint"],
            c["accuracy"].as_f64().unwrap_or(f64::NAN),
            c["coverage"].as_f64().unwrap_or(f64::NAN),
            c["n_pairs"],
            naming["attempts"],
        );
    }
    if let Some(narr) = result.config.get("narrative").filter(|n| !n.is_null()) {
        let beats = narr["beats"].as_array().map_or(0, Vec::len);
        let stats = &narr["stats"];
        println!(
            "Narrative: mode={} model={} beats={} (fired={}, cohort_rows={}, bursts={}, lifecycle={}, corrections={}, launched={}, deprecated={}, dropped={})",
            narr["mode"],
            narr["model"],
            beats,
            stats["beats_fired"],
            stats["cohort_rows_spawned"],
            stats["burst_rows_emitted"],
            stats["lifecycle_mutations"],
            stats["corrections_applied"],
            stats["tables_launched"],
            stats["tables_deprecated"],
            stats["tables_dropped"],
        );
    }
    Ok(())
}

pub(super) fn cmd_generate_many(args: GenerateManyArgs) -> Result<()> {
    let seeds = args.seeds.0;
    let start = args.world.start();
    let mut snapshots = args.snapshot_at;
    if let Some(every) = args.snapshot_every_days {
        if !(every.is_finite() && every > 0.0) {
            return invalid("--snapshot-every-days must be positive");
        }
        let end = start.plus_days(args.world.days);
        let step = Span::days(every);
        let mut at = start + step;
        while at <= end {
            snapshots.push(at);
            at = at + step;
        }
    }
    snapshots.sort_unstable();
    snapshots.dedup();
    let clients = args.world.build_clients()?;
    let options = BatchOptions {
        generate: args.world.generate_options(&clients),
        snapshots,
        overwrite: args.world.overwrite,
        jobs: args.jobs,
    };
    let total = seeds.len();
    let began = Instant::now();
    let outcomes = generate_many(&seeds, &args.out, &options, |done, outcome| {
        match (&outcome.summary, &outcome.error) {
            (Some(s), _) => eprintln!(
                "[{done}/{total}] seed {}: {} events, {} tables ({}) in {:.2}s",
                outcome.seed, s.n_events, s.n_tables, s.domain, s.seconds
            ),
            (None, error) => eprintln!(
                "[{done}/{total}] seed {} FAILED: {}",
                outcome.seed,
                error.as_deref().unwrap_or("?")
            ),
        }
    })?;
    let elapsed = began.elapsed().as_secs_f64();
    let events: usize = outcomes.iter().filter_map(|o| o.summary.as_ref()).map(|s| s.n_events).sum();
    let failed = outcomes.iter().filter(|o| o.error.is_some()).count();
    println!(
        "{} worlds, {events} events in {elapsed:.1}s ({:.2} M events/s); {failed} failed; index at {}",
        total - failed,
        events as f64 / elapsed / 1e6,
        args.out.join("batch.json").display()
    );
    if failed > 0 {
        return Err(Error::Invalid(format!("{failed} of {total} seeds failed")));
    }
    Ok(())
}

pub(super) fn cmd_snapshot(args: &SnapshotArgs) -> Result<()> {
    let world = World::open(&args.world)?;
    let out = materialize_snapshot(&world, args.at, &args.out, args.overwrite)?;
    println!("Wrote snapshot as of {} to {}", args.at, out.display());
    Ok(())
}

pub(super) fn cmd_info(args: &InfoArgs) -> Result<()> {
    let world = World::open(&args.world)?;
    let m = &world.manifest;
    println!("generator={} domain={} seed={} start={} end={}", m.generator, m.domain, m.seed, m.start, m.end);
    let events = world.read_events()?;
    let mut ops: BTreeMap<&str, usize> = BTreeMap::new();
    for e in &events {
        *ops.entry(e.op.as_str()).or_default() += 1;
    }
    let ops: Vec<String> = ops.iter().map(|(op, n)| format!("{op}={n}")).collect();
    println!("events: {}", ops.join(", "));
    let late = events.iter().filter(|e| e.recorded_at > e.occurred_at).count();
    let effective_cols: Vec<Vec<usize>> = world
        .schema
        .tables
        .iter()
        .map(|t| (0..t.columns.len()).filter_map(|c| t.announcement_indices(c).map(|(_, e)| e)).collect())
        .collect();
    let mut previous: HashMap<(usize, i64), &[Value]> = HashMap::new();
    let mut announced = 0;
    for e in &events {
        let before = previous.insert((e.table, e.row_id), &e.row);
        announced += effective_cols[e.table]
            .iter()
            .filter(|&&c| e.row[c] != Value::Null && before.is_none_or(|b| b[c] != e.row[c]))
            .count();
    }
    println!("recorded_late={late} announcements={announced}");
    let at = args.at.unwrap_or_else(|| world.end());
    for (table, rows) in world.schema.tables.iter().zip(replay(&events, &world.schema, at)) {
        println!("  {:<24} {:>8} rows at {at}", table.name, rows.len());
    }
    if let Some(narr) = m.config.get("narrative").filter(|n| !n.is_null())
        && let Some(beats) = narr["beats"].as_array()
        && !beats.is_empty()
    {
        println!("narrative ({}, {} beat(s)):", narr["mode"].as_str().unwrap_or("?"), beats.len());
        for beat in beats {
            println!(
                "  day {:>5.1} [{}] {}: {}",
                beat["day"].as_f64().unwrap_or(0.0),
                beat["kind"].as_str().unwrap_or("?"),
                beat["title"].as_str().unwrap_or("?"),
                beat["description"].as_str().unwrap_or(""),
            );
        }
    }
    Ok(())
}
