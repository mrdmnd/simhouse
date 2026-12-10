//! Command-line interface: world commands (`generate`, `generate-many`, `snapshot`, `info`) and
//! evaluation commands (`evalgen`, `run`).

mod evalgen;
mod world;

use clap::{Parser, Subcommand};

use simhouse::Result;
use simhouse::time::Ts;

#[derive(Parser)]
#[command(name = "simhouse", about = "Causal relational world simulator with point-in-time snapshots")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Simulate a new world.
    Generate(world::GenerateArgs),
    /// Simulate many worlds in parallel (one seed per task), with snapshots.
    GenerateMany(world::GenerateManyArgs),
    /// Materialize a point-in-time snapshot.
    Snapshot(world::SnapshotArgs),
    /// Generate, audit, and calibrate evaluation tasks for a world.
    Evalgen(evalgen::EvalgenArgs),
    /// Run one blind solver rollout of an analytical task, streaming the agent transcript as JSONL.
    Run(evalgen::RunArgs),
    /// Summarize a world.
    Info(world::InfoArgs),
}

fn parse_time(text: &str) -> std::result::Result<Ts, String> {
    Ts::parse(text).map_err(|e| e.to_string())
}

/// Parse the command line and run the chosen command.
pub fn run() -> Result<()> {
    match Cli::parse().command {
        Command::Generate(args) => world::cmd_generate(&args),
        Command::GenerateMany(args) => world::cmd_generate_many(args),
        Command::Snapshot(args) => world::cmd_snapshot(&args),
        Command::Info(args) => world::cmd_info(&args),
        Command::Evalgen(args) => evalgen::cmd_evalgen(&args),
        Command::Run(args) => evalgen::cmd_run(&args),
    }
}
