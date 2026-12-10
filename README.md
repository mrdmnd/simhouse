# simhouse

Synthetic relational-database simulator with leak-free point-in-time snapshots, a typed narrative intervention IR, automated analytical & forecasting eval generation, and a DuckDB time-travel browser.

## Repository Layout

- `src/`, `tests/`, `examples/`, `Cargo.toml` — Rust simulator, causal SCM engine, narrative IR compiler/planner, and `evalgen` CLI (`simhouse`).
- `browser/` — Standalone Python DuckDB time-travel browser (`simhouse-browser`) for inspecting worlds, narrative timelines, and eval tasks.
- `docs/` — Technical paper (`simhouse-paper.pdf`) and Track 1 (Forecast) / Track 2 (Analytical) eval design docs.

## Quickstart

### Build & test the Rust crate

```bash
cargo build --release
cargo test
```

### Generate a world & compile analytical tasks

```bash
./target/release/simhouse generate --out .cache/world_14t --tables 14 --days 240 --seed 42 --narrative planned
./target/release/simhouse evalgen analytical --world .cache/world_14t --anchor-frac 0.95
```

### Run the DuckDB time-travel browser

```bash
cd browser
uv sync --dev
uv run simhouse-browser --root ../.cache
```
