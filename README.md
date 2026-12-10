# simhouse

Synthetic relational-database simulator with leak-free point-in-time snapshots, a typed narrative intervention IR, automated analytical & forecasting eval generation, and a DuckDB time-travel browser.

## Repository Layout

- `src/`, `tests/`, `examples/`, `Cargo.toml` — Rust simulator, causal SCM engine, narrative IR compiler/planner, and `evalgen` CLI (`simhouse`).
- `python/` — PyO3 / `maturin` Python library (`simhouse`) exposing `World`, `Snapshot`, `SnapshotDiff`, and `generate()` with zero-disk Arrow IPC + DuckDB SQL.
- `browser/` — Standalone Python DuckDB time-travel browser (`simhouse-browser`) for inspecting worlds, narrative timelines, and eval tasks.
- `docs/` — Technical paper (`simhouse-paper.pdf`) and Track 1 (Forecast) / Track 2 (Analytical) eval design docs.

## Quickstart

### Python library (`World` & `Snapshot`)

```bash
cd python
uv venv && uv pip install maturin duckdb pyarrow
.venv/bin/maturin develop --release
```

```python
import simhouse

world = simhouse.generate(seed=42, tables=8, days=180.0)
# or: world = simhouse.World.open(".cache/world_14t")

early = world.snapshot(day=60)
late = world.snapshot(day=150)

orders = late.table(late.tables[0])        # in-memory pyarrow.Table (zero disk I/O)
counts = late.sql(f'SELECT COUNT(*) FROM "{late.tables[0]}"')
diff = late.diff(early)                    # per-table inserts/updates/deletes + schema/beat changes

with late.duckdb() as con:                 # UTC DuckDB with all visible tables pre-mounted
    print(con.execute("SHOW TABLES").fetchall())
```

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
