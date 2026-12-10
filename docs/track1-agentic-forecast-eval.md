# Track 1: Agentic Forecast Task Generation Over `simhouse` Snapshot Sequences

## 1. Objective

Automatically generate, validate, review, and evaluate **multi-snapshot forecasting tasks** over simulated `simhouse` warehouses. Given a sequence of leak-free point-in-time snapshots $S_{T_1}, S_{T_2}, \dots, S_{T_m}$ of a living database, an agent predicts the future distribution of entity-level target values over horizon $(T_m, T_m + H]$, scored with proper Binned RPS / RPSS against the leak-free entity-history GLM in `hindsight.core`.

This plan incorporates the core design learnings from [`stanford-star/agentic-task-gen`](https://github.com/stanford-star/agentic-task-gen) — specifically its **fail-fast ordered verification harness**, **Spearman novelty deduplication**, **bootstrap-CI learnability gating**, **3-phase diversity-steered proposer loop**, and **context-isolated independent reviewer agent** — adapted for `simhouse`'s living, multi-snapshot worlds.

Because `simhouse` point-in-time snapshots (`simhouse/src/store/snapshot.rs`) are **leak-free by construction** (replaying only `recorded_at <= as_of`, excluding future tables/rows/restatements and private latents), RelBench-style post-hoc leakage checks (`label_window`, `without_rows_at`, `remove_columns`, `LEAKAGE_SCORE`) are unnecessary and omitted.

### Producer / Consumer Boundary

`simhouse` (Rust) is the **producer** of worlds, snapshot sequences, and mechanically + semantically approved evaluation tasks; `hindsight` (Python) is the **consumer** that runs agent harnesses, proper scoring, bootstrap learnability curation, RL training, and Modal evals (eventually replacing `the-join` entirely).

```text
simhouse (Rust)                            hindsight (Python)
──────────────────────────────────────     ────────────────────────────────────────
RandomWorldSpec + NarrativeTimeline        Loads world bundle (read-only)
  -> simulate events                         -> EpisodeSpec + SnapshotSequence
  -> materialize snapshots/snap_01..m        -> ForecastRunner (sql+logits, python+submit)
  -> beat-anchored window selection          -> hindsight.core (bins, GLM, RPSS grading)
  -> 3-phase Proposer + fail-fast harness    -> Bootstrap-CI learnability curation
  -> Context-isolated Reviewer Agent         -> Modal distributed eval / RL / W&B
  -> write evals/forecast/tasks.json
     + evals/forecast/truth/*.parquet
```

---

## 2. Why Multi-Snapshot Forecasting Matters

Exposing a **snapshot sequence** $S_{T_1..T_m}$ rather than a single static snapshot tests operational foresight unique to living warehouses:
- Retroactive restatements and chargebacks (`LifecycleOp::RestateRecent`) visible only by diffing snapshots.
- Ingestion lag curves (`recorded_at` vs. `occurred_at`) and temporary `PlumbingIncident` delays/unit bugs.
- Advance notices (`scheduled_*` / `*_effective_at`) and SCD-2 entity state transitions.
- Live schema evolution (`LaunchTable`, `DeprecateTable`, `MigrateTable` with dual-write overlap).

---

## 3. On-Disk World Bundle Contract (`simhouse` → `hindsight`)

Every `simhouse` world with generated evaluations is a self-contained directory:

```text
world_dir/
  manifest.json                  # private world metadata, NarrativeTimeline, stats
  schema.json                    # full world schema
  events.parquet                 # private full event log
  snapshots/                     # agent-safe point-in-time snapshots (no future data)
    snap_01/                     # as_of = T_1 (schema.json, snapshot.json, *.parquet)
    ...
    snap_m/                      # as_of = T_m
  evals/
    forecast/
      tasks.json                 # approved ForecastTaskSpec list
      truth/
        <task_id>.parquet        # settled ground-truth (timestamp, entity_id, target)
      reviews/
        <task_id>.json           # independent reviewer verdict (approve/revise/reject)
      reports/
        <task_id>.json           # harness check report (label stats, leakage, novelty)
    analytical/                  # Track 2 (see docs/track2-agentic-analytical-eval.md)
      tasks.json
      gold/
```

### 3.1 Multi-Snapshot DuckDB Mounting Convention (Shared by `simhouse` & `hindsight`)

Given a task's `snapshot_ids = ["snap_01", ..., "snap_m"]`:
- Mount each snapshot $k$ as a read-only DuckDB schema: `snap_01.<table>`, ..., `snap_m.<table>`.
- Alias `main.<table>` to `snap_m.<table>` (the anchor snapshot $S_{T_m}$) so single-snapshot queries work unmodified.
- Expose `_snapshots(snap_id VARCHAR, as_of TIMESTAMPTZ, schema_name VARCHAR)`, `timestamps(timestamp)`, and `_task_entities`.

**Leakage invariant**: Only snapshots with `as_of <= anchor` are ever mounted in the agent session.

### 3.2 `evals/forecast/tasks.json` Schema

```json
{
  "version": 1,
  "world_id": "seed_001",
  "tasks": [
    {
      "task_id": "fc_001",
      "name": "accounts-order-count-30d",
      "kind": "forecast",
      "task_type": "regression",
      "description": "For each account active in the prior 30 days, predict its completed order count in (T, T + 30 days].",
      "entity_table": "dim_accounts",
      "entity_col": "account_id",
      "target_col": "order_count",
      "time_col": "date",
      "timedelta": "30 days 00:00:00",
      "horizon_days": 30.0,
      "sql": "WITH anchor_times AS (SELECT timestamp AS ts FROM timestamps) ... SELECT ts AS date, account_id, COALESCE(cnt, 0) AS order_count FROM ...",
      "validated_rows": 180,
      "truth_file": "truth/fc_001.parquet",
      "anchor_beat_ids": ["beat_2"],
      "tags": ["post_foreshadowing", "mid_migration"]
    }
  ]
}
```

---

## 4. `simhouse` (Rust) Generation, Verification & Review Pipeline

All generation lives inside `simhouse/src/evalgen/` and is invoked via `simhouse generate --with-evals` or `simhouse evals <world_dir>`.

### Shared Rust Infrastructure (`simhouse/src/evalgen/`)
- **Single-pass multi-snapshot materializer** (`simhouse/src/store/snapshot.rs`): materialize `snap_01..snap_m` (plus settled future snapshots) in one scan over `events`.
- **Read-only DuckDB runner** (`simhouse/src/evalgen/harness/sql.rs`): thin wrapper around the `duckdb` Rust crate (`features = ["bundled"]`) mounting `snap_01..snap_m` + `main` + `_snapshots` with single-statement read-only `SELECT`/`WITH` enforcement and row/char/time limits.
- **Multi-turn tool-calling LLM loop** (`simhouse/src/llm.rs`): extend `OpenRouterChat` (`ureq` + `ReasoningEffort` + `DiskCache`) with `complete_with_tools(...)` for `sql(query)` exploration.

### Stage 1: Beat-Anchored Window Selection (`simhouse/src/evalgen/forecast/windows.rs`)
Inspect `NarrativeTimeline` directly in memory to place candidate `(snapshot_times, anchor T_m, horizon H)` tuples:
- **Post-foreshadowing / pre-crisis**: $T_m$ between `BeatKind::Foreshadowing` and `Crisis`/`Aftermath`, with $(T_m, T_m + H]$ spanning the shock.
- **Mid-incident**: $T_m$ during a `PlumbingIncident` so recent rows in `snap_m` show lag, null spikes, or scaling anomalies relative to `snap_{m-1}`.
- **Mid-migration**: $T_m$ during a `MigrateTable` dual-write overlap or right after `from_table` freezes.
- **Stationary control**: 1–2 windows outside active beats.

Materialize $m \in [4, 8]$ historical snapshots ending at $T_m$, plus a private settled snapshot at $T_m + H + \text{settle\_buffer}$ for ground-truth computation.

### Stage 2: 3-Phase Diversity-Steered Proposer (`simhouse/src/evalgen/forecast/proposer.rs`)
Mirroring `agentic-task-gen/generate.md`, run the proposer in three structured phases:
1. **Phase 1 — Understand the warehouse**: query `snap_01..snap_m` to summarize table roles, FK paths, time spans/gaps, entity activity rates, schema migrations, and potentially leaky/mutable columns.
2. **Phase 2 — Ideate a diverse backlog**: generate a prioritized backlog spread across:
   - **Entity tables**: every PK table with meaningful activity.
   - **Label sources**: direct child tables and multi-hop joins.
   - **Label families**: churn/inactivity, specific event existence, counts, sums/means, rates/ratios, aggregate thresholds, extremes, variety (distinct counts), novelty (first-time partner/category), repeat (same as last time), trend (next window vs. previous), cohort rank at $T$, time-to-next-event, share of total.
   - **Horizons & cohorts**: short/medium/long relative to inter-event gaps; recently active, all existing, new, dormant (reactivation), and active-in-window cohorts.
   - **Regimes**: balanced, rare events (1–10% positives), heavy-tailed/zero-inflated, cold start.
3. **Phase 3 — Propose → Harness → Revise → Review loop**:
   - Pop next idea, write candidate SQL, run the fail-fast harness (`Stage 3`).
   - On **discard**, read the prefixed failure reason (`<check_name>: ...`) and revise up to **max 3 attempts per idea** (never gaming a check by dropping entities that legitimately fail).
   - On **keep**, hand off to the fresh Independent Reviewer (`Stage 4`).
   - **Diversity steering**: every 5 evaluations, inspect approved/rejected counts and steer upcoming ideas toward under-represented entity tables, label families, and beat archetypes.
   - **Stopping rule**: stop once the target number of approved tasks is reached, or after **2 consecutive dry rounds of 5 fresh ideas** with zero approvals.

### Stage 3: Fail-Fast Ordered Verification Harness (`simhouse/src/evalgen/forecast/checks.rs`)
Run checks strictly in **cheapest-first order**, stopping at the first failure and returning `<check_name>: <reason>` (no post-hoc leakage checks needed because `simhouse` snapshots are leak-free by construction):

| Order | Check | Rule (adapted from `agentic-task-gen`) |
|---|---|---|
| 1 | `manifest` | Valid keys, kebab-case name, valid `subtype` (`binary`/`count`/`bounded`/`nonnegative`/`real`), fixed-unit `horizon_days`. |
| 2 | `splits` | Materializes $\ge 3$ pre-anchor historical windows $W_j = (T_m - jH, T_m - (j-1)H]$ plus the anchor eval window $(T_m, T_m + H]$; respects `MAX_TRAIN_TIMESTAMPS`. |
| 3 | `output` | Exact 3 output columns `(time_col, entity_col, target_col)`, zero `NULL`s, finite numbers (`0`/`1` BIGINT for binary), every `entity_id` exists in `entity_table` at $S_{T_m}$, unique `(timestamp, entity_id)` rows. |
| 4 | `split_sizes` | Enough rows per split ($\ge 50$ eligible entities at anchor; $\ge 20$ per historical window) and enough non-majority labels ($\ge 5$ minority labels per split; binary positive rate in $[0.05, 0.95]$; multi-bin $\ge 3$ distinct bins, max bin mass $\le 85\%$). |
| 5 | `timestamp_independence` | When `label_sql` evaluates multiple historical windows in one query, running timestamps **together** vs. **individually** produces identical labels (catches unpartitioned window functions or cross-timestamp normalizations). |
| 6 | `novelty` | Against every already-kept task on the same `entity_table`, if shared `(timestamp, entity)` overlap $\ge 0.50$ and $|\rho_{\text{Spearman}}| \ge 0.95$, reject as near-duplicate. |

### Stage 4: Context-Isolated Independent Reviewer (`simhouse/src/evalgen/forecast/reviewer.rs`)
Because the harness checks mechanics rather than meaning, every task passing Stage 3 is sent to a **fresh `OpenRouterChat` session with zero proposer context** (never sees proposer notes, scratch, or intent — only the task manifest, materialized labels, harness report, snapshots, and already-kept tasks).

The reviewer queries the data directly and judges 4 semantic criteria:
1. **Description fidelity**: Does the description state *exactly* what the SQL computes (cohort, label, direction, window, units, settlement)? Verified against real label rows, not just SQL text.
2. **Domain meaning**: Are sentinels/nulls mistakenly counted as real values? Are labels trivially determined by cohort membership or the calendar?
3. **Semantic novelty**: Is it a restatement, rescaling, inversion, or slightly re-windowed copy of an already-kept task?
4. **Usefulness**: Would a domain practitioner care, and is the signal plausibly relational/operational rather than ID/calendar artifacts?

Returns structured JSON to `evals/forecast/reviews/<task_id>.json`:
- `approve` → counts toward target.
- `revise` → returns concrete `suggestions` to the proposer (counts toward the 3-revision cap; revised version goes to a brand-new reviewer).
- `reject` → final; delete candidate and record reason.

---

## 5. `hindsight` (Python) Consumption, Learnability Curation & Evaluation

`hindsight` consumes `simhouse` world bundles as read-only datasets:

1. **Loader (`src/hindsight/data/simhouse.py`)**:
   - Loads `evals/forecast/tasks.json` + `snapshots/` into `EpisodeSpec` (extended with `snapshot_paths: Mapping[str, Path]` for `snap_01..snap_m`).
   - Fits `BinSpec` (`hindsight.core.bins`) and the leak-free entity-history GLM (`hindsight.core.glm`) strictly on pre-anchor history.
2. **Multi-snapshot harness support**:
   - Update `SqlToolsProvider` (`src/hindsight/harness/tools/sql.py`) and `PythonToolsProvider` (`src/hindsight/harness/tools/python.py`) to mount `snap_01..snap_m` + `main` + `_snapshots`.
   - Existing `ForecastRunner`, `LogitReadout`, `SubmitReadout`, paired turn checkpoints, and `hindsight.modal_app` work out of the box.
3. **Bootstrap-CI Learnability Curation (`src/hindsight/taskgen/learnability.py`)**:
   - Adopting `agentic-task-gen`'s statistical learnability check: fit a relational/snapshot-diff predictor (LightGBM / XGBoost over 2-hop FK + snapshot-diff features) strictly on pre-anchor history and score against the best baseline (climatology + entity-history GLM).
   - **Bootstrap CI gate**: run 200 bootstrap resamples over scored rows; require the **95% CI of lift (RPSS / AUROC / $R^2$)** to lie **strictly above 0**.
   - Reject tasks where `glm_nrps < 0.03` (already solved by entity history alone).

---

## 6. Execution Plan

### Milestone 1: Shared `simhouse` Evalgen Core (Rust)
- [ ] Add single-pass multi-snapshot materialization (`materialize_snapshots`) in `simhouse/src/store/snapshot.rs`.
- [ ] Add `duckdb` crate (`bundled`) and read-only multi-snapshot query runner in `simhouse/src/evalgen/harness/sql.rs`.
- [ ] Extend `simhouse/src/llm.rs` with a multi-turn `complete_with_tools(...)` loop + disk caching.

### Milestone 2: `simhouse` Forecast Proposer, Fail-Fast Checks & Independent Reviewer (Rust)
- [ ] Implement `simhouse/src/evalgen/forecast/windows.rs` (beat-anchored window & snapshot cadence selection).
- [ ] Implement `simhouse/src/evalgen/forecast/checks.rs`: all 6 ordered checks (`manifest`, `splits`, `output`, `split_sizes`, `timestamp_independence`, Spearman `novelty`).
- [ ] Implement `simhouse/src/evalgen/forecast/proposer.rs` (3-phase understand → ideate → propose/revise loop with 3-revision cap and diversity steering).
- [ ] Implement `simhouse/src/evalgen/forecast/reviewer.rs` (context-isolated fresh reviewer agent outputting `approve`/`revise`/`reject`).
- [ ] Wire `--with-evals` into `simhouse generate` / `generate-many` and add `simhouse evals <world_dir>` CLI subcommand.
- [ ] Rust integration tests in `simhouse/tests/evalgen_forecast.rs` testing `output`, `split_sizes`, `timestamp_independence`, and Spearman `novelty` on synthetic candidate SQL queries.

### Milestone 3: `hindsight` Consumer, Bootstrap Learnability Screen & Eval (Python)
- [ ] Add `src/hindsight/data/simhouse.py` to load `simhouse` world bundles into `EpisodeSpec`.
- [ ] Extend `SqlToolsProvider` and `PythonToolsProvider` to mount `snap_01..snap_m` + `_snapshots`.
- [ ] Implement bootstrap-CI learnability curation script in `hindsight`.
- [ ] Run pilot generation + eval across 5–10 `simhouse` worlds on Modal (`sql+logits` and `python+submit`, turn checkpoints `2,4,8`) and compare `Named` vs. `Neutral` views.

---

## 7. Success Metrics

- **Generation yield**: $\ge 30\%$ of proposed ideas pass all 6 mechanical checks + independent semantic review with zero human edits.
- **Learnability headroom**: 95% bootstrap CI of relational/snapshot-diff probe lift strictly $> 0$ above the leak-free GLM, with mean probe `rpss` $\ge +0.10$.
- **Diversity & turn scaling**: Broad coverage across entity tables and label families, with monotonic frontier RPSS scaling across `t=0` < `t=2` < `t=4` < `t=8`.
