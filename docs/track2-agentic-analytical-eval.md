# Track 2: Agentic Analytical Task Generation & Dataframe Evaluation

## 1. Objective

Automatically compile, audit, calibrate, and evaluate **hard, unambiguous open-ended analytical tasks** over a single agent-safe `simhouse` DuckDB snapshot. Each task pairs:
- A realistic natural-language business KPI question grounded in the simulated company's domain (never naming the hidden data bug or operational trap).
- A **GOLD SQL** query executable strictly against the agent-safe DuckDB snapshot, producing a canonical ground-truth DataFrame (`gold_df`).
- A **loose DataFrame comparator** that grades an evaluated agent's submitted DataFrame against `gold_df`.

Target properties:
1. **Fully answerable** by exploring the agent-safe warehouse (no hidden external knowledge or private columns).
2. **Silent-trap verified**: every task is backed by one or more planted Narrative-IR data traps where naive SQL (`naive_sql`) provably disagrees with `gold_sql` (`compare(gold_df, naive_df) == false`), and composed multi-trap tasks pass per-beat causal ablation.
3. **Unambiguous**: a hinted verifier that knows the discovered data phenomenon reproduces `gold_df` `2/2` times (Solvability Audit).
4. **Non-trivial & calibrated**: empirical panel calibration defaults to the `(0%, 100%)` band (`min_pass_rate = 0.01`, `max_pass_rate = 0.99`), keeping every task that is neither trivially solved (`100%`) nor completely unsolved (`0%`).

Two task styles are compiled under the same DataFrame grading contract (`task_style`):
- `kpi_rollup`: multi-row monthly series or segment breakdowns where a silent trap corrupts the aggregate.
- `investigative`: pure hidden-information 1-row winner queries (e.g., peak month or top segment) verified to have a strictly unique top-1 winner that flips under naive SQL — insensitive to rounding and empty-month conventions.

---

## 2. Architecture: Deterministic Narrative-IR Compiler

Rather than relying on an LLM to invent SQL tasks from scratch, `simhouse` compiles Track 2 tasks **deterministically with 0 LLM calls** directly from `RandomWorldSpec` + `NarrativeTimeline` (`simhouse/src/evalgen/analytical/compiler.rs`):

```text
simhouse generate --narrative planned
  -> RandomWorldSpec + NarrativeTimeline (11+ planted IR interventions)
  -> simhouse propose --kind analytical          (0 LLM calls; default 1 anchor snapshot)
       -> compile_ir_analytical_tasks()          (analytical/compiler.rs)
            - compiles gold_sql + naive_sql per planted silent trap
            - verifies compare(gold_df, naive_df) == false
            - verifies per-beat causal ablation for composed multi-trap KPIs
            - writes evals/analytical/proposals.json
  -> simhouse audit                              (Solvability Audit: hinted blind-repro pass/reject)
       -> writes evals/analytical/audited.json
  -> simhouse calibrate                          (4-model × 3-rollout blind panel, default (0%, 100%))
       -> writes evals/analytical/calibrated.json
```

---

## 3. Silent-Trap IR Primitives (11 Families)

All compiled Track 2 KPIs target silent data traps where a plausible naive SQL query silently returns wrong numbers unless the analyst inspects the tables and distributions:

| # | Narrative-IR Intervention | Silent Trap Mechanism |
|---|---|---|
| 1 | `MigrateTable` | Dual-write overlap / schema cutover across `table_v1` and `table_v2` (requires `UNION` + PK deduplication). |
| 2 | `PlumbingIncident` (`ScaleFactor`) | Temporary unit-scaling bug (e.g., 10× / 100×) over a contiguous date window. |
| 3 | `PlumbingIncident` (`NullOut`) | Temporary column null-out window requiring exclusion or recovery. |
| 4 | `PlumbingIncident` (`LagShift`) | Delayed timestamp ingestion shifting events across period boundaries. |
| 5 | `SpawnCohort` + `CohortActivity` | Synthetic bot/promo cohort burst concentrated on specific accounts/patterns. |
| 6 | `DuplicateBurst` | Exact/near-duplicate row burst injected into a leaf fact table (requires deduplication). |
| 7 | `SignFlipIncident` | Sign inversion (`-x`) on a strictly non-negative numeric column over an incident window. |
| 8 | `SentinelNullIncident` | Sentinel value (`-999` / `-1` / `999999`) written into a strictly non-negative numeric column instead of `NULL`. |
| 9 | `TimezoneOffsetBug` | Auxiliary timestamp column shifted by a timezone offset relative to the primary event timestamp. |
| 10 | `CategoryRename` | Mid-timeline enum/category value rename splitting one logical segment into two strings. |
| 11 | `TestAccountLeak` | Internal/test accounts leaking into production fact tables via recognizable synthetic attributes. |

Multi-trap **composed KPIs** combine 2+ active traps on the same table/metric and are emitted only when every constituent trap passes causal ablation (removing any single fix changes the output DataFrame).

---

## 4. Audit & Calibration Pipeline

### Stage 1: Deterministic Compilation (`simhouse/src/evalgen/analytical/compiler.rs`)
- Executes `gold_sql` and `naive_sql` against a read-only DuckDB connection mounted on the anchor snapshot (`snap_01`).
- Enforces compact, non-empty output (`1 <= rows <= 200`, `1 <= cols <= 10`) and `compare(gold_df, naive_df) == false`.
- Writes `evals/analytical/proposals.json` (`AnalyticalProposalOutcome { model: "deterministic|narrative_ir", tasks }`).

### Stage 2: Solvability Audit (`simhouse/src/evalgen/analytical/audit.rs`)
- Runs a **Hinted Verifier** (`OpenRouterChat` + read-only DuckDB tool) given `question` + a high-level factual hint describing the planted data anomaly (never `gold_sql`).
- Requires `2/2` independent verifier trials to match `gold_df` under the loose comparator.
- Filter-only: tasks that fail `< 2/2` are rejected as-is (the question is never rewritten).

### Stage 3: Multi-Model Blind Calibration Panel (`simhouse/src/evalgen/analytical/solve.rs`)
- Runs a blind multi-model panel (default 4 frontier models × 3 independent rollouts = 12 rollouts/task, 12-turn budget) with **no hints** and read-only DuckDB access.
- Classifies each task against `DifficultyBand` (default `min_pass_rate = 0.01`, `max_pass_rate = 0.99`, i.e. `(0%, 100%)`):
  - `too_easy`: pass rate `> max_pass_rate` (`100%` by default)
  - `calibrated`: `min_pass_rate <= pass_rate <= max_pass_rate` (`(0%, 100%)` by default)
  - `hard`: `0 < pass_rate < min_pass_rate` (active when overriding with a tighter band like `--min-pass-rate 0.25 --max-pass-rate 0.75`)
  - `unsolved`: `0%` pass rate across all panel rollouts

---

## 5. Loose DataFrame Comparator (`simhouse/src/evalgen/analytical/grade.rs`)

Used consistently across IR verification, Solvability Audit, and panel calibration:
1. **Canonicalize**: numeric coercion to `f64`, UTC ISO timestamps, `NULL`/`NaN` equality.
2. **Shape**: exact row count match; `pred` may include extra helper/diagnostic columns as long as `pred_cols >= gold_cols`.
3. **Column-name-agnostic subset alignment**: injective 1-to-1 column matching (`gold_col -> distinct pred_col`) regardless of column order or aliases.
4. **Row comparison**:
   - `ordered = false`: canonical sort over matched columns + cell comparison within `(rtol, atol)`.
   - `ordered = true`: partitions `gold_df` into contiguous tie groups on `order_by_roles`; non-tied groups must preserve exact rank order while tied rows may appear in any order.

---

## 6. CLI Quickstart

```bash
# 1. Generate a 10-table, 240-day world with a planned multi-trap narrative
simhouse generate --out .cache/my_world --tables 10 --days 240 --narrative planned

# 2. Compile Track 2 silent-trap KPIs on a single anchor snapshot (0 LLM calls)
simhouse propose .cache/my_world --kind analytical --count 15

# 3. Run Solvability Audit (hinted reproducibility filter)
simhouse audit .cache/my_world

# 4. Run 4-model × 3-rollout blind calibration panel (defaults to (0%, 100%))
simhouse calibrate .cache/my_world

# 5. Run one task through the real solver harness and stream the full agent trace as JSONL
#    (prompt, assistant turns, tool results, then a final `result` with gold vs submitted)
simhouse run .cache/my_world --task an_001 --llm-model anthropic/claude-sonnet-5.5
```

### Browsing tasks and trying them live

`uv run simhouse-browser --path .cache/my_world --open` adds three tabs for a world:

- **Forecast tasks** — the proposed templates/SQL and their parameters. A *Ground truth at selected time* panel evaluates a task's label query at the timeline's current time, using the warehouse state through `anchor + horizon`, and lists the realized labels. Forecasting models are not run from the browser.
- **Analytical tasks** — the audited (refined) question, gold SQL with a preview of its result on the latest snapshot, calibration pass rates, and the narrative beats each task exercises.
- **Agent runs** — pick an analytical task and a model, then launch `simhouse run` as a subprocess. Events stream into the page live (system/user prompt, each assistant turn, each `sql`/`python` tool call and result, and the final gold-vs-submitted comparison). Traces are persisted to `<world>/evals/runs/<run_id>.jsonl` so earlier runs can be reopened.

The browser looks for the binary via `SIMHOUSE_BIN`, then `simhouse/target/{release,debug}/simhouse`, then `PATH`, and finally falls back to `cargo run --release`. Set the provider API key (e.g. `OPENROUTER_API_KEY`) in the environment before launching the browser.
