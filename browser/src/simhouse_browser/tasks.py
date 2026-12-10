"""Evaluation-task catalog for the simhouse browser.

Reads the files `simhouse propose / audit / calibrate` write under `<world>/evals/` and presents
them as two normalized task lists:

- **Forecast** (Track 1) tasks, from `evals/forecast/proposals.json`. Both the older
  `eligibility_sql` + `label_sql` layout and the newer single anchor-parameterized `sql` template
  are understood.
- **Analytical** (Track 2) tasks, from `evals/analytical/proposals.json`, merged with the
  Solvability Audit (`audited.json`) and the blind-panel calibration (`calibrated.json`).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb

from simhouse_browser.backend import _json_value
from simhouse_browser.sql import connect, ident, literal, parquet

JsonObject = dict[str, Any]

_EVALS_DIR = "evals"
_GOLD_PREVIEW_ROWS = 100


class TaskCatalogError(ValueError):
    """Raised for malformed task files or unknown task ids."""


def evals_dir(world_path: Path) -> Path:
    return world_path / _EVALS_DIR


def _read_json_object(path: Path) -> JsonObject | None:
    """Return the parsed JSON object at `path`, or `None` if the file does not exist."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TaskCatalogError(f"Could not read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise TaskCatalogError(f"{path} must contain a JSON object")
    return data


def _object_list(value: object) -> list[JsonObject]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _str_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


# ---------------------------------------------------------------------------------------------
# Forecast (Track 1)
# ---------------------------------------------------------------------------------------------


def _sql_block(label: str, sql: object) -> JsonObject | None:
    if isinstance(sql, str) and sql.strip():
        return {"label": label, "sql": sql.strip()}
    return None


def normalize_forecast_task(raw: Mapping[str, Any]) -> JsonObject:
    """Normalize one forecast task across the legacy and template file layouts."""
    blocks = [
        block
        for block in (
            _sql_block("Eligibility cohort", raw.get("eligibility_sql")),
            _sql_block("Label query", raw.get("label_sql")),
            _sql_block("Anchor-parameterized label template", raw.get("sql")),
        )
        if block is not None
    ]
    eligible = raw.get("eligible_count", raw.get("validated_rows"))
    template = raw["sql"] if isinstance(raw.get("sql"), str) else None
    legacy_label = raw["label_sql"] if isinstance(raw.get("label_sql"), str) else None
    legacy_cohort = raw["eligibility_sql"] if isinstance(raw.get("eligibility_sql"), str) else None
    return {
        "task_id": str(raw.get("task_id", "")),
        "name": str(raw.get("name", "")),
        "description": str(raw.get("description", "")),
        "subtype": str(raw.get("subtype", "")),
        "task_type": raw.get("task_type"),
        "label_family": str(raw.get("label_family", "")),
        "entity_table": str(raw.get("entity_table", "")),
        "entity_col": str(raw.get("entity_col", "")),
        "target_col": str(raw.get("target_col", "")),
        "time_col": str(raw.get("time_col", "")),
        "timedelta": raw.get("timedelta"),
        "horizon_days": raw.get("horizon_days"),
        "anchor": raw.get("anchor"),
        "snapshot_ids": _str_list(raw.get("snapshot_ids")),
        "eligible_count": eligible if isinstance(eligible, int) else None,
        "baselines": raw.get("baselines") if isinstance(raw.get("baselines"), dict) else None,
        "tags": _str_list(raw.get("tags")),
        "sql_blocks": blocks,
        "label_query": template or legacy_label,
        "cohort_query": None if template else legacy_cohort,
        "layout": "template" if raw.get("sql") else "legacy",
    }


def load_forecast_tasks(world_path: Path) -> JsonObject | None:
    """Return forecast proposals for a world, or `None` if none were generated."""
    raw = _read_json_object(evals_dir(world_path) / "forecast" / "proposals.json")
    if raw is None:
        return None
    return {
        "proposer_model": raw.get("model"),
        "proposer_turns": raw.get("turns"),
        "proposer_sql_queries": raw.get("sql_queries_executed"),
        "tasks": [normalize_forecast_task(t) for t in _object_list(raw.get("tasks"))],
    }


def format_timedelta(horizon_days: float) -> str:
    """Render `horizon_days` the way `simhouse` substitutes `{timedelta}` (e.g. `21 days 00:00:00`).

    Mirrors `format_timedelta` in `simhouse/src/evalgen/forecast.rs`.
    """
    total_secs = max(1, math.floor(horizon_days * 86_400 + 0.5))
    days, rem = divmod(total_secs, 86_400)
    hours, rem = divmod(rem, 3_600)
    mins, secs = divmod(rem, 60)
    return f"{days} days {hours:02d}:{mins:02d}:{secs:02d}"


_SCHEDULE_COLUMN_RE = re.compile(r"scheduled_|_effective_at", re.IGNORECASE)


def legacy_label_warnings(label_sql: str, *, cohort_sql: str | None) -> list[str]:
    """Caveats for a legacy label query that the browser cannot fix by evaluating it differently.

    A legacy label that reads `scheduled_*` or `*_effective_at` columns on the latest row version
    misses events once the change has applied: the row is updated and the schedule is cleared. So
    the realized count it reports is a lower bound. Template-layout labels never read these columns.
    """
    if cohort_sql is None or not _SCHEDULE_COLUMN_RE.search(label_sql):
        return []
    return [
        "This legacy label reads scheduled_* or *_effective_at on the latest row version. Once a "
        "scheduled change applies, the schedule is cleared, so realized events inside the window "
        "can be missed. Treat these counts as a lower bound."
    ]


def _render_timedelta(sql: str, horizon_days: float) -> str:
    return sql.replace("{timedelta}", format_timedelta(horizon_days)).strip().rstrip(";")


def _create_tables(con: duckdb.DuckDBPyConnection, tables: Mapping[str, str]) -> None:
    for name, select_sql in tables.items():
        con.execute(f"CREATE OR REPLACE TABLE main.{ident(name)} AS {select_sql}")


def run_forecast_label_at(
    *,
    label_sql: str,
    entity_col: str,
    anchor_iso: str,
    horizon_days: float,
    tables_at_window_end: Mapping[str, str],
    cohort_sql: str | None = None,
    tables_at_anchor: Mapping[str, str] | None = None,
    limit: int = _GOLD_PREVIEW_ROWS,
) -> JsonObject:
    """Realized labels for one forecast task at one anchor.

    Two layouts are supported, mirroring the file formats `simhouse propose` writes:

    - **Template** (`cohort_sql=None`): `label_sql` is an anchor-parameterized query that builds its
      own cohort from history `<= timestamps.timestamp` and counts realized events in the window.
    - **Legacy** (`cohort_sql` set): the cohort is `cohort_sql` evaluated on the warehouse as it was
      at the anchor (`tables_at_anchor`), and `label_sql` supplies the realized outcomes computed on
      the warehouse at the window end (`tables_at_window_end`). Only rows for that cohort are kept,
      so entities that appear only later cannot leak into the ground truth.

    The anchor is exposed as `timestamps(timestamp)`, exactly as the Track 1 harness binds it.
    """
    with connect(threads=2) as con:
        try:
            con.execute(
                "CREATE OR REPLACE VIEW main.timestamps AS "
                f"SELECT CAST({literal(anchor_iso)} AS TIMESTAMPTZ) AS timestamp"
            )
            final_sql = _render_timedelta(label_sql, horizon_days)
            if cohort_sql is not None:
                if tables_at_anchor is None:
                    raise TaskCatalogError(
                        "A legacy cohort query needs the warehouse at the anchor"
                    )
                _create_tables(con, tables_at_anchor)
                con.execute("CREATE SCHEMA cohort")
                con.execute(
                    "CREATE TABLE cohort.ids AS SELECT * FROM "
                    f"({_render_timedelta(cohort_sql, horizon_days)}) AS cohort_rows"
                )
                cohort_col = ident(
                    str(con.execute("SELECT * FROM cohort.ids LIMIT 0").description[0][0])
                )
                # The anchor state is no longer needed; the label query runs at the window end.
                _create_tables(con, tables_at_window_end)
                final_sql = (
                    f"SELECT * FROM ({final_sql}) AS label_rows "
                    f"WHERE {ident(entity_col)} IN (SELECT {cohort_col} FROM cohort.ids)"
                )
            else:
                _create_tables(con, tables_at_window_end)

            cursor = con.execute(final_sql)
            columns = [str(d[0]) for d in cursor.description or []]
            if len(columns) != 3:
                raise TaskCatalogError(
                    f"Label query must return 3 columns (time, entity, target); got {len(columns)}"
                )
            fetched = cursor.fetchmany(limit + 1)
            _, entity_ref, target_ref = (ident(c) for c in columns)
            stats = con.execute(
                f"""
                SELECT count(*), count(DISTINCT {entity_ref}),
                       avg(CAST({target_ref} AS DOUBLE)),
                       min(CAST({target_ref} AS DOUBLE)),
                       max(CAST({target_ref} AS DOUBLE)),
                       count(*) FILTER (WHERE CAST({target_ref} AS DOUBLE) > 0)
                FROM ({final_sql}) AS label_rows
                """
            ).fetchone()
        except duckdb.Error as exc:
            raise TaskCatalogError(str(exc)) from exc
    assert stats is not None
    n_rows = int(stats[0])
    positives = int(stats[5])
    return {
        "anchor": anchor_iso,
        "columns": columns,
        "rows": [[_json_value(v) for v in row] for row in fetched[:limit]],
        "truncated": len(fetched) > limit,
        "summary": {
            "rows": n_rows,
            "entities": int(stats[1]),
            "mean": _json_value(stats[2]),
            "min": _json_value(stats[3]),
            "max": _json_value(stats[4]),
            "positives": positives,
            "positive_rate": (positives / n_rows) if n_rows else None,
        },
    }


# ---------------------------------------------------------------------------------------------
# Analytical (Track 2)
# ---------------------------------------------------------------------------------------------


def _resolve_beats(beat_ids: Sequence[str], narrative: object) -> list[JsonObject]:
    """Look up the planted narrative beats a task elicits, for display next to the task."""
    beats = _object_list(narrative.get("beats")) if isinstance(narrative, dict) else []
    by_id = {str(b.get("id")): b for b in beats}
    resolved: list[JsonObject] = []
    for beat_id in beat_ids:
        beat = by_id.get(beat_id)
        if beat is None:
            resolved.append({"id": beat_id})
            continue
        resolved.append(
            {
                "id": beat_id,
                "title": beat.get("title"),
                "kind": beat.get("kind"),
                "description": beat.get("description"),
                "occurred_at": beat.get("occurred_at"),
                "intervention_types": [
                    str(iv.get("type")) for iv in _object_list(beat.get("interventions"))
                ],
            }
        )
    return resolved


def _rollout_summary(raw: Mapping[str, Any]) -> JsonObject:
    return {
        "model": raw.get("model"),
        "rollout_idx": raw.get("rollout_idx"),
        "passed": bool(raw.get("passed")),
        "turns": raw.get("turns"),
        "sql_queries": raw.get("sql_queries"),
        "failure_kind": raw.get("failure_kind"),
        "detail": raw.get("detail"),
        "submitted_sql": raw.get("submitted_sql"),
    }


def _calibration_summary(report: Mapping[str, Any]) -> JsonObject:
    return {
        "bucket": report.get("bucket"),
        "aggregate_pass_rate": report.get("aggregate_pass_rate"),
        "total_passes": report.get("total_passes"),
        "total_rollouts": report.get("total_rollouts"),
        "total_llm_errors": report.get("total_llm_errors"),
        "model_spread": report.get("model_spread"),
        "per_model": _object_list(report.get("per_model")),
        "rollouts": [_rollout_summary(r) for r in _object_list(report.get("rollouts"))],
    }


def _audit_summary(report: Mapping[str, Any]) -> JsonObject:
    return {
        "passed": bool(report.get("passed")),
        "verifier_passes": report.get("verifier_passes"),
        "verifier_trials": report.get("verifier_trials"),
        "notes": _str_list(report.get("notes")),
    }


def _analytical_task_view(
    task: Mapping[str, Any],
    *,
    original: Mapping[str, Any] | None,
    audit: Mapping[str, Any] | None,
    calibration: Mapping[str, Any] | None,
    narrative: object,
) -> JsonObject:
    beat_ids = _str_list(task.get("elicited_beat_ids"))
    refined = original is not None and (
        original.get("question") != task.get("question")
        or original.get("gold_sql") != task.get("gold_sql")
    )
    return {
        "task_id": str(task.get("task_id", "")),
        "task_style": str(task.get("task_style") or "kpi_rollup"),
        "question": str(task.get("question", "")),
        "original_question": str(original.get("question", "")) if refined and original else None,
        "refined": refined,
        "anchor": task.get("anchor"),
        "snapshot_ids": _str_list(task.get("snapshot_ids")),
        "output_contract": task.get("output_contract"),
        "gold_sql": str(task.get("gold_sql", "")),
        "gold_row_count": task.get("gold_row_count"),
        "gold_columns": _str_list(task.get("gold_columns")),
        "elicited_beat_ids": beat_ids,
        "beats": _resolve_beats(beat_ids, narrative),
        "intervention_types": _str_list(task.get("intervention_types")),
        "trap_count": task.get("trap_count", 1),
        "audit": _audit_summary(audit) if audit is not None else None,
        "calibration": _calibration_summary(calibration) if calibration is not None else None,
    }


def load_analytical_tasks(world_path: Path, narrative: object = None) -> JsonObject | None:
    """Return analytical tasks merged with their audit and calibration results.

    The task shown for each id is the audit's `final_task` when one exists (the version that was
    actually calibrated and that `simhouse run --task` resolves), falling back to the proposal.
    """
    base = evals_dir(world_path) / "analytical"
    proposals = _read_json_object(base / "proposals.json")
    audited = _read_json_object(base / "audited.json")
    calibrated = _read_json_object(base / "calibrated.json")
    if proposals is None and audited is None:
        return None

    originals = {str(t.get("task_id")): t for t in _object_list((proposals or {}).get("tasks"))}
    audits = {str(r.get("task_id")): r for r in _object_list((audited or {}).get("reports"))}
    calibrations = {
        str(r.get("task_id")): r for r in _object_list((calibrated or {}).get("reports"))
    }

    tasks: list[JsonObject] = []
    for task_id in sorted({*originals, *audits}):
        report = audits.get(task_id)
        final_task = report.get("final_task") if report is not None else None
        effective = final_task if isinstance(final_task, dict) else originals.get(task_id)
        if effective is None:
            continue
        tasks.append(
            _analytical_task_view(
                effective,
                original=originals.get(task_id),
                audit=report,
                calibration=calibrations.get(task_id),
                narrative=narrative,
            )
        )

    return {
        "proposer_model": (proposals or {}).get("model"),
        "verifier_model": (audited or {}).get("verifier_model"),
        "panel_models": _str_list((calibrated or {}).get("panel_models")),
        "rollouts_per_model": (calibrated or {}).get("rollouts_per_model"),
        "band": (calibrated or {}).get("band"),
        "tasks": tasks,
    }


# ---------------------------------------------------------------------------------------------
# Running a task's SQL exactly as the agent harness would see the warehouse
# ---------------------------------------------------------------------------------------------


def latest_snapshot(world_path: Path) -> tuple[Path, str] | None:
    """Return `(dir, as_of_iso)` of the latest snapshot under `<world>/snapshots`.

    The Rust harness mounts the latest snapshot as `main`, so this is the warehouse the agent sees.
    """
    root = world_path / "snapshots"
    if not root.is_dir():
        return None
    found: list[tuple[str, Path]] = []
    for child in sorted(root.iterdir()):
        meta_path = child / "snapshot.json"
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        found.append((str(meta["as_of"]), child))
    if not found:
        return None
    as_of, path = max(found, key=lambda item: item[0])
    return path, as_of


def run_snapshot_sql(world_path: Path, sql: str, *, limit: int = _GOLD_PREVIEW_ROWS) -> JsonObject:
    """Run trusted task SQL (e.g. `gold_sql`) against the harness's mounted snapshot."""
    snap = latest_snapshot(world_path)
    if snap is None:
        raise TaskCatalogError(f"No snapshots found under {world_path / 'snapshots'}")
    snap_dir, as_of = snap
    with connect(threads=2) as con:
        for parquet_path in sorted(snap_dir.glob("*.parquet")):
            view = ident(parquet_path.stem)
            con.execute(f"CREATE VIEW main.{view} AS SELECT * FROM {parquet(parquet_path)}")
        con.execute(
            "CREATE VIEW main.timestamps AS "
            f"SELECT CAST({literal(as_of)} AS TIMESTAMPTZ) AS timestamp"
        )
        try:
            cursor = con.execute(sql)
            description = cursor.description or []
            fetched = cursor.fetchmany(limit + 1)
        except duckdb.Error as exc:
            raise TaskCatalogError(str(exc)) from exc
    return {
        "as_of": as_of,
        "columns": [str(d[0]) for d in description],
        "rows": [[_json_value(v) for v in row] for row in fetched[:limit]],
        "truncated": len(fetched) > limit,
    }
