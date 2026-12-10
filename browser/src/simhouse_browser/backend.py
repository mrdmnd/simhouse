"""Read-only DuckDB query backend for time-travel browsing of simhouse worlds and snapshots."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Container, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import duckdb

from simhouse_browser.sql import column_types, connect, ident, literal, parquet

ClockMode = Literal["recorded", "occurred"]
SourceKind = Literal["world", "snapshots"]
DiffFilter = Literal["all", "changed", "added", "updated", "deleted"]
EventScope = Literal["up_to", "window", "in_flight", "all"]
TableLifecycle = Literal["active", "deprecated", "not_yet_launched", "dropped"]

type JsonValue = bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SIMHOUSE_DIR = _REPO_ROOT
_SIMHOUSE_MANIFEST = _SIMHOUSE_DIR / "Cargo.toml"


class SimhouseBrowserError(ValueError):
    """User-facing error raised when inspecting an invalid simhouse path, world, or query."""


@dataclass(frozen=True)
class SnapshotBookmark:
    as_of: datetime
    as_of_iso: str
    path: Path
    label: str


@dataclass(frozen=True)
class ColumnSchema:
    name: str
    dtype: str
    description: str
    mutable: bool
    nullable: bool
    scheduled_col: str | None = None
    effective_col: str | None = None
    is_announcement_companion: bool = False


@dataclass(frozen=True)
class ForeignKeySchema:
    column: str
    references: str


@dataclass(frozen=True)
class TableSchema:
    name: str
    description: str
    pkey: str
    time_col: str | None
    columns: tuple[ColumnSchema, ...]
    foreign_keys: tuple[ForeignKeySchema, ...]
    incoming_fkeys: tuple[tuple[str, str], ...]
    created_at: datetime | None = None
    deprecated_at: datetime | None = None
    dropped_at: datetime | None = None

    def column_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    def announcement_effective_cols(self) -> tuple[str, ...]:
        return tuple(c.effective_col for c in self.columns if c.effective_col is not None)

    def exists_at(self, as_of: datetime) -> bool:
        if self.created_at is not None and as_of < self.created_at:
            return False
        return not (self.dropped_at is not None and as_of >= self.dropped_at)

    def lifecycle_at(self, as_of: datetime) -> TableLifecycle:
        if self.created_at is not None and as_of < self.created_at:
            return "not_yet_launched"
        if self.dropped_at is not None and as_of >= self.dropped_at:
            return "dropped"
        if self.deprecated_at is not None and as_of >= self.deprecated_at:
            return "deprecated"
        return "active"

    def lifecycle_dates(self) -> dict[str, str | None]:
        return {
            "created_at": _iso_opt(self.created_at),
            "deprecated_at": _iso_opt(self.deprecated_at),
            "dropped_at": _iso_opt(self.dropped_at),
        }

    def diff_condition_sql(self) -> str:
        non_pk = [c.name for c in self.columns if c.name != self.pkey]
        if not non_pk:
            return "FALSE"
        return " OR ".join(f"_curr.{ident(c)} IS DISTINCT FROM _prev.{ident(c)}" for c in non_pk)


@dataclass(frozen=True)
class WorldEntry:
    id: str
    label: str
    kind: SourceKind
    path: Path
    generator: str
    domain: str
    seed: int | None
    start: datetime
    end: datetime
    n_events: int | None
    schema: tuple[TableSchema, ...]
    config: dict[str, Any]
    snapshots: tuple[SnapshotBookmark, ...]
    latent_names: tuple[str, ...]
    has_events_index: bool

    def table(self, name: str) -> TableSchema:
        for tbl in self.schema:
            if tbl.name == name:
                return tbl
        raise SimhouseBrowserError(f"Unknown table {name!r} in world {self.id!r}")

    def history_path(self, table_name: str) -> Path:
        return self.path / "history" / f"{table_name}.parquet"

    def events_path(self) -> Path:
        return self.path / "events.parquet"

    def latent_path(self, name: str) -> Path:
        return self.path / "latents" / f"{name}.parquet"


@dataclass(frozen=True)
class ResolvedSimhouseRoot:
    root: Path
    layout: str
    worlds: tuple[WorldEntry, ...]
    batch_meta: dict[str, Any] | None


def parse_timestamp(text: str) -> datetime:
    cleaned = text.strip()
    if not cleaned:
        raise SimhouseBrowserError("Timestamp is empty")
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise SimhouseBrowserError(f"Invalid ISO timestamp: {text!r}") from exc
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat()


def _iso_opt(dt: datetime | None) -> str | None:
    return _iso(dt) if dt is not None else None


def _ts_sql(dt: datetime) -> str:
    return f"CAST({literal(_iso(dt))} AS TIMESTAMPTZ)"


def _scalar_int(
    con: duckdb.DuckDBPyConnection, sql: str, params: Sequence[Any] | None = None
) -> int:
    row = con.execute(sql, params).fetchone() if params is not None else con.execute(sql).fetchone()
    return int(row[0]) if row is not None else 0


def _order_by_sql(
    sort_col: str | None,
    sort_dir: str,
    valid_cols: Container[str],
    default_order: str = "",
) -> str:
    if sort_col:
        if sort_col not in valid_cols:
            raise SimhouseBrowserError(f"Unknown sort column {sort_col!r}")
        direction = "DESC" if sort_dir.lower() == "desc" else "ASC"
        return f" ORDER BY {ident(sort_col)} {direction} NULLS LAST"
    return f" ORDER BY {default_order}" if default_order else ""


def _append_search_filter(
    where_clauses: list[str],
    params: list[Any],
    col_names: Sequence[str],
    search: str | None,
) -> None:
    if search and col_names:
        or_parts = [f"CAST({ident(c)} AS VARCHAR) ILIKE ?" for c in col_names]
        where_clauses.append("(" + " OR ".join(or_parts) + ")")
        params.extend([f"%{search}%"] * len(or_parts))


def _json_value(value: object) -> JsonValue:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, Decimal):
        fval = float(value)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    if isinstance(value, datetime):
        return value.astimezone(UTC).isoformat() if value.tzinfo is not None else value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, timedelta):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{len(bytes(value))} bytes>"
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    return str(value)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SimhouseBrowserError(f"Failed to parse JSON at {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise SimhouseBrowserError(f"Expected JSON object at {path}")
    return raw


def _parse_schema(raw: Mapping[str, Any]) -> tuple[str, tuple[TableSchema, ...]]:
    domain = str(raw.get("domain") or "unknown")
    raw_tables = raw.get("tables")
    if not isinstance(raw_tables, list):
        raise SimhouseBrowserError("schema.json is missing a 'tables' list")

    incoming_by_table: dict[str, list[tuple[str, str]]] = {}
    for t in raw_tables:
        if not isinstance(t, dict):
            continue
        tname = str(t["name"])
        for fk in t.get("foreign_keys") or []:
            if isinstance(fk, dict):
                ref = str(fk["references"])
                col = str(fk["column"])
                incoming_by_table.setdefault(ref, []).append((tname, col))

    tables: list[TableSchema] = []
    for t in raw_tables:
        if not isinstance(t, dict):
            continue
        tname = str(t["name"])
        raw_cols = t.get("columns") or []
        col_names = {str(c["name"]) for c in raw_cols if isinstance(c, dict)}
        cols: list[ColumnSchema] = []
        companion_names: set[str] = set()
        ann_pairs: dict[str, tuple[str, str]] = {}
        for c in raw_cols:
            if not isinstance(c, dict):
                continue
            cname = str(c["name"])
            sched, eff = f"scheduled_{cname}", f"{cname}_effective_at"
            if sched in col_names and eff in col_names:
                companion_names.update((sched, eff))
                ann_pairs[cname] = (sched, eff)

        for c in raw_cols:
            if not isinstance(c, dict):
                continue
            cname = str(c["name"])
            sched_col, eff_col = ann_pairs.get(cname, (None, None))
            cols.append(
                ColumnSchema(
                    name=cname,
                    dtype=str(c.get("dtype") or "string"),
                    description=str(c.get("description") or ""),
                    mutable=bool(c.get("mutable", False)),
                    nullable=bool(c.get("nullable", False)),
                    scheduled_col=sched_col,
                    effective_col=eff_col,
                    is_announcement_companion=cname in companion_names,
                )
            )
        fks = tuple(
            ForeignKeySchema(column=str(fk["column"]), references=str(fk["references"]))
            for fk in (t.get("foreign_keys") or [])
            if isinstance(fk, dict)
        )
        created_raw = t.get("created_at")
        deprecated_raw = t.get("deprecated_at")
        dropped_raw = t.get("dropped_at")
        tables.append(
            TableSchema(
                name=tname,
                description=str(t.get("description") or ""),
                pkey=str(t["pkey"]),
                time_col=str(t["time_col"]) if t.get("time_col") else None,
                columns=tuple(cols),
                foreign_keys=fks,
                incoming_fkeys=tuple(incoming_by_table.get(tname, ())),
                created_at=parse_timestamp(str(created_raw)) if created_raw else None,
                deprecated_at=parse_timestamp(str(deprecated_raw)) if deprecated_raw else None,
                dropped_at=parse_timestamp(str(dropped_raw)) if dropped_raw else None,
            )
        )
    return domain, tuple(tables)


def _is_world_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "manifest.json").is_file()
        and (path / "schema.json").is_file()
        and (path / "history").is_dir()
    )


def _is_snapshot_dir(path: Path) -> bool:
    return path.is_dir() and (path / "snapshot.json").is_file() and (path / "schema.json").is_file()


def _bookmark_from_dir(path: Path) -> SnapshotBookmark:
    meta = _read_json(path / "snapshot.json")
    dt = parse_timestamp(str(meta["as_of"]))
    return SnapshotBookmark(as_of=dt, as_of_iso=_iso(dt), path=path, label=path.name)


def _load_snapshot_bookmarks(directory: Path) -> list[SnapshotBookmark]:
    if _is_snapshot_dir(directory):
        return [_bookmark_from_dir(directory)]
    if not directory.is_dir():
        return []
    bookmarks = [_bookmark_from_dir(c) for c in sorted(directory.iterdir()) if _is_snapshot_dir(c)]
    bookmarks.sort(key=lambda b: b.as_of)
    return bookmarks


def _load_world_entry(
    world_dir: Path,
    *,
    entry_id: str | None = None,
    bookmarks: Sequence[SnapshotBookmark] = (),
) -> WorldEntry:
    manifest = _read_json(world_dir / "manifest.json")
    schema_raw = _read_json(world_dir / "schema.json")
    domain, tables = _parse_schema(schema_raw)
    start = parse_timestamp(str(manifest["start"]))
    end = parse_timestamp(str(manifest["end"]))
    seed_raw = manifest.get("seed")
    seed = int(seed_raw) if isinstance(seed_raw, int) else None
    generator = str(manifest.get("generator") or "world")
    manifest_domain = str(manifest.get("domain") or domain)
    n_events_raw = manifest.get("n_events")
    n_events = int(n_events_raw) if isinstance(n_events_raw, int) else None
    config = manifest.get("config")
    latents_dir = world_dir / "latents"
    latent_names = (
        tuple(sorted(p.stem for p in latents_dir.glob("*.parquet"))) if latents_dir.is_dir() else ()
    )
    resolved_id = entry_id or world_dir.name
    label = f"{resolved_id} ({manifest_domain})" if resolved_id != manifest_domain else resolved_id
    return WorldEntry(
        id=resolved_id,
        label=label,
        kind="world",
        path=world_dir,
        generator=generator,
        domain=manifest_domain,
        seed=seed,
        start=start,
        end=end,
        n_events=n_events,
        schema=tables,
        config=config if isinstance(config, dict) else {},
        snapshots=tuple(sorted(bookmarks, key=lambda b: b.as_of)),
        latent_names=latent_names,
        has_events_index=(world_dir / "events.parquet").is_file(),
    )


def _load_snapshots_entry(
    series_dir: Path,
    bookmarks: Sequence[SnapshotBookmark],
    *,
    entry_id: str | None = None,
) -> WorldEntry:
    ordered = tuple(sorted(bookmarks, key=lambda b: b.as_of))
    if not ordered:
        raise SimhouseBrowserError(f"No materialized snapshots found under {series_dir}")
    # Merge table definitions across all snapshots so tables launched later or dropped earlier
    # remain browsable across the full snapshot series.
    domain = "unknown"
    merged_raw_tables: dict[str, dict[str, Any]] = {}
    for bm in ordered:
        raw = _read_json(bm.path / "schema.json")
        if domain == "unknown" and raw.get("domain"):
            domain = str(raw["domain"])
        for t in raw.get("tables") or []:
            if isinstance(t, dict) and "name" in t:
                tname = str(t["name"])
                if tname not in merged_raw_tables:
                    merged_raw_tables[tname] = dict(t)
                else:
                    # Keep latest non-null lifecycle metadata if discovered in a later snapshot.
                    for key in ("created_at", "deprecated_at", "dropped_at"):
                        if t.get(key) and not merged_raw_tables[tname].get(key):
                            merged_raw_tables[tname][key] = t[key]
    domain, tables = _parse_schema({"domain": domain, "tables": list(merged_raw_tables.values())})
    resolved_id = entry_id or series_dir.name
    return WorldEntry(
        id=resolved_id,
        label=f"{resolved_id} ({len(ordered)} snapshots)",
        kind="snapshots",
        path=series_dir,
        generator="snapshots",
        domain=domain,
        seed=None,
        start=ordered[0].as_of,
        end=ordered[-1].as_of,
        n_events=None,
        schema=tables,
        config={},
        snapshots=ordered,
        latent_names=(),
        has_events_index=False,
    )


def discover_simhouse_root(path: Path) -> ResolvedSimhouseRoot:
    """Discover simhouse worlds and/or materialized snapshot series under `path`."""
    root = path.expanduser().resolve()
    if not root.exists():
        raise SimhouseBrowserError(f"Path does not exist: {root}")
    if not root.is_dir():
        raise SimhouseBrowserError(f"Path is not a directory: {root}")

    # 1. Single world directory
    if _is_world_dir(root):
        sibling_snaps: list[SnapshotBookmark] = []
        if root.parent.name == "worlds":
            cand = root.parent.parent / "snapshots" / root.name
            sibling_snaps = _load_snapshot_bookmarks(cand)
        entry = _load_world_entry(root, bookmarks=sibling_snaps)
        return ResolvedSimhouseRoot(root=root, layout="world", worlds=(entry,), batch_meta=None)

    # 2. Single materialized snapshot directory
    if _is_snapshot_dir(root):
        bookmarks = _load_snapshot_bookmarks(root)
        entry = _load_snapshots_entry(root, bookmarks)
        return ResolvedSimhouseRoot(
            root=root, layout="single_snapshot", worlds=(entry,), batch_meta=None
        )

    # 3. Direct snapshot series directory (subdirectories contain snapshot.json)
    direct_bookmarks = _load_snapshot_bookmarks(root)
    if direct_bookmarks:
        entry = _load_snapshots_entry(root, direct_bookmarks)
        return ResolvedSimhouseRoot(
            root=root, layout="snapshot_series", worlds=(entry,), batch_meta=None
        )

    # 4. Batch layout (`batch.json`, `worlds/`, and/or `snapshots/`)
    batch_json = root / "batch.json"
    batch_meta = _read_json(batch_json) if batch_json.is_file() else None
    worlds_dir = root / "worlds"
    snaps_dir = root / "snapshots"
    entries: list[WorldEntry] = []
    seen_ids: set[str] = set()

    if worlds_dir.is_dir() or snaps_dir.is_dir():
        if worlds_dir.is_dir():
            for child in sorted(worlds_dir.iterdir()):
                if _is_world_dir(child):
                    bms = (
                        _load_snapshot_bookmarks(snaps_dir / child.name)
                        if snaps_dir.is_dir()
                        else []
                    )
                    entries.append(_load_world_entry(child, entry_id=child.name, bookmarks=bms))
                    seen_ids.add(child.name)
        if snaps_dir.is_dir():
            for child in sorted(snaps_dir.iterdir()):
                if child.name in seen_ids or not child.is_dir():
                    continue
                bms = _load_snapshot_bookmarks(child)
                if bms:
                    entries.append(_load_snapshots_entry(child, bms, entry_id=child.name))
                    seen_ids.add(child.name)
        if entries:
            return ResolvedSimhouseRoot(
                root=root,
                layout="batch",
                worlds=tuple(entries),
                batch_meta=batch_meta,
            )

    # 5. Container directory of multiple worlds or snapshot series
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if _is_world_dir(child):
            entries.append(_load_world_entry(child, entry_id=child.name))
        else:
            bms = _load_snapshot_bookmarks(child)
            if bms:
                entries.append(_load_snapshots_entry(child, bms, entry_id=child.name))

    if entries:
        return ResolvedSimhouseRoot(
            root=root, layout="collection", worlds=tuple(entries), batch_meta=None
        )

    raise SimhouseBrowserError(
        f"No simhouse worlds (manifest.json + history/) or snapshots (snapshot.json) "
        f"found in {root}"
    )


def find_simhouse_command() -> list[str] | None:
    """Return command prefix to invoke the `simhouse` CLI, or `None` if unavailable."""
    if (env_bin := os.environ.get("SIMHOUSE_BIN")) and Path(env_bin).is_file():
        return [env_bin]
    for candidate in (
        _SIMHOUSE_DIR / "target" / "release" / "simhouse",
        _SIMHOUSE_DIR / "target" / "debug" / "simhouse",
    ):
        if candidate.is_file():
            return [str(candidate)]
    if installed := shutil.which("simhouse"):
        return [installed]
    cargo = shutil.which("cargo")
    if cargo is not None and _SIMHOUSE_MANIFEST.is_file():
        return [
            cargo,
            "run",
            "--release",
            "--quiet",
            "--manifest-path",
            str(_SIMHOUSE_MANIFEST),
            "--",
        ]
    return None


NarrativeMode = Literal["off", "planned"]

NARRATIVE_MODES: tuple[NarrativeMode, ...] = ("off", "planned")


def generate_simhouse_world(
    out_dir: Path,
    *,
    seed: int = 1,
    days: float = 180.0,
    tables: int | None = None,
    llm_model: str | None = None,
    narrative: NarrativeMode = "off",
    start: str | None = None,
    overwrite: bool = True,
) -> Path:
    """Invoke the `simhouse` CLI to generate a world at `out_dir`."""
    cmd = find_simhouse_command()
    if cmd is None:
        raise SimhouseBrowserError(
            "simhouse binary not found "
            "(build simhouse with `cargo build --release` or set SIMHOUSE_BIN)"
        )
    if days <= 0 or not math.isfinite(days):
        raise SimhouseBrowserError("days must be a positive finite number")
    if narrative not in NARRATIVE_MODES:
        raise SimhouseBrowserError(
            f"Unknown narrative mode {narrative!r}; expected one of {', '.join(NARRATIVE_MODES)}"
        )

    args = [
        *cmd,
        "generate",
        "--seed",
        str(seed),
        "--days",
        str(days),
        "--out",
        str(out_dir),
    ]
    if overwrite:
        args.append("--overwrite")
    if tables is not None:
        args.extend(["--tables", str(tables)])
    if llm_model:
        args.extend(["--llm-model", llm_model])
    if narrative != "off":
        args.extend(["--narrative", narrative])
    if start:
        args.extend(["--start", start])

    proc = subprocess.run(args, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
        raise SimhouseBrowserError(f"simhouse generate failed: {detail}")
    return out_dir


class SimhouseBrowser:
    """Read-only DuckDB query facade for time-travel exploration of simhouse worlds."""

    def __init__(self, root_path: Path | None = None) -> None:
        self._resolved: ResolvedSimhouseRoot | None = None
        self._worlds_by_id: dict[str, WorldEntry] = {}
        self._timeline_cache: dict[tuple[str, ClockMode, int], dict[str, Any]] = {}
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if root_path is not None:
            self.load_root(root_path)

    def close(self) -> None:
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def load_root(self, path: Path) -> ResolvedSimhouseRoot:
        resolved = discover_simhouse_root(path)
        self._resolved = resolved
        self._worlds_by_id = {w.id: w for w in resolved.worlds}
        self._timeline_cache.clear()
        return resolved

    def generate_and_add(
        self,
        *,
        seed: int = 1,
        days: float = 180.0,
        tables: int | None = None,
        llm_model: str | None = None,
        narrative: NarrativeMode = "off",
        start: str | None = None,
    ) -> WorldEntry:
        if self._temp_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="simhouse-browser-")
        base = Path(self._temp_dir.name)
        world_name = f"seed-{seed}"
        out_dir = base / world_name
        generate_simhouse_world(
            out_dir,
            seed=seed,
            days=days,
            tables=tables,
            llm_model=llm_model,
            narrative=narrative,
            start=start,
            overwrite=True,
        )
        entry = _load_world_entry(out_dir, entry_id=world_name)
        if self._resolved is None:
            self._resolved = ResolvedSimhouseRoot(
                root=base,
                layout="generated",
                worlds=(entry,),
                batch_meta=None,
            )
            self._worlds_by_id = {entry.id: entry}
        else:
            existing = [w for w in self._resolved.worlds if w.id != entry.id]
            existing.append(entry)
            self._resolved = ResolvedSimhouseRoot(
                root=self._resolved.root,
                layout=self._resolved.layout,
                worlds=tuple(existing),
                batch_meta=self._resolved.batch_meta,
            )
            self._worlds_by_id[entry.id] = entry
            self._timeline_cache = {
                k: v for k, v in self._timeline_cache.items() if k[0] != entry.id
            }
        return entry

    def config(self) -> dict[str, Any]:
        return {
            "ready": self._resolved is not None,
            "root": str(self._resolved.root) if self._resolved is not None else None,
            "layout": self._resolved.layout if self._resolved is not None else None,
            "world_count": len(self._resolved.worlds) if self._resolved is not None else 0,
            "generator_available": find_simhouse_command() is not None,
        }

    def world_entry(self, world_id: str) -> WorldEntry:
        """Return the loaded world (raising `SimhouseBrowserError` if the id is unknown)."""
        return self._get_world(world_id)

    def _get_world(self, world_id: str) -> WorldEntry:
        if world_id not in self._worlds_by_id:
            raise SimhouseBrowserError(f"Unknown world {world_id!r}")
        return self._worlds_by_id[world_id]

    def list_worlds(self) -> dict[str, Any]:
        if self._resolved is None:
            return {"root": None, "layout": None, "worlds": []}
        items: list[dict[str, Any]] = []
        for w in self._resolved.worlds:
            narr = w.config.get("narrative")
            narr_beats = narr.get("beats") if isinstance(narr, dict) else None
            beat_count = len(narr_beats) if isinstance(narr_beats, list) else 0
            narr_mode = (
                str(narr.get("mode")) if isinstance(narr, dict) and narr.get("mode") else None
            )
            items.append(
                {
                    "id": w.id,
                    "label": w.label,
                    "kind": w.kind,
                    "generator": w.generator,
                    "domain": w.domain,
                    "seed": w.seed,
                    "start": _iso(w.start),
                    "end": _iso(w.end),
                    "days": round((w.end - w.start).total_seconds() / 86400.0, 2),
                    "n_events": w.n_events,
                    "n_tables": len(w.schema),
                    "snapshot_count": len(w.snapshots),
                    "latent_count": len(w.latent_names),
                    "narrative_mode": narr_mode,
                    "narrative_beats": beat_count,
                }
            )
        return {
            "root": str(self._resolved.root),
            "layout": self._resolved.layout,
            "batch_meta": self._resolved.batch_meta,
            "worlds": items,
        }

    def get_world(self, world_id: str) -> dict[str, Any]:
        w = self._get_world(world_id)
        late_count: int | None = None
        op_counts: dict[str, int] = {}
        if w.kind == "world":
            with connect(threads=4) as con:
                ev_sql = self._events_union_sql(w)
                op_rows = con.execute(f"SELECT _op, count(*) FROM ({ev_sql}) GROUP BY 1").fetchall()
                op_counts = {str(op): int(cnt) for op, cnt in op_rows}
                late_count = _scalar_int(
                    con,
                    f"SELECT count(*) FILTER (WHERE _recorded_at > _occurred_at) FROM ({ev_sql})",
                )

        tables_out = [
            {
                "name": t.name,
                "description": t.description,
                "pkey": t.pkey,
                "time_col": t.time_col,
                "columns": [
                    {
                        "name": c.name,
                        "dtype": c.dtype,
                        "description": c.description,
                        "mutable": c.mutable,
                        "nullable": c.nullable,
                        "scheduled_col": c.scheduled_col,
                        "effective_col": c.effective_col,
                        "is_announcement_companion": c.is_announcement_companion,
                    }
                    for c in t.columns
                ],
                "foreign_keys": [
                    {"column": fk.column, "references": fk.references} for fk in t.foreign_keys
                ],
                "incoming_fkeys": [
                    {"table": child, "column": col} for child, col in t.incoming_fkeys
                ],
                **t.lifecycle_dates(),
            }
            for t in w.schema
        ]

        return {
            "id": w.id,
            "label": w.label,
            "kind": w.kind,
            "path": str(w.path),
            "generator": w.generator,
            "domain": w.domain,
            "seed": w.seed,
            "start": _iso(w.start),
            "end": _iso(w.end),
            "days": round((w.end - w.start).total_seconds() / 86400.0, 2),
            "n_events": w.n_events,
            "op_counts": op_counts,
            "late_recorded_count": late_count,
            "tables": tables_out,
            "snapshots": [
                {"as_of": b.as_of_iso, "label": b.label, "path": str(b.path)} for b in w.snapshots
            ],
            "latents": list(w.latent_names),
            "narrative": w.config.get("narrative"),
            "config": w.config,
        }

    def _clock_col(self, clock: ClockMode) -> str:
        return "_recorded_at" if clock == "recorded" else "_occurred_at"

    def _resolve_bookmark(self, world: WorldEntry, as_of: datetime) -> SnapshotBookmark:
        if not world.snapshots:
            raise SimhouseBrowserError(f"World {world.id!r} has no materialized snapshots")
        chosen = world.snapshots[0]
        for bm in world.snapshots:
            if bm.as_of <= as_of:
                chosen = bm
            else:
                break
        return chosen

    def _empty_table_sql(self, table: TableSchema) -> str:
        type_map = {
            "int": "BIGINT",
            "float": "DOUBLE",
            "bool": "BOOLEAN",
            "timestamp": "TIMESTAMPTZ",
            "string": "VARCHAR",
        }
        exprs = [
            f"CAST(NULL AS {type_map.get(c.dtype.lower(), 'VARCHAR')}) AS {ident(c.name)}"
            for c in table.columns
        ]
        return f"SELECT {', '.join(exprs)} WHERE FALSE"

    def _table_lifecycle(
        self, world: WorldEntry, table: TableSchema, as_of: datetime
    ) -> tuple[TableLifecycle, bool]:
        if world.kind == "snapshots":
            bm = self._resolve_bookmark(world, as_of)
            pq = bm.path / f"{table.name}.parquet"
            if not pq.is_file():
                lc = table.lifecycle_at(bm.as_of)
                if lc in ("not_yet_launched", "dropped"):
                    return lc, False
                # Infer whether this table appears in an earlier or later snapshot.
                seen_earlier = any(
                    (b.path / f"{table.name}.parquet").is_file()
                    for b in world.snapshots
                    if b.as_of < bm.as_of
                )
                return ("dropped" if seen_earlier else "not_yet_launched"), False
            if table.deprecated_at is not None and bm.as_of >= table.deprecated_at:
                return "deprecated", True
            return "active", True
        lc = table.lifecycle_at(as_of)
        return lc, table.exists_at(as_of)

    def _snapshot_sql(
        self,
        world: WorldEntry,
        table: TableSchema,
        as_of: datetime,
        clock: ClockMode,
    ) -> str:
        cols_sql = ", ".join(ident(c.name) for c in table.columns)
        if world.kind == "snapshots":
            bm = self._resolve_bookmark(world, as_of)
            pq = bm.path / f"{table.name}.parquet"
            if not pq.is_file():
                return self._empty_table_sql(table)
            return f"SELECT {cols_sql} FROM {parquet(pq)}"

        hist = world.history_path(table.name)
        if not hist.is_file():
            raise SimhouseBrowserError(f"History file missing: {hist}")
        if not table.exists_at(as_of):
            return f"SELECT {cols_sql} FROM {parquet(hist)} WHERE FALSE"
        pk = ident(table.pkey)
        clock_col = self._clock_col(clock)
        return (
            f"SELECT {cols_sql} FROM ("
            f"SELECT *, row_number() OVER (PARTITION BY {pk} ORDER BY _event_id DESC) AS _rank "
            f"FROM {parquet(hist)} "
            f"WHERE {clock_col} <= {_ts_sql(as_of)}"
            f") WHERE _rank = 1 AND _op <> 'delete'"
        )

    def _events_union_sql(self, world: WorldEntry) -> str:
        if world.has_events_index:
            return f"SELECT * FROM {parquet(world.events_path())}"
        parts = [
            f"SELECT _event_id, _occurred_at, _recorded_at, _op, "
            f"{literal(t.name)} AS _table, {ident(t.pkey)} AS _row_id "
            f"FROM {parquet(world.history_path(t.name))}"
            for t in world.schema
            if world.history_path(t.name).is_file()
        ]
        if not parts:
            raise SimhouseBrowserError(f"No event history files found in {world.path}")
        return " UNION ALL ".join(parts)

    def omniscient_table_sql(self, world_id: str, as_of_iso: str) -> dict[str, str]:
        """Per-table `SELECT` giving the omniscient (occurred-clock) warehouse state at `as_of`.

        Unlike the agent-visible recorded view, this includes events that had already happened by
        `as_of` even if they were only recorded later, which is what realized outcomes need.
        """
        w = self._get_world(world_id)
        if w.kind != "world":
            raise SimhouseBrowserError(f"World {world_id!r} has no event history")
        as_of = parse_timestamp(as_of_iso)
        return {
            t.name: self._snapshot_sql(w, t, as_of, "occurred")
            for t in w.schema
            if w.history_path(t.name).is_file()
        }

    def get_timeline(
        self,
        world_id: str,
        *,
        clock: ClockMode = "recorded",
        buckets: int = 60,
    ) -> dict[str, Any]:
        w = self._get_world(world_id)
        clamped_buckets = max(8, min(buckets, 180))
        cache_key = (w.id, clock, clamped_buckets)
        if (cached := self._timeline_cache.get(cache_key)) is not None:
            return cached

        if w.kind == "snapshots":
            result = self._timeline_for_snapshots(w)
            self._timeline_cache[cache_key] = result
            return result

        start_us = int(w.start.timestamp() * 1_000_000)
        end_us = int(w.end.timestamp() * 1_000_000)
        span_us = max(end_us - start_us, 1)
        n_buckets = clamped_buckets
        step_us = span_us / n_buckets

        bucket_starts = [
            w.start + timedelta(microseconds=round(i * step_us)) for i in range(n_buckets)
        ]
        bucket_ends = [
            w.start + timedelta(microseconds=round((i + 1) * step_us)) for i in range(n_buckets - 1)
        ] + [w.end]

        clock_col = self._clock_col(clock)
        ev_sql = self._events_union_sql(w)

        with connect(threads=4) as con:
            # 1. Event activity histogram across buckets
            activity_rows = con.execute(
                f"""
                SELECT
                    least({n_buckets - 1}, greatest(0,
                        CAST(floor(
                            epoch({clock_col} - {_ts_sql(w.start)}) /
                            {span_us / 1_000_000.0!r} * {n_buckets}
                        ) AS INTEGER)
                    )) AS b,
                    count(*) FILTER (WHERE _op = 'insert') AS ins,
                    count(*) FILTER (WHERE _op = 'update') AS upd,
                    count(*) FILTER (WHERE _op = 'delete') AS del,
                    count(*) FILTER (WHERE _recorded_at > _occurred_at) AS late,
                    count(*) AS total
                FROM ({ev_sql})
                GROUP BY 1
                ORDER BY 1
                """
            ).fetchall()

            act_map = {
                int(r[0]): (int(r[1]), int(r[2]), int(r[3]), int(r[4]), int(r[5]))
                for r in activity_rows
            }
            activity = [
                {
                    "start": _iso(bucket_starts[i]),
                    "end": _iso(bucket_ends[i]),
                    "inserts": act_map.get(i, (0, 0, 0, 0, 0))[0],
                    "updates": act_map.get(i, (0, 0, 0, 0, 0))[1],
                    "deletes": act_map.get(i, (0, 0, 0, 0, 0))[2],
                    "late": act_map.get(i, (0, 0, 0, 0, 0))[3],
                    "total": act_map.get(i, (0, 0, 0, 0, 0))[4],
                }
                for i in range(n_buckets)
            ]

            # 2. Cumulative row counts per table at bucket boundaries (including start and end)
            # Sample points: bucket_starts[0] (= start), then bucket_ends[0..n_buckets-1]
            sample_times = [w.start, *bucket_ends]
            delta_rows = con.execute(
                f"""
                SELECT
                    _table,
                    CASE
                        WHEN {clock_col} <= {_ts_sql(w.start)} THEN 0
                        ELSE least({n_buckets}, greatest(1,
                            CAST(ceil(
                                epoch({clock_col} - {_ts_sql(w.start)}) /
                                {span_us / 1_000_000.0!r} * {n_buckets}
                            ) AS INTEGER)
                        ))
                    END AS idx,
                    SUM(
                        CASE
                            WHEN _op = 'insert' THEN 1
                            WHEN _op = 'delete' THEN -1
                            ELSE 0
                        END
                    ) AS net_delta
                FROM ({ev_sql})
                WHERE {clock_col} <= {_ts_sql(w.end)}
                GROUP BY 1, 2
                ORDER BY 1, 2
                """
            ).fetchall()

        deltas_by_table: dict[str, dict[int, int]] = {t.name: {} for t in w.schema}
        for tbl_name, idx, net in delta_rows:
            tkey = str(tbl_name)
            if tkey in deltas_by_table:
                deltas_by_table[tkey][int(idx)] = int(net)

        series: dict[str, list[int]] = {}
        for t in w.schema:
            running = 0
            counts: list[int] = []
            t_deltas = deltas_by_table[t.name]
            for i, ts in enumerate(sample_times):
                running += t_deltas.get(i, 0)
                counts.append(max(0, running) if t.exists_at(ts) else 0)
            series[t.name] = counts

        result = {
            "world_id": w.id,
            "kind": w.kind,
            "clock": clock,
            "start": _iso(w.start),
            "end": _iso(w.end),
            "timestamps": [_iso(ts) for ts in sample_times],
            "series": series,
            "activity": activity,
            "snapshots": [{"as_of": b.as_of_iso, "label": b.label} for b in w.snapshots],
        }
        self._timeline_cache[cache_key] = result
        return result

    def _timeline_for_snapshots(self, w: WorldEntry) -> dict[str, Any]:
        series: dict[str, list[int]] = {t.name: [] for t in w.schema}
        timestamps: list[str] = []
        activity: list[dict[str, Any]] = []
        with connect(threads=4) as con:
            prev_total = 0
            for bm in w.snapshots:
                timestamps.append(bm.as_of_iso)
                snap_total = 0
                for t in w.schema:
                    pq = bm.path / f"{t.name}.parquet"
                    cnt = (
                        _scalar_int(con, f"SELECT count(*) FROM {parquet(pq)}")
                        if pq.is_file()
                        else 0
                    )
                    series[t.name].append(cnt)
                    snap_total += cnt
                delta = max(0, snap_total - prev_total)
                prev_total = snap_total
                activity.append(
                    {
                        "start": bm.as_of_iso,
                        "end": bm.as_of_iso,
                        "inserts": delta,
                        "updates": 0,
                        "deletes": 0,
                        "late": 0,
                        "total": snap_total,
                    }
                )
        return {
            "world_id": w.id,
            "kind": w.kind,
            "clock": "recorded",
            "start": _iso(w.start),
            "end": _iso(w.end),
            "timestamps": timestamps,
            "series": series,
            "activity": activity,
            "snapshots": [{"as_of": b.as_of_iso, "label": b.label} for b in w.snapshots],
        }

    def _table_diff_counts(
        self,
        con: duckdb.DuckDBPyConnection,
        prev_sql: str,
        curr_sql: str,
        table: TableSchema,
    ) -> dict[str, int]:
        pk = ident(table.pkey)
        diff_cond = table.diff_condition_sql()
        row = con.execute(
            f"""
            WITH _prev AS ({prev_sql}), _curr AS ({curr_sql})
            SELECT
                count(*) FILTER (WHERE _prev.{pk} IS NULL) AS added,
                count(*) FILTER (WHERE _curr.{pk} IS NULL) AS deleted,
                count(*) FILTER (
                    WHERE _prev.{pk} IS NOT NULL AND _curr.{pk} IS NOT NULL AND ({diff_cond})
                ) AS updated,
                count(*) FILTER (
                    WHERE _prev.{pk} IS NOT NULL AND _curr.{pk} IS NOT NULL AND NOT ({diff_cond})
                ) AS unchanged
            FROM _curr
            FULL OUTER JOIN _prev ON _curr.{pk} = _prev.{pk}
            """
        ).fetchone()
        assert row is not None
        return {
            "added": int(row[0]),
            "deleted": int(row[1]),
            "updated": int(row[2]),
            "unchanged": int(row[3]),
        }

    def get_state(
        self,
        world_id: str,
        as_of_iso: str | None = None,
        *,
        clock: ClockMode = "recorded",
        compare_to_iso: str | None = None,
    ) -> dict[str, Any]:
        w = self._get_world(world_id)
        as_of = parse_timestamp(as_of_iso) if as_of_iso else w.end
        compare_to = parse_timestamp(compare_to_iso) if compare_to_iso else None
        effective_clock: ClockMode = "recorded" if w.kind == "snapshots" else clock
        active_bookmark = self._resolve_bookmark(w, as_of) if w.kind == "snapshots" else None
        effective_as_of = active_bookmark.as_of if active_bookmark is not None else as_of

        events_recorded = 0
        events_occurred = 0
        in_flight = 0

        with connect(threads=4) as con:
            if w.kind == "world":
                ev_sql = self._events_union_sql(w)
                ev_row = con.execute(
                    f"""
                    SELECT
                        count(*) FILTER (WHERE _recorded_at <= {_ts_sql(effective_as_of)}),
                        count(*) FILTER (WHERE _occurred_at <= {_ts_sql(effective_as_of)}),
                        count(*) FILTER (
                            WHERE _occurred_at <= {_ts_sql(effective_as_of)}
                              AND _recorded_at > {_ts_sql(effective_as_of)}
                        )
                    FROM ({ev_sql})
                    """
                ).fetchone()
                if ev_row is not None:
                    events_recorded = int(ev_row[0])
                    events_occurred = int(ev_row[1])
                    in_flight = int(ev_row[2])

            tables_out: list[dict[str, Any]] = []
            total_rows = 0
            total_pending = 0
            active_tables = 0
            for t in w.schema:
                lifecycle, exists = self._table_lifecycle(w, t, effective_as_of)
                if exists:
                    active_tables += 1
                curr_sql = self._snapshot_sql(w, t, effective_as_of, effective_clock)
                eff_cols = t.announcement_effective_cols()
                if eff_cols:
                    pending_expr = " OR ".join(f"{ident(ec)} IS NOT NULL" for ec in eff_cols)
                    row = con.execute(
                        f"SELECT count(*), count(*) FILTER (WHERE {pending_expr}) FROM ({curr_sql})"
                    ).fetchone()
                    assert row is not None
                    row_count, pending_count = int(row[0]), int(row[1])
                else:
                    row = con.execute(f"SELECT count(*) FROM ({curr_sql})").fetchone()
                    assert row is not None
                    row_count, pending_count = int(row[0]), 0

                total_rows += row_count
                total_pending += pending_count

                diff_summary: dict[str, int] | None = None
                delta_rows: int | None = None
                if compare_to is not None:
                    prev_sql = self._snapshot_sql(w, t, compare_to, effective_clock)
                    diff_summary = self._table_diff_counts(con, prev_sql, curr_sql, t)
                    delta_rows = diff_summary["added"] - diff_summary["deleted"]

                tables_out.append(
                    {
                        "name": t.name,
                        "row_count": row_count,
                        "pending_announcements": pending_count,
                        "delta_rows": delta_rows,
                        "diff": diff_summary,
                        "lifecycle": lifecycle,
                        "exists_at": exists,
                        **t.lifecycle_dates(),
                    }
                )

        return {
            "world_id": w.id,
            "kind": w.kind,
            "as_of": _iso(effective_as_of),
            "requested_as_of": _iso(as_of),
            "snapshot_label": active_bookmark.label if active_bookmark is not None else None,
            "clock": effective_clock,
            "compare_to": _iso_opt(compare_to),
            "total_rows": total_rows,
            "total_pending_announcements": total_pending,
            "active_tables_count": active_tables,
            "total_tables_count": len(w.schema),
            "events_recorded_by_t": events_recorded,
            "events_occurred_by_t": events_occurred,
            "in_flight_events": in_flight,
            "tables": tables_out,
        }

    def get_table_rows(
        self,
        world_id: str,
        table_name: str,
        as_of_iso: str | None = None,
        *,
        clock: ClockMode = "recorded",
        compare_to_iso: str | None = None,
        diff_filter: DiffFilter = "all",
        limit: int = 50,
        offset: int = 0,
        sort_col: str | None = None,
        sort_dir: str = "asc",
        search: str | None = None,
        filter_col: str | None = None,
        filter_val: str | None = None,
        announcements_only: bool = False,
    ) -> dict[str, Any]:
        w = self._get_world(world_id)
        table = w.table(table_name)
        as_of = parse_timestamp(as_of_iso) if as_of_iso else w.end
        compare_to = parse_timestamp(compare_to_iso) if compare_to_iso else None
        effective_clock: ClockMode = "recorded" if w.kind == "snapshots" else clock
        lifecycle, exists = self._table_lifecycle(w, table, as_of)
        lifecycle_meta = {"lifecycle": lifecycle, "exists_at": exists, **table.lifecycle_dates()}
        col_names = list(table.column_names())
        col_set = set(col_names)

        with connect(threads=4) as con:
            curr_sql = self._snapshot_sql(w, table, as_of, effective_clock)
            clamped_limit = max(1, min(limit, 500))
            clamped_offset = max(0, offset)

            if compare_to is None:
                plain = self._query_plain_table(
                    con,
                    curr_sql,
                    table,
                    as_of=as_of,
                    clock=effective_clock,
                    limit=clamped_limit,
                    offset=clamped_offset,
                    sort_col=sort_col,
                    sort_dir=sort_dir,
                    search=search,
                    filter_col=filter_col,
                    filter_val=filter_val,
                    announcements_only=announcements_only,
                )
                return {**plain, **lifecycle_meta}

            prev_sql = self._snapshot_sql(w, table, compare_to, effective_clock)
            pk = ident(table.pkey)
            diff_cond = table.diff_condition_sql()
            display_exprs = [
                f"CASE WHEN _curr.{pk} IS NOT NULL THEN _curr.{ident(c)} ELSE _prev.{ident(c)} END "
                f"AS {ident(c)}"
                for c in col_names
            ]
            prev_exprs = [f"_prev.{ident(c)} AS {ident(f'__prev__{c}')}" for c in col_names]
            joined_sql = f"""
                WITH _prev AS ({prev_sql}), _curr AS ({curr_sql})
                SELECT
                    CASE
                        WHEN _prev.{pk} IS NULL THEN 'added'
                        WHEN _curr.{pk} IS NULL THEN 'deleted'
                        WHEN {diff_cond} THEN 'updated'
                        ELSE 'unchanged'
                    END AS __diff_status__,
                    {", ".join(display_exprs)},
                    {", ".join(prev_exprs)}
                FROM _curr
                FULL OUTER JOIN _prev ON _curr.{pk} = _prev.{pk}
            """

            summary = self._table_diff_counts(con, prev_sql, curr_sql, table)
            total_rows = sum(summary.values())

            where_clauses: list[str] = []
            params: list[Any] = []
            if diff_filter == "changed":
                where_clauses.append("__diff_status__ <> 'unchanged'")
            elif diff_filter in ("added", "updated", "deleted"):
                where_clauses.append("__diff_status__ = ?")
                params.append(diff_filter)

            self._append_row_filters(
                where_clauses,
                params,
                table=table,
                col_names=col_names,
                col_set=col_set,
                search=search,
                filter_col=filter_col,
                filter_val=filter_val,
                announcements_only=announcements_only,
            )

            default_diff_order = (
                "CASE __diff_status__ "
                "WHEN 'added' THEN 0 WHEN 'updated' THEN 1 WHEN 'deleted' THEN 2 ELSE 3 END, "
                f"{pk} ASC"
            )
            filtered_rows, raw_rows = self._count_and_fetch(
                con,
                f"({joined_sql}) AS _q",
                where_clauses,
                params,
                _order_by_sql(sort_col, sort_dir, col_set, default_diff_order),
                clamped_limit,
                clamped_offset,
                total_rows,
            )

        n_cols = len(col_names)
        rows_out: list[list[JsonValue]] = []
        diff_meta: list[dict[str, Any]] = []
        for raw in raw_rows:
            status = str(raw[0])
            curr_vals = [_json_value(raw[1 + i]) for i in range(n_cols)]
            prev_vals = [_json_value(raw[1 + n_cols + i]) for i in range(n_cols)]
            changed: dict[str, JsonValue] = {}
            if status == "updated":
                for i, cname in enumerate(col_names):
                    if curr_vals[i] != prev_vals[i]:
                        changed[cname] = prev_vals[i]
            rows_out.append(curr_vals)
            diff_meta.append({"status": status, "changed": changed})

        return {
            "world_id": w.id,
            "table": table.name,
            "pkey": table.pkey,
            "as_of": _iso(as_of),
            "clock": effective_clock,
            "compare_to": _iso(compare_to),
            "diff_filter": diff_filter,
            "diff_summary": summary,
            "columns": self._column_payload(table),
            "total_rows": total_rows,
            "filtered_rows": filtered_rows,
            "limit": clamped_limit,
            "offset": clamped_offset,
            "rows": rows_out,
            "diff_meta": diff_meta,
            **lifecycle_meta,
        }

    def _count_and_fetch(
        self,
        con: duckdb.DuckDBPyConnection,
        from_expr: str,
        where_clauses: Sequence[str],
        params: Sequence[Any],
        order_sql: str,
        limit: int,
        offset: int,
        total_rows: int,
    ) -> tuple[int, list[tuple[Any, ...]]]:
        where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        filtered_rows = (
            _scalar_int(con, f"SELECT count(*) FROM {from_expr}{where_sql}", params)
            if where_clauses
            else total_rows
        )
        raw_rows = con.execute(
            f"SELECT * FROM {from_expr}{where_sql}{order_sql} LIMIT {limit} OFFSET {offset}",
            params,
        ).fetchall()
        return filtered_rows, raw_rows

    def _query_plain_table(
        self,
        con: duckdb.DuckDBPyConnection,
        base_sql: str,
        table: TableSchema,
        *,
        as_of: datetime,
        clock: ClockMode,
        limit: int,
        offset: int,
        sort_col: str | None,
        sort_dir: str,
        search: str | None,
        filter_col: str | None,
        filter_val: str | None,
        announcements_only: bool,
    ) -> dict[str, Any]:
        col_names = list(table.column_names())
        col_set = set(col_names)
        total_rows = _scalar_int(con, f"SELECT count(*) FROM ({base_sql})")

        where_clauses: list[str] = []
        params: list[Any] = []
        self._append_row_filters(
            where_clauses,
            params,
            table=table,
            col_names=col_names,
            col_set=col_set,
            search=search,
            filter_col=filter_col,
            filter_val=filter_val,
            announcements_only=announcements_only,
        )

        filtered_rows, raw_rows = self._count_and_fetch(
            con,
            f"({base_sql}) AS _q",
            where_clauses,
            params,
            _order_by_sql(sort_col, sort_dir, col_set, f"{ident(table.pkey)} ASC"),
            limit,
            offset,
            total_rows,
        )

        return {
            "table": table.name,
            "pkey": table.pkey,
            "as_of": _iso(as_of),
            "clock": clock,
            "compare_to": None,
            "diff_filter": "all",
            "diff_summary": None,
            "columns": self._column_payload(table),
            "total_rows": total_rows,
            "filtered_rows": filtered_rows,
            "limit": limit,
            "offset": offset,
            "rows": [[_json_value(cell) for cell in r] for r in raw_rows],
            "diff_meta": None,
        }

    def _append_row_filters(
        self,
        where_clauses: list[str],
        params: list[Any],
        *,
        table: TableSchema,
        col_names: Sequence[str],
        col_set: set[str],
        search: str | None,
        filter_col: str | None,
        filter_val: str | None,
        announcements_only: bool,
    ) -> None:
        if announcements_only:
            eff_cols = table.announcement_effective_cols()
            where_clauses.append(
                "(" + " OR ".join(f"{ident(c)} IS NOT NULL" for c in eff_cols) + ")"
                if eff_cols
                else "FALSE"
            )
        if filter_col and filter_val is not None and filter_val != "":
            if filter_col not in col_set:
                raise SimhouseBrowserError(f"Unknown filter column {filter_col!r}")
            where_clauses.append(f"CAST({ident(filter_col)} AS VARCHAR) = ?")
            params.append(filter_val)
        _append_search_filter(where_clauses, params, col_names, search)

    def _column_payload(self, table: TableSchema) -> list[dict[str, Any]]:
        fk_map = {fk.column: fk.references for fk in table.foreign_keys}
        return [
            {
                "name": c.name,
                "dtype": c.dtype,
                "description": c.description,
                "mutable": c.mutable,
                "nullable": c.nullable,
                "is_pkey": c.name == table.pkey,
                "is_time_col": c.name == table.time_col,
                "fk_target": fk_map.get(c.name),
                "scheduled_col": c.scheduled_col,
                "effective_col": c.effective_col,
                "is_announcement_companion": c.is_announcement_companion,
            }
            for c in table.columns
        ]

    def get_row_history(
        self,
        world_id: str,
        table_name: str,
        row_id: int,
        as_of_iso: str | None = None,
        *,
        clock: ClockMode = "recorded",
        include_latents: bool = False,
    ) -> dict[str, Any]:
        w = self._get_world(world_id)
        table = w.table(table_name)
        as_of = parse_timestamp(as_of_iso) if as_of_iso else w.end
        effective_clock: ClockMode = "recorded" if w.kind == "snapshots" else clock
        col_names = list(table.column_names())
        pk = ident(table.pkey)

        versions: list[dict[str, Any]] = []
        current_row: dict[str, JsonValue] | None = None
        parent_rows: list[dict[str, Any]] = []
        child_groups: list[dict[str, Any]] = []
        latent_row: dict[str, JsonValue] | None = None

        def _to_utc(val: object) -> datetime:
            return val.astimezone(UTC) if isinstance(val, datetime) else parse_timestamp(str(val))

        def _changed_cols(
            prev: Mapping[str, JsonValue] | None, curr: Mapping[str, JsonValue]
        ) -> dict[str, dict[str, JsonValue]]:
            if prev is None:
                return {}
            return {c: {"old": prev[c], "new": curr[c]} for c in col_names if curr[c] != prev[c]}

        def _version_entry(
            event_id: int,
            occ_iso: str,
            rec_iso: str,
            lag_s: float,
            op: str,
            visible: bool,
            row: dict[str, JsonValue],
            changed: dict[str, dict[str, JsonValue]],
        ) -> dict[str, Any]:
            return {
                "event_id": event_id,
                "occurred_at": occ_iso,
                "recorded_at": rec_iso,
                "lag_seconds": round(lag_s, 1),
                "op": op,
                "visible_at_as_of": visible,
                "row": row,
                "changed": changed,
            }

        cols_sql = ", ".join(ident(c) for c in col_names)
        with connect(threads=4) as con:
            if w.kind == "world":
                hist = w.history_path(table.name)
                if not hist.is_file():
                    raise SimhouseBrowserError(f"History file missing: {hist}")
                raw = con.execute(
                    f"SELECT _event_id, _occurred_at, _recorded_at, _op, {cols_sql} "
                    f"FROM {parquet(hist)} WHERE {pk} = ? ORDER BY _event_id ASC",
                    [row_id],
                ).fetchall()
                prev_map: dict[str, JsonValue] | None = None
                for rec in raw:
                    ev_id, op = int(rec[0]), str(rec[3])
                    occ_dt, rec_dt = _to_utc(rec[1]), _to_utc(rec[2])
                    lag_s = max(0.0, (rec_dt - occ_dt).total_seconds())
                    row_map = {col_names[i]: _json_value(rec[4 + i]) for i in range(len(col_names))}
                    changed = _changed_cols(prev_map, row_map)
                    prev_map = row_map
                    visible = (rec_dt if effective_clock == "recorded" else occ_dt) <= as_of
                    if visible:
                        current_row = None if op == "delete" else row_map
                    versions.append(
                        _version_entry(
                            ev_id, _iso(occ_dt), _iso(rec_dt), lag_s, op, visible, row_map, changed
                        )
                    )
            else:
                # Reconstruct row versions across discrete snapshot bookmarks
                prev_map = None
                existed = False
                for idx, bm in enumerate(w.snapshots):
                    pq = bm.path / f"{table.name}.parquet"
                    if not pq.is_file():
                        continue
                    fetched = con.execute(
                        f"SELECT {cols_sql} FROM {parquet(pq)} WHERE {pk} = ?",
                        [row_id],
                    ).fetchone()
                    visible = bm.as_of <= as_of
                    if fetched is None:
                        if existed and prev_map is not None:
                            versions.append(
                                _version_entry(
                                    idx + 1,
                                    bm.as_of_iso,
                                    bm.as_of_iso,
                                    0.0,
                                    "delete",
                                    visible,
                                    prev_map,
                                    {},
                                )
                            )
                            existed = False
                            if visible:
                                current_row = None
                        continue
                    row_map = {col_names[i]: _json_value(fetched[i]) for i in range(len(col_names))}
                    if visible:
                        current_row = row_map
                    if not existed:
                        versions.append(
                            _version_entry(
                                idx + 1,
                                bm.as_of_iso,
                                bm.as_of_iso,
                                0.0,
                                "insert",
                                visible,
                                row_map,
                                {},
                            )
                        )
                        existed = True
                        prev_map = row_map
                    elif prev_map is not None and row_map != prev_map:
                        versions.append(
                            _version_entry(
                                idx + 1,
                                bm.as_of_iso,
                                bm.as_of_iso,
                                0.0,
                                "update",
                                visible,
                                row_map,
                                _changed_cols(prev_map, row_map),
                            )
                        )
                        prev_map = row_map

            # Outgoing FK parent rows at as_of
            ref_source = current_row or (versions[-1]["row"] if versions else None)
            if ref_source is not None:
                for fk in table.foreign_keys:
                    fk_val = ref_source.get(fk.column)
                    if fk_val is None:
                        continue
                    parent_tbl = w.table(fk.references)
                    parent_sql = self._snapshot_sql(w, parent_tbl, as_of, effective_clock)
                    prow = con.execute(
                        f"SELECT * FROM ({parent_sql}) WHERE {ident(parent_tbl.pkey)} = ?",
                        [fk_val],
                    ).fetchone()
                    p_cols = list(parent_tbl.column_names())
                    parent_rows.append(
                        {
                            "fk_column": fk.column,
                            "table": parent_tbl.name,
                            "row_id": fk_val,
                            "row": (
                                {p_cols[i]: _json_value(prow[i]) for i in range(len(p_cols))}
                                if prow is not None
                                else None
                            ),
                        }
                    )

            # Incoming FK children at as_of
            for child_name, fk_col in table.incoming_fkeys:
                child_tbl = w.table(child_name)
                child_sql = self._snapshot_sql(w, child_tbl, as_of, effective_clock)
                total_children = _scalar_int(
                    con, f"SELECT count(*) FROM ({child_sql}) WHERE {ident(fk_col)} = ?", [row_id]
                )
                c_cols = list(child_tbl.column_names())
                sample_raw = con.execute(
                    f"SELECT * FROM ({child_sql}) WHERE {ident(fk_col)} = ? "
                    f"ORDER BY {ident(child_tbl.pkey)} DESC LIMIT 15",
                    [row_id],
                ).fetchall()
                child_groups.append(
                    {
                        "table": child_tbl.name,
                        "fk_column": fk_col,
                        "pkey": child_tbl.pkey,
                        "total_count": total_children,
                        "columns": c_cols,
                        "rows": [[_json_value(v) for v in r] for r in sample_raw],
                    }
                )

            # Latent parameters for this row if requested
            if include_latents and table.name in w.latent_names:
                lpq = w.latent_path(table.name)
                if lpq.is_file():
                    lcols = list(column_types(con, lpq).keys())
                    key_col = table.pkey if table.pkey in lcols else (lcols[0] if lcols else None)
                    if key_col is not None:
                        lrow = con.execute(
                            f"SELECT * FROM {parquet(lpq)} WHERE {ident(key_col)} = ? LIMIT 1",
                            [row_id],
                        ).fetchone()
                        if lrow is not None:
                            latent_row = {lcols[i]: _json_value(lrow[i]) for i in range(len(lcols))}

        return {
            "world_id": w.id,
            "table": table.name,
            "pkey": table.pkey,
            "row_id": row_id,
            "as_of": _iso(as_of),
            "clock": effective_clock,
            "exists_at_as_of": current_row is not None,
            "current_row": current_row,
            "columns": self._column_payload(table),
            "versions": versions,
            "parents": parent_rows,
            "children": child_groups,
            "latent": latent_row,
        }

    def get_events(
        self,
        world_id: str,
        as_of_iso: str | None = None,
        *,
        clock: ClockMode = "recorded",
        compare_to_iso: str | None = None,
        scope: EventScope = "up_to",
        table_filter: str | None = None,
        op_filter: str | None = None,
        late_only: bool = False,
        row_id_filter: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        w = self._get_world(world_id)
        if w.kind != "world":
            return {
                "world_id": w.id,
                "supported": False,
                "total_events": 0,
                "filtered_events": 0,
                "limit": limit,
                "offset": offset,
                "events": [],
            }

        as_of = parse_timestamp(as_of_iso) if as_of_iso else w.end
        compare_to = parse_timestamp(compare_to_iso) if compare_to_iso else None
        clock_col = self._clock_col(clock)
        ev_sql = self._events_union_sql(w)

        where_clauses: list[str] = []
        params: list[Any] = []
        if scope == "up_to":
            where_clauses.append(f"{clock_col} <= {_ts_sql(as_of)}")
        elif scope == "window":
            if compare_to is not None:
                lo, hi = (compare_to, as_of) if compare_to <= as_of else (as_of, compare_to)
                where_clauses.append(
                    f"{clock_col} > {_ts_sql(lo)} AND {clock_col} <= {_ts_sql(hi)}"
                )
            else:
                where_clauses.append(f"{clock_col} <= {_ts_sql(as_of)}")
        elif scope == "in_flight":
            where_clauses.append(
                f"_occurred_at <= {_ts_sql(as_of)} AND _recorded_at > {_ts_sql(as_of)}"
            )

        if table_filter:
            where_clauses.append("_table = ?")
            params.append(table_filter)
        if op_filter in ("insert", "update", "delete"):
            where_clauses.append("_op = ?")
            params.append(op_filter)
        if late_only:
            where_clauses.append("_recorded_at > _occurred_at")
        if row_id_filter is not None:
            where_clauses.append("_row_id = ?")
            params.append(row_id_filter)

        where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        clamped_limit = max(1, min(limit, 500))
        clamped_offset = max(0, offset)

        with connect(threads=4) as con:
            total_events = _scalar_int(con, f"SELECT count(*) FROM ({ev_sql})")
            filtered_events = _scalar_int(
                con, f"SELECT count(*) FROM ({ev_sql}) AS _e{where_sql}", params
            )

            rows = con.execute(
                f"""
                SELECT
                    _event_id,
                    _occurred_at,
                    _recorded_at,
                    epoch(_recorded_at - _occurred_at) AS lag_s,
                    _op,
                    _table,
                    _row_id,
                    ({clock_col} <= {_ts_sql(as_of)}) AS is_visible
                FROM ({ev_sql}) AS _e
                {where_sql}
                ORDER BY _event_id DESC
                LIMIT {clamped_limit} OFFSET {clamped_offset}
                """,
                params,
            ).fetchall()

        events_out = [
            {
                "event_id": int(r[0]),
                "occurred_at": _json_value(r[1]),
                "recorded_at": _json_value(r[2]),
                "lag_seconds": round(float(r[3]), 1) if r[3] is not None else 0.0,
                "op": str(r[4]),
                "table": str(r[5]),
                "row_id": int(r[6]),
                "visible_at_as_of": bool(r[7]),
            }
            for r in rows
        ]
        return {
            "world_id": w.id,
            "supported": True,
            "as_of": _iso(as_of),
            "clock": clock,
            "scope": scope,
            "total_events": total_events,
            "filtered_events": filtered_events,
            "limit": clamped_limit,
            "offset": clamped_offset,
            "events": events_out,
        }

    def get_latent_table(
        self,
        world_id: str,
        latent_name: str,
        *,
        limit: int = 100,
        offset: int = 0,
        sort_col: str | None = None,
        sort_dir: str = "asc",
        search: str | None = None,
    ) -> dict[str, Any]:
        w = self._get_world(world_id)
        if latent_name not in w.latent_names:
            raise SimhouseBrowserError(f"Unknown latent table {latent_name!r} in world {w.id!r}")
        lpq = w.latent_path(latent_name)
        clamped_limit = max(1, min(limit, 500))
        clamped_offset = max(0, offset)

        with connect(threads=4) as con:
            cols = column_types(con, lpq)
            col_names = list(cols.keys())
            total_rows = _scalar_int(con, f"SELECT count(*) FROM {parquet(lpq)}")
            where_clauses: list[str] = []
            params: list[Any] = []
            _append_search_filter(where_clauses, params, col_names, search)
            filtered_rows, raw = self._count_and_fetch(
                con,
                parquet(lpq),
                where_clauses,
                params,
                _order_by_sql(sort_col, sort_dir, cols),
                clamped_limit,
                clamped_offset,
                total_rows,
            )

        return {
            "world_id": w.id,
            "name": latent_name,
            "columns": [{"name": c, "dtype": cols[c]} for c in col_names],
            "total_rows": total_rows,
            "filtered_rows": filtered_rows,
            "limit": clamped_limit,
            "offset": clamped_offset,
            "rows": [[_json_value(cell) for cell in r] for r in raw],
        }

    def run_sql(
        self,
        world_id: str,
        sql: str,
        as_of_iso: str | None = None,
        *,
        clock: ClockMode = "recorded",
        include_meta: bool = False,
        limit: int = 250,
    ) -> dict[str, Any]:
        query = sql.strip()
        if not query:
            raise SimhouseBrowserError("SQL query is empty")
        w = self._get_world(world_id)
        as_of = parse_timestamp(as_of_iso) if as_of_iso else w.end
        effective_clock: ClockMode = "recorded" if w.kind == "snapshots" else clock
        clamped = max(1, min(limit, 1000))

        t0 = time.perf_counter()
        with connect(threads=4) as con:
            views: list[str] = []
            for t in w.schema:
                _lc, exists = self._table_lifecycle(w, t, as_of)
                if not exists:
                    continue
                snap_sql = self._snapshot_sql(w, t, as_of, effective_clock)
                con.execute(f"CREATE OR REPLACE TEMP VIEW {ident(t.name)} AS {snap_sql}")
                views.append(t.name)

            if include_meta and w.kind == "world":
                ev_sql = self._events_union_sql(w)
                con.execute(f"CREATE OR REPLACE TEMP VIEW _events AS {ev_sql}")
                views.append("_events")
                for t in w.schema:
                    hist = w.history_path(t.name)
                    if hist.is_file():
                        vname = f"_history_{t.name}"
                        con.execute(
                            f"CREATE OR REPLACE TEMP VIEW {ident(vname)} "
                            f"AS SELECT * FROM {parquet(hist)}"
                        )
                        views.append(vname)
                for lname in w.latent_names:
                    lpq = w.latent_path(lname)
                    if lpq.is_file():
                        vname = f"_latent_{lname}"
                        con.execute(
                            f"CREATE OR REPLACE TEMP VIEW {ident(vname)} "
                            f"AS SELECT * FROM {parquet(lpq)}"
                        )
                        views.append(vname)

            try:
                cursor = con.execute(query)
                desc = cursor.description or []
                fetched = cursor.fetchmany(clamped + 1)
            except duckdb.Error as exc:
                raise SimhouseBrowserError(str(exc)) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        truncated = len(fetched) > clamped
        rows = fetched[:clamped]
        return {
            "as_of": _iso(as_of),
            "clock": effective_clock,
            "columns": [{"name": str(d[0]), "dtype": str(d[1])} for d in desc],
            "rows": [[_json_value(cell) for cell in r] for r in rows],
            "row_count": len(rows),
            "truncated": truncated,
            "elapsed_ms": round(elapsed_ms, 1),
            "views": views,
        }
