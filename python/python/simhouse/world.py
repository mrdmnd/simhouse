"""Ergonomic Python interface over simhouse worlds and leak-free point-in-time snapshots."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.ipc as pa_ipc

from simhouse import _simhouse


def _parse_iso_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _format_iso_utc(dt: datetime | str) -> str:
    if isinstance(dt, str):
        return dt
    utc_dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return utc_dt.isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class TableDiff:
    """Row-level change counts for one table across a snapshot interval."""

    table: str
    inserts: int
    updates: int
    deletes: int
    net_rows: int


@dataclass(frozen=True)
class SnapshotDiff:
    """Summary of row, schema, and narrative changes in `(from_as_of, to_as_of]`."""

    from_as_of: datetime
    to_as_of: datetime
    tables: tuple[TableDiff, ...]
    launched_tables: tuple[str, ...]
    deprecated_tables: tuple[str, ...]
    dropped_tables: tuple[str, ...]
    beats: tuple[dict[str, Any], ...]


class Snapshot:
    """A leak-free point-in-time view of a `World` as of `as_of` (UTC)."""

    def __init__(self, inner: _simhouse.Snapshot, world: World) -> None:
        self._inner = inner
        self._world = world
        self._table_cache: dict[str, pa.Table] = {}

    @property
    def as_of(self) -> datetime:
        return _parse_iso_utc(self._inner.as_of_iso)

    @property
    def as_of_iso(self) -> str:
        return self._inner.as_of_iso

    @property
    def tables(self) -> list[str]:
        return self._inner.table_names()

    @property
    def schema(self) -> dict[str, Any]:
        parsed: dict[str, Any] = json.loads(self._inner.schema_json())
        return parsed

    def table(self, name: str) -> pa.Table:
        """Return one visible table as an in-memory `pyarrow.Table` (zero disk I/O)."""
        cached = self._table_cache.get(name)
        if cached is not None:
            return cached
        raw = self._inner.table_ipc(name)
        with pa_ipc.open_stream(pa.py_buffer(raw)) as reader:
            tbl: pa.Table = reader.read_all()
        self._table_cache[name] = tbl
        return tbl

    @contextmanager
    def duckdb(self) -> Iterator[duckdb.DuckDBPyConnection]:
        """Yield a UTC DuckDB connection with all visible snapshot tables registered in memory."""
        con = duckdb.connect()
        try:
            con.execute("SET TimeZone = 'UTC'")
            con.execute("SET enable_progress_bar = false")
            for name in self.tables:
                con.register(name, self.table(name))
            yield con
        finally:
            con.close()

    def sql(self, query: str) -> pa.Table:
        """Execute a DuckDB SQL query against this snapshot and return a `pyarrow.Table`."""
        with self.duckdb() as con:
            result: pa.Table = con.sql(query).to_arrow_table()
            return result

    def diff(self, earlier: Snapshot) -> SnapshotDiff:
        """Summarize changes recorded in `(earlier.as_of, self.as_of]`."""
        return self._world.diff(earlier, self)

    def materialize(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Write standalone, leak-free Parquet files + `schema.json` + `snapshot.json` to `path`."""
        out = Path(path)
        self._inner.materialize(str(out), overwrite=overwrite)
        return out

    def __repr__(self) -> str:
        return f"Snapshot(as_of={self.as_of_iso!r}, tables={len(self.tables)})"


class World:
    """An immutable simulated relational database world supporting leak-free time travel."""

    def __init__(self, inner: _simhouse.World) -> None:
        self._inner = inner

    @classmethod
    def open(cls, path: str | Path) -> World:
        """Open an on-disk simhouse world directory (`manifest.json`, `schema.json`, `history/`)."""
        return cls(_simhouse.World.open(str(path)))

    @property
    def seed(self) -> int:
        return self._inner.seed

    @property
    def domain(self) -> str:
        return self._inner.domain

    @property
    def start(self) -> datetime:
        return _parse_iso_utc(self._inner.start_iso)

    @property
    def end(self) -> datetime:
        return _parse_iso_utc(self._inner.end_iso)

    @property
    def days(self) -> float:
        return self._inner.days

    @property
    def n_events(self) -> int:
        return self._inner.n_events

    @property
    def tables(self) -> list[str]:
        return self._inner.table_names()

    @property
    def schema(self) -> dict[str, Any]:
        parsed: dict[str, Any] = json.loads(self._inner.schema_json())
        return parsed

    @property
    def config(self) -> dict[str, Any]:
        parsed: dict[str, Any] = json.loads(self._inner.config_json())
        return parsed

    @property
    def timeline(self) -> dict[str, Any] | None:
        narrative = self.config.get("narrative")
        return narrative if isinstance(narrative, dict) else None

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Persist this world to disk in the standard simhouse world directory format."""
        out = Path(path)
        self._inner.save(str(out), overwrite=overwrite)
        return out

    def snapshot(
        self,
        *,
        day: float | None = None,
        at: datetime | str | None = None,
        frac: float | None = None,
    ) -> Snapshot:
        """Materialize a leak-free point-in-time `Snapshot` in memory.

        Pass at most one of `day` (days since start), `at` (UTC datetime or ISO-8601 string),
        or `frac` (fraction of horizon in `[0, 1]`). Defaults to `self.end`.
        """
        specified = sum(x is not None for x in (day, at, frac))
        if specified > 1:
            raise ValueError("Pass at most one of `day`, `at`, or `frac`")
        if day is not None:
            return Snapshot(self._inner.snapshot_at_day(float(day)), self)
        if at is not None:
            return Snapshot(self._inner.snapshot_at_iso(_format_iso_utc(at)), self)
        if frac is not None:
            return Snapshot(self._inner.snapshot_at_frac(float(frac)), self)
        return Snapshot(self._inner.snapshot_at_iso(self._inner.end_iso), self)

    def diff(
        self,
        from_point: Snapshot | datetime | str,
        to_point: Snapshot | datetime | str,
    ) -> SnapshotDiff:
        """Summarize row, schema, and narrative changes recorded in `(from_point, to_point]`."""
        from_iso = (
            from_point.as_of_iso
            if isinstance(from_point, Snapshot)
            else _format_iso_utc(from_point)
        )
        to_iso = (
            to_point.as_of_iso if isinstance(to_point, Snapshot) else _format_iso_utc(to_point)
        )
        raw: dict[str, Any] = json.loads(self._inner.diff_json(from_iso, to_iso))
        return SnapshotDiff(
            from_as_of=_parse_iso_utc(raw["from_as_of"]),
            to_as_of=_parse_iso_utc(raw["to_as_of"]),
            tables=tuple(
                TableDiff(
                    table=str(t["table"]),
                    inserts=int(t["inserts"]),
                    updates=int(t["updates"]),
                    deletes=int(t["deletes"]),
                    net_rows=int(t["net_rows"]),
                )
                for t in raw["tables"]
            ),
            launched_tables=tuple(str(x) for x in raw["launched_tables"]),
            deprecated_tables=tuple(str(x) for x in raw["deprecated_tables"]),
            dropped_tables=tuple(str(x) for x in raw["dropped_tables"]),
            beats=tuple(raw["beats"]),
        )

    def __repr__(self) -> str:
        return (
            f"World(domain={self.domain!r}, seed={self.seed}, "
            f"tables={len(self.tables)}, days={self.days:.1f}, n_events={self.n_events})"
        )


def generate(
    *,
    seed: int = 1,
    tables: int | None = None,
    days: float = 180.0,
    start: datetime | str | None = None,
) -> World:
    """Generate a synthetic relational warehouse `World` in memory."""
    start_iso = _format_iso_utc(start) if start is not None else None
    return World(_simhouse.generate(seed=seed, tables=tables, days=days, start=start_iso))
