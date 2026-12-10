"""Minimal DuckDB SQL identifier, literal, and connection helpers for simhouse-browser."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb


def ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def literal(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def parquet(path: Path) -> str:
    return f"read_parquet({literal(str(path))})"


def open_connection(
    *, threads: int | None = None, progress: bool = False
) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    if threads is not None:
        con.execute(f"SET threads = {threads}")
    if not progress:
        con.execute("SET enable_progress_bar = false")
    return con


@contextmanager
def connect(
    *, threads: int | None = None, progress: bool = False
) -> Iterator[duckdb.DuckDBPyConnection]:
    con = open_connection(threads=threads, progress=progress)
    try:
        yield con
    finally:
        con.close()


def column_types(con: duckdb.DuckDBPyConnection, source: Path | str) -> dict[str, str]:
    src = parquet(source) if isinstance(source, Path) else source
    rows = con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()
    return {str(r[0]): str(r[1]) for r in rows}
