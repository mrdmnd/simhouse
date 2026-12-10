"""Cross-check simhouse's Rust snapshot writer against an independent DuckDB SQL snapshot.

simhouse (``simhouse/``, Rust) writes each world's full history as Parquet: one row per event, with
``_occurred_at`` (when the change happened) and ``_recorded_at`` (when the database learned of
it). A snapshot as of T holds, per row, the last event recorded by T. Here the snapshots simhouse
materializes are recomputed from ``history/*.parquet`` with SQL and compared row-for-row,
including column names and types (timestamps must read as ``TIMESTAMP WITH TIME ZONE``).

The simhouse binary comes from ``$SIMHOUSE_BIN`` or ``cargo run --release``; without either, the
tests are skipped.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

import duckdb

REPO = Path(__file__).resolve().parents[2]
SIMHOUSE_MANIFEST = REPO / "Cargo.toml"
META = ("_event_id", "_occurred_at", "_recorded_at", "_op")
EFFECTIVE_SUFFIX = "_effective_at"
DAYS = 120

# (extra generate args, seed): two random warehouse worlds with distinct seeds/sizes.
WORLDS: tuple[tuple[tuple[str, ...], int], ...] = (
    ((), 3),
    (("--tables", "8"), 7),
)
PROBES: tuple[str, ...] = ("2024-02-15T00:00:00Z", "2024-04-01T12:00:00Z", "2024-04-20T00:00:00Z")


def _simhouse_command() -> list[str] | None:
    if binary := os.environ.get("SIMHOUSE_BIN"):
        return [binary]
    cargo = shutil.which("cargo")
    if cargo is None or not SIMHOUSE_MANIFEST.exists():
        return None
    return [cargo, "run", "--release", "--quiet", "--manifest-path", str(SIMHOUSE_MANIFEST), "--"]


SIMHOUSE = _simhouse_command()


def _simhouse(*args: str) -> None:
    assert SIMHOUSE is not None
    subprocess.run([*SIMHOUSE, *args], check=True, capture_output=True, text=True)


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _describe(con: duckdb.DuckDBPyConnection, query: str) -> list[tuple[str, str]]:
    return [(str(row[0]), str(row[1])) for row in con.execute(f"DESCRIBE {query}").fetchall()]


def _snapshot_sql(history: Path, table: dict[str, Any], as_of: str) -> str:
    columns = ", ".join(_quote(c["name"]) for c in table["columns"])
    pkey = _quote(table["pkey"])
    return f"""
        SELECT {columns} FROM (
            SELECT *, row_number() OVER (PARTITION BY {pkey} ORDER BY _event_id DESC) AS _rank
            FROM read_parquet('{history}')
            WHERE _recorded_at <= TIMESTAMPTZ '{as_of}'
        )
        WHERE _rank = 1 AND _op <> 'delete'
    """


@unittest.skipIf(
    SIMHOUSE is None,
    "simhouse binary unavailable (set SIMHOUSE_BIN or install cargo)",
)
@unittest.skipIf(
    not os.environ.get("OPENROUTER_API_KEY"),
    "OPENROUTER_API_KEY is required for simhouse generate",
)
class SimhouseSnapshotCrossCheck(unittest.TestCase):
    tmp: ClassVar[tempfile.TemporaryDirectory[str]]
    root: ClassVar[Path]

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="simhouse-crosscheck-")
        cls.root = Path(cls.tmp.name)
        for generator, seed in WORLDS:
            world = cls.root / f"world-{seed}"
            _simhouse(
                "generate",
                "--seed",
                str(seed),
                *generator,
                "--days",
                str(DAYS),
                "--out",
                str(world),
            )
            for k, as_of in enumerate(PROBES):
                _simhouse(
                    "snapshot",
                    str(world),
                    "--at",
                    as_of,
                    "--out",
                    str(cls.root / f"snapshot-{seed}-{k}"),
                )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _schema(self, seed: int) -> dict[str, Any]:
        schema: dict[str, Any] = json.loads(
            (self.root / f"world-{seed}" / "schema.json").read_text()
        )
        return schema

    def test_snapshots_match_sql_over_history(self) -> None:
        con = duckdb.connect()
        for _, seed in WORLDS:
            world = self.root / f"world-{seed}"
            total = pending = 0
            for k, as_of in enumerate(PROBES):
                snapshot = self.root / f"snapshot-{seed}-{k}"
                meta = json.loads((snapshot / "snapshot.json").read_text())
                self.assertEqual(
                    datetime.fromisoformat(meta["as_of"]), datetime.fromisoformat(as_of)
                )
                for table in self._schema(seed)["tables"]:
                    name, pkey = table["name"], _quote(table["pkey"])
                    where = f"seed={seed} as_of={as_of} table={name}"
                    expected_sql = _snapshot_sql(
                        world / "history" / f"{name}.parquet", table, as_of
                    )
                    actual_sql = f"SELECT * FROM read_parquet('{snapshot / f'{name}.parquet'}')"
                    self.assertEqual(
                        _describe(con, actual_sql), _describe(con, expected_sql), where
                    )
                    expected = con.execute(f"{expected_sql} ORDER BY {pkey}").fetchall()
                    actual = con.execute(f"{actual_sql} ORDER BY {pkey}").fetchall()
                    self.assertEqual(actual, expected, where)
                    total += len(actual)
                    for column in table["columns"]:
                        if not column["name"].endswith(EFFECTIVE_SUFFIX):
                            continue
                        effective = _quote(column["name"])
                        stale, waiting = con.execute(
                            f"SELECT count(*) FILTER ({effective} <= TIMESTAMPTZ '{as_of}'), "
                            f"count({effective}) FROM ({actual_sql})"
                        ).fetchall()[0]
                        self.assertEqual(stale, 0, f"{where}: announcement past its effective time")
                        pending += waiting
            self.assertGreater(total, 0, f"seed={seed}: empty snapshots prove nothing")
            self.assertGreater(pending, 0, f"seed={seed}: no pending announcements exercised")

    def test_history_is_causal_and_recorded_in_order(self) -> None:
        con = duckdb.connect()
        for _, seed in WORLDS:
            for table in self._schema(seed)["tables"]:
                history = self.root / f"world-{seed}" / "history" / f"{table['name']}.parquet"
                types = dict(_describe(con, f"SELECT * FROM read_parquet('{history}')"))
                self.assertEqual([*types][: len(META)], list(META))
                for column in ("_occurred_at", "_recorded_at"):
                    self.assertEqual(types[column], "TIMESTAMP WITH TIME ZONE")
                for column in table["columns"]:
                    if column["dtype"] == "timestamp":
                        self.assertEqual(types[column["name"]], "TIMESTAMP WITH TIME ZONE")
                early, out_of_order = con.execute(
                    f"""
                    SELECT count(*) FILTER (_recorded_at < _occurred_at),
                           count(*) FILTER (_recorded_at < _previous_recorded)
                    FROM (
                        SELECT *, lag(_recorded_at) OVER (
                            PARTITION BY {_quote(table["pkey"])} ORDER BY _event_id
                        ) AS _previous_recorded
                        FROM read_parquet('{history}')
                    )
                    """
                ).fetchall()[0]
                self.assertEqual((early, out_of_order), (0, 0), table["name"])


if __name__ == "__main__":
    unittest.main()
