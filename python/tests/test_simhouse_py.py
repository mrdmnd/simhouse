"""End-to-end tests for the `simhouse` PyO3 Python library."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import simhouse


class SimhousePythonLibraryTest(unittest.TestCase):
    def test_generate_snapshot_sql_duckdb_and_diff(self) -> None:
        world = simhouse.generate(seed=7, tables=6, days=90.0)
        self.assertEqual(world.seed, 7)
        self.assertEqual(len(world.tables), 6)
        self.assertGreater(world.n_events, 0)
        self.assertAlmostEqual(world.days, 90.0, places=3)

        early = world.snapshot(day=30.0)
        late = world.snapshot(day=80.0)
        self.assertEqual(set(early.tables), set(world.tables))
        self.assertGreater(late.as_of, early.as_of)

        # In-memory Arrow export & SQL query (no temp files).
        first_table = late.tables[0]
        arrow_tbl = late.table(first_table)
        res = late.sql(f'SELECT COUNT(*) AS n FROM "{first_table}"')
        self.assertEqual(res.column("n").to_pylist(), [arrow_tbl.num_rows])

        # DuckDB context manager pre-mounts all visible tables in UTC.
        with late.duckdb() as con:
            tz_row = con.execute("SELECT current_setting('TimeZone')").fetchone()
            assert tz_row is not None
            self.assertEqual(tz_row[0], "UTC")
            cnt_row = con.execute(f'SELECT COUNT(*) FROM "{first_table}"').fetchone()
            assert cnt_row is not None
            self.assertEqual(cnt_row[0], arrow_tbl.num_rows)

        # Diff between snapshots reports positive activity over (day 30, day 80].
        diff = late.diff(early)
        self.assertEqual(diff.from_as_of, early.as_of)
        self.assertEqual(diff.to_as_of, late.as_of)
        total_changes = sum(t.inserts + t.updates + t.deletes for t in diff.tables)
        self.assertGreater(total_changes, 0)

    def test_save_open_and_materialize_roundtrip(self) -> None:
        world = simhouse.generate(seed=11, tables=5, days=60.0)
        with tempfile.TemporaryDirectory() as tmp:
            world_dir = Path(tmp) / "world"
            world.save(world_dir)
            reopened = simhouse.World.open(world_dir)
            self.assertEqual(reopened.seed, world.seed)
            self.assertEqual(reopened.tables, world.tables)
            self.assertEqual(reopened.n_events, world.n_events)

            snap_mem = world.snapshot(frac=0.75)
            snap_disk = reopened.snapshot(frac=0.75)
            for t in snap_mem.tables:
                self.assertEqual(snap_mem.table(t).num_rows, snap_disk.table(t).num_rows)

            snap_dir = Path(tmp) / "snap"
            snap_mem.materialize(snap_dir)
            self.assertTrue((snap_dir / "schema.json").is_file())
            self.assertTrue((snap_dir / "snapshot.json").is_file())
            for t in snap_mem.tables:
                self.assertTrue((snap_dir / f"{t}.parquet").is_file())


if __name__ == "__main__":
    unittest.main()
