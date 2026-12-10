"""End-to-end tests for the `simhouse` PyO3 Python library."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import simhouse


def _ts(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def _write_test_world(world_dir: Path) -> None:
    """Write a minimal valid simhouse v6 on-disk world for testing `World.open`."""
    history_dir = world_dir / "history"
    history_dir.mkdir(parents=True, exist_ok=True)

    schema = {
        "domain": "retail",
        "tables": [
            {
                "name": "customers",
                "pkey": "customer_id",
                "columns": [
                    {"name": "customer_id", "dtype": "int", "nullable": False},
                    {"name": "region", "dtype": "string", "nullable": False},
                ],
            },
            {
                "name": "orders",
                "pkey": "order_id",
                "columns": [
                    {"name": "order_id", "dtype": "int", "nullable": False},
                    {
                        "name": "customer_id",
                        "dtype": "int",
                        "nullable": False,
                        "references": "customers",
                    },
                    {"name": "amount", "dtype": "float", "nullable": False},
                ],
            },
        ],
    }
    (world_dir / "schema.json").write_text(json.dumps(schema), encoding="utf-8")

    ts_type = pa.timestamp("us", tz="UTC")
    customers_tbl = pa.table(
        {
            "_event_id": pa.array([0, 1], type=pa.int64()),
            "_occurred_at": pa.array([_ts(2024, 1, 5), _ts(2024, 2, 10)], type=ts_type),
            "_recorded_at": pa.array([_ts(2024, 1, 5), _ts(2024, 2, 10)], type=ts_type),
            "_op": pa.array(["insert", "insert"], type=pa.string()),
            "customer_id": pa.array([1, 2], type=pa.int64()),
            "region": pa.array(["west", "east"], type=pa.string()),
        }
    )
    pq.write_table(customers_tbl, history_dir / "customers.parquet", compression="zstd")

    orders_tbl = pa.table(
        {
            "_event_id": pa.array([2, 3, 4], type=pa.int64()),
            "_occurred_at": pa.array(
                [_ts(2024, 1, 15), _ts(2024, 2, 20), _ts(2024, 3, 1)], type=ts_type
            ),
            "_recorded_at": pa.array(
                [_ts(2024, 1, 15), _ts(2024, 2, 20), _ts(2024, 3, 1)], type=ts_type
            ),
            "_op": pa.array(["insert", "insert", "update"], type=pa.string()),
            "order_id": pa.array([101, 102, 101], type=pa.int64()),
            "customer_id": pa.array([1, 2, 1], type=pa.int64()),
            "amount": pa.array([50.0, 120.0, 75.0], type=pa.float64()),
        }
    )
    pq.write_table(orders_tbl, history_dir / "orders.parquet", compression="zstd")

    manifest = {
        "format_version": 6,
        "generator": "random",
        "seed": 7,
        "domain": "retail",
        "start": "2024-01-01T00:00:00Z",
        "end": "2024-03-31T00:00:00Z",
        "n_events": 5,
        "config": {
            "narrative": {
                "mode": "planned",
                "model": "test/model",
                "attempts": 1,
                "arcs": [{"id": "arc_1", "title": "Promo", "theme": "promo", "summary": "Test"}],
                "beats": [
                    {
                        "id": "b1",
                        "arc_id": "arc_1",
                        "day": 45.0,
                        "title": "Mid-quarter promo",
                        "description": "Promo launches.",
                    }
                ],
            }
        },
    }
    (world_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class SimhousePythonLibraryTest(unittest.TestCase):
    def test_open_snapshot_sql_duckdb_and_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            world_dir = Path(tmp) / "world"
            _write_test_world(world_dir)

            world = simhouse.World.open(world_dir)
            self.assertEqual(world.seed, 7)
            self.assertEqual(world.domain, "retail")
            self.assertEqual(world.tables, ["customers", "orders"])
            self.assertEqual(world.n_events, 5)
            self.assertAlmostEqual(world.days, 90.0, places=3)
            self.assertIsNotNone(world.timeline)

            early = world.snapshot(day=30.0)
            late = world.snapshot(day=80.0)
            self.assertEqual(set(early.tables), {"customers", "orders"})
            self.assertGreater(late.as_of, early.as_of)

            # In-memory Arrow export & SQL query (no temp files).
            orders_late = late.table("orders")
            self.assertEqual(orders_late.num_rows, 2)
            res = late.sql('SELECT COUNT(*) AS n, SUM(amount) AS total FROM "orders"')
            self.assertEqual(res.column("n").to_pylist(), [2])
            self.assertEqual(res.column("total").to_pylist(), [195.0])

            # DuckDB context manager pre-mounts all visible tables in UTC.
            with late.duckdb() as con:
                tz_row = con.execute("SELECT current_setting('TimeZone')").fetchone()
                assert tz_row is not None
                self.assertEqual(tz_row[0], "UTC")
                cnt_row = con.execute('SELECT COUNT(*) FROM "customers"').fetchone()
                assert cnt_row is not None
                self.assertEqual(cnt_row[0], 2)

            # Diff between snapshots reports positive activity and narrative beats in (day 30, 80].
            diff = late.diff(early)
            self.assertEqual(diff.from_as_of, early.as_of)
            self.assertEqual(diff.to_as_of, late.as_of)
            total_changes = sum(t.inserts + t.updates + t.deletes for t in diff.tables)
            self.assertEqual(total_changes, 3)
            self.assertEqual(len(diff.beats), 1)
            self.assertEqual(diff.beats[0]["id"], "b1")

    def test_save_open_and_materialize_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "src_world"
            _write_test_world(src_dir)
            world = simhouse.World.open(src_dir)

            saved_dir = Path(tmp) / "saved_world"
            world.save(saved_dir)
            reopened = simhouse.World.open(saved_dir)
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
