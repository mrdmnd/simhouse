"""Tests for the Simhouse Time-Travel Browser backend and HTTP server."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, ClassVar

from simhouse_browser.backend import (
    SimhouseBrowser,
    SimhouseBrowserError,
    discover_simhouse_root,
    find_simhouse_command,
    generate_simhouse_world,
)
from simhouse_browser.server import create_server
from simhouse_browser.sql import connect, literal


def _write_synthetic_world(world_dir: Path) -> None:
    """Create a minimal valid simhouse world (format v6) with late arrivals, updates, deletes,
    announcements, FKs, and latents."""
    (world_dir / "history").mkdir(parents=True, exist_ok=True)
    (world_dir / "latents").mkdir(parents=True, exist_ok=True)

    schema = {
        "domain": "shop",
        "tables": [
            {
                "name": "customers",
                "description": "Registered shoppers",
                "pkey": "customer_id",
                "time_col": "created_at",
                "columns": [
                    {"name": "customer_id", "dtype": "int", "mutable": False, "nullable": False},
                    {
                        "name": "created_at",
                        "dtype": "timestamp",
                        "mutable": False,
                        "nullable": False,
                    },
                    {"name": "tier", "dtype": "string", "mutable": True, "nullable": False},
                    {
                        "name": "scheduled_tier",
                        "dtype": "string",
                        "mutable": True,
                        "nullable": True,
                    },
                    {
                        "name": "tier_effective_at",
                        "dtype": "timestamp",
                        "mutable": True,
                        "nullable": True,
                    },
                    {"name": "note", "dtype": "string", "mutable": True, "nullable": True},
                ],
                "foreign_keys": [],
            },
            {
                "name": "orders",
                "description": "Customer orders",
                "pkey": "order_id",
                "time_col": "ordered_at",
                "columns": [
                    {"name": "order_id", "dtype": "int", "mutable": False, "nullable": False},
                    {"name": "customer_id", "dtype": "int", "mutable": False, "nullable": False},
                    {
                        "name": "ordered_at",
                        "dtype": "timestamp",
                        "mutable": False,
                        "nullable": False,
                    },
                    {"name": "amount", "dtype": "float", "mutable": True, "nullable": False},
                ],
                "foreign_keys": [{"column": "customer_id", "references": "customers"}],
            },
        ],
    }
    manifest = {
        "format_version": 6,
        "generator": "template",
        "seed": 42,
        "domain": "shop",
        "start": "2024-01-01T00:00:00+00:00",
        "end": "2024-01-31T00:00:00+00:00",
        "n_events": 7,
        "config": {"domain": "shop", "params": {"rate": 1.5}},
    }
    (world_dir / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    (world_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    with connect(threads=2) as con:
        # Customer history:
        # 1: insert c1 on Jan 2 (recorded Jan 2) with note='vip'
        # 2: announce c1 tier->'gold' effective Jan 15 on Jan 5 (recorded Jan 5)
        # 3: insert c2 on Jan 10, recorded LATE on Jan 12 (in-flight on Jan 11!)
        # 4: apply announcement on Jan 15: c1 tier='gold', companions NULL, note->NULL
        # 5: delete c2 on Jan 20 (recorded Jan 20)
        cust_pq = world_dir / "history" / "customers.parquet"
        con.execute(
            f"""
            COPY (
                SELECT * FROM (VALUES
                    (
                        1::BIGINT, TIMESTAMPTZ '2024-01-02 00:00:00+00',
                        TIMESTAMPTZ '2024-01-02 00:00:00+00', 'insert',
                        1::BIGINT, TIMESTAMPTZ '2024-01-02 00:00:00+00',
                        'silver', NULL::VARCHAR, NULL::TIMESTAMPTZ, 'vip'
                    ),
                    (
                        2::BIGINT, TIMESTAMPTZ '2024-01-05 00:00:00+00',
                        TIMESTAMPTZ '2024-01-05 00:00:00+00', 'update',
                        1::BIGINT, TIMESTAMPTZ '2024-01-02 00:00:00+00',
                        'silver', 'gold', TIMESTAMPTZ '2024-01-15 00:00:00+00', 'vip'
                    ),
                    (
                        3::BIGINT, TIMESTAMPTZ '2024-01-10 00:00:00+00',
                        TIMESTAMPTZ '2024-01-12 00:00:00+00', 'insert',
                        2::BIGINT, TIMESTAMPTZ '2024-01-10 00:00:00+00',
                        'bronze', NULL::VARCHAR, NULL::TIMESTAMPTZ, 'new'
                    ),
                    (
                        4::BIGINT, TIMESTAMPTZ '2024-01-15 00:00:00+00',
                        TIMESTAMPTZ '2024-01-15 00:00:00+00', 'update',
                        1::BIGINT, TIMESTAMPTZ '2024-01-02 00:00:00+00',
                        'gold', NULL::VARCHAR, NULL::TIMESTAMPTZ, NULL::VARCHAR
                    ),
                    (
                        5::BIGINT, TIMESTAMPTZ '2024-01-20 00:00:00+00',
                        TIMESTAMPTZ '2024-01-20 00:00:00+00', 'delete',
                        2::BIGINT, TIMESTAMPTZ '2024-01-10 00:00:00+00',
                        'bronze', NULL::VARCHAR, NULL::TIMESTAMPTZ, 'new'
                    )
                ) AS t(
                    _event_id, _occurred_at, _recorded_at, _op,
                    customer_id, created_at, tier, scheduled_tier, tier_effective_at, note
                )
            ) TO {literal(str(cust_pq))} (FORMAT parquet)
            """
        )

        # Orders history:
        # 6: insert o1 for c1 on Jan 6 (recorded Jan 6) amount 50.0
        # 7: update o1 on Jan 18 (recorded Jan 18) amount 75.5
        ord_pq = world_dir / "history" / "orders.parquet"
        con.execute(
            f"""
            COPY (
                SELECT * FROM (VALUES
                    (
                        6::BIGINT, TIMESTAMPTZ '2024-01-06 00:00:00+00',
                        TIMESTAMPTZ '2024-01-06 00:00:00+00', 'insert',
                        101::BIGINT, 1::BIGINT,
                        TIMESTAMPTZ '2024-01-06 00:00:00+00', 50.0::DOUBLE
                    ),
                    (
                        7::BIGINT, TIMESTAMPTZ '2024-01-18 00:00:00+00',
                        TIMESTAMPTZ '2024-01-18 00:00:00+00', 'update',
                        101::BIGINT, 1::BIGINT,
                        TIMESTAMPTZ '2024-01-06 00:00:00+00', 75.5::DOUBLE
                    )
                ) AS t(
                    _event_id, _occurred_at, _recorded_at, _op,
                    order_id, customer_id, ordered_at, amount
                )
            ) TO {literal(str(ord_pq))} (FORMAT parquet)
            """
        )

        # Global events index
        ev_pq = world_dir / "events.parquet"
        con.execute(
            f"""
            COPY (
                SELECT _event_id, _occurred_at, _recorded_at, _op,
                       'customers' AS _table, customer_id AS _row_id
                FROM read_parquet({literal(str(cust_pq))})
                UNION ALL
                SELECT _event_id, _occurred_at, _recorded_at, _op,
                       'orders' AS _table, order_id AS _row_id
                FROM read_parquet({literal(str(ord_pq))})
                ORDER BY _event_id
            ) TO {literal(str(ev_pq))} (FORMAT parquet)
            """
        )

        # Latents
        lat_pq = world_dir / "latents" / "customers.parquet"
        con.execute(
            f"""
            COPY (
                SELECT * FROM (VALUES
                    (1::BIGINT, 0.85::DOUBLE),
                    (2::BIGINT, 0.25::DOUBLE)
                ) AS t(customer_id, propensity)
            ) TO {literal(str(lat_pq))} (FORMAT parquet)
            """
        )


def _write_snapshot_series(series_dir: Path, world_dir: Path) -> None:
    """Materialize two discrete snapshots from the synthetic world."""
    schema_text = (world_dir / "schema.json").read_text(encoding="utf-8")
    snap_dates = [
        ("2024-01-08T000000+0000", "2024-01-08T00:00:00+00:00"),
        ("2024-01-25T000000+0000", "2024-01-25T00:00:00+00:00"),
    ]
    browser = SimhouseBrowser(world_dir)
    world = browser._get_world(world_dir.name)
    with connect(threads=2) as con:
        for folder, as_of in snap_dates:
            sdir = series_dir / folder
            sdir.mkdir(parents=True, exist_ok=True)
            (sdir / "schema.json").write_text(schema_text, encoding="utf-8")
            (sdir / "snapshot.json").write_text(json.dumps({"as_of": as_of}), encoding="utf-8")
            for tbl in world.schema:
                sql = browser._snapshot_sql(
                    world,
                    tbl,
                    as_of=__import__("datetime").datetime.fromisoformat(as_of),
                    clock="recorded",
                )
                out_pq = literal(str(sdir / f"{tbl.name}.parquet"))
                con.execute(f"COPY ({sql}) TO {out_pq} (FORMAT parquet)")


class SimhouseBrowserUnitTests(unittest.TestCase):
    tmp: ClassVar[tempfile.TemporaryDirectory[str]]
    root: ClassVar[Path]
    world_dir: ClassVar[Path]
    series_dir: ClassVar[Path]
    batch_dir: ClassVar[Path]

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="simhouse-browser-test-")
        cls.root = Path(cls.tmp.name)
        cls.world_dir = cls.root / "single-world"
        _write_synthetic_world(cls.world_dir)

        cls.series_dir = cls.root / "snap-series"
        _write_snapshot_series(cls.series_dir, cls.world_dir)

        cls.batch_dir = cls.root / "batch"
        _write_synthetic_world(cls.batch_dir / "worlds" / "seed-000042")
        _write_snapshot_series(
            cls.batch_dir / "snapshots" / "seed-000042",
            cls.batch_dir / "worlds" / "seed-000042",
        )
        (cls.batch_dir / "batch.json").write_text(
            json.dumps({"generator": "template", "seeds": [{"seed": 42}]}),
            encoding="utf-8",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_discovery_layouts(self) -> None:
        w_root = discover_simhouse_root(self.world_dir)
        self.assertEqual(w_root.layout, "world")
        self.assertEqual(len(w_root.worlds), 1)
        self.assertEqual(w_root.worlds[0].kind, "world")

        s_root = discover_simhouse_root(self.series_dir)
        self.assertEqual(s_root.layout, "snapshot_series")
        self.assertEqual(s_root.worlds[0].kind, "snapshots")
        self.assertEqual(len(s_root.worlds[0].snapshots), 2)

        single_snap = discover_simhouse_root(self.series_dir / "2024-01-08T000000+0000")
        self.assertEqual(single_snap.layout, "single_snapshot")
        self.assertEqual(len(single_snap.worlds[0].snapshots), 1)

        b_root = discover_simhouse_root(self.batch_dir)
        self.assertEqual(b_root.layout, "batch")
        self.assertEqual(len(b_root.worlds), 1)
        self.assertEqual(b_root.worlds[0].id, "seed-000042")
        self.assertEqual(len(b_root.worlds[0].snapshots), 2)

        empty = self.root / "empty-dir"
        empty.mkdir(exist_ok=True)
        with self.assertRaises(SimhouseBrowserError):
            discover_simhouse_root(empty)

    def test_two_clock_time_travel_and_announcements(self) -> None:
        b = SimhouseBrowser(self.world_dir)
        wid = self.world_dir.name

        # On Jan 11: c2 occurred on Jan 10, recorded on Jan 12 => in-flight!
        rec_state = b.get_state(wid, "2024-01-11T00:00:00Z", clock="recorded")
        self.assertEqual(rec_state["in_flight_events"], 1)
        cust_rec = next(t for t in rec_state["tables"] if t["name"] == "customers")
        self.assertEqual(cust_rec["row_count"], 1)
        self.assertEqual(cust_rec["pending_announcements"], 1)

        occ_state = b.get_state(wid, "2024-01-11T00:00:00Z", clock="occurred")
        cust_occ = next(t for t in occ_state["tables"] if t["name"] == "customers")
        self.assertEqual(cust_occ["row_count"], 2)

        # On Jan 16: announcement has taken effect -> pending_announcements = 0, tier = 'gold'
        jan16_state = b.get_state(wid, "2024-01-16T00:00:00Z", clock="recorded")
        cust_16 = next(t for t in jan16_state["tables"] if t["name"] == "customers")
        self.assertEqual(cust_16["row_count"], 2)
        self.assertEqual(cust_16["pending_announcements"], 0)

        # Announcements-only filter works on Jan 11 and returns empty on Jan 16
        ann_11 = b.get_table_rows(wid, "customers", "2024-01-11T00:00:00Z", announcements_only=True)
        self.assertEqual(ann_11["filtered_rows"], 1)
        ann_16 = b.get_table_rows(wid, "customers", "2024-01-16T00:00:00Z", announcements_only=True)
        self.assertEqual(ann_16["filtered_rows"], 0)

    def test_diff_mode_detects_added_updated_null_and_deleted(self) -> None:
        b = SimhouseBrowser(self.world_dir)
        wid = self.world_dir.name

        # Compare Jan 13 (c1=silver+vip, c2=bronze) -> Jan 21 (c1=gold+NULL, c2 deleted)
        diff = b.get_table_rows(
            wid,
            "customers",
            "2024-01-21T00:00:00Z",
            compare_to_iso="2024-01-13T00:00:00Z",
            diff_filter="changed",
        )
        self.assertEqual(
            diff["diff_summary"],
            {"added": 0, "deleted": 1, "updated": 1, "unchanged": 0},
        )
        self.assertEqual(len(diff["rows"]), 2)

        by_status = {
            m["status"]: (r, m) for r, m in zip(diff["rows"], diff["diff_meta"], strict=True)
        }
        self.assertIn("updated", by_status)
        self.assertIn("deleted", by_status)

        upd_row, upd_meta = by_status["updated"]
        cols = [c["name"] for c in diff["columns"]]
        self.assertEqual(upd_row[cols.index("tier")], "gold")
        # Crucial: note transitioned from 'vip' -> NULL (must NOT fall back to 'vip' via COALESCE!)
        self.assertIsNone(upd_row[cols.index("note")])
        self.assertEqual(upd_meta["changed"]["tier"], "silver")
        self.assertEqual(upd_meta["changed"]["note"], "vip")

        # Compare Jan 3 (c1 only) -> Jan 13 (c1 updated w/ announcement, c2 added)
        diff2 = b.get_table_rows(
            wid,
            "customers",
            "2024-01-13T00:00:00Z",
            compare_to_iso="2024-01-03T00:00:00Z",
            diff_filter="added",
        )
        self.assertEqual(diff2["diff_summary"]["added"], 1)
        self.assertEqual(diff2["filtered_rows"], 1)
        self.assertEqual(diff2["rows"][0][0], 2)

    def test_row_lifecycle_parents_children_and_latents(self) -> None:
        b = SimhouseBrowser(self.world_dir)
        wid = self.world_dir.name

        hist = b.get_row_history(wid, "customers", 1, "2024-01-10T00:00:00Z", include_latents=True)
        self.assertTrue(hist["exists_at_as_of"])
        self.assertEqual(len(hist["versions"]), 3)
        # First 2 events visible on Jan 10, 3rd (Jan 15) is future
        self.assertEqual([v["visible_at_as_of"] for v in hist["versions"]], [True, True, False])
        self.assertIn("tier", hist["versions"][2]["changed"])
        self.assertEqual(hist["latent"], {"customer_id": 1, "propensity": 0.85})
        # Child orders at Jan 10
        self.assertEqual(len(hist["children"]), 1)
        self.assertEqual(hist["children"][0]["table"], "orders")
        self.assertEqual(hist["children"][0]["total_count"], 1)

        # Outgoing FK from order 101 -> customer 1
        oh = b.get_row_history(wid, "orders", 101, "2024-01-20T00:00:00Z")
        self.assertEqual(len(oh["parents"]), 1)
        self.assertEqual(oh["parents"][0]["table"], "customers")
        self.assertEqual(oh["parents"][0]["row"]["tier"], "gold")

    def test_snapshot_series_browsing_and_diff(self) -> None:
        b = SimhouseBrowser(self.series_dir)
        wid = self.series_dir.name

        tl = b.get_timeline(wid)
        self.assertEqual(tl["kind"], "snapshots")
        self.assertEqual(len(tl["timestamps"]), 2)
        self.assertEqual(tl["series"]["customers"], [1, 1])

        diff = b.get_table_rows(
            wid,
            "orders",
            "2024-01-25T00:00:00Z",
            compare_to_iso="2024-01-08T00:00:00Z",
        )
        self.assertEqual(diff["diff_summary"]["updated"], 1)
        self.assertEqual(diff["diff_meta"][0]["changed"]["amount"], 50.0)

        # Row history over discrete snapshots
        rh = b.get_row_history(wid, "orders", 101, "2024-01-25T00:00:00Z")
        self.assertEqual(len(rh["versions"]), 2)
        self.assertEqual(rh["versions"][0]["op"], "insert")
        self.assertEqual(rh["versions"][1]["op"], "update")

    def test_events_timeline_latents_and_sql(self) -> None:
        b = SimhouseBrowser(self.world_dir)
        wid = self.world_dir.name

        tl = b.get_timeline(wid, buckets=15)
        self.assertEqual(len(tl["activity"]), 15)
        self.assertEqual(tl["series"]["customers"][-1], 1)  # c1 alive, c2 deleted
        self.assertEqual(tl["series"]["orders"][-1], 1)

        in_flight = b.get_events(wid, "2024-01-11T00:00:00Z", scope="in_flight")
        self.assertEqual(in_flight["filtered_events"], 1)
        self.assertEqual(in_flight["events"][0]["event_id"], 3)
        self.assertGreater(in_flight["events"][0]["lag_seconds"], 0)

        lat = b.get_latent_table(wid, "customers")
        self.assertEqual(lat["total_rows"], 2)

        sql_res = b.run_sql(
            wid,
            "SELECT c.tier, o.amount FROM customers c "
            "JOIN orders o ON c.customer_id = o.customer_id",
            as_of_iso="2024-01-10T00:00:00Z",
        )
        self.assertEqual(sql_res["rows"], [["silver", 50.0]])

        meta_res = b.run_sql(
            wid,
            "SELECT count(*) FROM _events WHERE _recorded_at > _occurred_at",
            as_of_iso="2024-01-10T00:00:00Z",
            include_meta=True,
        )
        self.assertEqual(meta_res["rows"], [[1]])

    def test_http_server_endpoints(self) -> None:
        server = create_server(self.batch_dir, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"

        def get_json(path: str) -> dict[str, Any]:
            with urllib.request.urlopen(f"{base}{path}") as resp:
                data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
                return data

        def post_json(path: str, body: dict[str, Any]) -> dict[str, Any]:
            req = urllib.request.Request(
                f"{base}{path}",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
                return data

        try:
            with urllib.request.urlopen(f"{base}/") as resp:
                html = resp.read().decode("utf-8")
                self.assertIn("Simhouse Time-Travel Browser", html)

            cfg = get_json("/api/config")
            self.assertTrue(cfg["ready"])
            self.assertEqual(cfg["layout"], "batch")

            worlds = get_json("/api/worlds")
            self.assertEqual(len(worlds["worlds"]), 1)
            wid = worlds["worlds"][0]["id"]

            detail = get_json(f"/api/world?id={wid}")
            self.assertEqual(detail["domain"], "shop")

            st = get_json(f"/api/state?world={wid}&as_of=2024-01-16T00:00:00Z")
            self.assertEqual(st["total_rows"], 3)

            tbl = get_json(f"/api/table?world={wid}&table=customers&as_of=2024-01-16T00:00:00Z")
            self.assertEqual(tbl["total_rows"], 2)

            sql_out = post_json(
                "/api/sql",
                {
                    "world": wid,
                    "sql": "SELECT count(*) FROM orders",
                    "as_of": "2024-01-16T00:00:00Z",
                },
            )
            self.assertEqual(sql_out["rows"], [[1]])

            # Switch path dynamically to snapshot series
            cfg2 = post_json("/api/path", {"path": str(self.series_dir)})
            self.assertEqual(cfg2["layout"], "snapshot_series")

            # Unknown route -> 404
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"{base}/api/does-not-exist")
            self.assertEqual(ctx.exception.code, 404)
        finally:
            server.shutdown()
            server.server_close()


@unittest.skipIf(find_simhouse_command() is None, "simhouse binary/cargo unavailable")
class SimhouseLiveGeneratorBrowserTests(unittest.TestCase):
    @unittest.skipIf(
        not os.environ.get("OPENROUTER_API_KEY"),
        "OPENROUTER_API_KEY is required for simhouse generate",
    )
    def test_generated_world_matches_browser_replay(self) -> None:
        with tempfile.TemporaryDirectory(prefix="simhouse-browser-live-") as tmp:
            out = Path(tmp) / "random-world"
            generate_simhouse_world(
                out,
                seed=7,
                days=60.0,
                tables=6,
            )
            browser = SimhouseBrowser(out)
            wid = out.name
            world = browser.get_world(wid)
            self.assertTrue(world["domain"])
            self.assertIsNotNone(world["narrative"])
            self.assertGreater(world["n_events"], 0)
            self.assertEqual(len(world["tables"]), 6)

            tl = browser.get_timeline(wid, buckets=20)
            self.assertEqual(len(tl["activity"]), 20)

            st = browser.get_state(
                wid,
                "2024-02-15T00:00:00Z",
                compare_to_iso="2024-01-15T00:00:00Z",
            )
            self.assertGreater(st["total_rows"], 0)
            first_table = world["tables"][0]["name"]
            page = browser.get_table_rows(
                wid,
                first_table,
                "2024-02-15T00:00:00Z",
                compare_to_iso="2024-01-15T00:00:00Z",
            )
            self.assertEqual(len(page["rows"]), len(page["diff_meta"]))

    def test_narrative_world_surfaces_beats_in_browser(self) -> None:
        with tempfile.TemporaryDirectory(prefix="simhouse-browser-narrative-") as tmp:
            world_dir = Path(tmp) / "narrative-world"
            _write_synthetic_world(world_dir)
            manifest_path = world_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["config"]["narrative"] = {
                "mode": "planned",
                "model": "mock/planner",
                "attempts": 1,
                "arcs": [
                    {"id": "arc_1", "title": "Promo surge", "theme": "promo", "summary": "Test"}
                ],
                "beats": [
                    {
                        "id": "b1",
                        "arc_id": "arc_1",
                        "day": 10.0,
                        "occurred_at": "2024-01-11T00:00:00+00:00",
                        "title": "Launch promo",
                        "description": "Demand jumps.",
                        "kind": "intervention",
                        "interventions": [],
                    }
                ],
                "stats": {
                    "beats_fired": 1,
                    "cohort_rows_spawned": 0,
                    "burst_rows_emitted": 0,
                    "lifecycle_mutations": 0,
                    "corrections_applied": 0,
                },
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            beats_pq = world_dir / "latents" / "_narrative_beats.parquet"
            with connect(threads=2) as con:
                con.execute(
                    f"""
                    COPY (
                        SELECT
                            'b1' AS beat_id,
                            'arc_1' AS arc_id,
                            'intervention' AS kind,
                            TIMESTAMPTZ '2024-01-11 00:00:00+00' AS occurred_at,
                            10.0::DOUBLE AS day,
                            'Launch promo' AS title,
                            'Demand jumps.' AS description
                    ) TO {literal(str(beats_pq))} (FORMAT parquet)
                    """
                )

            browser = SimhouseBrowser(world_dir)
            wid = world_dir.name
            listed = browser.list_worlds()["worlds"]
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["narrative_mode"], "planned")
            self.assertEqual(listed[0]["narrative_beats"], 1)
            world = browser.get_world(wid)
            narrative = world["narrative"]
            self.assertIsNotNone(narrative)
            self.assertEqual(narrative["mode"], "planned")
            self.assertEqual(len(narrative["beats"]), 1)
            self.assertIn("occurred_at", narrative["beats"][0])
            self.assertIn("_narrative_beats", world["latents"])

    def test_schema_evolution_table_lifecycle_and_sql_gating(self) -> None:
        with tempfile.TemporaryDirectory(prefix="simhouse-lifecycle-test-") as td:
            world_dir = Path(td) / "evolving_world"
            _write_synthetic_world(world_dir)

            schema_path = world_dir / "schema.json"
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            for tbl in schema["tables"]:
                if tbl["name"] == "orders":
                    tbl["created_at"] = "2024-01-10T00:00:00+00:00"
                    tbl["deprecated_at"] = "2024-01-16T00:00:00+00:00"
                    tbl["dropped_at"] = "2024-01-22T00:00:00+00:00"
            schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")

            browser = SimhouseBrowser(world_dir)
            wid = world_dir.name

            # Pre-launch (Jan 8): orders does not exist yet
            st_pre = browser.get_state(wid, "2024-01-08T00:00:00Z")
            self.assertEqual(st_pre["active_tables_count"], 1)
            self.assertEqual(st_pre["total_tables_count"], 2)
            orders_pre = next(t for t in st_pre["tables"] if t["name"] == "orders")
            self.assertEqual(orders_pre["lifecycle"], "not_yet_launched")
            self.assertFalse(orders_pre["exists_at"])
            self.assertEqual(orders_pre["row_count"], 0)

            # SQL console at pre-launch must NOT mount orders view
            sql_pre = browser.run_sql(wid, "SELECT count(*) FROM customers", "2024-01-08T00:00:00Z")
            self.assertEqual(sql_pre["views"], ["customers"])
            with self.assertRaises(SimhouseBrowserError):
                browser.run_sql(wid, "SELECT * FROM orders", "2024-01-08T00:00:00Z")

            # Live window (Jan 12): orders active
            st_live = browser.get_state(wid, "2024-01-12T00:00:00Z")
            self.assertEqual(st_live["active_tables_count"], 2)
            orders_live = next(t for t in st_live["tables"] if t["name"] == "orders")
            self.assertEqual(orders_live["lifecycle"], "active")
            self.assertTrue(orders_live["exists_at"])
            self.assertEqual(orders_live["row_count"], 1)

            # Deprecated grace window (Jan 18): still readable, marked deprecated
            st_dep = browser.get_state(wid, "2024-01-18T00:00:00Z")
            orders_dep = next(t for t in st_dep["tables"] if t["name"] == "orders")
            self.assertEqual(orders_dep["lifecycle"], "deprecated")
            self.assertTrue(orders_dep["exists_at"])
            self.assertEqual(orders_dep["row_count"], 1)

            # Post-drop (Jan 25): orders absent from state & SQL views, diff shows deleted
            st_drop = browser.get_state(wid, "2024-01-25T00:00:00Z")
            self.assertEqual(st_drop["active_tables_count"], 1)
            orders_drop = next(t for t in st_drop["tables"] if t["name"] == "orders")
            self.assertEqual(orders_drop["lifecycle"], "dropped")
            self.assertFalse(orders_drop["exists_at"])
            self.assertEqual(orders_drop["row_count"], 0)

            sql_drop = browser.run_sql(
                wid, "SELECT count(*) FROM customers", "2024-01-25T00:00:00Z"
            )
            self.assertEqual(sql_drop["views"], ["customers"])

            diff_drop = browser.get_table_rows(
                wid,
                "orders",
                "2024-01-25T00:00:00Z",
                compare_to_iso="2024-01-18T00:00:00Z",
            )
            self.assertEqual(diff_drop["lifecycle"], "dropped")
            self.assertEqual(diff_drop["diff_summary"]["deleted"], 1)

            tl = browser.get_timeline(wid, buckets=15)
            self.assertEqual(tl["series"]["orders"][0], 0)
            self.assertEqual(tl["series"]["orders"][-1], 0)


if __name__ == "__main__":
    unittest.main()
