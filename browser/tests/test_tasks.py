"""Tests for the simhouse browser's evaluation-task catalog, agent runs, and their HTTP routes."""

from __future__ import annotations

import json
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

# `unittest discover -s tests` puts this directory on sys.path.
from test_browser import _write_synthetic_world

from simhouse_browser.runs import (
    RunError,
    RunManager,
    RunRecord,
    validate_run_request,
)
from simhouse_browser.server import create_server
from simhouse_browser.sql import connect, literal
from simhouse_browser.tasks import (
    TaskCatalogError,
    format_timedelta,
    legacy_label_warnings,
    load_analytical_tasks,
    load_forecast_tasks,
    normalize_forecast_task,
    run_snapshot_sql,
)

_ANCHOR = "2024-01-16T00:00:00+00:00"


def _get_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url) as resp:
        data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        return data


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _analytical_task(task_id: str, question: str, gold_sql: str) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "snapshot_ids": ["snap_01"],
        "anchor": _ANCHOR,
        "question": question,
        "output_contract": {"grain": "one row per tier", "columns": [], "ordered": False},
        "gold_sql": gold_sql,
        "gold_row_count": 1,
        "gold_columns": ["tier", "n"],
        "elicited_beat_ids": ["beat_1"],
        "intervention_types": ["ingest_incident"],
        "trap_count": 1,
    }


def _write_evals(world_dir: Path) -> None:
    """Write forecast + analytical eval files: one refined task, one that never got audited."""
    base = world_dir / "evals"
    _write_json(
        base / "forecast" / "proposals.json",
        {
            "model": "openrouter|test/proposer",
            "turns": 4,
            "sql_queries_executed": 9,
            "tasks": [
                {
                    "task_id": "fc_001",
                    "name": "legacy-layout",
                    "description": "Predict X.",
                    "subtype": "binary",
                    "label_family": "churn",
                    "entity_table": "customers",
                    "entity_col": "customer_id",
                    "target_col": "churned",
                    "time_col": "timestamp",
                    "anchor": _ANCHOR,
                    "snapshot_ids": ["snap_01"],
                    "horizon_days": 21.0,
                    "eligibility_sql": "SELECT customer_id FROM customers",
                    "label_sql": "SELECT 1",
                    "eligible_count": 2,
                    "tags": ["a"],
                },
                {
                    "task_id": "fc_002",
                    "name": "template-layout",
                    "description": "Predict Y.",
                    "subtype": "count",
                    "label_family": "count",
                    "entity_table": "customers",
                    "entity_col": "customer_id",
                    "target_col": "n",
                    "time_col": "date",
                    "timedelta": "21 days 00:00:00",
                    "horizon_days": 21.0,
                    "sql": "SELECT 1 /* {timedelta} */",
                    "validated_rows": 40,
                    "baselines": {"n_pairs": 10, "persistence_error": 0.3},
                },
            ],
        },
    )
    _write_json(
        base / "analytical" / "proposals.json",
        {
            "model": "deterministic|narrative_ir",
            "tasks": [
                _analytical_task("an_001", "Original question?", "SELECT 1 AS n"),
                _analytical_task("an_002", "Unaudited question?", "SELECT 2 AS n"),
            ],
        },
    )
    refined = _analytical_task("an_001", "Refined question with exact bounds?", "SELECT 1 AS n")
    _write_json(
        base / "analytical" / "audited.json",
        {
            "verifier_model": "openrouter|test/verifier",
            "reports": [
                {
                    "task_id": "an_001",
                    "passed": True,
                    "verifier_passes": 2,
                    "verifier_trials": 2,
                    "notes": ["passed 2/2 hinted blind-repro trials"],
                    "final_task": refined,
                }
            ],
            "passed_tasks": [refined],
        },
    )
    _write_json(
        base / "analytical" / "calibrated.json",
        {
            "panel_models": ["openrouter|test/a", "openrouter|test/b"],
            "rollouts_per_model": 1,
            "band": {"min_pass_rate": 0.01, "max_pass_rate": 0.99},
            "reports": [
                {
                    "task_id": "an_001",
                    "total_passes": 1,
                    "total_rollouts": 2,
                    "total_llm_errors": 0,
                    "aggregate_pass_rate": 0.5,
                    "model_spread": 1.0,
                    "bucket": "calibrated",
                    "per_model": [{"model": "openrouter|test/a", "passes": 1, "rollouts": 1}],
                    "rollouts": [
                        {
                            "model": "openrouter|test/a",
                            "rollout_idx": 0,
                            "passed": True,
                            "turns": 3,
                            "sql_queries": 2,
                            "submitted_sql": "SELECT 1 AS n",
                        }
                    ],
                }
            ],
        },
    )


class TaskCatalogTests(unittest.TestCase):
    tmp: ClassVar[tempfile.TemporaryDirectory[str]]
    world_dir: ClassVar[Path]

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="simhouse-tasks-test-")
        cls.world_dir = Path(cls.tmp.name) / "world"
        _write_synthetic_world(cls.world_dir)
        _write_evals(cls.world_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_forecast_layouts_are_normalized(self) -> None:
        catalog = load_forecast_tasks(self.world_dir)
        assert catalog is not None
        self.assertEqual(catalog["proposer_turns"], 4)
        legacy, template = catalog["tasks"]

        self.assertEqual(legacy["layout"], "legacy")
        self.assertEqual(
            [b["label"] for b in legacy["sql_blocks"]], ["Eligibility cohort", "Label query"]
        )
        self.assertEqual(legacy["eligible_count"], 2)

        self.assertEqual(template["layout"], "template")
        self.assertEqual(template["eligible_count"], 40)
        self.assertEqual(template["baselines"]["persistence_error"], 0.3)
        self.assertEqual(len(template["sql_blocks"]), 1)

    def test_forecast_task_without_sql_has_no_blocks(self) -> None:
        task = normalize_forecast_task({"task_id": "fc_x", "name": "n"})
        self.assertEqual(task["sql_blocks"], [])
        self.assertIsNone(task["eligible_count"])

    def test_missing_eval_files_yield_none(self) -> None:
        with tempfile.TemporaryDirectory() as empty:
            self.assertIsNone(load_forecast_tasks(Path(empty)))
            self.assertIsNone(load_analytical_tasks(Path(empty)))

    def test_analytical_merges_audit_calibration_and_beats(self) -> None:
        narrative = {
            "beats": [
                {
                    "id": "beat_1",
                    "title": "Retries arrive late",
                    "kind": "crisis",
                    "interventions": [{"type": "ingest_incident"}],
                }
            ]
        }
        catalog = load_analytical_tasks(self.world_dir, narrative)
        assert catalog is not None
        self.assertEqual(catalog["panel_models"], ["openrouter|test/a", "openrouter|test/b"])
        refined, unaudited = catalog["tasks"]

        # The audit's Spec-Refiner version is what is shown, and what `simhouse run` resolves.
        self.assertEqual(refined["question"], "Refined question with exact bounds?")
        self.assertTrue(refined["refined"])
        self.assertEqual(refined["original_question"], "Original question?")
        self.assertTrue(refined["audit"]["passed"])
        self.assertEqual(refined["calibration"]["bucket"], "calibrated")
        self.assertEqual(refined["calibration"]["rollouts"][0]["turns"], 3)
        self.assertEqual(refined["beats"][0]["title"], "Retries arrive late")
        self.assertEqual(refined["beats"][0]["intervention_types"], ["ingest_incident"])

        self.assertEqual(unaudited["task_id"], "an_002")
        self.assertFalse(unaudited["refined"])
        self.assertIsNone(unaudited["audit"])
        self.assertIsNone(unaudited["calibration"])
        self.assertEqual(unaudited["beats"][0]["title"], "Retries arrive late")

    def test_beats_without_a_narrative_still_surface_their_ids(self) -> None:
        catalog = load_analytical_tasks(self.world_dir)
        assert catalog is not None
        self.assertEqual(catalog["tasks"][0]["beats"], [{"id": "beat_1"}])

    def test_malformed_json_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "evals" / "forecast" / "proposals.json"
            bad.parent.mkdir(parents=True)
            bad.write_text("{not json", encoding="utf-8")
            with self.assertRaises(TaskCatalogError):
                load_forecast_tasks(Path(tmp))


class SnapshotSqlTests(unittest.TestCase):
    def test_runs_against_latest_snapshot_with_timestamps_view(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            world = Path(tmp)
            for name, as_of, n in (
                ("snap_01", "2024-01-10T00:00:00+00:00", 1),
                ("snap_02", _ANCHOR, 3),
            ):
                snap = world / "snapshots" / name
                snap.mkdir(parents=True)
                (snap / "snapshot.json").write_text(json.dumps({"as_of": as_of}), encoding="utf-8")
                with connect() as con:
                    con.execute(
                        f"COPY (SELECT range AS id FROM range({n})) "
                        f"TO {literal(str(snap / 'items.parquet'))} (FORMAT parquet)"
                    )

            out = run_snapshot_sql(
                world, "SELECT count(*) AS n, (SELECT timestamp FROM timestamps) AS ts FROM items"
            )
            self.assertEqual(out["columns"], ["n", "ts"])
            self.assertEqual(out["rows"][0][0], 3)  # latest snapshot, not snap_01
            self.assertEqual(out["as_of"], _ANCHOR)

            limited = run_snapshot_sql(world, "SELECT id FROM items", limit=2)
            self.assertEqual(len(limited["rows"]), 2)
            self.assertTrue(limited["truncated"])

            with self.assertRaises(TaskCatalogError):
                run_snapshot_sql(world, "SELECT * FROM missing_table")

    def test_no_snapshots_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(TaskCatalogError):
            run_snapshot_sql(Path(tmp), "SELECT 1")


_FAKE_SIMHOUSE = textwrap.dedent(
    """
    import json, sys, time
    mode = sys.argv[sys.argv.index("--task") + 1]
    def emit(event):
        print(json.dumps(event), flush=True)
    def start(task_id):
        emit({"type": "start", "task_id": task_id, "model": "fake|m",
              "max_turns": 5, "reasoning": "low"})
    if mode == "ok":
        start("ok")
        emit({"type": "assistant", "turn": 1, "content": "hi", "tool_calls": [], "elapsed_ms": 1})
        emit({"type": "result", "task_id": "ok", "model": "fake|m", "passed": True, "turns": 1,
              "sql_queries": 0, "failure_kind": None, "elapsed_ms": 7})
    elif mode == "boom":
        print("kaboom: missing key", file=sys.stderr)
        sys.exit(2)
    elif mode == "hang":
        start("hang")
        time.sleep(60)
    """
)


class RunManagerTests(unittest.TestCase):
    tmp: ClassVar[tempfile.TemporaryDirectory[str]]
    script: ClassVar[Path]

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="simhouse-runs-test-")
        cls.script = Path(cls.tmp.name) / "fake_simhouse.py"
        cls.script.write_text(_FAKE_SIMHOUSE, encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _start(
        self, manager: RunManager, world: Path, task: str, model: str | None = None
    ) -> RunRecord:
        return manager.start(
            [sys.executable, str(self.script)],
            world_id="w",
            world_path=world,
            task_id=task,
            model=model,
            max_turns=5,
            reasoning="low",
        )

    def _wait(self, manager: RunManager, run_id: str, timeout: float = 15.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            payload = manager.get_run(run_id)
            if payload["status"] != "running":
                return payload
            time.sleep(0.05)
        raise AssertionError("run did not finish")

    def test_successful_run_streams_events_and_is_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as world_tmp:
            world = Path(world_tmp)
            manager = RunManager()
            record = self._start(manager, world, "ok", model="fake/model")
            payload = self._wait(manager, record.run_id)

            self.assertEqual(payload["status"], "completed")
            self.assertTrue(payload["passed"])
            self.assertEqual(payload["model"], "fake|m")
            self.assertEqual(
                [e["type"] for e in payload["events"]], ["start", "assistant", "result", "end"]
            )

            # Incremental polling only returns events after `since`.
            tail = manager.get_run(record.run_id, since=2)
            self.assertEqual([e["type"] for e in tail["events"]], ["result", "end"])
            self.assertEqual(tail["next"], 4)

            # A fresh manager (new browser session) recovers the persisted trace.
            fresh = RunManager()
            runs = fresh.list_runs("w", world)
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["run_id"], record.run_id)
            self.assertEqual(runs[0]["status"], "completed")
            self.assertTrue(runs[0]["passed"])
            self.assertEqual(fresh.list_runs("w", world, task_id="other"), [])

    def test_nonzero_exit_without_result_is_reported_as_failed_with_stderr(self) -> None:
        with tempfile.TemporaryDirectory() as world_tmp:
            manager = RunManager()
            record = self._start(manager, Path(world_tmp), "boom")
            payload = self._wait(manager, record.run_id)

            self.assertEqual(payload["status"], "failed")
            errors = [e for e in payload["events"] if e["type"] == "error"]
            self.assertEqual(len(errors), 1)
            self.assertIn("kaboom", errors[0]["message"])

    def test_cancel_terminates_a_running_process(self) -> None:
        with tempfile.TemporaryDirectory() as world_tmp:
            manager = RunManager()
            record = self._start(manager, Path(world_tmp), "hang")
            self.assertEqual(manager.get_run(record.run_id)["status"], "running")
            manager.cancel(record.run_id)
            payload = self._wait(manager, record.run_id)
            self.assertEqual(payload["status"], "cancelled")
            self.assertEqual(payload["events"][-1]["type"], "end")

    def test_unknown_run_is_an_error(self) -> None:
        with self.assertRaises(RunError):
            RunManager().get_run("nope")

    def test_request_validation(self) -> None:
        self.assertEqual(
            validate_run_request("an_001", " openai/gpt-6.2-sol ", 12, "medium"),
            ("an_001", "openai/gpt-6.2-sol", 12, "medium"),
        )
        self.assertEqual(validate_run_request("an_001", "", 1, "none")[1], None)
        for bad in (
            ("../etc/passwd", None, 12, "medium"),
            ("an_001", "--evil flag", 12, "medium"),
            ("an_001", None, 0, "medium"),
            ("an_001", None, 41, "medium"),
            ("an_001", None, 12, "extreme"),
        ):
            with self.subTest(bad=bad), self.assertRaises(RunError):
                validate_run_request(*bad)


class TaskHttpTests(unittest.TestCase):
    def test_task_and_run_routes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="simhouse-tasks-http-") as tmp:
            world_dir = Path(tmp) / "world"
            _write_synthetic_world(world_dir)
            _write_evals(world_dir)
            server = create_server(world_dir, host="127.0.0.1", port=0)
            base = f"http://127.0.0.1:{server.server_address[1]}"
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def get_json(path: str) -> dict[str, Any]:
                with urllib.request.urlopen(f"{base}{path}") as resp:
                    data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
                    return data

            try:
                wid = get_json("/api/worlds")["worlds"][0]["id"]
                tasks = get_json(f"/api/tasks?world={wid}")
                self.assertEqual(len(tasks["forecast"]["tasks"]), 2)
                self.assertEqual(
                    [t["task_id"] for t in tasks["analytical"]["tasks"]], ["an_001", "an_002"]
                )
                self.assertIn("test/a", tasks["run"]["suggested_models"])
                self.assertIn("medium", tasks["run"]["reasoning_efforts"])

                # No snapshots in the synthetic world: gold preview degrades to an error payload.
                gold = get_json(f"/api/task/gold?world={wid}&task=an_001")
                self.assertIn("error", gold)

                with self.assertRaises(urllib.error.HTTPError) as unknown_task:
                    urllib.request.urlopen(f"{base}/api/task/gold?world={wid}&task=zzz")
                self.assertEqual(unknown_task.exception.code, 400)

                self.assertEqual(get_json(f"/api/runs?world={wid}")["runs"], [])

                bad = urllib.request.Request(
                    f"{base}/api/runs",
                    data=json.dumps({"world": wid, "task": "an_001", "max_turns": 999}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as bad_run:
                    urllib.request.urlopen(bad)
                self.assertEqual(bad_run.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()


# A Track 1 label template in the shape the forecast proposer emits (realized future counts).
_LABEL_TEMPLATE = (
    "WITH eligible AS ("
    " SELECT DISTINCT t.timestamp AS ts, c.customer_id AS e"
    " FROM timestamps t JOIN customers c ON c.created_at <= t.timestamp"
    "), fut AS ("
    " SELECT t.timestamp AS ts, o.customer_id AS e, COUNT(*) AS n"
    " FROM timestamps t JOIN orders o"
    " ON o.ordered_at > t.timestamp AND o.ordered_at <= t.timestamp + INTERVAL '{timedelta}'"
    " GROUP BY 1, 2"
    ") SELECT el.ts AS date, el.e AS entity_id, CAST(COALESCE(f.n, 0) AS DOUBLE) AS future_count"
    " FROM eligible el LEFT JOIN fut f ON f.ts = el.ts AND f.e = el.e"
)


def _truth_task(task_id: str, horizon_days: float) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "name": "orders-next-window",
        "description": "Count orders placed in the next window.",
        "subtype": "count",
        "label_family": "orders",
        "entity_table": "customers",
        "entity_col": "entity_id",
        "target_col": "future_count",
        "time_col": "date",
        "horizon_days": horizon_days,
        "anchor": _ANCHOR,
        "snapshot_ids": [],
        "sql": _LABEL_TEMPLATE,
    }


class ForecastTruthTests(unittest.TestCase):
    """Realized forecast labels, evaluated from the omniscient (occurred-clock) warehouse."""

    def test_timedelta_matches_simhouse_formatting(self) -> None:
        self.assertEqual(format_timedelta(21.0), "21 days 00:00:00")
        self.assertEqual(format_timedelta(0.5), "0 days 12:00:00")
        self.assertEqual(format_timedelta(1.0 / 86_400), "0 days 00:00:01")

    def _serve(self, world_dir: Path, tasks: list[dict[str, Any]]) -> ThreadingHTTPServer:
        _write_json(
            world_dir / "evals" / "forecast" / "proposals.json",
            {"model": "openrouter|test/proposer", "turns": 1, "tasks": tasks},
        )
        server = create_server(world_dir, host="127.0.0.1", port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server

    def test_label_counts_orders_in_the_realized_window(self) -> None:
        with tempfile.TemporaryDirectory(prefix="simhouse-truth-") as tmp:
            world_dir = Path(tmp) / "world"
            _write_synthetic_world(world_dir)
            server = self._serve(world_dir, [_truth_task("fc_t", 21.0)])
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                wid = _get_json(f"{base}/api/worlds")["worlds"][0]["id"]
                # Anchor Jan 5: only c1 exists; o1 (ordered Jan 6) falls in (Jan 5, Jan 26].
                payload = _get_json(
                    f"{base}/api/task/truth?world={wid}&task=fc_t"
                    "&anchor=2024-01-05T00:00:00%2B00:00"
                )
                self.assertNotIn("error", payload)
                self.assertEqual(payload["columns"], ["date", "entity_id", "future_count"])
                self.assertEqual(payload["clock"], "occurred")
                self.assertEqual(payload["window_end"], "2024-01-26T00:00:00+00:00")
                self.assertEqual(len(payload["rows"]), 1)
                self.assertEqual(payload["rows"][0][1:], [1, 1.0])
                summary = payload["summary"]
                self.assertEqual(summary["rows"], 1)
                self.assertEqual(summary["positives"], 1)
                self.assertEqual(summary["positive_rate"], 1.0)
            finally:
                server.shutdown()
                server.server_close()

    def test_labels_use_occurred_clock_so_late_arrivals_count(self) -> None:
        # c2 happened Jan 10 but was only recorded Jan 12. At a window ending Jan 11 12:00 the
        # agent-visible (recorded) warehouse would not contain c2, but the omniscient one does.
        with tempfile.TemporaryDirectory(prefix="simhouse-truth-") as tmp:
            world_dir = Path(tmp) / "world"
            _write_synthetic_world(world_dir)
            server = self._serve(world_dir, [_truth_task("fc_t", 0.5)])
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                wid = _get_json(f"{base}/api/worlds")["worlds"][0]["id"]
                payload = _get_json(
                    f"{base}/api/task/truth?world={wid}&task=fc_t"
                    "&anchor=2024-01-11T00:00:00%2B00:00"
                )
                self.assertNotIn("error", payload)
                self.assertEqual(sorted(row[1] for row in payload["rows"]), [1, 2])
                self.assertEqual(payload["summary"]["entities"], 2)
                self.assertEqual(payload["summary"]["positives"], 0)
            finally:
                server.shutdown()
                server.server_close()

    def test_legacy_schedule_labels_are_flagged_as_lower_bounds(self) -> None:
        scheduled = "SELECT 1 FROM main.dim_members s WHERE s.scheduled_status = 'former'"
        self.assertEqual(
            len(legacy_label_warnings(scheduled, cohort_sql="SELECT 1")),
            1,
        )
        # Template labels and insert-only event counts never read schedule columns.
        self.assertEqual(legacy_label_warnings(scheduled, cohort_sql=None), [])
        self.assertEqual(
            legacy_label_warnings("SELECT count(*) FROM main.orders", cohort_sql="SELECT 1"),
            [],
        )

    def test_legacy_cohort_is_fixed_at_the_anchor(self) -> None:
        # c2 is created Jan 10: after the Jan 9 12:00 anchor, before the Jan 10 12:00 window end.
        # The legacy cohort is taken as of the anchor, so c2 must not be scored.
        legacy = {
            "task_id": "fc_legacy",
            "name": "legacy-orders",
            "subtype": "count",
            "target_col": "y",
            "entity_table": "customers",
            "entity_col": "customer_id",
            "time_col": "timestamp",
            "horizon_days": 1.0,
            "eligibility_sql": "SELECT customer_id FROM main.customers",
            "label_sql": (
                "SELECT t.timestamp AS timestamp, c.customer_id AS customer_id, "
                "CAST(COUNT(o.order_id) AS DOUBLE) AS y "
                "FROM timestamps t CROSS JOIN main.customers c "
                "LEFT JOIN main.orders o ON o.customer_id = c.customer_id "
                "AND o.ordered_at > t.timestamp "
                "AND o.ordered_at <= t.timestamp + INTERVAL '1 days' "
                "GROUP BY 1, 2"
            ),
        }
        with tempfile.TemporaryDirectory(prefix="simhouse-truth-") as tmp:
            world_dir = Path(tmp) / "world"
            _write_synthetic_world(world_dir)
            server = self._serve(world_dir, [legacy])
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                wid = _get_json(f"{base}/api/worlds")["worlds"][0]["id"]
                payload = _get_json(
                    f"{base}/api/task/truth?world={wid}&task=fc_legacy"
                    "&anchor=2024-01-09T12:00:00%2B00:00"
                )
                self.assertNotIn("error", payload)
                self.assertEqual(payload["cohort"], "anchor")
                self.assertEqual([row[1] for row in payload["rows"]], [1])
                self.assertEqual(payload["summary"]["entities"], 1)
            finally:
                server.shutdown()
                server.server_close()

    def test_unusable_anchors_and_unknown_tasks_report_errors(self) -> None:
        with tempfile.TemporaryDirectory(prefix="simhouse-truth-") as tmp:
            world_dir = Path(tmp) / "world"
            _write_synthetic_world(world_dir)
            server = self._serve(world_dir, [_truth_task("fc_t", 21.0)])
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                wid = _get_json(f"{base}/api/worlds")["worlds"][0]["id"]
                past_end = _get_json(
                    f"{base}/api/task/truth?world={wid}&task=fc_t"
                    "&anchor=2024-01-30T00:00:00%2B00:00"
                )
                self.assertIn("outside the world's span", past_end["error"])

                with self.assertRaises(urllib.error.HTTPError) as unknown:
                    urllib.request.urlopen(
                        f"{base}/api/task/truth?world={wid}&task=zzz"
                        "&anchor=2024-01-05T00:00:00%2B00:00"
                    )
                self.assertEqual(unknown.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
