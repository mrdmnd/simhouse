"""Lightweight local HTTP server and CLI for the Simhouse Time-Travel Browser."""

from __future__ import annotations

import argparse
import json
import os
import threading
import webbrowser
from collections.abc import Mapping, Sequence
from datetime import timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlparse

from simhouse_browser.backend import (
    NARRATIVE_MODES,
    ClockMode,
    DiffFilter,
    EventScope,
    NarrativeMode,
    SimhouseBrowser,
    SimhouseBrowserError,
    find_simhouse_command,
    parse_timestamp,
)
from simhouse_browser.runs import (
    DEFAULT_MAX_TURNS,
    REASONING_EFFORTS,
    RunError,
    RunManager,
)
from simhouse_browser.tasks import (
    JsonObject,
    TaskCatalogError,
    legacy_label_warnings,
    load_analytical_tasks,
    load_forecast_tasks,
    run_forecast_label_at,
    run_snapshot_sql,
)

_INDEX_HTML = Path(__file__).with_name("index.html")

# Solver models offered in the Run panel; matches the default calibration panel in `simhouse`.
SUGGESTED_MODELS: tuple[str, ...] = (
    "openai/gpt-6.2-sol",
    "anthropic/claude-sonnet-5.5",
    "google/gemini-4-hydrogen",
    "x-ai/grok-4.7",
)
_API_KEY_ENV = "OPENROUTER_API_KEY"


class SimhouseServerState:
    """Thread-safe container around `SimhouseBrowser`."""

    def __init__(self, root_path: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._browser = SimhouseBrowser()
        self._init_error: str | None = None
        self._requested_root: str | None = str(root_path.expanduser()) if root_path else None
        self._runs = RunManager()
        if root_path is not None:
            try:
                self._browser.load_root(root_path)
            except SimhouseBrowserError as exc:
                self._init_error = str(exc)

    @property
    def browser(self) -> SimhouseBrowser:
        return self._browser

    def close(self) -> None:
        self._runs.close()
        with self._lock:
            self._browser.close()

    def set_path(self, path: Path) -> dict[str, Any]:
        with self._lock:
            self._requested_root = str(path.expanduser())
            self._browser.load_root(path)
            self._init_error = None
            return self.config()

    def generate(
        self,
        *,
        seed: int = 1,
        days: float = 180.0,
        tables: int | None = None,
        llm_model: str | None = None,
        narrative: NarrativeMode = "off",
        start: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            entry = self._browser.generate_and_add(
                seed=seed,
                days=days,
                tables=tables,
                llm_model=llm_model,
                narrative=narrative,
                start=start,
            )
            self._init_error = None
            return {
                "world_id": entry.id,
                "config": self.config(),
            }

    # -- evaluation tasks & agent runs -------------------------------------------------------

    def _task_world(self, world_id: str) -> tuple[Path, object]:
        """Return `(world_dir, narrative)` for a world that can host evaluation tasks."""
        with self._lock:
            entry = self._browser.world_entry(world_id)
        if entry.kind != "world":
            raise SimhouseBrowserError("Evaluation tasks are only available for full worlds")
        return entry.path, entry.config.get("narrative")

    def tasks(self, world_id: str) -> JsonObject:
        """Forecast and analytical tasks for a world, plus what the Run panel needs."""
        world_path, narrative = self._task_world(world_id)
        analytical = load_analytical_tasks(world_path, narrative)
        panel = analytical["panel_models"] if analytical else []
        panel_slugs = [str(m).split("|", 1)[-1] for m in panel]
        suggested = list(dict.fromkeys([*panel_slugs, *SUGGESTED_MODELS]))
        return {
            "world_id": world_id,
            "forecast": load_forecast_tasks(world_path),
            "analytical": analytical,
            "run": {
                "available": find_simhouse_command() is not None,
                "api_key_present": bool(os.environ.get(_API_KEY_ENV)),
                "suggested_models": suggested,
                "reasoning_efforts": list(REASONING_EFFORTS),
                "default_max_turns": DEFAULT_MAX_TURNS,
            },
        }

    def task_gold(self, world_id: str, task_id: str) -> JsonObject:
        """Execute an analytical task's `gold_sql` on the snapshot the agent harness mounts."""
        world_path, narrative = self._task_world(world_id)
        analytical = load_analytical_tasks(world_path, narrative)
        tasks = analytical["tasks"] if analytical else []
        task = next((t for t in tasks if t["task_id"] == task_id), None)
        if task is None:
            raise SimhouseBrowserError(f"Unknown analytical task {task_id!r}")
        try:
            return run_snapshot_sql(world_path, str(task["gold_sql"]))
        except TaskCatalogError as exc:
            return {"error": str(exc)}

    def forecast_truth(self, world_id: str, task_id: str, anchor_iso: str) -> JsonObject:
        """Realized labels for one forecast task at `anchor_iso`, from the omniscient state."""
        world_path, _ = self._task_world(world_id)
        forecast = load_forecast_tasks(world_path)
        tasks = forecast["tasks"] if forecast else []
        task = next((t for t in tasks if t["task_id"] == task_id), None)
        if task is None:
            raise SimhouseBrowserError(f"Unknown forecast task {task_id!r}")
        label_sql = task.get("label_query")
        cohort_sql = task.get("cohort_query")
        horizon = task.get("horizon_days")
        if not isinstance(label_sql, str):
            return {"error": "This task has no label query to evaluate."}
        if not isinstance(horizon, (int, float)) or horizon <= 0:
            raise SimhouseBrowserError(f"Task {task_id!r} has no positive horizon_days")

        with self._lock:
            entry = self._browser.world_entry(world_id)
        anchor = parse_timestamp(anchor_iso)
        window_end = anchor + timedelta(days=float(horizon))
        if anchor < entry.start or window_end > entry.end:
            return {
                "error": (
                    f"The {float(horizon):g}-day window after {anchor.isoformat()} ends at "
                    f"{window_end.isoformat()}, outside the world's span "
                    f"({entry.start.isoformat()} to {entry.end.isoformat()}). "
                    "Pick an earlier time on the slider."
                )
            }

        window_tables = self._browser.omniscient_table_sql(world_id, window_end.isoformat())
        anchor_tables = (
            self._browser.omniscient_table_sql(world_id, anchor.isoformat())
            if isinstance(cohort_sql, str)
            else None
        )
        try:
            result = run_forecast_label_at(
                label_sql=label_sql,
                cohort_sql=cohort_sql if isinstance(cohort_sql, str) else None,
                entity_col=str(task.get("entity_col", "")),
                anchor_iso=anchor.isoformat(),
                horizon_days=float(horizon),
                tables_at_window_end=window_tables,
                tables_at_anchor=anchor_tables,
            )
        except TaskCatalogError as exc:
            return {"error": str(exc)}
        return {
            "task_id": task_id,
            "target_col": task.get("target_col"),
            "window_end": window_end.isoformat(),
            "clock": "occurred",
            "cohort": "anchor" if isinstance(cohort_sql, str) else "template",
            "warnings": legacy_label_warnings(
                label_sql, cohort_sql=cohort_sql if isinstance(cohort_sql, str) else None
            ),
            **result,
        }

    def start_run(
        self,
        world_id: str,
        task_id: str,
        *,
        model: str | None,
        max_turns: int,
        reasoning: str,
    ) -> JsonObject:
        world_path, _ = self._task_world(world_id)
        command = find_simhouse_command()
        if command is None:
            raise SimhouseBrowserError(
                "simhouse binary not found "
                "(build simhouse with `cargo build --release` or set SIMHOUSE_BIN)"
            )
        record = self._runs.start(
            command,
            world_id=world_id,
            world_path=world_path,
            task_id=task_id,
            model=model,
            max_turns=max_turns,
            reasoning=reasoning,
        )
        return record.summary()

    def list_runs(self, world_id: str, task_id: str | None) -> JsonObject:
        world_path, _ = self._task_world(world_id)
        return {"runs": self._runs.list_runs(world_id, world_path, task_id)}

    def get_run(self, world_id: str, run_id: str, since: int) -> JsonObject:
        world_path, _ = self._task_world(world_id)
        self._runs.load_persisted(world_id, world_path)
        return self._runs.get_run(run_id, since)

    def cancel_run(self, run_id: str) -> JsonObject:
        return self._runs.cancel(run_id).summary()

    def config(self) -> dict[str, Any]:
        with self._lock:
            cfg = self._browser.config()
            if not cfg["ready"] and self._requested_root is not None:
                cfg["root"] = self._requested_root
            cfg["error"] = self._init_error
            return cfg


def _param(qs: Mapping[str, list[str]], key: str, default: str | None = None) -> str | None:
    vals = qs.get(key)
    if not vals:
        return default
    return vals[0]


def _require_param(qs: Mapping[str, list[str]], key: str) -> str:
    val = _param(qs, key)
    if val is None or val == "":
        raise SimhouseBrowserError(f"Missing required query parameter: {key}")
    return val


def _optional_int_param(qs: Mapping[str, list[str]], key: str) -> int | None:
    raw = _param(qs, key)
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise SimhouseBrowserError(f"Parameter {key!r} must be an integer, got {raw!r}") from exc


def _int_param(qs: Mapping[str, list[str]], key: str, default: int) -> int:
    val = _optional_int_param(qs, key)
    return default if val is None else val


def _bool_param(qs: Mapping[str, list[str]], key: str, default: bool = False) -> bool:
    raw = _param(qs, key)
    if raw is None or raw == "":
        return default
    return raw.lower() in ("1", "true", "yes", "on")


def _enum_param[T: str](raw: str | None, default: T, allowed: tuple[T, ...], label: str) -> T:
    if raw in (None, ""):
        return default
    for opt in allowed:
        if raw == opt:
            return opt
    raise SimhouseBrowserError(f"Invalid {label} {raw!r}")


def _clock_mode(raw: str | None) -> ClockMode:
    return _enum_param(raw, "recorded", ("recorded", "occurred"), "clock")


def _diff_filter(raw: str | None) -> DiffFilter:
    return _enum_param(raw, "all", ("all", "changed", "added", "updated", "deleted"), "diff_filter")


def _event_scope(raw: str | None) -> EventScope:
    return _enum_param(raw, "up_to", ("up_to", "window", "in_flight", "all"), "scope")


def _make_handler(state: SimhouseServerState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_bytes(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(int(status))
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: HTTPStatus, payload: Mapping[str, Any]) -> None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self._send_bytes(status, body, "application/json; charset=utf-8")

        def _read_json_body(self) -> dict[str, Any]:
            length_raw = self.headers.get("Content-Length", "0")
            try:
                length = int(length_raw)
            except ValueError as exc:
                raise SimhouseBrowserError("Invalid Content-Length") from exc
            if length > 2 * 1024 * 1024:
                raise SimhouseBrowserError("Request body too large")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise SimhouseBrowserError(f"Invalid JSON body: {exc}") from exc
            if not isinstance(data, dict):
                raise SimhouseBrowserError("JSON body must be an object")
            return data

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query, keep_blank_values=True)

            if path in ("/", "/index.html"):
                html = _INDEX_HTML.read_bytes()
                self._send_bytes(HTTPStatus.OK, html, "text/html; charset=utf-8")
                return

            try:
                if path == "/api/config":
                    self._send_json(HTTPStatus.OK, state.config())
                elif path == "/api/worlds":
                    self._send_json(HTTPStatus.OK, state.browser.list_worlds())
                elif path == "/api/world":
                    world_id = _require_param(qs, "id")
                    self._send_json(HTTPStatus.OK, state.browser.get_world(world_id))
                elif path == "/api/timeline":
                    world_id = _require_param(qs, "world")
                    clock = _clock_mode(_param(qs, "clock"))
                    buckets = _int_param(qs, "buckets", 60)
                    self._send_json(
                        HTTPStatus.OK,
                        state.browser.get_timeline(world_id, clock=clock, buckets=buckets),
                    )
                elif path == "/api/state":
                    world_id = _require_param(qs, "world")
                    self._send_json(
                        HTTPStatus.OK,
                        state.browser.get_state(
                            world_id,
                            _param(qs, "as_of"),
                            clock=_clock_mode(_param(qs, "clock")),
                            compare_to_iso=_param(qs, "compare_to") or None,
                        ),
                    )
                elif path == "/api/table":
                    world_id = _require_param(qs, "world")
                    table_name = _require_param(qs, "table")
                    self._send_json(
                        HTTPStatus.OK,
                        state.browser.get_table_rows(
                            world_id,
                            table_name,
                            _param(qs, "as_of"),
                            clock=_clock_mode(_param(qs, "clock")),
                            compare_to_iso=_param(qs, "compare_to") or None,
                            diff_filter=_diff_filter(_param(qs, "diff_filter")),
                            limit=_int_param(qs, "limit", 50),
                            offset=_int_param(qs, "offset", 0),
                            sort_col=_param(qs, "sort_col") or None,
                            sort_dir=_param(qs, "sort_dir") or "asc",
                            search=_param(qs, "search") or None,
                            filter_col=_param(qs, "filter_col") or None,
                            filter_val=_param(qs, "filter_val"),
                            announcements_only=_bool_param(qs, "announcements_only", False),
                        ),
                    )
                elif path == "/api/row":
                    world_id = _require_param(qs, "world")
                    table_name = _require_param(qs, "table")
                    row_id = _int_param(qs, "row_id", -1)
                    if row_id < 0:
                        raise SimhouseBrowserError("Missing or invalid 'row_id' parameter")
                    self._send_json(
                        HTTPStatus.OK,
                        state.browser.get_row_history(
                            world_id,
                            table_name,
                            row_id,
                            _param(qs, "as_of"),
                            clock=_clock_mode(_param(qs, "clock")),
                            include_latents=_bool_param(qs, "include_latents", False),
                        ),
                    )
                elif path == "/api/events":
                    world_id = _require_param(qs, "world")
                    self._send_json(
                        HTTPStatus.OK,
                        state.browser.get_events(
                            world_id,
                            _param(qs, "as_of"),
                            clock=_clock_mode(_param(qs, "clock")),
                            compare_to_iso=_param(qs, "compare_to") or None,
                            scope=_event_scope(_param(qs, "scope")),
                            table_filter=_param(qs, "table") or None,
                            op_filter=_param(qs, "op") or None,
                            late_only=_bool_param(qs, "late_only", False),
                            row_id_filter=_optional_int_param(qs, "row_id"),
                            limit=_int_param(qs, "limit", 100),
                            offset=_int_param(qs, "offset", 0),
                        ),
                    )
                elif path == "/api/tasks":
                    self._send_json(HTTPStatus.OK, state.tasks(_require_param(qs, "world")))
                elif path == "/api/task/gold":
                    self._send_json(
                        HTTPStatus.OK,
                        state.task_gold(_require_param(qs, "world"), _require_param(qs, "task")),
                    )
                elif path == "/api/task/truth":
                    self._send_json(
                        HTTPStatus.OK,
                        state.forecast_truth(
                            _require_param(qs, "world"),
                            _require_param(qs, "task"),
                            _require_param(qs, "anchor"),
                        ),
                    )
                elif path == "/api/runs":
                    self._send_json(
                        HTTPStatus.OK,
                        state.list_runs(_require_param(qs, "world"), _param(qs, "task") or None),
                    )
                elif path == "/api/run":
                    self._send_json(
                        HTTPStatus.OK,
                        state.get_run(
                            _require_param(qs, "world"),
                            _require_param(qs, "id"),
                            _int_param(qs, "since", 0),
                        ),
                    )
                elif path == "/api/latent":
                    world_id = _require_param(qs, "world")
                    name = _require_param(qs, "name")
                    self._send_json(
                        HTTPStatus.OK,
                        state.browser.get_latent_table(
                            world_id,
                            name,
                            limit=_int_param(qs, "limit", 100),
                            offset=_int_param(qs, "offset", 0),
                            sort_col=_param(qs, "sort_col") or None,
                            sort_dir=_param(qs, "sort_dir") or "asc",
                            search=_param(qs, "search") or None,
                        ),
                    )
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
            except (SimhouseBrowserError, RunError, TaskCatalogError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
                if path == "/api/path":
                    raw_path = body.get("path")
                    if not isinstance(raw_path, str) or not raw_path.strip():
                        raise SimhouseBrowserError("Missing 'path' string in request body")
                    cfg = state.set_path(Path(raw_path.strip()))
                    self._send_json(HTTPStatus.OK, cfg)
                elif path == "/api/generate":
                    seed = int(body.get("seed", 1))
                    days = float(body.get("days", 180.0))
                    tables_raw = body.get("tables")
                    tables = int(tables_raw) if tables_raw not in (None, "") else None
                    model_raw = body.get("llm_model")
                    llm_model = str(model_raw).strip() if model_raw else None
                    narrative_raw = str(body.get("narrative") or "off")
                    if narrative_raw not in NARRATIVE_MODES:
                        expected = ", ".join(NARRATIVE_MODES)
                        raise SimhouseBrowserError(
                            f"Invalid narrative {narrative_raw!r}; expected one of {expected}"
                        )
                    start_raw = body.get("start")
                    start = str(start_raw).strip() if start_raw else None
                    res = state.generate(
                        seed=seed,
                        days=days,
                        tables=tables,
                        llm_model=llm_model,
                        narrative=narrative_raw,
                        start=start,
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif path == "/api/sql":
                    world_id = str(body.get("world") or "")
                    if not world_id:
                        raise SimhouseBrowserError("Missing 'world' in request body")
                    sql = str(body.get("sql") or "")
                    as_of = str(body["as_of"]) if body.get("as_of") else None
                    clock = _clock_mode(str(body["clock"]) if body.get("clock") else None)
                    include_meta = bool(body.get("include_meta", False))
                    limit = int(body.get("limit", 250))
                    result = state.browser.run_sql(
                        world_id,
                        sql,
                        as_of,
                        clock=clock,
                        include_meta=include_meta,
                        limit=limit,
                    )
                    self._send_json(HTTPStatus.OK, result)
                elif path == "/api/runs":
                    model_raw = body.get("model")
                    self._send_json(
                        HTTPStatus.OK,
                        state.start_run(
                            str(body.get("world") or ""),
                            str(body.get("task") or ""),
                            model=str(model_raw).strip() if model_raw else None,
                            max_turns=int(body.get("max_turns", DEFAULT_MAX_TURNS)),
                            reasoning=str(body.get("reasoning") or "medium"),
                        ),
                    )
                elif path == "/api/runs/cancel":
                    self._send_json(HTTPStatus.OK, state.cancel_run(str(body.get("id") or "")))
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
            except (SimhouseBrowserError, RunError, TaskCatalogError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return Handler


class SimhouseHTTPServer(ThreadingHTTPServer):
    """`ThreadingHTTPServer` owning a `SimhouseServerState` for clean shutdown."""

    def __init__(
        self,
        server_address: tuple[str, int],
        state: SimhouseServerState,
    ) -> None:
        self.simhouse_state = state
        super().__init__(server_address, _make_handler(state))

    def server_close(self) -> None:
        super().server_close()
        self.simhouse_state.close()


def create_server(
    root_path: Path | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8766,
) -> SimhouseHTTPServer:
    """Create a configured `SimhouseHTTPServer` for browsing simhouse worlds & snapshots."""
    state = SimhouseServerState(root_path)
    return SimhouseHTTPServer((host, port), state)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Time-travel browser for simhouse synthetic relational worlds and snapshot sequences."
        )
    )
    parser.add_argument(
        "positional_path",
        nargs="?",
        type=Path,
        default=None,
        help="Path to a simhouse world, batch directory, or snapshot series directory",
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=None,
        help="Path to a simhouse world, batch directory, or snapshot series directory",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Generate a fresh simhouse world on startup in a temporary directory",
    )
    parser.add_argument("--seed", type=int, default=1, help="Seed for --generate (default: 1)")
    parser.add_argument(
        "--days", type=float, default=180.0, help="Simulated days for --generate (default: 180)"
    )
    parser.add_argument(
        "--start",
        default=None,
        help="Simulation start timestamp (ISO-8601 UTC) for --generate",
    )
    parser.add_argument(
        "--tables",
        type=int,
        default=None,
        help="Table count for --generate (default: sampled from warehouse prior)",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="OpenRouter model slug for naming and planned narrative",
    )
    parser.add_argument(
        "--narrative",
        choices=NARRATIVE_MODES,
        default="off",
        help="Narrative distribution-shift mode for --generate (default: off)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8766, help="Bind port (default: 8766)")
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the browser UI in the default web browser on startup",
    )
    args = parser.parse_args(argv)

    root_path = args.path or args.positional_path
    server = create_server(root_path, host=args.host, port=args.port)
    if args.generate:
        print(
            f"Generating world (seed={args.seed}, days={args.days}"
            + (f", tables={args.tables}" if args.tables is not None else "")
            + (f", narrative={args.narrative}" if args.narrative != "off" else "")
            + (f", llm_model={args.llm_model}" if args.llm_model else "")
            + ")..."
        )
        server.simhouse_state.generate(
            seed=args.seed,
            days=args.days,
            tables=args.tables,
            llm_model=args.llm_model,
            narrative=cast(NarrativeMode, args.narrative),
            start=args.start,
        )

    raw_host, bound_port = server.server_address[:2]
    bound_host = raw_host.decode("utf-8") if isinstance(raw_host, (bytes, bytearray)) else raw_host
    url = f"http://{bound_host}:{bound_port}"
    print(f"Simhouse Time-Travel Browser running at {url}")
    if root_path is not None:
        print(f"Source path: {root_path.expanduser()}")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()
