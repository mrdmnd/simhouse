"""Live agent runs for the simhouse browser.

A run launches `simhouse run <world> --task <id>` as a subprocess. That command executes one
blind-solver rollout of an analytical task in the same harness used for audit and calibration
(read-only DuckDB `sql` tool plus `submit_sql`, graded against `gold_sql`) and streams the
transcript as JSONL on stdout. This module tails that stream into memory so the UI can poll for
new events, and persists each run under `<world>/evals/runs/<run_id>.jsonl` so traces survive a
browser restart.
"""

from __future__ import annotations

import json
import re
import secrets
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Literal

from simhouse_browser.tasks import JsonObject, evals_dir

RunStatus = Literal["running", "completed", "failed", "cancelled"]

REASONING_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high")
MAX_TURNS_LIMIT = 40
DEFAULT_MAX_TURNS = 12
_MODEL_SLUG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/+-]*$")
_TASK_ID = re.compile(r"^[A-Za-z0-9_.-]+$")
_RUN_ID_STAMP = re.compile(r"^run_(\d{8}_\d{6})_")
_STDERR_TAIL_CHARS = 4000


class RunError(ValueError):
    """Raised for invalid run requests or unknown run ids."""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class RunRecord:
    """In-memory state of one agent run (live or loaded from disk)."""

    run_id: str
    world_id: str
    task_id: str
    started_at: str
    status: RunStatus = "running"
    ended_at: str | None = None
    events: list[JsonObject] = field(default_factory=list)
    trace_path: Path | None = None
    process: subprocess.Popen[str] | None = None
    stderr_tail: str = ""
    cancel_requested: bool = False

    def event_of_type(self, kind: str) -> JsonObject | None:
        return next((e for e in self.events if e.get("type") == kind), None)

    def summary(self) -> JsonObject:
        start = self.event_of_type("start") or {}
        result = self.event_of_type("result") or {}
        return {
            "run_id": self.run_id,
            "world_id": self.world_id,
            "task_id": self.task_id,
            "status": self.status,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "model": start.get("model") or result.get("model"),
            "max_turns": start.get("max_turns"),
            "reasoning": start.get("reasoning"),
            "passed": result.get("passed"),
            "turns": result.get("turns"),
            "sql_queries": result.get("sql_queries"),
            "failure_kind": result.get("failure_kind"),
            "elapsed_ms": result.get("elapsed_ms"),
            "n_events": len(self.events),
        }


def validate_run_request(
    task_id: str, model: str | None, max_turns: int, reasoning: str
) -> tuple[str, str | None, int, str]:
    """Validate and normalize user-supplied run parameters before they reach a subprocess."""
    if not _TASK_ID.match(task_id):
        raise RunError(f"Invalid task id {task_id!r}")
    clean_model = model.strip() if model else None
    if clean_model and not _MODEL_SLUG.match(clean_model):
        raise RunError(f"Invalid model slug {clean_model!r}")
    if not 1 <= max_turns <= MAX_TURNS_LIMIT:
        raise RunError(f"max_turns must be between 1 and {MAX_TURNS_LIMIT}")
    if reasoning not in REASONING_EFFORTS:
        raise RunError(f"reasoning must be one of {', '.join(REASONING_EFFORTS)}")
    return task_id, clean_model or None, max_turns, reasoning


class RunManager:
    """Launches `simhouse run` subprocesses and exposes their streamed transcripts."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._runs: dict[str, RunRecord] = {}

    # -- lifecycle ---------------------------------------------------------------------------

    def start(
        self,
        command: list[str],
        *,
        world_id: str,
        world_path: Path,
        task_id: str,
        model: str | None,
        max_turns: int,
        reasoning: str,
    ) -> RunRecord:
        """Spawn a run and begin streaming its transcript; returns immediately."""
        task_id, model, max_turns, reasoning = validate_run_request(
            task_id, model, max_turns, reasoning
        )
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        run_id = f"run_{stamp}_{task_id}_{secrets.token_hex(2)}"
        runs_dir = evals_dir(world_path) / "runs"
        trace_path: Path | None = runs_dir / f"{run_id}.jsonl"
        try:
            runs_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            trace_path = None  # read-only world: keep the trace in memory only

        args = [
            *command,
            "run",
            str(world_path),
            "--task",
            task_id,
            "--max-turns",
            str(max_turns),
            "--reasoning",
            reasoning,
        ]
        if model:
            args.append(f"--llm-model={model}")
        try:
            proc = subprocess.Popen(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        except OSError as exc:
            raise RunError(f"Could not launch simhouse: {exc}") from exc

        record = RunRecord(
            run_id=run_id,
            world_id=world_id,
            task_id=task_id,
            started_at=_now_iso(),
            trace_path=trace_path,
            process=proc,
        )
        with self._lock:
            self._runs[run_id] = record
        threading.Thread(target=self._pump, args=(record,), name=run_id, daemon=True).start()
        return record

    def _append(self, record: RunRecord, event: JsonObject) -> None:
        with self._lock:
            record.events.append(event)
        if record.trace_path is not None:
            try:
                with record.trace_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event) + "\n")
            except OSError:
                record.trace_path = None

    def _pump(self, record: RunRecord) -> None:
        """Read the subprocess's stdout/stderr to completion and finalize the record."""
        proc = record.process
        if proc is None or proc.stdout is None or proc.stderr is None:
            return
        stderr_chunks: list[str] = []
        stderr_thread = threading.Thread(
            target=_drain, args=(proc.stderr, stderr_chunks.append), daemon=True
        )
        stderr_thread.start()
        for line in proc.stdout:
            text = line.strip()
            if not text:
                continue
            try:
                event = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                self._append(record, event)
        code = proc.wait()
        stderr_thread.join(timeout=2.0)
        proc.stdout.close()
        proc.stderr.close()
        record.stderr_tail = "".join(stderr_chunks)[-_STDERR_TAIL_CHARS:]

        with self._lock:
            cancelled = record.cancel_requested
        if cancelled:
            self._finish(record, "cancelled")
        elif code == 0 and record.event_of_type("result") is not None:
            self._finish(record, "completed")
        else:
            message = record.stderr_tail.strip() or f"simhouse run exited with code {code}"
            self._append(record, {"type": "error", "message": message})
            self._finish(record, "failed")

    def _finish(self, record: RunRecord, status: RunStatus) -> None:
        """Append the terminal `end` event and flip the status in one critical section."""
        with self._lock:
            ended_at = _now_iso()
            self._append(record, {"type": "end", "status": status, "ended_at": ended_at})
            record.status = status
            record.ended_at = ended_at

    def cancel(self, run_id: str) -> RunRecord:
        """Ask a running run to stop; its status flips to `cancelled` once the process exits."""
        record = self._require(run_id)
        with self._lock:
            if record.status != "running" or record.process is None:
                return record
            record.cancel_requested = True
        record.process.terminate()
        return record

    def close(self) -> None:
        """Terminate any still-running subprocesses (called on server shutdown)."""
        with self._lock:
            live = [r for r in self._runs.values() if r.process and r.status == "running"]
        for record in live:
            if record.process is not None:
                record.process.terminate()

    # -- queries -----------------------------------------------------------------------------

    def _require(self, run_id: str) -> RunRecord:
        with self._lock:
            record = self._runs.get(run_id)
        if record is None:
            raise RunError(f"Unknown run {run_id!r}")
        return record

    def load_persisted(self, world_id: str, world_path: Path) -> None:
        """Load traces saved by earlier sessions that are not already in memory."""
        runs_dir = evals_dir(world_path) / "runs"
        if not runs_dir.is_dir():
            return
        for path in sorted(runs_dir.glob("run_*.jsonl")):
            run_id = path.stem
            with self._lock:
                if run_id in self._runs:
                    continue
            record = _record_from_trace(world_id, path)
            if record is not None:
                with self._lock:
                    self._runs.setdefault(run_id, record)

    def list_runs(
        self, world_id: str, world_path: Path, task_id: str | None = None
    ) -> list[JsonObject]:
        self.load_persisted(world_id, world_path)
        with self._lock:
            records = [
                r
                for r in self._runs.values()
                if r.world_id == world_id and (task_id is None or r.task_id == task_id)
            ]
            summaries = [r.summary() for r in records]
        summaries.sort(key=lambda s: str(s["started_at"]), reverse=True)
        return summaries

    def get_run(self, run_id: str, since: int = 0) -> JsonObject:
        """Return a run's status and the events from index `since` onward."""
        record = self._require(run_id)
        with self._lock:
            start = max(0, since)
            events = record.events[start:]
            return {
                **record.summary(),
                "events": events,
                "next": start + len(events),
                "stderr": record.stderr_tail,
            }


def _drain(stream: IO[str], sink: Callable[[str], object]) -> None:
    """Forward every line of `stream` to `sink` until EOF."""
    for line in iter(stream.readline, ""):
        sink(line)


def _started_at_from_run_id(run_id: str) -> str | None:
    match = _RUN_ID_STAMP.match(run_id)
    if match is None:
        return None
    parsed = datetime.strptime(match.group(1), "%Y%m%d_%H%M%S").replace(tzinfo=UTC)
    return parsed.isoformat(timespec="seconds")


def _record_from_trace(world_id: str, path: Path) -> RunRecord | None:
    """Rebuild a finished `RunRecord` from a persisted JSONL trace."""
    events: list[JsonObject] = []
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                text = line.strip()
                if not text:
                    continue
                try:
                    event = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict):
                    events.append(event)
    except OSError:
        return None
    if not events:
        return None
    start = next((e for e in events if e.get("type") == "start"), {})
    end = next((e for e in reversed(events) if e.get("type") == "end"), None)
    status: RunStatus = "failed"
    if end is not None and end.get("status") in ("completed", "failed", "cancelled"):
        status = end["status"]
    elif any(e.get("type") == "result" for e in events):
        status = "completed"
    # Runs interrupted mid-flight (no `end` event) are reported as failed rather than running.
    started_at = _started_at_from_run_id(path.stem) or datetime.fromtimestamp(
        path.stat().st_mtime, UTC
    ).isoformat(timespec="seconds")
    return RunRecord(
        run_id=path.stem,
        world_id=world_id,
        task_id=str(start.get("task_id", "")),
        started_at=started_at,
        status=status,
        ended_at=str(end["ended_at"]) if end and end.get("ended_at") else None,
        events=events,
        trace_path=path,
    )
