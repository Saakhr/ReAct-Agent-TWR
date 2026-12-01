"""JSON trace logger for recording ReAct reasoning and tool execution steps."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any
from uuid import uuid4

from src import config


@dataclass
class TraceStep:
    """Single step in a ReAct execution trace."""

    step: int
    thought: str
    action: str | None
    action_input: str | None
    observation: str | None
    raw_response: str
    error: str | None = None
    duration_seconds: float = 0.0


class TraceLogger:
    """Collects per-step ReAct events and serializes the run trace to JSON."""

    def __init__(
        self,
        question: str,
        model: str = config.AGENT_DEFAULT_MODEL,
        max_steps: int = config.AGENT_MAX_STEPS,
        trace_dir: str | Path | None = None,
    ) -> None:
        self.run_id: str = uuid4().hex[:8]
        self.question: str = question
        self.model: str = model
        self.max_steps: int = max_steps
        self.trace_dir: Path | None = Path(trace_dir) if trace_dir is not None else None
        self.started_at: str = datetime.now(timezone.utc).isoformat()
        self._start_mono: float = time.monotonic()
        self.finished_at: str | None = None
        self._duration_seconds: float | None = None
        self.status: str = "running"
        self.final_answer: str | None = None
        self.steps: list[TraceStep] = []

    def log_step(
        self,
        step: int,
        thought: str,
        action: str | None,
        action_input: str | None,
        observation: str | None,
        raw_response: str,
        error: str | None = None,
        duration_seconds: float = 0.0,
    ) -> TraceStep:
        """Append a step record to the trace."""
        entry = TraceStep(
            step=step,
            thought=thought,
            action=action,
            action_input=action_input,
            observation=observation,
            raw_response=raw_response,
            error=error,
            duration_seconds=round(duration_seconds, 4),
        )
        self.steps.append(entry)
        return entry

    def finish(
        self, status: str, final_answer: str | None = None
    ) -> dict[str, Any]:
        """Mark the trace as finished and return the serialized dictionary."""
        self.status = status
        self.final_answer = final_answer
        self.finished_at = datetime.now(timezone.utc).isoformat()
        self._duration_seconds = round(time.monotonic() - self._start_mono, 4)
        return self.to_dict()

    def to_dict(self) -> dict[str, Any]:
        """Return the full trace as a JSON-serializable dictionary."""
        elapsed = (
            self._duration_seconds
            if self._duration_seconds is not None
            else round(time.monotonic() - self._start_mono, 4)
        )
        return {
            "run_id": self.run_id,
            "question": self.question,
            "model": self.model,
            "max_steps": self.max_steps,
            "status": self.status,
            "final_answer": self.final_answer,
            "total_steps": len(self.steps),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_seconds": elapsed,
            "steps": [asdict(step) for step in self.steps],
        }

    def save(self, path: str | Path | None = None) -> Path:
        """Write the trace to a JSON file and return the output path."""
        if path is not None:
            target = Path(path)
        else:
            directory = self.trace_dir or Path(config.AGENT_TRACE_DIR)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            target = directory / f"trace_{stamp}_{self.run_id}.json"

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return target
