"""ReAct controller – iterative Thought → Action → Observation loop."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

from src import config
from src.action_parser import ActionParsingError, parse_step, truncate_at_stop
from src.prompts import build_react_prompt
from src.tools.registry import (
    ToolExecutionError,
    ToolNotFoundError,
    ToolRegistry,
    create_default_registry,
)
from src.trace_logger import TraceLogger


@dataclass(frozen=True)
class AgentResult:
    """Result returned by a completed ReAct controller run."""

    question: str
    answer: str
    status: str
    steps_taken: int
    trace: dict[str, Any]
    trace_path: Path | None = None


def _default_ollama_llm(
    model: str,
    temperature: float,
    stop: Sequence[str] | None = config.AGENT_STOP_SEQUENCES,
) -> Callable[[str], str]:
    """Build a synchronous LLM callable backed by ``ollama.chat``."""

    def _call(prompt: str) -> str:
        try:
            import ollama
        except ImportError as exc:
            raise RuntimeError(
                "The 'ollama' package is required when no custom llm_fn is provided."
            ) from exc

        options: dict[str, Any] = {"temperature": temperature}
        if stop:
            options["stop"] = list(stop)

        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options=options,
        )
        return response["message"]["content"]

    return _call


class ReActController:
    """Orchestrates the Thought → Action → Observation loop with a step guard."""

    def __init__(
        self,
        llm_fn: Callable[[str], str] | None = None,
        registry: ToolRegistry | None = None,
        model: str = config.AGENT_DEFAULT_MODEL,
        max_steps: int = config.AGENT_MAX_STEPS,
        temperature: float = config.AGENT_TEMPERATURE,
        trace_dir: str | Path | None = config.AGENT_TRACE_DIR,
        save_trace: bool = True,
        stop: Sequence[str] | None = config.AGENT_STOP_SEQUENCES,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError(f"max_steps must be a positive integer, got {max_steps!r}.")

        self.model = model
        self.max_steps = max_steps
        self.temperature = temperature
        self.stop = tuple(stop) if stop is not None else None
        self.llm_fn = llm_fn or _default_ollama_llm(
            model=model, temperature=temperature, stop=self.stop
        )
        self.registry = registry if registry is not None else create_default_registry()
        self.trace_dir = trace_dir
        self.save_trace = save_trace
        self.on_event = on_event

    def _emit(self, event: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(event)

    def _append_history(
        self, history: str, raw_response: str, observation: str
    ) -> str:
        truncated = truncate_at_stop(raw_response, stop=self.stop).rstrip()
        if truncated:
            return f"{history}{truncated}\nObservation: {observation}\n"
        return f"{history}Observation: {observation}\n"

    def _finalize(
        self,
        logger: TraceLogger,
        question: str,
        answer: str,
        status: str,
    ) -> AgentResult:
        trace_data = logger.finish(status=status, final_answer=answer)
        trace_path = logger.save() if self.save_trace else None
        return AgentResult(
            question=question,
            answer=answer,
            status=status,
            steps_taken=len(logger.steps),
            trace=trace_data,
            trace_path=trace_path,
        )

    def run(self, question: str) -> AgentResult:
        """Execute the ReAct loop for ``question`` up to ``self.max_steps``."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")

        clean_question = question.strip()
        logger = TraceLogger(
            question=clean_question,
            model=self.model,
            max_steps=self.max_steps,
            trace_dir=self.trace_dir,
        )
        history = ""
        tool_descriptions = self.registry.format_descriptions()

        for step_num in range(1, self.max_steps + 1):
            step_start = time.monotonic()
            self._emit(
                {
                    "event": "step_start",
                    "step": step_num,
                    "max_steps": self.max_steps,
                }
            )
            prompt = build_react_prompt(
                question=clean_question,
                history=history,
                tool_descriptions=tool_descriptions,
            )

            try:
                raw_response = self.llm_fn(prompt)
            except Exception as exc:
                err_msg = f"LLM call failed: {exc}"
                self._emit({"event": "error", "step": step_num, "error": err_msg})
                logger.log_step(
                    step=step_num,
                    thought="",
                    action=None,
                    action_input=None,
                    observation=None,
                    raw_response="",
                    error=err_msg,
                    duration_seconds=time.monotonic() - step_start,
                )
                return self._finalize(
                    logger=logger,
                    question=clean_question,
                    answer=f"Agent error: {exc}",
                    status="error",
                )

            try:
                parsed = parse_step(raw_response, stop=self.stop)
            except ActionParsingError as exc:
                obs = (
                    f"Invalid response format ({exc}). "
                    "Respond with Thought, Action, Action Input, or Final Answer."
                )
                self._emit(
                    {
                        "event": "parse_error",
                        "step": step_num,
                        "error": str(exc),
                        "observation": obs,
                    }
                )
                history = self._append_history(history, raw_response, obs)
                logger.log_step(
                    step=step_num,
                    thought="",
                    action=None,
                    action_input=None,
                    observation=obs,
                    raw_response=raw_response,
                    error=str(exc),
                    duration_seconds=time.monotonic() - step_start,
                )
                continue

            self._emit(
                {
                    "event": "thought",
                    "step": step_num,
                    "thought": parsed.thought,
                }
            )

            if parsed.action.lower() == "finish":
                self._emit(
                    {
                        "event": "final_answer",
                        "step": step_num,
                        "answer": parsed.action_input,
                    }
                )
                logger.log_step(
                    step=step_num,
                    thought=parsed.thought,
                    action="Finish",
                    action_input=parsed.action_input,
                    observation=None,
                    raw_response=raw_response,
                    duration_seconds=time.monotonic() - step_start,
                )
                return self._finalize(
                    logger=logger,
                    question=clean_question,
                    answer=parsed.action_input,
                    status="success",
                )

            self._emit(
                {
                    "event": "action",
                    "step": step_num,
                    "action": parsed.action,
                    "action_input": parsed.action_input,
                }
            )

            error_msg: str | None = None
            try:
                observation = self.registry.execute(parsed.action, parsed.action_input)
            except (ToolNotFoundError, ToolExecutionError) as exc:
                error_msg = str(exc)
                observation = f"Error: {exc}"
            else:
                try:
                    payload = json.loads(observation)
                except (TypeError, ValueError):
                    payload = None
                if isinstance(payload, dict) and payload.get("success") is False:
                    error_msg = str(
                        payload.get("error")
                        or f"Tool '{parsed.action}' returned failure."
                    )

            self._emit(
                {
                    "event": "observation",
                    "step": step_num,
                    "action": parsed.action,
                    "observation": observation,
                    "error": error_msg,
                }
            )
            history = self._append_history(history, raw_response, observation)
            logger.log_step(
                step=step_num,
                thought=parsed.thought,
                action=parsed.action,
                action_input=parsed.action_input,
                observation=observation,
                raw_response=raw_response,
                error=error_msg,
                duration_seconds=time.monotonic() - step_start,
            )

        self._emit(
            {
                "event": "max_steps_reached",
                "step": self.max_steps,
                "answer": "Max steps reached.",
            }
        )
        return self._finalize(
            logger=logger,
            question=clean_question,
            answer="Max steps reached.",
            status="max_steps_reached",
        )


def react(
    question: str,
    llm_fn: Callable[[str], str] | None = None,
    registry: ToolRegistry | None = None,
    model: str = config.AGENT_DEFAULT_MODEL,
    max_steps: int = config.AGENT_MAX_STEPS,
    trace_dir: str | Path | None = config.AGENT_TRACE_DIR,
    save_trace: bool = True,
    stop: Sequence[str] | None = config.AGENT_STOP_SEQUENCES,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    temperature: float = config.AGENT_TEMPERATURE,
) -> AgentResult:
    """Run the ReAct controller on a single question."""
    controller = ReActController(
        llm_fn=llm_fn,
        registry=registry,
        model=model,
        max_steps=max_steps,
        temperature=temperature,
        trace_dir=trace_dir,
        save_trace=save_trace,
        stop=stop,
        on_event=on_event,
    )
    return controller.run(question)
