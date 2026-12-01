"""ReAct controller – iterative Thought → Action → Observation loop."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

from src import config
from src.action_parser import ActionParsingError, parse_action, parse_step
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
    ) -> None:
        if not isinstance(max_steps, int) or max_steps < 1:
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
            prompt = build_react_prompt(
                question=clean_question,
                history=history,
                tool_descriptions=tool_descriptions,
            )

            try:
                raw_response = self.llm_fn(prompt)
            except Exception as exc:
                logger.log_step(
                    step=step_num,
                    thought="",
                    action=None,
                    action_input=None,
                    observation=None,
                    raw_response="",
                    error=f"LLM call failed: {exc}",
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
                history += f"{raw_response.rstrip()}\nObservation: {obs}\n"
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

            if parsed.action.lower() == "finish":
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

            error_msg: str | None = None
            try:
                observation = self.registry.execute(parsed.action, parsed.action_input)
            except (ToolNotFoundError, ToolExecutionError) as exc:
                error_msg = str(exc)
                observation = f"Error: {exc}"

            history += f"{raw_response.rstrip()}\nObservation: {observation}\n"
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
) -> AgentResult:
    """Run the ReAct controller on a single question."""
    controller = ReActController(
        llm_fn=llm_fn,
        registry=registry,
        model=model,
        max_steps=max_steps,
        trace_dir=trace_dir,
        save_trace=save_trace,
        stop=stop,
    )
    return controller.run(question)
