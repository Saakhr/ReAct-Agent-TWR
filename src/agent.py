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
from src.memory import format_memory_context
from src.prompts import build_react_prompt, split_react_messages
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


def _extract_ollama_model_names(list_response: Any) -> list[str]:
    """Extract installed model names from an ``ollama.list()`` response."""
    raw_models = (
        list_response.get("models")
        if isinstance(list_response, dict)
        else getattr(list_response, "models", None)
    )
    if not raw_models:
        return []
    names: list[str] = []
    for item in raw_models:
        name = (
            item.get("model") or item.get("name")
            if isinstance(item, dict)
            else getattr(item, "model", None) or getattr(item, "name", None)
        )
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    return names


def detect_ollama_model(preferred: str = config.AGENT_DEFAULT_MODEL) -> str:
    """Detect the best matching local Ollama model, falling back to ``preferred``."""
    try:
        import ollama

        installed = _extract_ollama_model_names(ollama.list())
    except Exception:
        return preferred

    if not installed:
        return preferred

    lower_map = {name.lower(): name for name in installed}
    pref_lower = preferred.strip().lower()
    if not pref_lower:
        return preferred
    base_family = pref_lower.split(":", 1)[0]

    exact_candidates: list[str] = []
    for candidate in (pref_lower, f"{base_family}:latest", base_family):
        if candidate not in exact_candidates:
            exact_candidates.append(candidate)
    for exact in exact_candidates:
        if exact in lower_map:
            return lower_map[exact]

    if ":" in pref_lower:
        for name in installed:
            if name.lower().startswith(f"{pref_lower}-"):
                return name
        for name in installed:
            if name.lower().startswith(pref_lower):
                return name
    else:
        for name in installed:
            if name.lower().startswith(f"{pref_lower}-"):
                return name

    for name in installed:
        if name.lower().startswith(f"{base_family}:"):
            return name

    return preferred


def _default_ollama_llm(
    model: str,
    temperature: float,
    stop: Sequence[str] | None = config.AGENT_STOP_SEQUENCES,
    num_ctx: int | None = config.AGENT_OLLAMA_NUM_CTX,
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
        if num_ctx is not None:
            options["num_ctx"] = num_ctx

        response = ollama.chat(
            model=model,
            messages=split_react_messages(prompt),
            options=options,
        )
        return response["message"]["content"]

    return _call


_TRANSIENT_ERROR_PHRASES: tuple[str, ...] = (
    "timed out",
    "timeout",
    "rate-limited",
    "rate limit",
    "temporarily unavailable",
    "unable to connect",
    "unable to resolve",
    "network error",
)


def _is_transient_error(error_msg: str | None) -> bool:
    """Return True if ``error_msg`` indicates a transient network or rate-limit failure."""
    if not isinstance(error_msg, str) or not error_msg.strip():
        return False
    lowered = error_msg.lower()
    return any(phrase in lowered for phrase in _TRANSIENT_ERROR_PHRASES)


_PLACEHOLDER_INPUTS: dict[str, set[str]] = {
    "search": {"query", "<query>", "search query", "<search query>", "search_query"},
    "read": {"url", "<url>", "http://url", "https://url", "<https://url>"},
    "calc": {"expression", "<expression>", "math expression", "<math expression>"},
}


def _normalize_tool_input(action: str, action_input: str) -> str:
    """Normalize tool input for duplicate-call detection."""
    stripped = action_input.strip()
    if action.strip().lower() == "read":
        return stripped
    return " ".join(stripped.split())


def _check_placeholder_input(action: str, action_input: str) -> str | None:
    """Return a corrective error message if ``action_input`` is a template placeholder."""
    lower_action = action.strip().lower()
    placeholders = _PLACEHOLDER_INPUTS.get(lower_action)
    if not placeholders:
        return None
    normalized = " ".join(action_input.strip().lower().split())
    if normalized not in placeholders:
        return None

    if lower_action == "search":
        return (
            f"Placeholder input {action_input.strip()!r} is not allowed for 'search'. "
            "Provide concrete search keywords for the question."
        )
    if lower_action == "read":
        return (
            f"Placeholder input {action_input.strip()!r} is not allowed for 'read'. "
            "Provide an exact http:// or https:// URL returned by a previous search result."
        )
    return (
        f"Placeholder input {action_input.strip()!r} is not allowed for 'calc'. "
        "Provide a valid arithmetic expression with numbers."
    )


class ReActController:
    """Orchestrates the Thought → Action → Observation loop with a step guard."""

    def __init__(
        self,
        llm_fn: Callable[[str], str] | None = None,
        registry: ToolRegistry | None = None,
        model: str | None = None,
        max_steps: int = config.AGENT_MAX_STEPS,
        temperature: float = config.AGENT_TEMPERATURE,
        trace_dir: str | Path | None = config.AGENT_TRACE_DIR,
        save_trace: bool = True,
        stop: Sequence[str] | None = config.AGENT_STOP_SEQUENCES,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        num_ctx: int | None = config.AGENT_OLLAMA_NUM_CTX,
        memory: Any | None = None,
        memory_top_k: int = config.MEMORY_TOP_K,
        memory_min_score: float | None = None,
    ) -> None:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError(f"max_steps must be a positive integer, got {max_steps!r}.")
        if num_ctx is not None and (
            isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or num_ctx < 1
        ):
            raise ValueError(f"num_ctx must be a positive integer or None, got {num_ctx!r}.")
        if (
            isinstance(memory_top_k, bool)
            or not isinstance(memory_top_k, int)
            or memory_top_k < 1
        ):
            raise ValueError(
                f"memory_top_k must be a positive integer, got {memory_top_k!r}."
            )

        resolved_model = (
            detect_ollama_model(config.AGENT_DEFAULT_MODEL)
            if llm_fn is None and model is None
            else (model or config.AGENT_DEFAULT_MODEL)
        )
        self.model = resolved_model
        self.max_steps = max_steps
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.stop = tuple(stop) if stop is not None else None
        self.llm_fn = llm_fn or _default_ollama_llm(
            model=resolved_model,
            temperature=temperature,
            stop=self.stop,
            num_ctx=num_ctx,
        )
        self.registry = registry if registry is not None else create_default_registry()
        self.trace_dir = trace_dir
        self.save_trace = save_trace
        self.on_event = on_event
        self.memory = memory
        self.memory_top_k = memory_top_k
        self.memory_min_score = memory_min_score

    def _emit(self, event: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(event)

    def _append_history(
        self, history: str, raw_response: Any, observation: str
    ) -> str:
        safe_raw = raw_response if isinstance(raw_response, str) else ""
        truncated = truncate_at_stop(safe_raw, stop=self.stop).rstrip()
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
        result = AgentResult(
            question=question,
            answer=answer,
            status=status,
            steps_taken=len(logger.steps),
            trace=trace_data,
            trace_path=trace_path,
        )
        if self.memory is not None and status == "success":
            try:
                warn_before = getattr(self.memory, "last_warning", None)
                saved = self.memory.remember(result)
                warn_after = getattr(self.memory, "last_warning", None)
                if warn_after and warn_after != warn_before:
                    self._emit({"event": "memory_warning", "warning": warn_after})
                if saved is not None:
                    self._emit(
                        {
                            "event": "memory_saved",
                            "backend": saved.embed_backend,
                            "embed_model": saved.embed_model,
                        }
                    )
            except Exception as exc:
                self._emit(
                    {"event": "memory_warning", "warning": f"Memory store skipped: {exc}"}
                )
        return result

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
        call_attempts: dict[tuple[str, str], tuple[int, bool]] = {}

        memory_context = ""
        if self.memory is not None:
            try:
                warn_before = getattr(self.memory, "last_warning", None)
                matches = self.memory.search(
                    clean_question,
                    top_k=self.memory_top_k,
                    min_score=self.memory_min_score,
                )
                warn_after = getattr(self.memory, "last_warning", None)
                if warn_after and warn_after != warn_before:
                    self._emit({"event": "memory_warning", "warning": warn_after})
                memory_context = format_memory_context(
                    matches, max_chars=config.MEMORY_MAX_CONTEXT_CHARS
                )
                self._emit(
                    {
                        "event": "memory_retrieved",
                        "count": len(matches),
                        "backend": getattr(self.memory, "active_backend", "unknown"),
                        "matches": [
                            {
                                "question": m.question,
                                "score": m.score,
                                "created_at": m.created_at,
                            }
                            for m in matches
                        ],
                    }
                )
            except Exception as exc:
                self._emit(
                    {"event": "memory_warning", "warning": f"Memory lookup failed: {exc}"}
                )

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
                memory_context=memory_context,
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
                safe_raw = raw_response if isinstance(raw_response, str) else ""
                logged_raw = (
                    raw_response if isinstance(raw_response, str) else repr(raw_response)
                )
                history = self._append_history(history, safe_raw, obs)
                logger.log_step(
                    step=step_num,
                    thought="",
                    action=None,
                    action_input=None,
                    observation=obs,
                    raw_response=logged_raw,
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
            placeholder_err = _check_placeholder_input(parsed.action, parsed.action_input)
            if placeholder_err is not None:
                error_msg = placeholder_err
                observation = f"Error: {placeholder_err}"
            else:
                call_key = (
                    parsed.action.lower(),
                    _normalize_tool_input(parsed.action, parsed.action_input),
                )
                prev_attempts, prev_transient = call_attempts.get(call_key, (0, False))
                max_allowed = 2 if prev_transient else 1
                if prev_attempts >= max_allowed:
                    error_msg = (
                        f"Duplicate tool call: '{parsed.action}' with input "
                        f"{parsed.action_input.strip()!r} was already executed."
                    )
                    observation = (
                        f"Error: {error_msg} Try a different or more specific query, "
                        "read a different URL, or give your Final Answer."
                    )
                else:
                    try:
                        observation = self.registry.execute(
                            parsed.action, parsed.action_input
                        )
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
                    call_attempts[call_key] = (
                        prev_attempts + 1,
                        _is_transient_error(error_msg),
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
    model: str | None = None,
    max_steps: int = config.AGENT_MAX_STEPS,
    trace_dir: str | Path | None = config.AGENT_TRACE_DIR,
    save_trace: bool = True,
    stop: Sequence[str] | None = config.AGENT_STOP_SEQUENCES,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    temperature: float = config.AGENT_TEMPERATURE,
    num_ctx: int | None = config.AGENT_OLLAMA_NUM_CTX,
    memory: Any | None = None,
    memory_top_k: int = config.MEMORY_TOP_K,
    memory_min_score: float | None = None,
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
        num_ctx=num_ctx,
        memory=memory,
        memory_top_k=memory_top_k,
        memory_min_score=memory_min_score,
    )
    return controller.run(question)
