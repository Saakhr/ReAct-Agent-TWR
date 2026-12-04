"""CLI entry point for ReAct-Agent-TWR with live step-by-step terminal streaming."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, TextIO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from src import config
from src.agent import AgentResult, ReActController, detect_ollama_model
from src.memory import VectorMemoryStore, index_traces
from src.prompts import split_react_messages
from src.tools.registry import ToolRegistry

_DEFAULT_OBS_PREVIEW_CHARS = 600
_SUPPORTED_PROVIDERS: tuple[str, ...] = ("ollama", "openrouter")
_ANSI_RESET = "\033[0m"
_ANSI_BOLD = "\033[1m"
_ANSI_DIM = "\033[2m"
_ANSI_CYAN = "\033[36m"
_ANSI_YELLOW = "\033[33m"
_ANSI_GREEN = "\033[32m"
_ANSI_RED = "\033[31m"


def _supports_color(stream: TextIO, no_color: bool = False) -> bool:
    """Return True when ANSI colors should be emitted to ``stream``."""
    if no_color or os.environ.get("NO_COLOR"):
        return False
    isatty = getattr(stream, "isatty", None)
    return bool(callable(isatty) and isatty())


def _truncate_preview(text: str, max_chars: int | None) -> str:
    """Truncate long terminal observation text while keeping trace data intact."""
    if max_chars is None or max_chars <= 0 or len(text) <= max_chars:
        return text
    return f"{text[:max_chars].rstrip()} ... [truncated, {len(text)} chars total]"


def _format_observation_for_terminal(observation: str, max_chars: int | None) -> str:
    """Format JSON or plain-text observations readably for terminal output."""
    text = observation.strip()
    if text.startswith(("{", "[")):
        try:
            parsed = json.loads(text)
            text = json.dumps(parsed, indent=2, ensure_ascii=False)
        except (TypeError, ValueError):
            pass
    return _truncate_preview(text, max_chars)


class TerminalStreamPrinter:
    """Streams ReAct loop events step-by-step to a terminal text stream."""

    def __init__(
        self,
        stream: TextIO | None = None,
        *,
        no_color: bool = False,
        max_obs_chars: int | None = _DEFAULT_OBS_PREVIEW_CHARS,
    ) -> None:
        self.stream: TextIO = stream if stream is not None else sys.stdout
        self.use_color: bool = _supports_color(self.stream, no_color=no_color)
        self.max_obs_chars = max_obs_chars

    def _style(self, text: str, *codes: str) -> str:
        if not self.use_color or not codes:
            return text
        return f"{''.join(codes)}{text}{_ANSI_RESET}"

    def _write_line(self, line: str = "") -> None:
        self.stream.write(f"{line}\n")
        self.stream.flush()

    def handle_event(self, event: dict[str, Any]) -> None:
        """Render and immediately flush a single ReAct controller event."""
        kind = event.get("event")
        if kind == "step_start":
            step = event.get("step", "?")
            max_steps = event.get("max_steps", "?")
            self._write_line()
            self._write_line(
                self._style(f"── Step {step}/{max_steps} ──", _ANSI_BOLD, _ANSI_DIM)
            )
            return

        if kind == "thought":
            thought = str(event.get("thought", "")).strip()
            if thought:
                label = self._style("Thought:", _ANSI_BOLD, _ANSI_CYAN)
                self._write_line(f"{label} {thought}")
            return

        if kind == "action":
            action = event.get("action", "")
            action_input = event.get("action_input", "")
            act_label = self._style("Action:", _ANSI_BOLD, _ANSI_YELLOW)
            inp_label = self._style("Action Input:", _ANSI_BOLD, _ANSI_YELLOW)
            self._write_line(f"{act_label} {action}")
            self._write_line(f"{inp_label} {action_input}")
            return

        if kind == "observation":
            raw_obs = str(event.get("observation", ""))
            has_error = bool(event.get("error"))
            formatted = _format_observation_for_terminal(raw_obs, self.max_obs_chars)
            color = _ANSI_RED if has_error else _ANSI_GREEN
            label = self._style("Observation:", _ANSI_BOLD, color)
            self._write_line(f"{label} {formatted}")
            return

        if kind == "parse_error":
            err = event.get("error", "Invalid format")
            obs = str(event.get("observation", ""))
            err_label = self._style("Parse Error:", _ANSI_BOLD, _ANSI_RED)
            obs_label = self._style("Observation:", _ANSI_BOLD, _ANSI_YELLOW)
            self._write_line(f"{err_label} {err}")
            self._write_line(f"{obs_label} {obs}")
            return

        if kind == "final_answer":
            answer = event.get("answer", "")
            label = self._style("Final Answer:", _ANSI_BOLD, _ANSI_GREEN)
            self._write_line()
            self._write_line(f"{label} {answer}")
            return

        if kind == "error":
            err = event.get("error", "Unknown error")
            label = self._style("Error:", _ANSI_BOLD, _ANSI_RED)
            self._write_line(f"{label} {err}")
            return

        if kind == "max_steps_reached":
            step = event.get("step", "?")
            label = self._style(
                f"Stopped: reached maximum step limit ({step}).",
                _ANSI_BOLD,
                _ANSI_RED,
            )
            self._write_line()
            self._write_line(label)
            return

        if kind == "memory_retrieved":
            count = int(event.get("count", 0))
            backend = event.get("backend", "unknown")
            matches = event.get("matches") or []
            if count > 0 and matches:
                top_score = float(matches[0].get("score", 0.0))
                msg = (
                    f"[memory: retrieved {count} past query(s) | "
                    f"backend={backend} | top_score={top_score:.2f}]"
                )
            else:
                msg = f"[memory: 0 matching past queries | backend={backend}]"
            self._write_line(self._style(msg, _ANSI_DIM))
            return

        if kind == "memory_saved":
            backend = event.get("backend", "unknown")
            embed_model = event.get("embed_model", "")
            self._write_line(
                self._style(
                    f"[memory: saved run | backend={backend} | embed_model={embed_model}]",
                    _ANSI_DIM,
                )
            )
            return

        if kind == "memory_warning":
            warning = event.get("warning", "")
            self._write_line(self._style(f"[memory warning: {warning}]", _ANSI_YELLOW))

    def print_summary(self, result: AgentResult, elapsed_seconds: float) -> None:
        """Print compact post-run metadata."""
        trace_info = f" | trace={result.trace_path}" if result.trace_path else ""
        summary = (
            f"[status={result.status} | steps={result.steps_taken} "
            f"| elapsed={elapsed_seconds:.2f}s{trace_info}]"
        )
        self._write_line(self._style(summary, _ANSI_DIM))


def build_openrouter_llm(
    model: str,
    temperature: float,
    stop: Sequence[str] | None = config.AGENT_STOP_SEQUENCES,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    site_url: str | None = None,
    app_name: str | None = None,
    timeout: float | None = None,
) -> Callable[[str], str]:
    """Build a synchronous LLM callable backed by OpenRouter via the ``openai`` SDK."""
    resolved_key = (
        api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY")
    )
    if not resolved_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY must be set when using --provider openrouter."
        )

    resolved_base_url = (
        base_url
        if base_url is not None
        else (os.environ.get("OPENROUTER_BASE_URL") or config.OPENROUTER_BASE_URL)
    )
    resolved_timeout = timeout if timeout is not None else config.OPENROUTER_TIMEOUT
    headers: dict[str, str] = {}
    resolved_site = (
        site_url if site_url is not None else os.environ.get("OPENROUTER_SITE_URL")
    )
    resolved_app = (
        app_name
        if app_name is not None
        else os.environ.get("OPENROUTER_APP_NAME", "ReAct-Agent-TWR")
    )
    if resolved_site:
        headers["HTTP-Referer"] = resolved_site
    if resolved_app:
        headers["X-Title"] = resolved_app

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "The 'openai' package is required when using --provider openrouter."
        ) from exc

    client_kwargs: dict[str, Any] = {
        "api_key": resolved_key,
        "base_url": resolved_base_url,
        "timeout": resolved_timeout,
    }
    if headers:
        client_kwargs["default_headers"] = headers
    client = OpenAI(**client_kwargs)

    def _call(prompt: str) -> str:
        request_kwargs: dict[str, Any] = {
            "model": model,
            "messages": split_react_messages(prompt),
            "temperature": temperature,
        }
        if stop:
            request_kwargs["stop"] = list(stop)

        response = client.chat.completions.create(**request_kwargs)
        choices = getattr(response, "choices", None)
        if not choices or getattr(choices[0], "message", None) is None:
            raise RuntimeError(
                "OpenRouter returned an empty response without choices or message."
            )
        content = choices[0].message.content
        return content or ""

    return _call


def resolve_provider(cli_provider: str | None = None) -> str:
    """Resolve and validate the effective LLM provider from CLI flag or ``REACT_PROVIDER``."""
    if cli_provider is not None:
        normalized = cli_provider.strip().lower()
        if normalized not in _SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported provider '{cli_provider}'. "
                "Choose 'ollama' or 'openrouter'."
            )
        return normalized

    raw_env = (os.environ.get("REACT_PROVIDER") or "").strip().lower()
    env_provider = raw_env or "ollama"
    if env_provider not in _SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported REACT_PROVIDER '{env_provider}'. "
            "Choose 'ollama' or 'openrouter'."
        )
    return env_provider


def resolve_model_name(provider: str, requested_model: str | None) -> str:
    """Resolve the effective model name from CLI flag, env vars, or local Ollama."""
    if requested_model:
        return requested_model
    normalized = provider.strip().lower()
    if normalized == "openrouter":
        return (
            os.environ.get("OPENROUTER_MODEL")
            or os.environ.get("REACT_MODEL")
            or config.OPENROUTER_DEFAULT_MODEL
        )
    env_ollama = os.environ.get("OLLAMA_MODEL") or os.environ.get("REACT_MODEL")
    if env_ollama:
        return env_ollama
    return detect_ollama_model(config.AGENT_DEFAULT_MODEL)


def build_llm_fn(
    provider: str,
    model: str,
    temperature: float,
    stop: Sequence[str] | None = config.AGENT_STOP_SEQUENCES,
) -> Callable[[str], str] | None:
    """Return an LLM callable for ``provider``, or ``None`` for controller default."""
    normalized = provider.strip().lower()
    if normalized == "ollama":
        return None
    if normalized == "openrouter":
        return build_openrouter_llm(model=model, temperature=temperature, stop=stop)
    raise ValueError(
        f"Unsupported provider '{provider}'. Choose 'ollama' or 'openrouter'."
    )


def run_question(
    question: str,
    *,
    printer: TerminalStreamPrinter,
    model: str = config.AGENT_DEFAULT_MODEL,
    provider: str = "ollama",
    max_steps: int = config.AGENT_MAX_STEPS,
    temperature: float = config.AGENT_TEMPERATURE,
    trace_dir: str | Path | None = config.AGENT_TRACE_DIR,
    save_trace: bool = True,
    stop: Sequence[str] | None = config.AGENT_STOP_SEQUENCES,
    llm_fn: Callable[[str], str] | None = None,
    registry: ToolRegistry | None = None,
    memory: VectorMemoryStore | None = None,
    memory_top_k: int = config.MEMORY_TOP_K,
    memory_min_score: float | None = None,
) -> AgentResult:
    """Execute one question with live step-by-step terminal streaming."""
    resolved_llm = llm_fn or build_llm_fn(
        provider=provider,
        model=model,
        temperature=temperature,
        stop=stop,
    )
    controller = ReActController(
        llm_fn=resolved_llm,
        registry=registry,
        model=model,
        max_steps=max_steps,
        temperature=temperature,
        trace_dir=trace_dir,
        save_trace=save_trace,
        stop=stop,
        on_event=printer.handle_event,
        memory=memory,
        memory_top_k=memory_top_k,
        memory_min_score=memory_min_score,
    )
    printer._write_line(
        printer._style(f"Question: {question.strip()}", _ANSI_BOLD)
    )
    started = time.monotonic()
    result = controller.run(question)
    elapsed = time.monotonic() - started
    printer.print_summary(result, elapsed)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``src.main``."""
    parser = argparse.ArgumentParser(
        prog="python -m src.main",
        description="Run the ReAct web research agent with live step-by-step terminal streaming.",
    )
    parser.add_argument(
        "question_words",
        nargs="*",
        help="Question to answer. Omit to launch interactive mode.",
    )
    parser.add_argument(
        "-q",
        "--question",
        dest="question_flag",
        default=None,
        help="Explicit question string (alternative to positional arguments).",
    )
    parser.add_argument(
        "--provider",
        type=lambda s: s.strip().lower(),
        choices=_SUPPORTED_PROVIDERS,
        default=None,
        help="LLM backend provider (default: REACT_PROVIDER or ollama).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Model name (defaults to OLLAMA_MODEL / OPENROUTER_MODEL / REACT_MODEL, "
            "or auto-detected from local Ollama)."
        ),
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=config.AGENT_MAX_STEPS,
        help=f"Maximum ReAct steps per question (default: {config.AGENT_MAX_STEPS}).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=config.AGENT_TEMPERATURE,
        help=f"Sampling temperature (default: {config.AGENT_TEMPERATURE}).",
    )
    parser.add_argument(
        "--trace-dir",
        default=config.AGENT_TRACE_DIR,
        help=f"Directory for JSON execution traces (default: {config.AGENT_TRACE_DIR}).",
    )
    parser.add_argument(
        "--no-trace",
        action="store_true",
        help="Disable writing JSON trace files.",
    )
    parser.add_argument(
        "--full-obs",
        action="store_true",
        help="Print complete Observation output without terminal truncation.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color formatting.",
    )
    parser.add_argument(
        "--memory",
        action="store_true",
        help="Enable persistent SQLite vector memory for past queries.",
    )
    parser.add_argument(
        "--memory-db",
        default=config.MEMORY_DB_PATH,
        help=f"SQLite vector memory database path (default: {config.MEMORY_DB_PATH}).",
    )
    parser.add_argument(
        "--memory-backend",
        choices=("auto", "ollama", "lexical"),
        default="auto",
        help="Embedding backend for --memory (default: auto).",
    )
    parser.add_argument(
        "--memory-embed-model",
        default=None,
        help="Ollama embedding model override for --memory (defaults to OLLAMA_EMBED_MODEL or auto-detected).",
    )
    parser.add_argument(
        "--memory-top-k",
        type=int,
        default=config.MEMORY_TOP_K,
        help=f"Maximum past queries injected per run (default: {config.MEMORY_TOP_K}).",
    )
    parser.add_argument(
        "--index-traces",
        action="store_true",
        help="Index successful JSON traces from --trace-dir into --memory-db.",
    )
    return parser


def _run_repl(
    *,
    printer: TerminalStreamPrinter,
    stdin: TextIO,
    model: str,
    provider: str,
    max_steps: int,
    temperature: float,
    trace_dir: str | Path,
    save_trace: bool,
    llm_fn: Callable[[str], str] | None,
    registry: ToolRegistry | None,
    memory: VectorMemoryStore | None = None,
    memory_top_k: int = config.MEMORY_TOP_K,
) -> int:
    printer._write_line(
        printer._style(
            f"ReAct-Agent-TWR interactive mode (provider={provider}, model={model}). "
            "Type 'exit' or 'quit' to stop.",
            _ANSI_BOLD,
        )
    )
    while True:
        printer.stream.write("\nQuestion> ")
        printer.stream.flush()
        try:
            line = stdin.readline()
        except KeyboardInterrupt:
            printer._write_line("\nExiting.")
            return 0
        if not line:
            printer._write_line()
            return 0

        question = line.strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit", ":q"}:
            return 0

        try:
            run_question(
                question,
                printer=printer,
                model=model,
                provider=provider,
                max_steps=max_steps,
                temperature=temperature,
                trace_dir=trace_dir,
                save_trace=save_trace,
                llm_fn=llm_fn,
                registry=registry,
                memory=memory,
                memory_top_k=memory_top_k,
            )
        except KeyboardInterrupt:
            printer._write_line()
            printer._write_line(printer._style("Interrupted.", _ANSI_BOLD, _ANSI_YELLOW))
        except Exception as exc:
            printer._write_line(printer._style(f"Error: {exc}", _ANSI_BOLD, _ANSI_RED))


def main(
    argv: Sequence[str] | None = None,
    *,
    llm_fn: Callable[[str], str] | None = None,
    registry: ToolRegistry | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    memory: VectorMemoryStore | None = None,
) -> int:
    """CLI entry point returning an integer process exit code."""
    load_dotenv()
    out_stream = stdout if stdout is not None else sys.stdout
    in_stream = stdin if stdin is not None else sys.stdin

    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    try:
        provider = resolve_provider(args.provider)
    except ValueError as exc:
        fallback_printer = TerminalStreamPrinter(stream=out_stream, no_color=True)
        fallback_printer._write_line(f"Error: {exc}")
        return 1

    model = resolve_model_name(provider, args.model)
    printer = TerminalStreamPrinter(
        stream=out_stream,
        no_color=args.no_color,
        max_obs_chars=None if args.full_obs else _DEFAULT_OBS_PREVIEW_CHARS,
    )

    question = args.question_flag
    if question is None and args.question_words:
        question = " ".join(args.question_words).strip()

    needs_memory_store = args.memory or args.index_traces
    owns_memory = memory is None and needs_memory_store
    active_memory = memory
    if active_memory is None and needs_memory_store:
        try:
            active_memory = VectorMemoryStore(
                db_path=args.memory_db,
                embed_model=args.memory_embed_model,
                embed_backend=args.memory_backend,
            )
        except Exception as exc:
            printer._write_line(printer._style(f"Error: {exc}", _ANSI_BOLD, _ANSI_RED))
            return 1

    try:
        if args.index_traces and active_memory is not None:
            warn_before = active_memory.last_warning
            try:
                stats = index_traces(trace_dir=args.trace_dir, store=active_memory)
            except Exception as exc:
                printer._write_line(printer._style(f"Error: {exc}", _ANSI_BOLD, _ANSI_RED))
                return 1
            if active_memory.last_warning and active_memory.last_warning != warn_before:
                printer._write_line(
                    printer._style(
                        f"[memory warning: {active_memory.last_warning}]",
                        _ANSI_YELLOW,
                    )
                )
            printer._write_line(
                printer._style(
                    f"[memory: indexed {stats.indexed} trace(s) from {args.trace_dir} "
                    f"(scanned={stats.scanned}, skipped_existing={stats.skipped_existing}, "
                    f"backend={stats.embed_backend})]",
                    _ANSI_DIM,
                )
            )
            if not question and not args.memory:
                return 0

        controller_memory = active_memory if (args.memory or memory is not None) else None

        if question:
            try:
                result = run_question(
                    question,
                    printer=printer,
                    model=model,
                    provider=provider,
                    max_steps=args.max_steps,
                    temperature=args.temperature,
                    trace_dir=args.trace_dir,
                    save_trace=not args.no_trace,
                    llm_fn=llm_fn,
                    registry=registry,
                    memory=controller_memory,
                    memory_top_k=args.memory_top_k,
                )
            except Exception as exc:
                printer._write_line(printer._style(f"Error: {exc}", _ANSI_BOLD, _ANSI_RED))
                return 1
            return 0 if result.status == "success" else 1

        return _run_repl(
            printer=printer,
            stdin=in_stream,
            model=model,
            provider=provider,
            max_steps=args.max_steps,
            temperature=args.temperature,
            trace_dir=args.trace_dir,
            save_trace=not args.no_trace,
            llm_fn=llm_fn,
            registry=registry,
            memory=controller_memory,
            memory_top_k=args.memory_top_k,
        )
    finally:
        if owns_memory and active_memory is not None:
            active_memory.close()


if __name__ == "__main__":
    raise SystemExit(main())
