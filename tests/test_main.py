"""Unit and integration tests for src/main.py live terminal streaming CLI."""

from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from src.main import (
    TerminalStreamPrinter,
    build_arg_parser,
    build_llm_fn,
    build_openrouter_llm,
    main,
    resolve_model_name,
    resolve_provider,
    run_question,
)
from src.prompts import build_react_prompt
from src.tools.registry import ToolRegistry


def test_live_streaming_flushes_thought_and_action_before_tool_finishes() -> None:
    stream = io.StringIO()
    seen_during_tool_call: list[str] = []

    def slow_calc(expr: str) -> dict[str, object]:
        # Thought and Action must already be flushed before the tool returns.
        seen_during_tool_call.append(stream.getvalue())
        return {"success": True, "expression": expr, "result": 117, "error": None}

    registry = ToolRegistry()
    registry.register("calc", slow_calc, description="math", arg_name="expression")

    responses = iter(
        [
            "Thought: Calculate (25 * 4) + 17.\nAction: calc\nAction Input: (25 * 4) + 17",
            "Thought: I now know the answer.\nFinal Answer: 117",
        ]
    )

    exit_code = main(
        ["--no-trace", "--no-color", "What is (25 * 4) + 17?"],
        llm_fn=lambda _: next(responses),
        registry=registry,
        stdout=stream,
    )

    assert exit_code == 0
    assert len(seen_during_tool_call) == 1
    mid_run = seen_during_tool_call[0]
    assert "── Step 1/8 ──" in mid_run
    assert "Thought: Calculate (25 * 4) + 17." in mid_run
    assert "Action: calc" in mid_run
    assert "Action Input: (25 * 4) + 17" in mid_run
    assert "Observation:" not in mid_run

    full_output = stream.getvalue()
    assert "Observation:" in full_output
    assert '"result": 117' in full_output
    assert "── Step 2/8 ──" in full_output
    assert "Final Answer: 117" in full_output
    assert "[status=success | steps=2" in full_output


def test_main_truncates_long_observation_unless_full_obs() -> None:
    long_text = "x" * 1000
    registry = ToolRegistry()
    registry.register("read", lambda _: long_text, description="read", arg_name="url")

    def make_llm():
        responses = iter(
            [
                "Thought: Read page.\nAction: read\nAction Input: https://example.com",
                "Thought: Done.\nFinal Answer: ok",
            ]
        )
        return lambda _: next(responses)

    truncated_out = io.StringIO()
    assert (
        main(
            ["--no-trace", "--no-color", "-q", "Summarize"],
            llm_fn=make_llm(),
            registry=registry,
            stdout=truncated_out,
        )
        == 0
    )
    assert "... [truncated, 1000 chars total]" in truncated_out.getvalue()

    full_out = io.StringIO()
    assert (
        main(
            ["--no-trace", "--no-color", "--full-obs", "-q", "Summarize"],
            llm_fn=make_llm(),
            registry=registry,
            stdout=full_out,
        )
        == 0
    )
    assert "[truncated" not in full_out.getvalue()
    assert long_text in full_out.getvalue()


def test_main_streams_parse_and_tool_errors_and_max_steps(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register("search", lambda q: f"found {q}", description="search", arg_name="query")

    responses = iter(
        [
            "Malformed output",
            "Thought: Try missing tool.\nAction: missing\nAction Input: x",
        ]
    )
    out = io.StringIO()
    code = main(
        ["--max-steps", "2", "--trace-dir", str(tmp_path), "--no-color", "Question?"],
        llm_fn=lambda _: next(responses),
        registry=registry,
        stdout=out,
    )

    text = out.getvalue()
    assert code == 1
    assert "Parse Error:" in text
    assert "Observation: Error: Unknown tool 'missing'" in text
    assert "Stopped: reached maximum step limit (2)." in text
    assert "[status=max_steps_reached | steps=2" in text
    assert list(tmp_path.glob("trace_*.json"))


def test_main_interactive_repl_runs_question_and_exits() -> None:
    registry = ToolRegistry()
    responses = iter(["Thought: Easy.\nFinal Answer: Algiers"])
    out = io.StringIO()
    stdin = io.StringIO("\nWhat is the capital of Algeria?\nquit\n")

    code = main(
        ["--no-trace", "--no-color"],
        llm_fn=lambda _: next(responses),
        registry=registry,
        stdin=stdin,
        stdout=out,
    )

    text = out.getvalue()
    assert code == 0
    assert "ReAct-Agent-TWR interactive mode" in text
    assert "Question> " in text
    assert "Final Answer: Algiers" in text


def test_resolve_model_name_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    from src import main as main_module

    monkeypatch.delenv("REACT_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    monkeypatch.setattr(main_module, "detect_ollama_model", lambda preferred="llama3": "llama3:8b-instruct-q3_K_S")

    assert resolve_model_name("ollama", None) == "llama3:8b-instruct-q3_K_S"
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b")
    assert resolve_model_name("ollama", None) == "qwen2.5:7b"

    assert resolve_model_name("openrouter", None) == "nvidia/nemotron-3.5-super-vl:free"
    monkeypatch.setenv("REACT_MODEL", "llama3:8b-instruct-q3_K_S")
    monkeypatch.setenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct")
    assert resolve_model_name("openrouter", None) == "meta-llama/llama-3.3-70b-instruct"
    assert resolve_model_name("openrouter", "custom-model") == "custom-model"


def test_build_llm_fn_rejects_openai_and_unknown_providers() -> None:
    assert build_llm_fn("ollama", "llama3", 0.0) is None
    with pytest.raises(ValueError, match="Choose 'ollama' or 'openrouter'"):
        build_llm_fn("openai", "gpt-4o-mini", 0.0)


def test_build_openrouter_llm_uses_openrouter_defaults_and_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured["request"] = kwargs
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="Thought: Done.\nFinal Answer: ok")
                    )
                ]
            )

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            captured["client"] = kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("OPENROUTER_SITE_URL", "https://github.com/Saakhr/ReAct-Agent-TWR")
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_APP_NAME", raising=False)

    llm = build_openrouter_llm(model="nvidia/nemotron-3.5-super-vl:free", temperature=0.0)
    assert llm("Hi") == "Thought: Done.\nFinal Answer: ok"
    assert captured["client"] == {
        "api_key": "sk-or-test",
        "base_url": "https://openrouter.ai/api/v1",
        "timeout": 120.0,
        "default_headers": {
            "HTTP-Referer": "https://github.com/Saakhr/ReAct-Agent-TWR",
            "X-Title": "ReAct-Agent-TWR",
        },
    }
    assert captured["request"]["stop"] == ["Observation:"]


def test_build_openrouter_llm_requires_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        build_openrouter_llm(model="nvidia/nemotron-3.5-super-vl:free", temperature=0.0)


def test_main_cli_provider_openrouter_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured["model"] = kwargs["model"]
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="Thought: Ready.\nFinal Answer: 42")
                    )
                ]
            )

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            captured["base_url"] = kwargs.get("base_url")
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-cli")

    out = io.StringIO()
    code = main(
        ["--provider", "openrouter", "--no-trace", "--no-color", "Meaning of life?"],
        registry=ToolRegistry(),
        stdout=out,
    )

    assert code == 0
    assert captured["base_url"] == "https://openrouter.ai/api/v1"
    assert captured["model"] == "nvidia/nemotron-3.5-super-vl:free"
    assert "Final Answer: 42" in out.getvalue()


def test_printer_handles_non_json_and_json_observations() -> None:
    out = io.StringIO()
    printer = TerminalStreamPrinter(stream=out, no_color=True)
    printer.handle_event(
        {
            "event": "observation",
            "step": 1,
            "action": "search",
            "observation": json.dumps([{"title": "Test"}]),
            "error": None,
        }
    )
    assert '"title": "Test"' in out.getvalue()


def test_cli_help_invocations_succeed() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    for cmd in ([sys.executable, "-m", "src.main", "--help"], [sys.executable, "src/main.py", "--help"]):
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert "live step-by-step terminal streaming" in proc.stdout


def test_printer_renders_failed_tool_observation_in_red() -> None:
    from src.tools.calc import calc
    from src.tools.read import read

    class TtyStringIO(io.StringIO):
        def isatty(self) -> bool:
            return True

    registry = ToolRegistry()
    registry.register("calc", calc, description="calc", arg_name="expression")
    registry.register("read", read, description="read", arg_name="url")

    responses = iter(
        [
            "Thought: Try dividing by zero.\nAction: calc\nAction Input: 1/0",
            "Thought: Try loopback URL.\nAction: read\nAction Input: http://127.0.0.1/",
            "Thought: Done.\nFinal Answer: Handled failures",
        ]
    )

    out = TtyStringIO()
    printer = TerminalStreamPrinter(stream=out, no_color=False)
    result = run_question(
        "Test failed tools in color",
        printer=printer,
        save_trace=False,
        llm_fn=lambda _: next(responses),
        registry=registry,
    )

    rendered = out.getvalue()
    assert result.status == "success"
    assert result.trace["steps"][0]["error"] == "Division by zero."
    assert "private, loopback" in result.trace["steps"][1]["error"]
    assert rendered.count("\033[1m\033[31mObservation:\033[0m") == 2


def test_build_openrouter_llm_reuses_client_passes_timeout_and_rejects_empty_choices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client_inits: list[dict[str, object]] = []
    call_count = 0

    class FakeCompletions:
        def create(self, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="Thought: Compute.\nAction: calc\nAction Input: 2+2"
                            )
                        )
                    ]
                )
            if call_count == 2:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content="Thought: Done.\nFinal Answer: 4")
                        )
                    ]
                )
            if call_count == 3:
                return SimpleNamespace(choices=[])
            return SimpleNamespace(choices=[SimpleNamespace(message=None)])

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            client_inits.append(kwargs)
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-reuse")

    registry = ToolRegistry()
    registry.register("calc", lambda _: "4", description="calc", arg_name="expression")
    out = io.StringIO()
    result = run_question(
        "What is 2+2?",
        printer=TerminalStreamPrinter(stream=out, no_color=True),
        provider="openrouter",
        model="nvidia/nemotron-3.5-super-vl:free",
        save_trace=False,
        registry=registry,
    )
    assert result.status == "success"
    assert result.answer == "4"
    assert len(client_inits) == 1
    assert client_inits[0]["timeout"] == 120.0

    llm = build_openrouter_llm(
        model="nvidia/nemotron-3.5-super-vl:free",
        temperature=0.0,
        api_key="sk-or-reuse",
        timeout=45.0,
    )
    assert client_inits[1]["timeout"] == 45.0

    with pytest.raises(RuntimeError, match="empty response"):
        llm("empty-choices")
    with pytest.raises(RuntimeError, match="empty response"):
        llm("empty-message")


def test_run_question_forwards_stop_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src import main as main_module

    seen_build_stops: list[object] = []
    seen_controller_stops: list[object] = []

    def fake_build_llm_fn(*, provider, model, temperature, stop):
        seen_build_stops.append(stop)
        return lambda _: "Final Answer: ok"

    class FakeController:
        def __init__(self, **kwargs) -> None:
            seen_controller_stops.append(kwargs["stop"])

        def run(self, question: str):
            return SimpleNamespace(
                question=question,
                answer="ok",
                status="success",
                steps_taken=1,
                trace={},
                trace_path=None,
            )

    monkeypatch.setattr(main_module, "build_llm_fn", fake_build_llm_fn)
    monkeypatch.setattr(main_module, "ReActController", FakeController)

    printer = TerminalStreamPrinter(stream=io.StringIO(), no_color=True)
    run_question("Default stop?", printer=printer, save_trace=False)
    run_question("Custom stop?", printer=printer, save_trace=False, stop=["STOP:"])
    run_question("No stop?", printer=printer, save_trace=False, stop=None)

    assert seen_build_stops == [("Observation:",), ["STOP:"], None]
    assert seen_controller_stops == [("Observation:",), ["STOP:"], None]


def test_mixed_case_and_invalid_react_provider_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REACT_PROVIDER", "OpenRouter")
    monkeypatch.delenv("REACT_MODEL", raising=False)
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)

    args = build_arg_parser().parse_args(["--no-trace", "hi"])
    assert args.provider is None
    provider = resolve_provider(args.provider)
    assert provider == "openrouter"
    assert resolve_model_name(provider, None) == "nvidia/nemotron-3.5-super-vl:free"
    assert resolve_model_name(" OpenRouter ", None) == "nvidia/nemotron-3.5-super-vl:free"

    monkeypatch.setenv("REACT_PROVIDER", "")
    assert resolve_provider(build_arg_parser().parse_args([]).provider) == "ollama"
    monkeypatch.setenv("REACT_PROVIDER", "   ")
    assert resolve_provider(None) == "ollama"

    monkeypatch.setenv("REACT_PROVIDER", "invalid")
    # build_arg_parser() must not fail before --provider is parsed.
    parsed_default = build_arg_parser().parse_args(["--no-trace", "hi"])
    assert parsed_default.provider is None
    with pytest.raises(ValueError, match="Unsupported REACT_PROVIDER"):
        resolve_provider(parsed_default.provider)

    out_err = io.StringIO()
    code_err = main(["--no-trace", "hi"], stdout=out_err)
    assert code_err == 1
    assert "Unsupported REACT_PROVIDER" in out_err.getvalue()

    out_override = io.StringIO()
    code_override = main(
        ["--provider", "ollama", "--no-trace", "--no-color", "hi"],
        llm_fn=lambda _: "Final Answer: ok",
        registry=ToolRegistry(),
        stdout=out_override,
    )
    assert code_override == 0
    assert "Final Answer: ok" in out_override.getvalue()


def test_build_openrouter_llm_splits_system_and_user_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src import main as main_module
    from src.prompts import split_react_messages

    sent_messages: list[list[dict[str, str]]] = []
    split_calls: list[str] = []

    def tracked_split(prompt: str) -> list[dict[str, str]]:
        split_calls.append(prompt)
        return split_react_messages(prompt)

    class FakeCompletions:
        def create(self, **kwargs):
            sent_messages.append(kwargs["messages"])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Final Answer: ok"))]
            )

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(main_module, "split_react_messages", tracked_split)
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    llm = build_openrouter_llm(
        model="nvidia/nemotron-3.5-super-vl:free",
        temperature=0.0,
        api_key="sk-or-split",
    )

    task_prompt = build_react_prompt("Who built Python?")
    assert llm(task_prompt) == "Final Answer: ok"
    assert [msg["role"] for msg in sent_messages[0]] == ["system", "user"]
    assert "=== TASK ===" not in sent_messages[0][0]["content"]
    assert sent_messages[0][1]["content"].startswith("Question: Who built Python?")

    assert llm("Plain prompt without marker") == "Final Answer: ok"
    assert sent_messages[1] == [{"role": "user", "content": "Plain prompt without marker"}]
    assert len(split_calls) == 2


def test_repl_recovers_from_keyboard_interrupt_and_continues() -> None:
    calls = 0

    def interrupting_then_ok_llm(_: str) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise KeyboardInterrupt
        return "Thought: Answered.\nFinal Answer: Paris"

    out = io.StringIO()
    stdin = io.StringIO("Slow question\nCapital of France?\nexit\n")

    code = main(
        ["--no-trace", "--no-color"],
        llm_fn=interrupting_then_ok_llm,
        registry=ToolRegistry(),
        stdin=stdin,
        stdout=out,
    )

    text = out.getvalue()
    assert code == 0
    assert "Interrupted." in text
    assert "Final Answer: Paris" in text
