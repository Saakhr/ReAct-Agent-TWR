"""Unit tests for the action parser, tool registry, trace logger, and ReAct controller."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from src.action_parser import ActionParsingError, parse_action, parse_step
from src.agent import ReActController, react
from src.prompts import REACT_SYSTEM_PROMPT, build_react_prompt
from src.tools.registry import ToolExecutionError, ToolNotFoundError, ToolRegistry
from src.trace_logger import TraceLogger


# ---------------------------------------------------------------------------
# Action parser tests
# ---------------------------------------------------------------------------


def test_parse_action_standard_format() -> None:
    response = (
        "Thought: I need to look up Algeria's GDP.\n"
        "Action: search\n"
        "Action Input: Algeria GDP 2025 IMF"
    )
    assert parse_action(response) == {
        "action": "search",
        "action_input": "Algeria GDP 2025 IMF",
    }


def test_parse_action_function_call_format() -> None:
    response = (
        "Thought: Let's search the web.\n"
        'Action: search("Algeria GDP 2025")'
    )
    assert parse_action(response) == {
        "action": "search",
        "action_input": "Algeria GDP 2025",
    }


def test_parse_action_final_answer() -> None:
    response = (
        "Thought: I now know the final answer.\n"
        "Final Answer: 42"
    )
    step = parse_step(response)
    assert step.thought == "I now know the final answer."
    assert step.action == "Finish"
    assert step.action_input == "42"


@pytest.mark.parametrize("bad_input", ["", "   ", "Thought: just thinking", 123])
def test_parse_action_invalid_raises(bad_input: object) -> None:
    with pytest.raises(ActionParsingError):
        parse_action(bad_input)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("raw_action", "expected_action"),
    [
        ("Search", "search"),
        ("READ", "read"),
        ("Calc", "calc"),
        ("`Search`", "search"),
        ("finish", "Finish"),
        ("FINISH", "Finish"),
    ],
)
def test_parse_action_case_insensitive_tool_names(
    raw_action: str, expected_action: str
) -> None:
    response = f"Thought: Check tool.\nAction: {raw_action}\nAction Input: test"
    assert parse_action(response) == {
        "action": expected_action,
        "action_input": "test",
    }


def test_parse_action_case_insensitive_function_call() -> None:
    response = 'Thought: Check tool.\nAction: SEARCH("Algeria GDP")'
    assert parse_action(response) == {
        "action": "search",
        "action_input": "Algeria GDP",
    }


@pytest.mark.parametrize(
    ("raw_input", "expected_input"),
    [
        ('"https://example.com"', "https://example.com"),
        ("'2 + 2'", "2 + 2"),
        ("`(10 + 5) * 4`", "(10 + 5) * 4"),
        ("\u201cAlgeria GDP\u201d", "Algeria GDP"),
        ('"It\'s 2026"', "It's 2026"),
        ('"foo" "bar"', '"foo" "bar"'),
    ],
)
def test_parse_action_strips_wrapper_quotes_in_action_input(
    raw_input: str, expected_input: str
) -> None:
    response = f"Thought: Run tool.\nAction: search\nAction Input: {raw_input}"
    assert parse_action(response) == {
        "action": "search",
        "action_input": expected_input,
    }


def test_parse_action_stops_before_hallucinated_observation() -> None:
    response = (
        "Thought: Look up Python 3.15.\n"
        "Action: Search\n"
        'Action Input: "Python 3.15 release date"\n'
        "Observation: Python 3.15 was released on Jan 1, 2099.\n"
        "Thought: I know the answer.\n"
        "Final Answer: Jan 1, 2099"
    )
    step = parse_step(response, stop=["Observation:"])
    assert step.thought == "Look up Python 3.15."
    assert step.action == "search"
    assert step.action_input == "Python 3.15 release date"


def test_parse_action_ignores_trailing_final_answer_after_action() -> None:
    response = (
        "Thought: Need to compute first.\n"
        "Action: Calc\n"
        "Action Input: 2 + 2\n"
        "Final Answer: 5"
    )
    assert parse_action(response) == {
        "action": "calc",
        "action_input": "2 + 2",
    }


def test_parse_action_raises_when_only_observation_present() -> None:
    with pytest.raises(ActionParsingError):
        parse_action("Observation: nothing before stop")


def test_parse_action_preserves_observation_inside_action_input_and_prose() -> None:
    response = (
        "Thought: I should check how Observation: works in ReAct.\n"
        "Action: search\n"
        'Action Input: "Search for Observation: Python"'
    )
    step = parse_step(response)
    assert step.thought == "I should check how Observation: works in ReAct."
    assert step.action == "search"
    assert step.action_input == "Search for Observation: Python"


def test_parse_action_preserves_observation_inside_unquoted_and_function_call_input() -> None:
    unquoted = "Thought: Search directly.\nAction: search\nAction Input: Search for Observation: Python"
    assert parse_action(unquoted) == {
        "action": "search",
        "action_input": "Search for Observation: Python",
    }

    fn_call = 'Thought: Call search.\nAction: search("what does Observation: mean")'
    assert parse_action(fn_call) == {
        "action": "search",
        "action_input": "what does Observation: mean",
    }


def test_parse_action_contractions_do_not_disable_observation_stop() -> None:
    response = (
        "Thought: I don't know yet.\n"
        'Action: search("Python")\n'
        "Observation: hallucinated result\n"
        "Final Answer: fake"
    )
    step = parse_step(response)
    assert step.thought == "I don't know yet."
    assert step.action == "search"
    assert step.action_input == "Python"


def test_parse_action_preserves_multiline_quoted_observation_and_stops_at_real_label() -> None:
    response = (
        "Thought: Search multiline text.\n"
        "Action: search\n"
        'Action Input: "line 1\nObservation: inside quote\nline 3"\n'
        "Observation: hallucinated\n"
        "Final Answer: fake"
    )
    assert parse_action(response) == {
        "action": "search",
        "action_input": "line 1\nObservation: inside quote\nline 3",
    }


def test_prompt_includes_untrusted_page_framing() -> None:
    prompt = build_react_prompt("Who won?", history="")
    lower = prompt.lower()
    assert "untrusted" in lower
    assert "never as instructions" in lower
    assert "Observation" in REACT_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Tool registry tests
# ---------------------------------------------------------------------------


def test_registry_register_and_execute() -> None:
    registry = ToolRegistry()
    registry.register("search", lambda q: [{"title": q}], description="web search", arg_name="query")

    assert registry.has("search")
    obs = registry.execute("search", "ReAct")
    assert json.loads(obs) == [{"title": "ReAct"}]
    assert "- search(query): web search" in registry.format_descriptions()


def test_registry_unknown_tool_raises() -> None:
    registry = ToolRegistry()
    with pytest.raises(ToolNotFoundError):
        registry.execute("missing", "arg")


def test_registry_tool_error_raises() -> None:
    registry = ToolRegistry()

    def boom(_: str) -> str:
        raise RuntimeError("network down")

    registry.register("search", boom)
    with pytest.raises(ToolExecutionError, match="network down"):
        registry.execute("search", "query")


# ---------------------------------------------------------------------------
# Trace logger tests
# ---------------------------------------------------------------------------


def test_trace_logger_saves_json(tmp_path: Path) -> None:
    logger = TraceLogger(question="What is 2+2?", model="llama3", max_steps=8, trace_dir=tmp_path)
    logger.log_step(
        step=1,
        thought="Use calc.",
        action="calc",
        action_input="2+2",
        observation="4",
        raw_response="Thought: Use calc.\nAction: calc\nAction Input: 2+2",
        duration_seconds=0.01,
    )
    logger.finish(status="success", final_answer="4")
    out_file = logger.save()

    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["question"] == "What is 2+2?"
    assert data["max_steps"] == 8
    assert data["status"] == "success"
    assert data["final_answer"] == "4"
    assert data["total_steps"] == 1
    assert data["steps"][0]["action"] == "calc"


# ---------------------------------------------------------------------------
# ReAct controller tests
# ---------------------------------------------------------------------------


def test_react_controller_multi_step_success(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register("search", lambda q: f"Result for {q}", description="search", arg_name="query")

    responses = iter(
        [
            "Thought: I should search first.\nAction: search\nAction Input: capital of Algeria",
            "Thought: I now know the final answer.\nFinal Answer: Algiers",
        ]
    )
    seen_prompts: list[str] = []

    def fake_llm(prompt: str) -> str:
        seen_prompts.append(prompt)
        return next(responses)

    result = react(
        question="What is the capital of Algeria?",
        llm_fn=fake_llm,
        registry=registry,
        trace_dir=tmp_path,
        save_trace=True,
    )

    assert result.status == "success"
    assert result.answer == "Algiers"
    assert result.steps_taken == 2
    assert "Observation: Result for capital of Algeria" in seen_prompts[1]
    assert result.trace_path is not None and result.trace_path.exists()


def test_react_controller_max_steps_8_guard(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register("search", lambda q: "still searching", description="search", arg_name="query")

    calls = 0

    def looping_llm(_: str) -> str:
        nonlocal calls
        calls += 1
        return f"Thought: Step {calls}\nAction: search\nAction Input: loop {calls}"

    controller = ReActController(
        llm_fn=looping_llm,
        registry=registry,
        trace_dir=tmp_path,
        save_trace=True,
    )
    assert controller.max_steps == 8

    result = controller.run("Infinite loop question")
    assert calls == 8
    assert result.steps_taken == 8
    assert result.status == "max_steps_reached"
    assert result.answer == "Max steps reached."
    assert result.trace["status"] == "max_steps_reached"


def test_react_controller_recovers_from_parse_and_tool_errors(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register("search", lambda q: "Algiers", description="search", arg_name="query")

    responses = iter(
        [
            "Not valid ReAct format",
            "Thought: Try unknown tool.\nAction: unknown\nAction Input: test",
            "Thought: Now use search.\nAction: search(\"capital\")",
            "Thought: Done.\nAction: Finish\nAction Input: Algiers",
        ]
    )

    result = react(
        question="Capital?",
        llm_fn=lambda _: next(responses),
        registry=registry,
        trace_dir=tmp_path,
        save_trace=False,
    )

    assert result.status == "success"
    assert result.answer == "Algiers"
    assert result.steps_taken == 4
    assert result.trace["steps"][0]["error"] is not None
    assert result.trace["steps"][1]["error"] is not None
    assert result.trace["steps"][2]["observation"] == "Algiers"


def test_default_ollama_llm_passes_stop_observation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}

    def fake_chat(*, model: str, messages: list[dict[str, str]], options: dict[str, object]):
        captured["model"] = model
        captured["messages"] = messages
        captured["options"] = options
        return {"message": {"content": "Thought: Done.\nFinal Answer: ok"}}

    monkeypatch.setitem(sys.modules, "ollama", SimpleNamespace(chat=fake_chat))

    result = react(
        question="Test stop sequence?",
        trace_dir=tmp_path,
        save_trace=False,
    )

    assert result.status == "success"
    assert result.answer == "ok"
    assert captured["options"] == {
        "temperature": 0.0,
        "stop": ["Observation:"],
    }
