"""Unit tests for the action parser, tool registry, trace logger, and ReAct controller."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from src import config
from src.action_parser import (
    ActionParsingError,
    parse_action,
    parse_step,
    parse_thought,
    truncate_at_stop,
)
from src.agent import ReActController, _default_ollama_llm, detect_ollama_model, react
from src.prompts import REACT_SYSTEM_PROMPT, build_react_prompt, split_react_messages
from src.tools.registry import (
    ToolExecutionError,
    ToolNotFoundError,
    ToolRegistry,
    create_default_registry,
)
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
        "num_ctx": 8192,
    }


def test_default_ollama_llm_forwards_and_validates_num_ctx(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="num_ctx"):
        ReActController(llm_fn=lambda _: "Final Answer: ok", num_ctx=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_ctx"):
        ReActController(llm_fn=lambda _: "Final Answer: ok", num_ctx=0)

    captured: dict[str, object] = {}

    def fake_chat(*, model: str, messages: list[dict[str, str]], options: dict[str, object]):
        captured["options"] = options
        return {"message": {"content": "Final Answer: ok"}}

    monkeypatch.setitem(sys.modules, "ollama", SimpleNamespace(chat=fake_chat))

    result = react(
        question="Custom ctx?",
        trace_dir=tmp_path,
        save_trace=False,
        num_ctx=8192,
    )

    assert result.status == "success"
    assert captured["options"]["num_ctx"] == 8192


def test_default_ollama_llm_splits_system_and_user_task_messages(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from src import agent as agent_module

    captured_messages: list[list[dict[str, str]]] = []
    split_calls: list[str] = []
    real_split = split_react_messages

    def tracked_split(prompt: str) -> list[dict[str, str]]:
        split_calls.append(prompt)
        return real_split(prompt)

    def fake_chat(*, model: str, messages: list[dict[str, str]], options: dict[str, object]):
        captured_messages.append(messages)
        return {"message": {"content": "Final Answer: ok"}}

    monkeypatch.setattr(agent_module, "split_react_messages", tracked_split)
    monkeypatch.setitem(sys.modules, "ollama", SimpleNamespace(chat=fake_chat))

    result = react(question="Hello?", trace_dir=tmp_path, save_trace=False)
    assert result.status == "success"
    assert len(captured_messages) == 1
    assert [msg["role"] for msg in captured_messages[0]] == ["system", "user"]
    assert "=== TASK ===" not in captured_messages[0][0]["content"]
    assert captured_messages[0][1]["content"].startswith("Question: Hello?")

    ollama_llm = _default_ollama_llm(model="llama3:8b", temperature=0.0)
    assert ollama_llm("Plain prompt") == "Final Answer: ok"
    assert captured_messages[1] == [{"role": "user", "content": "Plain prompt"}]
    assert len(split_calls) == 2


def test_parse_action_multi_step_function_call_and_intervening_headers() -> None:
    multi_fn = (
        'Thought: Step 1.\nAction: search("a")\n'
        "Thought: Step 2.\nAction: calc\nAction Input: 1+1"
    )
    assert parse_action(multi_fn) == {"action": "search", "action_input": "a"}
    assert parse_action(
        'Action: search("a")\nThought: Step 2.\nAction: calc\nAction Input: 1+1'
    ) == {"action": "search", "action_input": "a"}

    missing_input_with_thought = (
        "Action: search\nThought: wait\nAction: calc\nAction Input: 1+1"
    )
    with pytest.raises(ActionParsingError):
        parse_action(missing_input_with_thought)

    missing_input_with_action = "Action: search\nAction: calc\nAction Input: 1+1"
    with pytest.raises(ActionParsingError):
        parse_action(missing_input_with_action)


def test_parse_thought_empty_before_action_and_multiline_thought() -> None:
    assert parse_thought('Thought:\nAction: search("Python")') == ""
    empty_thought = parse_step('Thought:\nAction: search("Python")')
    assert empty_thought.thought == ""
    assert empty_thought.action == "search"
    assert empty_thought.action_input == "Python"

    multiline_thought = parse_step('Thought:\nFirst reason.\nAction: search("Python")')
    assert multiline_thought.thought == "First reason."


def test_parse_action_common_shapes_finish_markdown_and_call_spacing() -> None:
    assert parse_action("Action: Finish\nFinal Answer: 42") == {
        "action": "Finish",
        "action_input": "42",
    }
    assert parse_action('Action: **search("foo")**') == {
        "action": "search",
        "action_input": "foo",
    }
    assert parse_action('Action: search ("foo")') == {
        "action": "search",
        "action_input": "foo",
    }


def test_controller_truncates_history_at_stop_while_keeping_raw_response(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry()
    registry.register("search", lambda q: f"REAL:{q}", description="search", arg_name="query")

    hallucinated_tool_resp = (
        "Thought: Look up.\nAction: search\nAction Input: Python\n"
        "Observation: FAKE TOOL RESULT\nFinal Answer: FAKE TOOL ANSWER"
    )
    hallucinated_bad_resp = (
        "Not valid ReAct format\n"
        "Observation: FAKE PARSE OBS\nFinal Answer: FAKE PARSE ANSWER"
    )
    seen_prompts: list[str] = []
    responses = iter([hallucinated_bad_resp, hallucinated_tool_resp, "Final Answer: Done"])

    def fake_llm(prompt: str) -> str:
        seen_prompts.append(prompt)
        return next(responses)

    result = react(
        question="Test history?",
        llm_fn=fake_llm,
        registry=registry,
        trace_dir=tmp_path,
        save_trace=False,
    )

    assert result.status == "success"
    assert "FAKE PARSE OBS" not in seen_prompts[1]
    assert "FAKE PARSE ANSWER" not in seen_prompts[1]
    assert "FAKE TOOL RESULT" not in seen_prompts[2]
    assert "FAKE TOOL ANSWER" not in seen_prompts[2]
    assert "Observation: REAL:Python" in seen_prompts[2]
    assert result.trace["steps"][0]["raw_response"] == hallucinated_bad_resp
    assert result.trace["steps"][1]["raw_response"] == hallucinated_tool_resp


def test_controller_surfaces_structured_tool_failure_in_trace_and_event(
    tmp_path: Path,
) -> None:
    from src.tools.calc import calc
    from src.tools.read import read

    registry = ToolRegistry()
    registry.register("calc", calc, description="calc", arg_name="expression")
    registry.register("read", read, description="read", arg_name="url")

    events: list[dict[str, object]] = []
    responses = iter(
        [
            "Thought: Divide.\nAction: calc\nAction Input: 1/0",
            "Thought: Read.\nAction: read\nAction Input: http://127.0.0.1/",
            "Thought: Done.\nFinal Answer: Handled",
        ]
    )

    result = react(
        question="Test tool failures",
        llm_fn=lambda _: next(responses),
        registry=registry,
        trace_dir=tmp_path,
        save_trace=False,
        on_event=events.append,
    )

    assert result.status == "success"
    assert result.trace["steps"][0]["error"] == "Division by zero."
    assert "private, loopback" in result.trace["steps"][1]["error"]
    obs_events = [ev for ev in events if ev.get("event") == "observation"]
    assert obs_events[0]["error"] == "Division by zero."
    assert obs_events[1]["error"] == result.trace["steps"][1]["error"]


def test_create_default_registry_logs_missing_dep_and_reraises_internal_import_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import importlib
    import logging

    real_import = importlib.import_module

    def fake_missing_third_party(name: str):
        if name == "src.tools.search":
            raise ModuleNotFoundError("No module named 'ddgs'", name="ddgs")
        return real_import(name)

    monkeypatch.setattr(importlib, "import_module", fake_missing_third_party)
    with caplog.at_level(logging.WARNING, logger="src.tools.registry"):
        registry = create_default_registry()
    assert not registry.has("search")
    assert registry.has("calc")
    assert any("missing third-party dependency 'ddgs'" in r.getMessage() for r in caplog.records)

    def fake_broken_internal(name: str):
        if name == "src.tools.calc":
            raise ModuleNotFoundError("No module named 'src.broken'", name="src.broken")
        return real_import(name)

    monkeypatch.setattr(importlib, "import_module", fake_broken_internal)
    with pytest.raises(ModuleNotFoundError, match="src.broken"):
        create_default_registry()

    def fake_broken_internal_symbol(name: str):
        if name == "src.tools.calc":
            raise ImportError("cannot import name 'missing' from 'src.config'", name="src.config")
        return real_import(name)

    monkeypatch.setattr(importlib, "import_module", fake_broken_internal_symbol)
    with pytest.raises(ImportError, match="src.config"):
        create_default_registry()


def test_trace_logger_freezes_duration_on_finish(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import src.trace_logger as tl_module

    times = iter([100.0, 101.25, 999.0])
    monkeypatch.setattr(tl_module.time, "monotonic", lambda: next(times))

    logger = TraceLogger(question="Freeze?", trace_dir=tmp_path)
    finished = logger.finish(status="success", final_answer="yes")
    saved_path = logger.save()
    saved_payload = json.loads(saved_path.read_text(encoding="utf-8"))

    assert finished["duration_seconds"] == 1.25
    assert saved_payload["duration_seconds"] == 1.25


def test_controller_rejects_bool_max_steps_and_react_forwards_temperature(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ReActController(llm_fn=lambda _: "Final Answer: x", max_steps=True)  # type: ignore[arg-type]

    captured: dict[str, object] = {}

    def fake_chat(*, model: str, messages: list[dict[str, str]], options: dict[str, object]):
        captured["options"] = options
        return {"message": {"content": "Final Answer: ok"}}

    monkeypatch.setitem(sys.modules, "ollama", SimpleNamespace(chat=fake_chat))
    result = react(
        question="Temp?",
        trace_dir=tmp_path,
        save_trace=False,
        temperature=0.2,
    )

    assert result.status == "success"
    assert captured["options"]["temperature"] == 0.2


def test_detect_ollama_model_matches_tagged_and_fallback_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys
    from types import SimpleNamespace

    seen_models: list[str] = []

    def fake_list_tagged():
        return SimpleNamespace(models=[SimpleNamespace(model="llama3:8b-instruct-q3_K_S", name=None)])

    def fake_chat(*, model: str, messages: list[dict[str, str]], options: dict[str, object]):
        seen_models.append(model)
        return {"message": {"content": "Final Answer: ok"}}

    monkeypatch.setitem(
        sys.modules,
        "ollama",
        SimpleNamespace(list=fake_list_tagged, chat=fake_chat),
    )

    assert detect_ollama_model("llama3") == "llama3:8b-instruct-q3_K_S"
    result = react(question="Hi?", trace_dir=tmp_path, save_trace=False)
    assert result.status == "success"
    assert seen_models == ["llama3:8b-instruct-q3_K_S"]

    monkeypatch.setitem(
        sys.modules,
        "ollama",
        SimpleNamespace(
            list=lambda: {
                "models": [
                    {"model": "nomic-embed-text:latest"},
                    {"model": "mistral:latest"},
                ]
            }
        ),
    )
    assert detect_ollama_model("llama3") == "llama3"
    assert detect_ollama_model("llama3:8b") == "llama3:8b"

    monkeypatch.setitem(
        sys.modules,
        "ollama",
        SimpleNamespace(
            list=lambda: {
                "models": [
                    {"model": "mistral:latest"},
                    {"model": "llama3:latest"},
                ]
            }
        ),
    )
    assert detect_ollama_model("llama3:8b") == "llama3:latest"

    monkeypatch.setitem(
        sys.modules,
        "ollama",
        SimpleNamespace(list=lambda: (_ for _ in ()).throw(ConnectionError("down"))),
    )
    assert detect_ollama_model("llama3") == "llama3"


def test_controller_blocks_placeholder_inputs_and_recovers(
    tmp_path: Path,
) -> None:
    seen_calls: list[tuple[str, str]] = []
    registry = ToolRegistry()
    registry.register("search", lambda q: seen_calls.append(("search", q)) or f"res:{q}")
    registry.register("read", lambda u: seen_calls.append(("read", u)) or f"page:{u}")
    registry.register("calc", lambda e: seen_calls.append(("calc", e)) or "4")

    responses = iter(
        [
            "Thought: Try search.\nAction: search\nAction Input: query",
            "Thought: Try read.\nAction: read\nAction Input: url",
            "Thought: Try calc.\nAction: calc\nAction Input: expression",
            "Thought: Use real input.\nAction: calc\nAction Input: 2 + 2",
            "Thought: Done.\nFinal Answer: 4",
        ]
    )
    events: list[dict[str, object]] = []

    result = react(
        question="What is 2+2?",
        llm_fn=lambda _: next(responses),
        registry=registry,
        trace_dir=tmp_path,
        save_trace=False,
        on_event=events.append,
    )

    assert result.status == "success"
    assert result.answer == "4"
    assert seen_calls == [("calc", "2 + 2")]
    for idx in range(3):
        assert result.trace["steps"][idx]["error"] is not None
        assert "Placeholder input" in result.trace["steps"][idx]["error"]
    obs_events = [ev for ev in events if ev.get("event") == "observation"]
    assert all(obs_events[idx]["error"] is not None for idx in range(3))


def test_controller_blocks_duplicate_tool_calls_and_recovers(
    tmp_path: Path,
) -> None:
    read_calls: list[str] = []
    registry = ToolRegistry()
    registry.register("read", lambda u: read_calls.append(u) or "Page text")

    responses = iter(
        [
            "Thought: Read page.\nAction: read\nAction Input: https://example.com",
            "Thought: Read again.\nAction: read\nAction Input:  https://example.com ",
            "Thought: Answer now.\nFinal Answer: Page text",
        ]
    )
    events: list[dict[str, object]] = []

    result = react(
        question="Read once?",
        llm_fn=lambda _: next(responses),
        registry=registry,
        trace_dir=tmp_path,
        save_trace=False,
        on_event=events.append,
    )

    assert result.status == "success"
    assert result.answer == "Page text"
    assert read_calls == ["https://example.com"]
    assert "Duplicate tool call" in result.trace["steps"][1]["error"]
    obs_events = [ev for ev in events if ev.get("event") == "observation"]
    assert obs_events[0]["error"] is None
    assert "Duplicate tool call" in str(obs_events[1]["error"])


def test_prompt_builder_includes_example_anti_placeholder_and_preserves_custom_args() -> None:
    prompt = build_react_prompt(
        question="Sample question?",
        history="Thought: step 1\nObservation: obs 1\n",
        tool_descriptions="- custom(arg): does something",
    )
    assert "- custom(arg): does something" in prompt
    assert "Thought: step 1\nObservation: obs 1\n" in prompt
    assert "Question: Sample question?" in prompt
    assert "Example 1" in prompt
    assert "Option B — Finish (no Action line):" in prompt
    assert "Lyon population Wikipedia" in prompt
    assert 'NEVER pass the literal words "query", "url", or "expression"' in prompt
    assert "NEVER repeat the exact same Action and Action Input twice" in prompt


def test_parse_action_strips_trailing_blank_line_commentary_from_action_input() -> None:
    response = (
        "Thought: Read page.\n"
        "Action: read\n"
        "Action Input: https://en.wikipedia.org/wiki/History_of_Python\n\n"
        "Please wait for the results..."
    )
    assert parse_action(response) == {
        "action": "read",
        "action_input": "https://en.wikipedia.org/wiki/History_of_Python",
    }
    assert parse_action("Action: search\nAction Input:\nPython\n\nTrailing commentary") == {
        "action": "search",
        "action_input": "Python",
    }
    assert parse_action("Action: search\nAction Input:   \nPython\n\nTrailing commentary") == {
        "action": "search",
        "action_input": "Python",
    }


def test_config_ollama_ctx_and_openrouter_timeout_defaults() -> None:
    assert config.AGENT_OLLAMA_NUM_CTX == 8192
    assert config.OPENROUTER_TIMEOUT == 120.0


def test_controller_preserves_explicit_model_and_autodetects_only_when_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from src import agent as agent_module

    detect_calls: list[str] = []

    def fake_detect(preferred: str = config.AGENT_DEFAULT_MODEL) -> str:
        detect_calls.append(preferred)
        return "llama3:latest"

    seen_chat_models: list[str] = []

    def fake_chat(*, model: str, messages: list[dict[str, str]], options: dict[str, object]):
        seen_chat_models.append(model)
        return {"message": {"content": "Final Answer: ok"}}

    monkeypatch.setattr(agent_module, "detect_ollama_model", fake_detect)
    monkeypatch.setitem(sys.modules, "ollama", SimpleNamespace(chat=fake_chat))

    explicit_ctrl = ReActController(
        model="llama3:8b",
        registry=ToolRegistry(),
        trace_dir=tmp_path,
        save_trace=False,
    )
    assert explicit_ctrl.model == "llama3:8b"
    assert detect_calls == []
    assert explicit_ctrl.run("Hi?").status == "success"
    assert seen_chat_models == ["llama3:8b"]

    auto_ctrl = ReActController(
        registry=ToolRegistry(),
        trace_dir=tmp_path,
        save_trace=False,
    )
    assert auto_ctrl.model == "llama3:latest"
    assert detect_calls == [config.AGENT_DEFAULT_MODEL]


def test_controller_recovers_from_non_string_llm_response(tmp_path: Path) -> None:
    assert truncate_at_stop(None) == ""  # type: ignore[arg-type]

    responses = iter([None, "Thought: Recovered.\nFinal Answer: ok"])
    result = react(
        question="Recover from None?",
        llm_fn=lambda _: next(responses),  # type: ignore[arg-type, return-value]
        registry=ToolRegistry(),
        trace_dir=tmp_path,
        save_trace=True,
    )

    assert result.status == "success"
    assert result.answer == "ok"
    assert result.steps_taken == 2
    assert result.trace["steps"][0]["raw_response"] == "None"
    assert result.trace["steps"][0]["error"] is not None
    assert result.trace_path is not None and result.trace_path.exists()


def test_controller_allows_one_transient_retry_and_blocks_deterministic_repeats(
    tmp_path: Path,
) -> None:
    from src.tools.calc import calc

    # 1. Transient failure succeeds on retry (step 2).
    search_calls = 0

    def flaky_search(query: str) -> str:
        nonlocal search_calls
        search_calls += 1
        if search_calls == 1:
            raise TimeoutError("Search request timed out.")
        return f"Result for {query}"

    registry1 = ToolRegistry()
    registry1.register("search", flaky_search, description="search", arg_name="query")
    responses1 = iter(
        [
            "Thought: Try search.\nAction: search\nAction Input: python",
            "Thought: Retry search.\nAction: search\nAction Input: python",
            "Thought: Done.\nFinal Answer: ok",
        ]
    )
    res1 = react(
        question="Retry transient?",
        llm_fn=lambda _: next(responses1),
        registry=registry1,
        trace_dir=tmp_path,
        save_trace=False,
    )
    assert res1.status == "success"
    assert search_calls == 2
    assert "timed out" in str(res1.trace["steps"][0]["error"]).lower()
    assert res1.trace["steps"][1]["observation"] == "Result for python"
    assert res1.trace["steps"][1]["error"] is None

    # 2. Persistent transient failure blocks on 3rd identical attempt.
    always_timeout_calls = 0

    def always_timeout(_: str) -> str:
        nonlocal always_timeout_calls
        always_timeout_calls += 1
        raise TimeoutError("Search request timed out.")

    registry2 = ToolRegistry()
    registry2.register("search", always_timeout, description="search", arg_name="query")
    responses2 = iter(
        [
            "Action: search\nAction Input: python",
            "Action: search\nAction Input: python",
            "Action: search\nAction Input: python",
            "Final Answer: stopped",
        ]
    )
    res2 = react(
        question="Block 3rd transient?",
        llm_fn=lambda _: next(responses2),
        registry=registry2,
        trace_dir=tmp_path,
        save_trace=False,
    )
    assert res2.status == "success"
    assert always_timeout_calls == 2
    assert "Duplicate tool call" in str(res2.trace["steps"][2]["error"])

    # 3. Deterministic failure (calc("1/0")) blocks immediately on 2nd attempt.
    calc_calls = 0

    def tracked_calc(expr: str) -> dict[str, object]:
        nonlocal calc_calls
        calc_calls += 1
        return calc(expr)

    registry3 = ToolRegistry()
    registry3.register("calc", tracked_calc, description="calc", arg_name="expression")
    responses3 = iter(
        [
            "Action: calc\nAction Input: 1/0",
            "Action: calc\nAction Input: 1/0",
            "Final Answer: handled",
        ]
    )
    res3 = react(
        question="Block deterministic repeat?",
        llm_fn=lambda _: next(responses3),
        registry=registry3,
        trace_dir=tmp_path,
        save_trace=False,
    )
    assert res3.status == "success"
    assert calc_calls == 1
    assert res3.trace["steps"][0]["error"] == "Division by zero."
    assert "Duplicate tool call" in str(res3.trace["steps"][1]["error"])
