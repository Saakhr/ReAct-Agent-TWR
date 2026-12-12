"""Unit tests for the Meridian/Gemini-style Gradio web UI in src/app.py."""

from __future__ import annotations

import importlib

from src.app import (
    build_demo,
    extract_sources_from_trace,
    format_conversation_html,
    format_trace_html,
    format_trace_markdown,
    get_model_choices,
    is_hf_space,
    resolve_server_name,
    resolve_ui_default_provider,
    run_agent_query,
)


def test_run_agent_query_empty_question() -> None:
    answer, status, trace_html, trace_json = run_agent_query("   ")
    assert "Please enter a question" in answer
    assert status == "status=idle"
    assert "No reasoning steps" in trace_html
    assert trace_json == {}


def test_run_agent_query_with_mock_llm() -> None:
    responses = iter(
        [
            "Thought: Calculate 25 * 4 + 17.\nAction: calc\nAction Input: 25 * 4 + 17",
            "Thought: I now know the final answer.\nFinal Answer: 117",
        ]
    )

    answer, status, trace_html, trace_json = run_agent_query(
        question="What is (25 * 4) + 17?",
        provider="ollama",
        model="llama3.2:3b",
        max_steps=8,
        temperature=0.0,
        save_trace=False,
        llm_fn=lambda _: next(responses),
    )

    assert "117" in answer
    assert "status=success" in status
    assert "steps=2" in status
    assert "Show thinking" in trace_html
    assert "calc" in trace_html
    assert trace_json["status"] == "success"
    assert trace_json["total_steps"] == 2


def test_get_model_choices_includes_both_ollama_models() -> None:
    choices = get_model_choices("ollama")
    assert "llama3.2:3b" in choices
    assert "llama3:8b-instruct-q3_K_S" in choices


def test_format_conversation_and_sources() -> None:
    trace = {
        "duration_seconds": 2.1,
        "steps": [
            {
                "step": 1,
                "thought": "Search Africa",
                "action": "search",
                "action_input": "largest country in Africa 2000",
                "observation": '[{"title": "Sudan", "url": "https://example.com/sudan", "source": "example.com"}]',
                "error": None,
            }
        ],
    }
    sources = extract_sources_from_trace(trace)
    assert sources == [("example.com", "https://example.com/sudan")]

    html_out = format_conversation_html(
        [{"question": "Biggest country?", "answer": "Sudan.", "trace": trace}]
    )
    assert "Biggest country?" in html_out
    assert "Sudan." in html_out
    assert "https://example.com/sudan" in html_out


def test_format_trace_helpers_empty() -> None:
    assert format_trace_markdown({"steps": []}) == "_No reasoning steps recorded._"
    assert "No reasoning steps" in format_trace_html({"steps": []})


def test_hf_space_host_and_provider_resolution(monkeypatch) -> None:
    monkeypatch.delenv("SPACE_ID", raising=False)
    monkeypatch.delenv("GRADIO_SERVER_NAME", raising=False)
    monkeypatch.delenv("REACT_PROVIDER", raising=False)

    assert not is_hf_space()
    assert resolve_server_name() == "127.0.0.1"
    assert resolve_ui_default_provider() == "ollama"

    monkeypatch.setenv("SPACE_ID", "user/react-agent-twr")
    assert is_hf_space()
    assert resolve_server_name() == "0.0.0.0"
    assert resolve_ui_default_provider() == "openrouter"

    monkeypatch.setenv("REACT_PROVIDER", "ollama")
    monkeypatch.setenv("GRADIO_SERVER_NAME", "127.0.0.1")
    assert resolve_server_name() == "127.0.0.1"
    assert resolve_ui_default_provider() == "ollama"


def test_run_agent_query_forwards_openrouter_api_key(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_build_openrouter_llm(model: str, temperature: float, api_key: str | None = None):
        captured["model"] = model
        captured["temperature"] = temperature
        captured["api_key"] = api_key
        return lambda _: "Thought: I now know the final answer.\nFinal Answer: ok"

    monkeypatch.setattr("src.main.build_openrouter_llm", fake_build_openrouter_llm)

    answer, status, _, _ = run_agent_query(
        question="hi",
        provider="openrouter",
        model="nvidia/nemotron-3.5-lightning:free",
        save_trace=False,
        openrouter_api_key="sk-or-test-key",
    )
    assert answer == "ok"
    assert "status=success" in status
    assert captured == {
        "model": "nvidia/nemotron-3.5-lightning:free",
        "temperature": 0.0,
        "api_key": "sk-or-test-key",
    }


def test_root_app_entrypoint_builds_demo() -> None:
    demo = build_demo()
    assert demo is not None
    root_app = importlib.import_module("app")
    assert hasattr(root_app, "demo")


