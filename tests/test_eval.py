"""Unit tests for src/evaluation/metrics.py and src/evaluation/run_eval.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.evaluation.metrics import (
    compute_summary_metrics,
    normalize_answer,
    parse_bool_flag,
    parse_reasoning_score,
    suggest_error_category,
    token_f1,
)
from src.evaluation.run_eval import (
    RAW_CSV_FIELDNAMES,
    build_arg_parser,
    load_questions,
    run_evaluation,
    wrap_llm_with_rate_limit_retries,
)
from src.prompts import VANILLA_SYSTEM_PROMPT, build_vanilla_prompt, split_react_messages
from src.tools.registry import ToolRegistry


def test_normalize_answer_and_token_f1() -> None:
    assert normalize_answer("The October 9, 2026!") == "october 9 2026"
    assert token_f1("October 9, 2026.", "October 9, 2026") == 1.0
    assert token_f1("completely wrong", "October 9, 2026") == 0.0
    assert 0.0 < token_f1("Released October 9, 2026 by Python", "October 9, 2026") < 1.0


def test_parse_bool_and_reasoning_score() -> None:
    assert parse_bool_flag("true") is True
    assert parse_bool_flag("0") is False
    assert parse_bool_flag("") is None
    assert parse_reasoning_score("4") == 4.0
    assert parse_reasoning_score("") is None
    with pytest.raises(ValueError):
        parse_reasoning_score("6")


def test_suggest_error_category() -> None:
    assert suggest_error_category({"status": "success", "steps": []}) == "none"
    assert suggest_error_category({"status": "error", "steps": []}) == "llm_api_error"
    assert (
        suggest_error_category(
            {
                "status": "max_steps_reached",
                "steps": [{"action": "read", "error": "Duplicate tool call: 'read'"}],
            }
        )
        == "loop_or_duplicate"
    )
    assert (
        suggest_error_category(
            {
                "status": "max_steps_reached",
                "steps": [{"action": "search", "observation": "[]", "error": None}],
            }
        )
        == "search_empty_or_failed"
    )


def test_compute_summary_metrics_aggregates_correctly() -> None:
    rows = [
        {
            "type": "factual",
            "status": "success",
            "steps_taken": 2,
            "duration_seconds": 4.0,
            "tools_used": "search,read",
            "manual_correct": "true",
            "reasoning_score": "5",
            "error_category": "none",
        },
        {
            "type": "comparative",
            "status": "max_steps_reached",
            "steps_taken": 8,
            "duration_seconds": 10.0,
            "tools_used": "search,calc",
            "manual_correct": "false",
            "reasoning_score": "2",
            "error_category": "loop_or_duplicate",
        },
    ]
    summary = compute_summary_metrics(rows)
    assert summary["total_questions"] == 2
    assert summary["success_count"] == 1
    assert summary["max_steps_count"] == 1
    assert summary["verified_correct_count"] == 1
    assert summary["accuracy"] == 0.5
    assert summary["avg_steps"] == 5.0
    assert summary["avg_duration_seconds"] == 7.0
    assert summary["avg_reasoning_score"] == 3.5
    assert summary["tool_usage_counts"] == {"calc": 1, "read": 1, "search": 2}
    assert summary["total_tool_calls"] == 4
    assert summary["total_tool_errors"] == 0
    assert summary["tool_call_accuracy"] == 1.0
    assert summary["tool_selection_accuracy"] is None
    assert summary["error_category_counts"] == {"loop_or_duplicate": 1, "none": 1}
    assert summary["by_type"]["factual"]["accuracy"] == 1.0
    assert summary["by_type"]["comparative"]["accuracy"] == 0.0


def test_compute_summary_metrics_tool_accuracy_and_selection() -> None:
    rows = [
        {
            "type": "factual",
            "tool_focus": "search+read",
            "status": "success",
            "steps_taken": 3,
            "duration_seconds": 5.0,
            "tools_used": "search,read",
            "tool_error_count": 0,
            "manual_correct": "true",
            "reasoning_score": "5",
            "error_category": "none",
        },
        {
            "type": "comparative",
            "tool_focus": "search+read+calc",
            "status": "success",
            "steps_taken": 4,
            "duration_seconds": 8.0,
            "tools_used": "search,search",  # missed calc; 1 error
            "tool_error_count": 1,
            "manual_correct": "false",
            "reasoning_score": "2",
            "error_category": "calc_error_or_skipped",
        },
    ]
    summary = compute_summary_metrics(rows)
    assert summary["total_tool_calls"] == 4
    assert summary["total_tool_errors"] == 1
    assert summary["tool_call_accuracy"] == 0.75
    assert summary["tool_selection_accuracy"] == 0.5

    vanilla_summary = compute_summary_metrics(
        [
            {
                "type": "factual",
                "tool_focus": "search+read",
                "status": "success",
                "steps_taken": 1,
                "duration_seconds": 2.0,
                "tools_used": "",
                "tool_error_count": 0,
                "manual_correct": "false",
                "reasoning_score": "2",
                "error_category": "wrong_or_incomplete_reasoning",
            }
        ]
    )
    assert vanilla_summary["total_tool_calls"] == 0
    assert vanilla_summary["tool_call_accuracy"] is None
    assert vanilla_summary["tool_selection_accuracy"] == 0.0


def test_run_evaluation_saves_traces_csv_and_resumes(tmp_path: Path) -> None:
    dataset = tmp_path / "questions.csv"
    dataset.write_text(
        "id,question,type,expected_answer,source_title,source_url,evidence_summary,verification_date,tool_focus\n"
        'Q01,"What is 2+2?",factual,"4",S,https://example.com,E,2026-01-01,calc\n'
        'Q02,"Capital of Algeria?",factual,"Algiers",S,https://example.com,E,2026-01-01,search\n',
        encoding="utf-8",
    )
    assert len(load_questions(dataset)) == 2

    registry = ToolRegistry()
    registry.register("calc", lambda expr: {"success": True, "result": 4}, description="math")

    calls: list[str] = []

    def fake_llm(prompt: str) -> str:
        calls.append(prompt)
        if "2+2" in prompt:
            return "Thought: Use calc.\nAction: calc\nAction Input: 2+2" if "Observation:" not in prompt else "Final Answer: 4"
        return "Final Answer: Algiers"

    csv_path, summary_path, rows = run_evaluation(
        provider="ollama",
        model="llama3",
        dataset_path=dataset,
        results_dir=tmp_path / "results",
        trace_dir=tmp_path / "traces",
        run_tag="test_run",
        llm_fn=fake_llm,
        registry=registry,
    )

    assert csv_path.exists()
    assert summary_path.exists()
    assert len(rows) == 2
    assert all(Path(row["trace_path"]).exists() for row in rows)
    assert json.loads(summary_path.read_text(encoding="utf-8"))["metrics"]["success_count"] == 2

    # Resuming should skip already-completed rows without extra LLM calls.
    prev_calls = len(calls)
    _, _, resumed_rows = run_evaluation(
        provider="ollama",
        model="llama3",
        dataset_path=dataset,
        results_dir=tmp_path / "results",
        trace_dir=tmp_path / "traces",
        run_tag="test_run",
        resume=True,
        llm_fn=fake_llm,
        registry=registry,
    )
    assert len(calls) == prev_calls
    assert len(resumed_rows) == 2


def test_wrap_llm_with_rate_limit_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.evaluation.run_eval as eval_module

    sleeps: list[float] = []
    monkeypatch.setattr(eval_module.time, "sleep", sleeps.append)

    attempts = 0

    def flaky(_: str) -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("Error code: 429 - rate-limited")
        return "Final Answer: ok"

    wrapped = wrap_llm_with_rate_limit_retries(flaky, max_retries=3, base_delay=2.0)
    assert wrapped("hi") == "Final Answer: ok"
    assert sleeps == [2.0, 4.0]


def test_build_vanilla_prompt_splits_system_and_user_messages() -> None:
    prompt = build_vanilla_prompt("  What is 2+2?  ")
    assert "do not know" in VANILLA_SYSTEM_PROMPT.lower()
    messages = split_react_messages(prompt)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert "Do not invent citations or tool outputs" in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "Question: What is 2+2?\n"}


def test_run_evaluation_vanilla_mode_csv_summary_traces_and_stop_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.evaluation.run_eval as eval_module

    dataset = tmp_path / "questions.csv"
    dataset.write_text(
        "id,question,type,expected_answer,source_title,source_url,evidence_summary,verification_date,tool_focus\n"
        'Q01,"What is 2+2?",factual,"4",S,https://example.com,E,2026-01-01,calc\n'
        'Q02,"Capital of Algeria?",factual,"Algiers",S,https://example.com,E,2026-01-01,search\n',
        encoding="utf-8",
    )

    # Zero tools must be invoked even if a registry with failing tools is supplied.
    tool_calls: list[str] = []
    registry = ToolRegistry()
    registry.register("search", lambda q: tool_calls.append(q) or "should-not-run")

    seen_build_calls: list[dict[str, object]] = []
    seen_ollama_calls: list[dict[str, object]] = []
    llm_prompts: list[str] = []

    def fake_build_llm_fn(*, provider, model, temperature, stop):
        seen_build_calls.append(
            {
                "provider": provider,
                "model": model,
                "temperature": temperature,
                "stop": stop,
            }
        )
        return None

    def fake_default_ollama_llm(*, model, temperature, stop, num_ctx):
        seen_ollama_calls.append(
            {
                "model": model,
                "temperature": temperature,
                "stop": stop,
                "num_ctx": num_ctx,
            }
        )

        def _call(prompt: str) -> str:
            llm_prompts.append(prompt)
            if "2+2" in prompt:
                return "4"
            return "Algiers"

        return _call

    monkeypatch.setattr(eval_module, "build_llm_fn", fake_build_llm_fn)
    monkeypatch.setattr(eval_module, "_default_ollama_llm", fake_default_ollama_llm)

    v_csv, v_summary_path, v_rows = run_evaluation(
        provider="ollama",
        model="llama3",
        mode="vanilla",
        dataset_path=dataset,
        results_dir=tmp_path / "results",
        trace_dir=tmp_path / "vanilla_traces",
        registry=registry,
    )

    assert v_csv.name == "vanilla_ollama_llama3_raw.csv"
    assert v_summary_path.name == "vanilla_ollama_llama3_summary.json"
    assert seen_build_calls == [
        {"provider": "ollama", "model": "llama3", "temperature": 0.0, "stop": None}
    ]
    assert seen_ollama_calls == [
        {"model": "llama3", "temperature": 0.0, "stop": None, "num_ctx": 8192}
    ]
    assert len(llm_prompts) == 2
    assert tool_calls == []

    # Compare CSV columns and summary keys against react mode.
    r_csv, r_summary_path, _ = run_evaluation(
        provider="ollama",
        model="llama3",
        mode="react",
        dataset_path=dataset,
        results_dir=tmp_path / "results",
        trace_dir=tmp_path / "react_traces",
        llm_fn=lambda _: "Final Answer: 4",
        registry=registry,
    )

    with v_csv.open("r", encoding="utf-8", newline="") as vh:
        v_reader = csv.DictReader(vh)
        assert tuple(v_reader.fieldnames or ()) == RAW_CSV_FIELDNAMES
        v_csv_rows = list(v_reader)
    with r_csv.open("r", encoding="utf-8", newline="") as rh:
        r_reader = csv.DictReader(rh)
        assert tuple(v_reader.fieldnames or ()) == tuple(r_reader.fieldnames or ())

    assert len(v_rows) == 2
    assert v_csv_rows[0]["status"] == "success"
    assert v_csv_rows[0]["steps_taken"] == "1"
    assert v_csv_rows[0]["tools_used"] == ""
    assert v_csv_rows[0]["tool_error_count"] == "0"
    assert v_csv_rows[0]["parse_error_count"] == "0"
    assert float(v_csv_rows[0]["token_f1"]) == 1.0
    assert v_csv_rows[0]["manual_correct"] == ""
    assert v_csv_rows[0]["reasoning_score"] == ""
    assert v_csv_rows[0]["error_category"] == "none"

    for row in v_rows:
        trace_data = json.loads(Path(row["trace_path"]).read_text(encoding="utf-8"))
        assert trace_data["mode"] == "vanilla"
        assert trace_data["model"] == "llama3"
        assert trace_data["status"] == "success"
        assert trace_data["steps"] == []

    v_summary = json.loads(v_summary_path.read_text(encoding="utf-8"))
    r_summary = json.loads(r_summary_path.read_text(encoding="utf-8"))
    assert set(v_summary.keys()) == set(r_summary.keys())
    assert v_summary["mode"] == "vanilla"
    assert r_summary["mode"] == "react"
    assert v_summary["metrics"]["success_count"] == 2
    assert v_summary["metrics"]["tool_usage_counts"] == {}
    assert v_summary["metrics"]["avg_steps"] == 1.0


def test_run_evaluation_vanilla_handles_errors_and_resumes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.evaluation.run_eval as eval_module

    dataset = tmp_path / "questions.csv"
    dataset.write_text(
        "id,question,type,expected_answer,source_title,source_url,evidence_summary,verification_date,tool_focus\n"
        'Q01,"What is 2+2?",factual,"4",S,https://example.com,E,2026-01-01,calc\n'
        'Q02,"Capital of Algeria?",factual,"Algiers",S,https://example.com,E,2026-01-01,search\n',
        encoding="utf-8",
    )

    seen_calls: list[str] = []
    wrap_calls: list[int] = []

    def fake_build_llm_fn(*, provider, model, temperature, stop):
        assert provider == "openrouter"
        assert stop is None

        def _call(prompt: str) -> str:
            seen_calls.append(prompt)
            if "Algeria" in prompt and len(seen_calls) == 2:
                raise RuntimeError("Upstream 503 unavailable")
            return "4" if "2+2" in prompt else "Algiers"

        return _call

    def fake_wrap(fn, *, max_retries=3, base_delay=5.0):
        wrap_calls.append(max_retries)
        return fn

    monkeypatch.setattr(eval_module, "build_llm_fn", fake_build_llm_fn)
    monkeypatch.setattr(eval_module, "wrap_llm_with_rate_limit_retries", fake_wrap)

    csv_path, _, rows1 = run_evaluation(
        provider="openrouter",
        model="nvidia/nemotron-3.5-lightning:free",
        mode="vanilla",
        dataset_path=dataset,
        results_dir=tmp_path / "results",
        trace_dir=tmp_path / "traces",
        run_tag="vanilla_or_test",
    )
    assert wrap_calls == [3]
    assert len(seen_calls) == 2
    assert rows1[0]["status"] == "success"
    assert rows1[0]["steps_taken"] == 1
    assert rows1[1]["status"] == "error"
    assert rows1[1]["steps_taken"] == 0
    assert rows1[1]["error_category"] == "llm_api_error"
    assert rows1[1]["token_f1"] == 0.0

    # Resume skips Q01 and retries only the failed Q02.
    _, _, rows2 = run_evaluation(
        provider="openrouter",
        model="nvidia/nemotron-3.5-lightning:free",
        mode="vanilla",
        dataset_path=dataset,
        results_dir=tmp_path / "results",
        trace_dir=tmp_path / "traces",
        run_tag="vanilla_or_test",
        resume=True,
    )
    assert len(seen_calls) == 3
    assert rows2[0]["status"] == "success"
    assert rows2[1]["status"] == "success"
    assert rows2[1]["error_category"] == "none"
    assert csv_path.exists()


def test_eval_cli_mode_defaults_tag_alias_and_validation(tmp_path: Path) -> None:
    parser = build_arg_parser()
    default_args = parser.parse_args([])
    assert default_args.mode == "react"

    vanilla_args = parser.parse_args(["--mode", "vanilla", "--tag", "my_tag"])
    assert vanilla_args.mode == "vanilla"
    assert vanilla_args.run_tag == "my_tag"

    with pytest.raises(SystemExit):
        parser.parse_args(["--mode", "invalid"])

    with pytest.raises(ValueError, match="Unsupported evaluation mode"):
        run_evaluation(
            provider="ollama",
            mode="invalid",
            dataset_path=tmp_path / "missing.csv",
        )
