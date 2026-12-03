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
    load_questions,
    run_evaluation,
    wrap_llm_with_rate_limit_retries,
)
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
    assert summary["error_category_counts"] == {"loop_or_duplicate": 1, "none": 1}
    assert summary["by_type"]["factual"]["accuracy"] == 1.0
    assert summary["by_type"]["comparative"]["accuracy"] == 0.0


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
