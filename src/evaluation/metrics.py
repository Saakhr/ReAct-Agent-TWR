"""Evaluation metrics, scoring helpers, and error taxonomy for ReAct-Agent-TWR."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
import re
import string
from typing import Any

ERROR_CATEGORIES: tuple[str, ...] = (
    "none",
    "parse_error",
    "loop_or_duplicate",
    "placeholder_input",
    "search_empty_or_failed",
    "read_failed_or_truncated",
    "calc_error_or_skipped",
    "wrong_or_incomplete_reasoning",
    "llm_api_error",
)

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)


def normalize_answer(text: str) -> str:
    """Normalize an answer string for light lexical comparison."""
    if not isinstance(text, str):
        return ""
    lowered = text.lower()
    no_punct = lowered.translate(str.maketrans("", "", string.punctuation))
    no_articles = _ARTICLES_RE.sub(" ", no_punct)
    return " ".join(no_articles.split())


def token_f1(prediction: str, expected: str) -> float:
    """Compute whitespace-token F1 between normalized ``prediction`` and ``expected``."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(expected).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    pred_counts = Counter(pred_tokens)
    gold_counts = Counter(gold_tokens)
    overlap = sum((pred_counts & gold_counts).values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return round(2 * precision * recall / (precision + recall), 4)


def parse_bool_flag(value: Any) -> bool | None:
    """Parse manual verification flags (True/False/1/0/yes/no) or ``None`` if unset."""
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if text in {"true", "1", "yes", "y", "correct", "pass"}:
        return True
    if text in {"false", "0", "no", "n", "incorrect", "fail"}:
        return False
    return None


def parse_reasoning_score(value: Any) -> float | None:
    """Parse a 1-5 reasoning score or return ``None`` if blank/unset."""
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    if not text:
        return None
    score = float(text)
    if not (1.0 <= score <= 5.0):
        raise ValueError(f"Reasoning score must be between 1 and 5, got {value!r}.")
    return score


def suggest_error_category(trace: Mapping[str, Any]) -> str:
    """Infer a preliminary error category from a completed ReAct execution trace."""
    status = str(trace.get("status", ""))
    steps = trace.get("steps") or []

    if status == "error":
        return "llm_api_error"

    parse_errors = 0
    duplicate_errors = 0
    placeholder_errors = 0
    read_errors = 0
    calc_errors = 0
    empty_searches = 0

    for step in steps:
        err = str(step.get("error") or "")
        action = str(step.get("action") or "").lower()
        obs = str(step.get("observation") or "")

        if err:
            if "Placeholder input" in err:
                placeholder_errors += 1
            elif "Duplicate tool call" in err:
                duplicate_errors += 1
            elif action == "read":
                read_errors += 1
            elif action == "calc":
                calc_errors += 1
            elif step.get("action") is None:
                parse_errors += 1

        if action == "search" and obs.strip() == "[]":
            empty_searches += 1

    if status == "max_steps_reached":
        if duplicate_errors > 0:
            return "loop_or_duplicate"
        if placeholder_errors > 0:
            return "placeholder_input"
        if parse_errors > 0:
            return "parse_error"
        if read_errors > 0:
            return "read_failed_or_truncated"
        if empty_searches > 0:
            return "search_empty_or_failed"
        if calc_errors > 0:
            return "calc_error_or_skipped"
        return "wrong_or_incomplete_reasoning"

    return "none"


def _parse_nonneg_int(value: Any) -> int:
    """Parse a non-negative integer field, returning ``0`` when unset or invalid."""
    if value is None or isinstance(value, bool):
        return 0
    try:
        parsed = int(float(str(value).strip()))
    except (TypeError, ValueError):
        return 0
    return max(0, parsed)


def _row_matches_tool_focus(row_tools: set[str], tool_focus: str) -> bool:
    """Return True when invoked tools cover required lookup/math tools in ``tool_focus``."""
    required = {token.strip().lower() for token in tool_focus.split("+") if token.strip()}
    if "search" in required and "search" not in row_tools:
        return False
    if "calc" in required and "calc" not in row_tools:
        return False
    return bool(required)


def compute_summary_metrics(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate accuracy, tool accuracy, latency, steps, reasoning, and error stats."""
    row_list = list(rows)
    total = len(row_list)
    if total == 0:
        return {
            "total_questions": 0,
            "success_count": 0,
            "max_steps_count": 0,
            "error_count": 0,
            "verified_count": 0,
            "verified_correct_count": 0,
            "accuracy": None,
            "avg_steps": 0.0,
            "avg_duration_seconds": 0.0,
            "avg_reasoning_score": None,
            "total_tool_calls": 0,
            "total_tool_errors": 0,
            "tool_call_accuracy": None,
            "tool_selection_accuracy": None,
            "tool_usage_counts": {},
            "error_category_counts": {},
            "by_type": {},
        }

    status_counts: Counter[str] = Counter()
    tool_counts: Counter[str] = Counter()
    error_cat_counts: Counter[str] = Counter()
    by_type_rows: dict[str, list[Mapping[str, Any]]] = {}

    steps_values: list[float] = []
    duration_values: list[float] = []
    reasoning_values: list[float] = []
    verified_flags: list[bool] = []
    total_tool_errors = 0
    focus_total = 0
    focus_matches = 0

    for row in row_list:
        status = str(row.get("status") or "unknown")
        status_counts[status] += 1

        qtype = str(row.get("type") or "unknown")
        by_type_rows.setdefault(qtype, []).append(row)

        try:
            steps_values.append(float(row.get("steps_taken") or 0))
        except (TypeError, ValueError):
            pass

        try:
            duration_values.append(float(row.get("duration_seconds") or 0.0))
        except (TypeError, ValueError):
            pass

        row_tool_names: set[str] = set()
        tools_raw = str(row.get("tools_used") or "")
        for tool_entry in tools_raw.split(","):
            tool_name = tool_entry.strip()
            if tool_name:
                tool_counts[tool_name] += 1
                row_tool_names.add(tool_name.lower())

        total_tool_errors += _parse_nonneg_int(row.get("tool_error_count"))

        tool_focus = str(row.get("tool_focus") or "").strip()
        if tool_focus:
            focus_total += 1
            if _row_matches_tool_focus(row_tool_names, tool_focus):
                focus_matches += 1

        verified = parse_bool_flag(row.get("manual_correct"))
        if verified is not None:
            verified_flags.append(verified)

        score = parse_reasoning_score(row.get("reasoning_score"))
        if score is not None:
            reasoning_values.append(score)

        cat = str(row.get("error_category") or "").strip()
        if cat:
            error_cat_counts[cat] += 1

    verified_count = len(verified_flags)
    verified_correct = sum(1 for flag in verified_flags if flag)
    accuracy = (
        round(verified_correct / verified_count, 4) if verified_count > 0 else None
    )
    total_tool_calls = sum(tool_counts.values())
    tool_call_accuracy = (
        round(max(0, total_tool_calls - total_tool_errors) / total_tool_calls, 4)
        if total_tool_calls > 0
        else None
    )
    tool_selection_accuracy = (
        round(focus_matches / focus_total, 4) if focus_total > 0 else None
    )

    by_type_summary: dict[str, dict[str, Any]] = {}
    for qtype, subset in sorted(by_type_rows.items()):
        sub_verified = [
            flag
            for r in subset
            if (flag := parse_bool_flag(r.get("manual_correct"))) is not None
        ]
        sub_scores = [
            s
            for r in subset
            if (s := parse_reasoning_score(r.get("reasoning_score"))) is not None
        ]
        sub_correct = sum(1 for flag in sub_verified if flag)
        by_type_summary[qtype] = {
            "count": len(subset),
            "verified_count": len(sub_verified),
            "correct_count": sub_correct,
            "accuracy": (
                round(sub_correct / len(sub_verified), 4) if sub_verified else None
            ),
            "avg_reasoning_score": (
                round(sum(sub_scores) / len(sub_scores), 3) if sub_scores else None
            ),
        }

    return {
        "total_questions": total,
        "success_count": status_counts.get("success", 0),
        "max_steps_count": status_counts.get("max_steps_reached", 0),
        "error_count": status_counts.get("error", 0),
        "verified_count": verified_count,
        "verified_correct_count": verified_correct,
        "accuracy": accuracy,
        "avg_steps": round(sum(steps_values) / len(steps_values), 3) if steps_values else 0.0,
        "avg_duration_seconds": (
            round(sum(duration_values) / len(duration_values), 3)
            if duration_values
            else 0.0
        ),
        "avg_reasoning_score": (
            round(sum(reasoning_values) / len(reasoning_values), 3)
            if reasoning_values
            else None
        ),
        "total_tool_calls": total_tool_calls,
        "total_tool_errors": total_tool_errors,
        "tool_call_accuracy": tool_call_accuracy,
        "tool_selection_accuracy": tool_selection_accuracy,
        "tool_usage_counts": dict(sorted(tool_counts.items())),
        "error_category_counts": dict(sorted(error_cat_counts.items())),
        "by_type": by_type_summary,
    }
