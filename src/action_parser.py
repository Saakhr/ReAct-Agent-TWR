"""Action and thought parsing for ReAct LLM responses."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re

DEFAULT_STOP_SEQUENCES: tuple[str, ...] = ("Observation:",)

_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ('"', '"'),
    ("'", "'"),
    ("`", "`"),
    ("\u201c", "\u201d"),
    ("\u2018", "\u2019"),
)

_INTERVENING_HEADER_PATTERN = (
    r"[ \t]*(?:Thought\s*:|Action(?!\s+Input\b)\s*:|Observation\s*:|Final\s+Answer\s*:)"
)


class ActionParsingError(Exception):
    """Raised when the LLM response cannot be parsed into a valid action."""


@dataclass(frozen=True)
class ParsedStep:
    """Structured representation of a single LLM ReAct response."""

    thought: str
    action: str
    action_input: str


def _validate_response(response: str) -> None:
    if not isinstance(response, str):
        raise ActionParsingError(
            f"Expected a string response, got {type(response).__name__}."
        )
    if not response.strip():
        raise ActionParsingError("Response is empty or whitespace-only.")


def _find_label_boundary(
    text: str,
    label_pattern: str = r"[ \t]*Observation\s*:",
) -> int | None:
    """Return index of the earliest unquoted line-start match for ``label_pattern``."""
    in_double = False
    in_single = False
    in_backtick = False
    in_curly_double = False
    in_curly_single = False
    escaped = False

    for idx, ch in enumerate(text):
        if not (
            in_double
            or in_single
            or in_backtick
            or in_curly_double
            or in_curly_single
        ):
            if (idx == 0 or text[idx - 1] == "\n") and re.match(
                label_pattern, text[idx:], re.IGNORECASE
            ):
                return idx

        if escaped:
            escaped = False
            continue
        if ch == "\\" and (in_double or in_single):
            escaped = True
            continue

        if ch == '"' and not (
            in_single or in_backtick or in_curly_double or in_curly_single
        ):
            in_double = not in_double
        elif ch == "`" and not (
            in_double or in_single or in_curly_double or in_curly_single
        ):
            in_backtick = not in_backtick
        elif ch == "\u201c" and not (
            in_double or in_single or in_backtick or in_curly_single
        ):
            in_curly_double = True
        elif ch == "\u201d" and in_curly_double:
            in_curly_double = False
        elif ch == "\u2018" and not (
            in_double or in_single or in_backtick or in_curly_double
        ):
            in_curly_single = True
        elif ch == "\u2019" and in_curly_single:
            in_curly_single = False
        elif ch == "'" and not (
            in_double or in_backtick or in_curly_double or in_curly_single
        ):
            prev_is_word = idx > 0 and text[idx - 1].isalnum()
            next_is_word = idx + 1 < len(text) and text[idx + 1].isalnum()
            if in_single:
                if not (prev_is_word and next_is_word):
                    in_single = False
            elif not prev_is_word:
                in_single = True

    return None


def truncate_at_stop(
    response: str,
    stop: Sequence[str] | None = DEFAULT_STOP_SEQUENCES,
) -> str:
    """Truncate ``response`` before the earliest stop sequence (e.g. ``Observation:``)."""
    if not isinstance(response, str):
        return ""
    if not stop:
        return response

    earliest: int | None = None
    for marker in stop:
        if not marker:
            continue
        if marker.strip().lower() == "observation:":
            pos = _find_label_boundary(response)
        else:
            match = re.search(re.escape(marker), response)
            pos = match.start() if match is not None else None
        if pos is not None and (earliest is None or pos < earliest):
            earliest = pos

    return response[:earliest] if earliest is not None else response


def _truncate_at_stop(
    response: str,
    stop: Sequence[str] | None = DEFAULT_STOP_SEQUENCES,
) -> str:
    """Backward-compatible internal alias for :func:`truncate_at_stop`."""
    return truncate_at_stop(response, stop=stop)


def _has_unescaped_quote(text: str, quote: str) -> bool:
    escaped = False
    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == quote:
            return True
    return False


def _strip_matching_quotes(value: str) -> str:
    """Strip balanced outer wrapper quotes while preserving internal quote pairs."""
    cleaned = value.strip()
    while len(cleaned) >= 2:
        matched = False
        for open_q, close_q in _QUOTE_PAIRS:
            if cleaned.startswith(open_q) and cleaned.endswith(close_q):
                inner = cleaned[1:-1]
                if open_q == close_q and _has_unescaped_quote(inner, open_q):
                    break
                if open_q != close_q and (open_q in inner or close_q in inner):
                    break
                cleaned = inner.strip()
                matched = True
                break
        if not matched:
            break
    return cleaned


def _strip_markdown_wrappers(value: str) -> str:
    """Strip balanced outer markdown ``**`` and backtick wrappers."""
    cleaned = value.strip()
    while cleaned:
        if len(cleaned) >= 4 and cleaned.startswith("**") and cleaned.endswith("**"):
            cleaned = cleaned[2:-2].strip()
        elif len(cleaned) >= 2 and cleaned.startswith("`") and cleaned.endswith("`"):
            cleaned = cleaned[1:-1].strip()
        else:
            break
    return cleaned


def _normalize_action_name(raw_name: str) -> str:
    """Normalize tool names case-insensitively while keeping ``Finish`` canonical."""
    cleaned = _strip_markdown_wrappers(raw_name)
    if not cleaned:
        raise ActionParsingError("Parsed action name is empty.")
    if cleaned.lower() == "finish":
        return "Finish"
    return cleaned.lower()


def parse_thought(
    response: str,
    stop: Sequence[str] | None = DEFAULT_STOP_SEQUENCES,
) -> str:
    """Extract the ``Thought:`` text from an LLM response, or ``""`` if absent."""
    if not isinstance(response, str):
        return ""
    bounded = truncate_at_stop(response, stop=stop)
    match = re.search(
        r"^Thought[ \t]*:(.*?)(?=^(?:Action|Final\s+Answer)\s*:|\Z)",
        bounded,
        re.MULTILINE | re.IGNORECASE | re.DOTALL,
    )
    return match.group(1).strip() if match else ""


def parse_action(
    response: str,
    stop: Sequence[str] | None = DEFAULT_STOP_SEQUENCES,
) -> dict[str, str]:
    """Extract the action name and action input from an LLM response.

    Supports three ReAct output conventions:

    1. Standard ``Action:`` / ``Action Input:`` pairs::

           Thought: I need to search for Python.
           Action: search
           Action Input: Python programming language

    2. Function-call style (used in the Project 4 ReAct prompt)::

           Thought: I need to search for Python.
           Action: search("Python programming language")

    3. Final answer termination (``Final Answer:``, ``Action: Finish``,
       or ``Action: Finish`` followed by ``Final Answer:``)::

           Thought: I now know the final answer.
           Final Answer: Python is a programming language.

    Hallucinated ``Observation:`` continuations (configured via ``stop``) are
    stripped before parsing, tool names are normalized case-insensitively, and
    outer wrapper quotes around tool arguments are removed.
    """
    _validate_response(response)
    bounded = truncate_at_stop(response, stop=stop)
    _validate_response(bounded)

    final_match = re.search(
        r"^Final\s+Answer[ \t]*:(.*)\Z",
        bounded,
        re.MULTILINE | re.IGNORECASE | re.DOTALL,
    )
    action_match = re.search(
        r"^Action[ \t]*:[ \t]*(.+?)$", bounded, re.MULTILINE | re.IGNORECASE
    )

    # Prefer Final Answer only when no Action precedes it.
    if final_match is not None and (
        action_match is None or final_match.start() < action_match.start()
    ):
        final_answer = final_match.group(1).strip()
        if not final_answer:
            raise ActionParsingError("Parsed 'Final Answer:' is empty.")
        return {"action": "Finish", "action_input": final_answer}

    if action_match is None:
        raise ActionParsingError(
            "Could not find 'Action: <tool_name>' or 'Final Answer:' in the LLM response."
        )

    raw_action = _strip_markdown_wrappers(action_match.group(1))
    if not raw_action:
        raise ActionParsingError("Parsed action name is empty.")

    # Check function-call syntax on the Action line before scanning for Action Input.
    call_match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)[ \t]*\((.*)\)$", raw_action)
    if call_match is not None:
        tool_name = _normalize_action_name(call_match.group(1))
        tool_arg = _strip_matching_quotes(call_match.group(2))
        return {"action": tool_name, "action_input": tool_arg}

    # Scope Action Input search to before the next intervening step header.
    after_action = bounded[action_match.end() :]
    intervening = _find_label_boundary(after_action, _INTERVENING_HEADER_PATTERN)
    action_scope = after_action[:intervening] if intervening is not None else after_action

    action_input_match = re.search(
        r"^Action\s+Input[ \t]*:(.*)\Z",
        action_scope,
        re.MULTILINE | re.IGNORECASE | re.DOTALL,
    )
    if action_input_match is not None:
        raw_input = action_input_match.group(1).lstrip(" \t\r\n")
        trailing_label = _find_label_boundary(raw_input, _INTERVENING_HEADER_PATTERN)
        if trailing_label is not None:
            raw_input = raw_input[:trailing_label]
        blank_line = _find_label_boundary(raw_input, r"[ \t]*(?:\r?\n|$)")
        if blank_line is not None and raw_input[:blank_line].strip():
            raw_input = raw_input[:blank_line]
        if raw_input.strip():
            return {
                "action": _normalize_action_name(raw_action),
                "action_input": _strip_matching_quotes(raw_input),
            }

    # Support "Action: Finish" followed by "Final Answer: <text>".
    normalized_action = _normalize_action_name(raw_action)
    if (
        normalized_action == "Finish"
        and final_match is not None
        and final_match.start() > action_match.start()
    ):
        final_answer = final_match.group(1).strip()
        if not final_answer:
            raise ActionParsingError("Parsed 'Final Answer:' is empty.")
        return {"action": "Finish", "action_input": final_answer}

    raise ActionParsingError(
        "Could not find 'Action Input: <value>' or 'tool(arg)' syntax in the LLM response."
    )


def parse_step(
    response: str,
    stop: Sequence[str] | None = DEFAULT_STOP_SEQUENCES,
) -> ParsedStep:
    """Parse ``thought``, ``action``, and ``action_input`` from an LLM response."""
    parsed = parse_action(response, stop=stop)
    return ParsedStep(
        thought=parse_thought(response, stop=stop),
        action=parsed["action"],
        action_input=parsed["action_input"],
    )
