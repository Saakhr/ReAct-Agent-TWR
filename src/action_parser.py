"""Action and thought parsing for ReAct LLM responses."""

from __future__ import annotations

from dataclasses import dataclass
import re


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


def _strip_matching_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        return value[1:-1]
    return value


def parse_thought(response: str) -> str:
    """Extract the ``Thought:`` text from an LLM response, or ``""`` if absent."""
    if not isinstance(response, str):
        return ""
    match = re.search(
        r"^Thought\s*:\s*(.+?)(?=^(?:Action|Final\s+Answer)\s*:|\Z)",
        response,
        re.MULTILINE | re.IGNORECASE | re.DOTALL,
    )
    return match.group(1).strip() if match else ""


def parse_action(response: str) -> dict[str, str]:
    """Extract the action name and action input from an LLM response.

    Supports three ReAct output conventions:

    1. Standard ``Action:`` / ``Action Input:`` pairs::

           Thought: I need to search for Python.
           Action: search
           Action Input: Python programming language

    2. Function-call style (used in the Project 4 ReAct prompt)::

           Thought: I need to search for Python.
           Action: search("Python programming language")

    3. Final answer termination (either ``Final Answer:`` or ``Action: Finish``)::

           Thought: I now know the final answer.
           Final Answer: Python is a programming language.

    Parameters
    ----------
    response : str
        Raw text returned by the language model.

    Returns
    -------
    dict[str, str]
        A dictionary with exactly two keys: ``"action"`` and ``"action_input"``.

    Raises
    ------
    ActionParsingError
        If the response is not a string, is empty, or does not contain
        a recognisable action or final answer.
    """
    _validate_response(response)

    # 1. Check for "Final Answer: <answer>"
    final_match = re.search(
        r"^Final\s+Answer\s*:\s*(.+)\Z",
        response,
        re.MULTILINE | re.IGNORECASE | re.DOTALL,
    )
    if final_match is not None:
        final_answer = final_match.group(1).strip()
        if not final_answer:
            raise ActionParsingError("Parsed 'Final Answer:' is empty.")
        return {"action": "Finish", "action_input": final_answer}

    # 2. Check for "Action: <tool_name>"
    action_match = re.search(
        r"^Action\s*:\s*(.+?)$", response, re.MULTILINE | re.IGNORECASE
    )
    if action_match is None:
        raise ActionParsingError(
            "Could not find 'Action: <tool_name>' or 'Final Answer:' in the LLM response."
        )

    raw_action = action_match.group(1).strip()
    if not raw_action:
        raise ActionParsingError("Parsed action name is empty.")

    # 2a. Check for explicit "Action Input: <value>" (captures multi-line input until end)
    action_input_match = re.search(
        r"^Action\s+Input\s*:\s*(.+)\Z",
        response,
        re.MULTILINE | re.IGNORECASE | re.DOTALL,
    )
    if action_input_match is not None:
        return {
            "action": raw_action,
            "action_input": action_input_match.group(1).strip(),
        }

    # 2b. Check for function-call syntax: tool_name(argument)
    call_match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\((.*)\)$", raw_action)
    if call_match is not None:
        tool_name = call_match.group(1).strip()
        tool_arg = _strip_matching_quotes(call_match.group(2))
        return {"action": tool_name, "action_input": tool_arg}

    raise ActionParsingError(
        "Could not find 'Action Input: <value>' or 'tool(arg)' syntax in the LLM response."
    )


def parse_step(response: str) -> ParsedStep:
    """Parse ``thought``, ``action``, and ``action_input`` from an LLM response."""
    parsed = parse_action(response)
    return ParsedStep(
        thought=parse_thought(response),
        action=parsed["action"],
        action_input=parsed["action_input"],
    )
