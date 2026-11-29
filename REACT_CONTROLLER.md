# ReAct Controller, Prompt Parser, Tool Registry & JSON Trace Logger

This document summarizes all files added and edited for the **ReAct Agent with Tools for Web Research (Project 4)** controller pipeline.

---

## 1. Files Added & Modified

| File | Status | Purpose |
|---|---|---|
| `src/action_parser.py` | Added & updated | Parses `Thought:`, `Action:`, `Action Input:`, `tool(arg)`, and `Final Answer:` from LLM outputs. |
| `src/tools/registry.py` | Implemented | Registers tools, formats prompt descriptions, and dispatches tool calls safely. |
| `src/prompts.py` | Implemented | Defines `REACT_SYSTEM_PROMPT` and `build_react_prompt(...)`. |
| `src/trace_logger.py` | Added | Records step-by-step ReAct execution traces and saves them as UTF-8 JSON files. |
| `src/agent.py` | Updated | Implements `ReActController`, `AgentResult`, and `react(...)` with a `max_steps=8` guard. |
| `src/config.py` | Updated | Adds agent controller configuration constants (`AGENT_MAX_STEPS`, `AGENT_DEFAULT_MODEL`, etc.). |
| `tests/test_agent.py` | Added | Unit tests for the parser, registry, trace logger, and ReAct controller (14 tests). |

---

## 2. Component Details

### `src/action_parser.py`
- **`ActionParsingError`**: Exception raised when an LLM response is not a string, is empty, or cannot be parsed into an action/final answer.
- **`ParsedStep`**: Frozen dataclass with `thought`, `action`, and `action_input`.
- **`parse_thought(response: str) -> str`**: Extracts the `Thought:` block if present.
- **`parse_action(response: str) -> dict[str, str]`**: Returns `{"action": ..., "action_input": ...}` supporting:
  1. `Action: <tool_name>` + `Action Input: <value>`
  2. Function-call syntax: `Action: search("query")`
  3. Termination: `Final Answer: <answer>` or `Action: Finish` + `Action Input: <answer>`
- **`parse_step(response: str) -> ParsedStep`**: Combines `parse_thought` and `parse_action`.

### `src/tools/registry.py`
- **`ToolRegistryError`**, **`ToolNotFoundError`**, **`ToolExecutionError`**: Structured registry exceptions.
- **`ToolSpec`**: Frozen dataclass storing `name`, `fn`, `description`, and `arg_name`.
- **`ToolRegistry`**:
  - `register(name, fn, description="", arg_name="input")`
  - `unregister(name)`
  - `has(name)` / `get(name)`
  - `execute(name, action_input) -> str` (serializes `dict`/`list` outputs to JSON strings)
  - `list_tools()` / `format_descriptions()`
- **`create_default_registry()`**: Creates a `ToolRegistry` and auto-registers `search`, `read`, and `calc` when those modules are available.

### `src/prompts.py`
- **`DEFAULT_TOOL_DESCRIPTIONS`**: Default bullet list for `search(query)`, `read(url)`, and `calc(expression)`.
- **`REACT_SYSTEM_PROMPT`**: ReAct prompt template instructing the model to output `Thought`, `Action`, `Action Input`, or `Final Answer`.
- **`build_react_prompt(question, history="", tool_descriptions=None) -> str`**: Builds the full prompt passed to the LLM at each step.

### `src/trace_logger.py`
- **`TraceStep`**: Dataclass storing `step`, `thought`, `action`, `action_input`, `observation`, `raw_response`, `error`, and `duration_seconds`.
- **`TraceLogger`**:
  - Tracks `run_id`, `question`, `model`, `max_steps`, `status`, `final_answer`, `started_at`, `finished_at`, `duration_seconds`, and `steps`.
  - `log_step(...)` appends a `TraceStep`.
  - `finish(status, final_answer=None)` finalizes the run metadata.
  - `to_dict()` returns a JSON-serializable dictionary.
  - `save(path=None)` writes formatted UTF-8 JSON (`ensure_ascii=False`) to `traces/trace_<timestamp>_<run_id>.json` by default.

### `src/config.py`
Added ReAct controller defaults:
- `AGENT_MAX_STEPS: int = 8`
- `AGENT_DEFAULT_MODEL: str = "llama3"`
- `AGENT_TEMPERATURE: float = 0.0`
- `AGENT_PAGE_MAX_CHARS: int = 3000`
- `AGENT_TRACE_DIR: str = "traces"`

### `src/agent.py`
- **`AgentResult`**: Frozen dataclass containing `question`, `answer`, `status`, `steps_taken`, `trace`, and `trace_path`.
- **`ReActController`**:
  - Enforces `max_steps=8` (configurable, must be `>= 1`).
  - Uses `ollama.chat` by default (lazy-imported) or a custom `llm_fn(prompt: str) -> str`.
  - Uses `ToolRegistry` (defaulting to `create_default_registry()`).
  - Feeds `ActionParsingError`, `ToolNotFoundError`, and `ToolExecutionError` back to the LLM as `Observation:` messages so the agent can recover on subsequent steps.
  - Stops with `status="max_steps_reached"` and `answer="Max steps reached."` if the step limit is reached.
  - Saves the JSON trace via `TraceLogger` when `save_trace=True`.
- **`react(question, ...)`**: Convenience function wrapping `ReActController(...).run(question)`.

---

## 3. Usage Example

```python
from src.agent import react

result = react("What is the capital of Algeria?")
print(result.status)       # "success" or "max_steps_reached"
print(result.answer)       # Final answer string
print(result.steps_taken)  # Number of steps executed (<= 8)
print(result.trace_path)   # Path to saved JSON trace
```

---

## 4. Verification

Unit tests in `tests/test_agent.py`:

```bash
python3 -m pytest tests/test_agent.py -v
```

- **Result**: `14 passed` (covering `parse_action`, `parse_step`, `ToolRegistry`, `TraceLogger`, multi-step `ReActController` runs with mocked LLM/tools, the `max_steps=8` guard, and error recovery).
