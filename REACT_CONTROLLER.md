# ReAct Controller, Prompt Parser, Tool Registry & JSON Trace Logger

This document explains everything implemented and updated for the **ReAct Agent with Tools for Web Research (Project 4)** controller pipeline.

---

## 1. Big Picture: How the ReAct Loop Works

When you call `react(question)` (or `ReActController().run(question)`), the agent runs an iterative **Thought → Action → Observation** loop:

1. **Build Prompt** (`src/prompts.py`): Combines the system instructions, available tool descriptions from the registry, the user's `question`, and the `history` of previous steps.
2. **Call LLM** (`src/agent.py`): Sends the prompt to the LLM (`ollama.chat` by default, or any custom `llm_fn`).
3. **Parse Output** (`src/action_parser.py`): Extracts `Thought`, `Action`, and `Action Input` (or `Final Answer`).
4. **Execute or Finish**:
   - If the action is `Finish` (or `Final Answer:`), stop and return the answer.
   - Otherwise, run the tool via `ToolRegistry` (`src/tools/registry.py`), get the `Observation`, append it to `history`, and repeat.
5. **Guard & Log**:
   - Stops automatically after **`max_steps=8`** (`src/config.py`) to prevent infinite loops.
   - Records every step and saves a **JSON trace** (`src/trace_logger.py`).

---

## 2. Files Added & Modified

| File | Status | Purpose |
|---|---|---|
| `src/action_parser.py` | Added & updated | Parses `Thought:`, `Action:`, `Action Input:`, `tool(arg)`, and `Final Answer:` from LLM outputs. |
| `src/tools/registry.py` | Implemented | Registers tools, formats prompt descriptions, and dispatches tool calls safely. |
| `src/prompts.py` | Implemented | Defines `REACT_SYSTEM_PROMPT` and `build_react_prompt(...)`. |
| `src/trace_logger.py` | Added | Records step-by-step ReAct execution traces and saves them as UTF-8 JSON files. |
| `src/agent.py` | Updated | Implements `ReActController`, `AgentResult`, and `react(...)` with a `max_steps=8` guard. |
| `src/config.py` | Updated | Adds agent controller configuration constants (`AGENT_MAX_STEPS`, `AGENT_DEFAULT_MODEL`, etc.). |
| `tests/test_agent.py` | Added | Unit tests for the parser, registry, trace logger, and ReAct controller (14 tests). |
| `REACT_CONTROLLER.md` | Added | Documentation of all implemented components and test results. |

---

## 3. File-by-File Breakdown

### A. Action & Thought Parser — `src/action_parser.py`
- **`ActionParsingError`**: Raised when the LLM output is not a string, is empty, or doesn't match any valid ReAct format.
- **`parse_thought(response: str) -> str`**: Extracts the `Thought:` text so it can be logged in the JSON trace.
- **`parse_action(response: str) -> dict[str, str]`**: Extracts `{"action": ..., "action_input": ...}` and supports three formats:
  1. Standard ReAct: `Action: search` + `Action Input: Algeria GDP`
  2. Function-call style (from Project 4): `Action: search("Algeria GDP")`
  3. Final answer termination: `Final Answer: ...` or `Action: Finish` + `Action Input: ...`
- **`parse_step(response: str) -> ParsedStep`**: Combines `parse_thought` and `parse_action` into a `ParsedStep(thought, action, action_input)` dataclass.

### B. Tool Registry — `src/tools/registry.py`
- **`ToolRegistryError`**, **`ToolNotFoundError`**, **`ToolExecutionError`**: Structured registry exceptions.
- **`ToolSpec`**: Frozen dataclass storing `name`, `fn`, `description`, and `arg_name`.
- **`ToolRegistry`**:
  - `register(name, fn, description="", arg_name="input")`
  - `unregister(name)`
  - `has(name)` / `get(name)`
  - `execute(name, action_input) -> str`: Calls the tool and converts `dict`/`list` results into JSON strings (`_format_observation`) so the LLM can read them as text.
  - `list_tools()` / `format_descriptions()`: Generates `- tool(arg): description` lines injected into the system prompt.
- **`create_default_registry()`**: Creates a `ToolRegistry` and auto-registers `search`, `read`, and `calc` when those modules are available.

### C. Prompt Template — `src/prompts.py`
- **`DEFAULT_TOOL_DESCRIPTIONS`**: Default bullet list for `search(query)`, `read(url)`, and `calc(expression)`.
- **`REACT_SYSTEM_PROMPT`**: Instructs the LLM to reason step-by-step using `Thought`, `Action`, `Action Input`, `Observation`, and `Final Answer`.
- **`build_react_prompt(question, history="", tool_descriptions=None) -> str`**: Fills in the tool descriptions, question, and accumulated step history for each LLM call.

### D. JSON Trace Logger — `src/trace_logger.py`
- **`TraceStep`**: Stores one step's `step`, `thought`, `action`, `action_input`, `observation`, `raw_response`, `error`, and `duration_seconds`.
- **`TraceLogger`**:
  - Tracks `run_id`, `question`, `model`, `max_steps`, `status` (`"success"`, `"max_steps_reached"`, or `"error"`), `final_answer`, `started_at`, `finished_at`, `duration_seconds`, and `steps`.
  - `log_step(...)` appends a `TraceStep`.
  - `finish(status, final_answer=None)` finalizes the run metadata.
  - `to_dict()` returns a JSON-serializable dictionary.
  - `save(path=None)` writes formatted UTF-8 JSON (`ensure_ascii=False`, so Arabic text is preserved) into `traces/trace_<timestamp>_<run_id>.json` by default.

### E. Configuration — `src/config.py`
Added ReAct controller constants matching the Project 4 specification:
- `AGENT_MAX_STEPS: int = 8`
- `AGENT_DEFAULT_MODEL: str = "llama3"`
- `AGENT_TEMPERATURE: float = 0.0`
- `AGENT_PAGE_MAX_CHARS: int = 3000`
- `AGENT_TRACE_DIR: str = "traces"`

### F. ReAct Controller — `src/agent.py`
- **`AgentResult`**: Frozen dataclass containing `question`, `answer`, `status`, `steps_taken`, `trace`, and `trace_path`.
- **`ReActController`**:
  - Enforces `max_steps=8` (validated to be `>= 1`).
  - Accepts an optional `llm_fn` (for testing or swapping models/providers) and defaults to `_default_ollama_llm` (`ollama.chat` with `temperature=0.0`).
  - **Graceful error recovery**: If the LLM outputs invalid syntax (`ActionParsingError`), calls an unknown tool (`ToolNotFoundError`), or a tool fails (`ToolExecutionError`), the controller feeds the error back as an `Observation:` so the LLM can recover on the next step.
  - Stops with `status="max_steps_reached"` and `answer="Max steps reached."` if the step limit is reached.
  - Saves the JSON trace via `TraceLogger` when `save_trace=True`.
- **`react(question, ...)`**: Convenience function wrapping `ReActController(...).run(question)`.

---

## 4. Usage Example

```python
from src.agent import react

result = react("What is the capital of Algeria?")
print(result.status)       # "success" or "max_steps_reached"
print(result.answer)       # Final answer string
print(result.steps_taken)  # Number of steps executed (<= 8)
print(result.trace_path)   # Path to saved JSON trace
```

---

## 5. Verification

Unit tests in `tests/test_agent.py`:

```bash
python3 -m pytest tests/test_agent.py -v
```

- **Result**: `14 passed` (covering `parse_action`, `parse_step`, `ToolRegistry`, `TraceLogger`, multi-step `ReActController` runs with mocked LLM/tools, the `max_steps=8` guard, and error recovery).
