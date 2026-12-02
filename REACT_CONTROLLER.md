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
| `tests/test_agent.py` | Added | Unit tests for the parser, registry, trace logger, and ReAct controller. |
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
ReAct controller and provider constants:
- `AGENT_MAX_STEPS: int = 8`
- `AGENT_DEFAULT_MODEL: str = "llama3:8b"`
- `AGENT_TEMPERATURE: float = 0.0`
- `AGENT_PAGE_MAX_CHARS: int = 3000`
- `AGENT_TRACE_DIR: str = "traces"`
- `AGENT_STOP_SEQUENCES: tuple[str, ...] = ("Observation:",)`
- `AGENT_OLLAMA_NUM_CTX: int = 16384`

### F. ReAct Controller — `src/agent.py`
- **`AgentResult`**: Frozen dataclass containing `question`, `answer`, `status`, `steps_taken`, `trace`, and `trace_path`.
- **`detect_ollama_model(preferred=config.AGENT_DEFAULT_MODEL)`**: Inspects `ollama.list()` and selects exact, tagged, prefix-matched, or non-embedding installed Ollama models, falling back to `preferred` when offline.
- **`ReActController`**:
  - Enforces `max_steps=8` (validated to be a positive non-bool `int`).
  - Accepts an optional `llm_fn` (for testing or swapping models/providers) and defaults to `_default_ollama_llm` (`ollama.chat` with `temperature=0.0`, `stop=["Observation:"]`, `num_ctx=16384`, and `system`/`user` splitting at `=== TASK ===`).
  - **Pre-execution guards**: Blocks literal placeholder inputs (`"query"`, `"url"`, `"expression"`) via `_check_placeholder_input()` and identical repeated `(action, normalized_input)` calls within a run, feeding corrective errors back as `Observation:`.
  - **Graceful error recovery**: If the LLM outputs invalid syntax (`ActionParsingError`), calls an unknown tool (`ToolNotFoundError`), or a tool fails (`ToolExecutionError` or JSON `{"success": false}`), the controller feeds the error back as an `Observation:` so the LLM can recover on the next step.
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

Run the full automated suite (or `tests/test_agent.py` alone):

```bash
.venv/bin/python -m pytest -v
```

- **Result**: `258 passed` across the repository (`tests/test_agent.py`, `tests/test_main.py`, `tests/test_calc.py`, `tests/test_read.py`, `tests/test_tools.py`), using mocked DNS, HTTP, `ddgs`, `ollama`, and `openai` calls.

---

## 6. Live Ollama (`llama3`) Issues & Fixes

During live end-to-end testing with local Ollama (`llama3:8b-instruct-q3_K_S` and `llama3:latest` / `llama3:8b`), several failure modes surfaced that did not appear in mocked unit tests:

| Issue Observed | Root Cause | Fix Implemented | Files Changed |
|---|---|---|---|
| **Installed model not detected** | `AGENT_DEFAULT_MODEL` defaulted to a single un-tagged string and CLI ignored `OLLAMA_MODEL` / `ollama.list()`, failing when only tagged variants (e.g. `llama3:8b-instruct-q3_K_S` or `llama3:latest`) were pulled. | Added `detect_ollama_model()` to query `ollama.list()` (matching exact, `:latest`, `:tag` prefix, or first non-embedding model) and added `OLLAMA_MODEL` support in `resolve_model_name()`. | `src/agent.py`, `src/main.py`, `.env.example` |
| **Literal placeholder inputs (`Action Input: query` / `url`)** | Quantized 8B models copied parameter names from `- search(query)` / `- read(url)` because the prompt lacked concrete examples and allowed raw placeholders through. | Added few-shot examples + explicit rules in `REACT_SYSTEM_PROMPT`, plus `_check_placeholder_input()` in `ReActController.run()` returning a corrective `Observation:`. | `src/prompts.py`, `src/agent.py` |
| **Repeated identical tool calls until `max_steps=8`** | Without duplicate tracking, 8B models repeated identical `search` or truncated `read` calls across steps even after retrieving the page. | Added per-run `executed_calls` tracking (`_normalize_tool_input()`) in `ReActController.run()` that blocks exact duplicates and returns an error `Observation:`. | `src/agent.py`, `src/prompts.py` |
| **Context window truncation on multi-step runs** | Omitting `num_ctx` left Ollama at its smaller default runtime context window, truncating system rules and early `Observation:` steps once 3,000-char `read` outputs accumulated. | Added `AGENT_OLLAMA_NUM_CTX = 16384` and forwarded `num_ctx` in `_default_ollama_llm()` `options` (validated as a positive `int`). | `src/config.py`, `src/agent.py` |
| **Example bleed, negative-rule priming, & greeting failures (`hello`)** | Combining instructions, examples, and `Question:` in a single `user` message caused `llama3:8b` to either continue the `Lyon vs Nice` example on `Question: hello` or treat `"hello"` as a placeholder and invent `Action: none` / `Action Input: None` (primed by negative examples in the prompt). | Added a `=== TASK ===` separator, replaced negative `"Action: final answer"` / `"Action Input: None"` examples with a direct-reply `Example 1` (`hi` → `Final Answer:`), and updated `_default_ollama_llm()` to split `=== TASK ===` into `role: "system"` and `role: "user"` messages. | `src/prompts.py`, `src/agent.py` |
| **Trailing commentary breaking `read()` URLs** | `llama3` occasionally appended `\n\nPlease wait for the results...` after `Action Input: https://...`, failing URL validation (`URL contains invalid control characters`). | Truncated unquoted `Action Input:` at the first blank line (`\n\s*\n`) in `parse_action()` while keeping multiline quoted inputs intact. | `src/action_parser.py` |
| **3-bit quantization (`q3_K_S`) loop degradation** | `llama3:8b-instruct-q3_K_S` (`3.7 GB`) repeatedly failed to transition to `Final Answer:` even when the answer was already in `Observation:` and duplicate-call feedback told it to finish. | Pulled standard `llama3:latest` (`Q4_0`, `4.7 GB`). | Environment / Ollama |

### Live Verification After Fixes (`llama3:8b` / `llama3:latest`)
- **Greeting / direct reply** (`"hello"`): `status=success`, `steps=1/8`, `elapsed=7.58s` → `"Hello! What would you like me to research or calculate?"`
- **Factual web search** (`"On what exact date was Python 3.15.0 officially released?"`): `status=success`, `steps=2/8`, `elapsed=16.81s` → `"Python 3.15.0 was officially released on October 9, 2026."`
- **Remaining caveat**: Live `ddgs` queries can intermittently return `[]`; when that happens on post-2024 facts, `llama3` (2024 cutoff) may pivot queries to older versions unless the search returns results.
