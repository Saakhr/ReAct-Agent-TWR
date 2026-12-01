# ReAct Agent - Tool Registry (`src/tools/registry.py`)

## 1. What the Tool Registry Is & Why It Exists

The **Tool Registry** (`src/tools/registry.py`) is the central dispatch layer between the **ReAct Controller** (`src/agent.py`) and the agent's tools (`search`, `read`, `calc`).

Instead of hardcoding `if action == "search": ... elif action == "read": ...` inside `ReActController`, the registry:
- Stores available tools in one place.
- Generates formatted tool descriptions for the LLM prompt.
- Validates tool names and executes the requested tool with its string argument.
- Converts tool return values (like `dict` and `list`) into JSON string observations.
- Wraps tool failures in a consistent exception (`ToolExecutionError`).

> **Important architectural distinction:** The Registry **dispatches** whichever tool the Agent/LLM requests. It does **not** independently decide which tool is best for a question—that reasoning is performed by the LLM inside the ReAct loop.

---

## 2. Core Components

### Exception Hierarchy
- **`ToolRegistryError(Exception)`**: Base exception for all registry errors.
- **`ToolNotFoundError(ToolRegistryError)`**: Raised by `get()` / `execute()` when a requested tool name is not registered.
- **`ToolExecutionError(ToolRegistryError)`**: Raised by `execute()` when the tool function raises an exception or returns a value that cannot be JSON-serialized.

### `ToolSpec`
A frozen dataclass (`@dataclass(frozen=True)`) holding the metadata for one registered tool:
- `name: str` — Tool identifier used by the LLM (e.g., `"calc"`).
- `fn: Callable[[str], Any]` — Python function invoked when the tool is executed.
- `description: str = ""` — Human-readable summary shown in the system prompt.
- `arg_name: str = "input"` — Parameter name shown in the prompt (e.g., `"expression"`).

Because `ToolSpec` is frozen, callers reading it via `get()` or `list_tools()` cannot mutate the registered metadata.

---

## 3. `ToolRegistry` Public Methods

| Method | Signature | Behavior |
|---|---|---|
| `register` | `register(name, fn, description="", arg_name="input") -> None` | Validates `name` is a non-empty `str` (`ValueError` otherwise) and `fn` is callable (`TypeError` otherwise). Strips `name` and registers or **replaces** an existing tool with the same name. |
| `unregister` | `unregister(name) -> None` | Removes `name` if present; does nothing if `name` is not registered. |
| `has` | `has(name) -> bool` | Returns `True` if `name` is registered (case-sensitive exact match). |
| `get` | `get(name) -> ToolSpec` | Returns the `ToolSpec` for `name`, or raises `ToolNotFoundError` listing available tools. |
| `execute` | `execute(name, action_input) -> str` | Looks up `name`, calls `spec.fn(action_input)`, and converts the output via `_format_observation()`. Wraps tool exceptions and JSON serialization errors in `ToolExecutionError`. |
| `list_tools` | `list_tools() -> list[ToolSpec]` | Returns a shallow list copy of all registered `ToolSpec` objects in insertion order. |
| `format_descriptions` | `format_descriptions() -> str` | Formats tools as `- name(arg_name): description` lines for `build_react_prompt()`. Returns `"- (no tools registered)"` when empty. |

### How Results Become Observations (`_format_observation`)
- `None` → `""`
- `str` → returned as-is
- `dict` or `list` → `json.dumps(result, ensure_ascii=False)` (preserves Arabic and Unicode characters)
- Any other type (`int`, `float`, `bool`, etc.) → `str(result)`
- Non-JSON-serializable `dict`/`list` (e.g., containing a `set` or custom object) → raises `ToolExecutionError` inside `execute()`.

### Duplicate Registrations & Unknown Tools
- **Duplicate registration**: Intentionally **replaces** the existing `ToolSpec` for that name (useful for overriding tools in tests).
- **Unknown tool**: `get()` and `execute()` raise `ToolNotFoundError`. In `ReActController.run()`, this is caught and returned to the LLM as `Observation: Error: Unknown tool ...` so the LLM can recover on the next step.

---

## 4. Default Registry (`create_default_registry`)

`create_default_registry()` creates a `ToolRegistry` and registers the three project tools (each wrapped in `try ... except ImportError` so missing optional modules do not break startup):

| Tool Name | Function | `arg_name` | Prompt Description |
|---|---|---|---|
| `search` | `src.tools.search.search` | `query` | `returns top-3 web results` |
| `read` | `src.tools.read.read` | `url` | `reads a public web page URL and returns extracted text (truncated)` |
| `calc` | `src.tools.calc.calc` | `expression` | `evaluates a math expression` |

---

## 5. Usage Examples

```python
from src.tools.registry import ToolRegistry, create_default_registry

# 1. Default registry with search, read, and calc
registry = create_default_registry()
print(registry.format_descriptions())
obs = registry.execute("calc", "(10 + 5) * 4")
print(obs)  # '{"success": true, "expression": "(10 + 5) * 4", "result": 60, "error": null}'

# 2. Custom registry
custom = ToolRegistry()
custom.register("echo", lambda text: {"echo": text}, description="echoes input", arg_name="text")
print(custom.list_tools())
print(custom.execute("echo", "hello"))  # '{"echo": "hello"}'
```

---

## 6. Tests Covering the Registry

Registry behavior is verified in both [`tests/test_agent.py`](tests/test_agent.py) and [`tests/test_calc.py`](tests/test_calc.py) (`TestRegistryAudit`):
- Registering, listing, duplicate replacement, and unregistering (existing and unknown tools).
- Rejecting invalid names (`""`, `"   "`, `None`, `123`) and non-callable functions.
- Unknown tool lookup (`ToolNotFoundError`) and empty-registry `format_descriptions()`.
- Wrapping tool exceptions and non-JSON-serializable outputs in `ToolExecutionError`.
- Serializing `dict`, `list`, `int`, `None`, and Arabic/Unicode text.
- Verifying `create_default_registry()` registers `search`, `read`, and `calc` and integrates with `ReActController`.
