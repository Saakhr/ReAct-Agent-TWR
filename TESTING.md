# Testing Guide (`tests/`)

All automated tests use `pytest` with `unittest.mock`, `MagicMock`, and `monkeypatch` so the entire suite runs deterministically without live internet access or a running Ollama server.

---

## Running Tests

### Complete Test Suite
```bash
python -m pytest -v
```

### Individual Components
```bash
# Search Tool
python -m pytest tests/test_tools.py -v

# Web Read Tool
python -m pytest tests/test_read.py -v

# Calculator Tool & ToolRegistry Audit
python -m pytest tests/test_calc.py -v

# ReAct Controller, Parser, Registry & TraceLogger
python -m pytest tests/test_agent.py -v

# Only Registry tests across both test files
python -m pytest tests/test_calc.py -k "Registry" -v
```

---

## Test Modules & Coverage

| Test File | Tests | Scope |
|---|---|---|
| [`tests/test_tools.py`](tests/test_tools.py) | 58 | `search()` result counts, schema, Arabic/Unicode queries, control-char rejection, config validation, deduplication, error mapping, exponential backoff, `retry_after`, and logging. |
| [`tests/test_read.py`](tests/test_read.py) | 64 | `read()` URL validation, SSRF IP/hostname/redirect blocking, HTTP/TLS/timeout/retry handling, Content-Type & size limits, HTML extraction, Arabic/Unicode text cleaning, word-boundary truncation, and Search→Read agent integration. |
| [`tests/test_calc.py`](tests/test_calc.py) | 66 | `calc()` arithmetic & precedence, decimal behavior, AST security/injection rejection (`__import__`, `open`, `__class__`, `lambda`, comprehensions), division/power errors, length/node/depth/exponent/magnitude limits, `ToolRegistry` audit, and ReAct math integration. |
| [`tests/test_agent.py`](tests/test_agent.py) | 14 | `parse_action`/`parse_step`, `ToolRegistry` basics, `TraceLogger` JSON output, `ReActController` multi-step runs, `max_steps=8` guard, and error recovery. |

---

## Verified Test Result

Command executed:
```bash
.\.venv\Scripts\python.exe -m pytest -v
```
- **Total:** **202 passed, 0 failed, 0 skipped** (in `1.41s`).
- *(Note: Passing unit tests verify logic under mocked DNS, HTTP, `ddgs`, and LLM responses; they do not prove live network availability or eliminate OS-level DNS rebinding TOCTOU.)*
