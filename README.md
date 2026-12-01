# ReAct-Agent-TWR

**ReAct-Agent-TWR** is a Python **ReAct (Reason + Act)** web research agent built to answer multi-step factual and computational questions by combining LLM reasoning with external tools.

---

## What ReAct Means & Problem Solved

Standard LLMs cannot verify live facts, read external web pages, or reliably perform exact arithmetic on their own. **ReAct (Reason + Act)** solves this by running an iterative **Thought → Action → Observation** loop:

1. **Thought**: The LLM reasons about what information is missing.
2. **Action**: The LLM requests a tool (`search`, `read`, or `calc`) with an argument.
3. **Observation**: The system executes the tool and feeds the result back to the LLM until it can produce a `Final Answer`.

---

## Main Features & Architecture

- **ReAct Controller** (`src/agent.py`): Orchestrates the Thought → Action → Observation loop (`max_steps=8`), handles error recovery, and saves JSON execution traces.
- **Action Parser** (`src/action_parser.py`): Extracts `Thought`, `Action`, `Action Input`, `tool(arg)`, and `Final Answer` from LLM responses.
- **Tool Registry** (`src/tools/registry.py`): Central dispatcher that registers tools, generates prompt descriptions, runs tools, and serializes results into observations.
- **Three Core Tools**:
  - **`search`** (`src/tools/search.py`): Synchronous DuckDuckGo web search via `ddgs` with query validation and bounded retries.
  - **`read`** (`src/tools/read.py`): Safe web page reader with URL validation, SSRF protections, streaming byte limits, and BeautifulSoup HTML extraction.
  - **`calc`** (`src/tools/calc.py`): Safe AST-based mathematical evaluator (no `eval()`/`exec()`) with complexity and magnitude guards.
- **Trace Logger** (`src/trace_logger.py`): Saves step-by-step UTF-8 JSON traces to `traces/`.

```text
User Question ─▶ ReActController ─▶ Prompt (prompts.py) ─▶ LLM (Ollama / llm_fn)
                      ▲                                            │
                      │                                            ▼
               Observation ◀── ToolRegistry (registry.py) ◀── ActionParser
                                  ├── search (search.py)
                                  ├── read   (read.py)
                                  └── calc   (calc.py)
```

---

## Project Folder Structure

```text
ReAct-Agent-TWR/
├── README.md                 # Main project overview and entry point
├── REACT_CONTROLLER.md       # ReAct loop, parser, prompt, and trace logger docs
├── TOOL_REGISTRY.md          # ToolRegistry, ToolSpec, and dispatch docs
├── SEARCH_TOOL.md            # Web Search Tool docs
├── READ_TOOL.md              # Web Read Tool & SSRF protection docs
├── CALC_TOOL.md              # AST Calculator Tool docs
├── TESTING.md                # Test suite guide and verified results
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template (currently empty)
├── .gitignore                # Ignored caches, .venv/, .env, traces/
├── data/
│   └── questions.csv         # 30-question benchmark dataset
├── src/
│   ├── main.py               # CLI entry point (placeholder, not yet implemented)
│   ├── config.py             # Central configuration constants
│   ├── agent.py              # ReActController, AgentResult, react()
│   ├── prompts.py            # REACT_SYSTEM_PROMPT, build_react_prompt()
│   ├── action_parser.py      # parse_thought(), parse_action(), parse_step()
│   ├── trace_logger.py       # TraceLogger, TraceStep
│   ├── tools/
│   │   ├── registry.py       # ToolRegistry, ToolSpec, create_default_registry()
│   │   ├── search.py         # DuckDuckGo search tool
│   │   ├── read.py           # SSRF-safe web page reader tool
│   │   └── calc.py           # Safe AST calculator tool
│   └── evaluation/
│       ├── run_eval.py       # Evaluation runner (placeholder, not yet implemented)
│       └── metrics.py        # Evaluation metrics (placeholder, not yet implemented)
└── tests/
    ├── test_tools.py         # 58 Search Tool unit tests
    ├── test_read.py          # 64 Read Tool unit & integration tests
    ├── test_calc.py          # 66 Calculator, Registry & integration tests
    └── test_agent.py         # 14 Controller, Parser, Registry & TraceLogger tests
```

---

## Installation & Environment Setup

Requires **Python 3.11+**.

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Install project dependencies:
pip install -r requirements.txt
```

Core dependencies in `requirements.txt`:
- `ddgs>=9.16.1,<10.0.0` (DuckDuckGo search)
- `requests>=2.34.2,<3.0.0` (HTTP fetching for `read`)
- `beautifulsoup4>=4.15.0,<5.0.0` (HTML extraction for `read`)
- `pytest>=8.4.1,<10.0.0` (unit and integration testing)

For live LLM runs with the default Ollama backend (`AGENT_DEFAULT_MODEL = "llama3"`), install `ollama` (`pip install ollama`) and ensure a local Ollama server is running with `llama3` pulled.

---

## Configuration & Running

All settings live in [`src/config.py`](src/config.py) (`SEARCH_*`, `AGENT_*`, `READ_*`, `CALC_*`).

### Run Individual Tools
```python
from src.tools.search import search
from src.tools.read import read
from src.tools.calc import calc

results = search("ReAct AI agents")
page = read("https://example.com")
math_res = calc("(10 + 5) * 4")  # {'success': True, 'expression': '(10 + 5) * 4', 'result': 60, 'error': None}
```

### Run the ReAct Agent
```python
from src.agent import react

result = react("What is (25 * 4) + 17?")
print(result.status, "->", result.answer)
```

### Run Tests
```bash
python -m pytest -v
```
*(All **202 tests** pass using mocked network, DNS, and LLM calls; see [TESTING.md](TESTING.md).)*

### Evaluation Status
`src/main.py`, `src/evaluation/run_eval.py`, and `src/evaluation/metrics.py` are currently empty placeholders; automated evaluation over `data/questions.csv` is not yet implemented.

---

## Known Limitations

- `src/main.py` and `src/evaluation/` are not implemented yet.
- `search` depends on third-party search engines (`ddgs`), which may throttle or return `202` depending on network/IP.
- `read` uses `requests` after `socket.getaddrinfo()`, so DNS rebinding between check and TCP connect (TOCTOU) is a documented limitation.
- `calc` supports standard arithmetic operators only (no scientific functions like `sin`/`sqrt`) and uses IEEE-754 floats.

---

## Detailed Documentation

- [REACT_CONTROLLER.md](REACT_CONTROLLER.md) — Controller loop, parser, prompts, and JSON trace logger
- [TOOL_REGISTRY.md](TOOL_REGISTRY.md) — Tool registration, `ToolSpec`, dispatch, serialization, and error handling
- [SEARCH_TOOL.md](SEARCH_TOOL.md) — DuckDuckGo web search tool
- [READ_TOOL.md](READ_TOOL.md) — Web page reader, HTML extraction, and SSRF protection
- [CALC_TOOL.md](CALC_TOOL.md) — Safe AST calculator, limits, and security model
- [TESTING.md](TESTING.md) — Test suite structure, commands, and results
