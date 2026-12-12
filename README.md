---
title: ReAct-Agent-TWR
emoji: 🔍
colorFrom: red
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

# ReAct-Agent-TWR

**ReAct-Agent-TWR** is a Python **ReAct (Reason + Act)** web research agent built to answer multi-step factual and computational questions by combining LLM reasoning with external tools.

- **Hugging Face Space**: [huggingface.co/spaces/Saakhr/ReAct-Agent-TWR](https://huggingface.co/spaces/Saakhr/ReAct-Agent-TWR) ([static holding page](https://saakhr-react-agent-twr.static.hf.space) while awaiting [Academic Community Grant approval](https://huggingface.co/spaces/Saakhr/ReAct-Agent-TWR/discussions/1) for Gradio/ZeroGPU compute)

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
├── requirements.txt          # Pinned Python dependencies
├── .env.example              # Environment variable template (Ollama / OpenRouter)
├── .gitignore                # Ignored caches, .venv/, .env, traces/
├── data/
│   └── questions.csv         # 30-question benchmark dataset
├── src/
│   ├── main.py               # CLI & interactive REPL with live terminal streaming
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
│       ├── run_eval.py       # Automated 30-question runner, resume & CSV/JSON output
│       └── metrics.py        # Token F1, normalization, verification & error taxonomy
├── reports/
│   ├── evaluation_report.md  # Side-by-side manual verification & error analysis report
│   └── results/              # Verified raw CSVs, JSON summaries & comparison metrics
└── tests/
    ├── test_tools.py         # 59 Search Tool unit tests
    ├── test_read.py          # 66 Read Tool unit & integration tests
    ├── test_calc.py          # 66 Calculator, Registry & integration tests
    ├── test_agent.py         # 55 Controller, Parser, Prompt & TraceLogger tests
    ├── test_main.py          # 17 CLI, config & OpenRouter client tests
    └── test_eval.py          # 6 Evaluation metrics & runner tests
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

Core dependencies in `requirements.txt` (pinned exact versions):
- `ddgs==9.16.1` (DuckDuckGo search)
- `requests==2.34.2` (HTTP fetching for `read`)
- `beautifulsoup4==4.15.0` (HTML extraction for `read`)
- `ollama==0.6.4` (local Ollama backend)
- `openai==3.61.0` (OpenAI-compatible client used for OpenRouter)
- `python-dotenv==1.2.4` (`.env` configuration loading)
- `gradio==6.33.0` (Gradio web interface in `src/app.py`)
- `pytest==9.2.0` (unit and integration testing)

For local runs with Ollama (`AGENT_DEFAULT_MODEL = "llama3"`), ensure an Ollama server is running with `llama3` pulled. For OpenRouter runs, copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, and pass `--provider openrouter` (or set `REACT_PROVIDER=openrouter`).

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
```bash
# CLI single-question run with live Thought / Action / Observation streaming (Ollama default)
python -m src.main "What is (25 * 4) + 17?"

# CLI run using OpenRouter (reads OPENROUTER_API_KEY / OPENROUTER_MODEL from .env)
python -m src.main --provider openrouter "What is (25 * 4) + 17?"

# Interactive REPL mode
python -m src.main
```

### Run the Web UI (Gradio)
```bash
# Launch the Gradio web interface (opens on http://127.0.0.1:7860)
python -m src.app

# Or run directly:
python src/app.py

# Optional: override the default port (7860)
GRADIO_SERVER_PORT=7861 python -m src.app
```
Once launched, open `http://127.0.0.1:7860` in your browser. You can switch between `ollama` and `openrouter` providers, select or enter a model, and adjust `max_steps` and `temperature` from the sidebar.

### Deployed on Hugging Face Spaces
This project is deployed on Hugging Face Spaces at [huggingface.co/spaces/Saakhr/ReAct-Agent-TWR](https://huggingface.co/spaces/Saakhr/ReAct-Agent-TWR) (currently serving a [static holding page](https://saakhr-react-agent-twr.static.hf.space) while awaiting Academic Community Grant approval in [Discussion #1](https://huggingface.co/spaces/Saakhr/ReAct-Agent-TWR/discussions/1) to enable the Gradio/ZeroGPU runtime).

The repository includes [`app.py`](app.py) and Hugging Face Spaces YAML metadata at the top of this README (`sdk: gradio`, `sdk_version: 6.33.0`, `app_file: app.py`). When `SPACE_ID` is present, [`src/app.py`](src/app.py) automatically binds `0.0.0.0` and defaults to `openrouter`. Set `OPENROUTER_API_KEY` in Space **Settings → Variables and secrets** (or enter a key in the sidebar).

Or from Python:
```python
from src.agent import react

result = react("What is (25 * 4) + 17?")
print(result.status, "->", result.answer)
```

### Run Tests
```bash
python -m pytest -v
```

### Run Automated Benchmark Evaluation
```bash
# Run all 30 questions in data/questions.csv using Ollama (ReAct)
python -m src.evaluation.run_eval --provider ollama --model llama3 --run-tag ollama_llama3

# Run via OpenRouter (supports incremental checkpointing & automatic resume)
python -m src.evaluation.run_eval --provider openrouter --run-tag openrouter_eval --delay 1.5

# Run no-tools Vanilla baseline (--mode vanilla)
python -m src.evaluation.run_eval --mode vanilla --provider openrouter --model nvidia/nemotron-3.5-lightning:free --run-tag vanilla_openrouter_nemotron_lightning --delay 1.5
```

- **Latest Results (`30/30` Verified ReAct vs. Vanilla)**:
  - **Ollama `llama3`**: ReAct **`11/30` (`36.67%`)** vs. Vanilla **`1/30` (`3.33%`)** (`+33.34 pp` lift).
  - **OpenRouter `nvidia/nemotron-3.5-lightning:free`**: ReAct **`20/30` (`66.67%`)** vs. Vanilla **`2/30` (`6.67%`)** (`+60.00 pp` lift).
  - Full question-by-question verification and error taxonomy are documented in [`reports/evaluation_report.md`](reports/evaluation_report.md).

---

## Known Limitations

- Free OpenRouter accounts without purchased credits (`< $10`) are limited to `50` free-model requests/day (`free-models-per-day`), and popular free models (e.g., `google/gemma-4-26b-a4b-it:free`) can return upstream `HTTP 429` shared-pool throttling.
- `search` depends on third-party search engines (`ddgs`), which may throttle or return `202` depending on network/IP.
- `read` uses `requests` after `socket.getaddrinfo()`, so DNS rebinding between check and TCP connect (TOCTOU) is a documented limitation.
- `calc` supports standard arithmetic operators only (no scientific functions or calendar/date arithmetic such as `"September 14 - June 16"`).

---

## Detailed Documentation

- [REACT_CONTROLLER.md](REACT_CONTROLLER.md) — Controller loop, parser, prompts, and JSON trace logger
- [reports/evaluation_report.md](reports/evaluation_report.md) — 30-question benchmark results, manual verification, and error taxonomy
- [ISSUES_AND_FIXES.md](ISSUES_AND_FIXES.md) — Issues encountered across Ollama (`llama3`), OpenRouter, tools, and parser/controller fixes
- [TOOL_REGISTRY.md](TOOL_REGISTRY.md) — Tool registration, `ToolSpec`, dispatch, serialization, and error handling
- [SEARCH_TOOL.md](SEARCH_TOOL.md) — DuckDuckGo web search tool
- [READ_TOOL.md](READ_TOOL.md) — Web page reader, HTML extraction, and SSRF protection
- [CALC_TOOL.md](CALC_TOOL.md) — Safe AST calculator, limits, and security model
- [TESTING.md](TESTING.md) — Test suite structure, commands, and results
