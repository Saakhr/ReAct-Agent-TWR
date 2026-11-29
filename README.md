# ReAct-Agent-TWR

A ReAct (Reason + Act) agent with tools for web research, built around an iterative **Thought → Action → Observation** loop (`src/agent.py`), prompt and action parsing (`src/prompts.py`, `src/action_parser.py`), a tool registry (`src/tools/registry.py`), web search (`src/tools/search.py`), and JSON trace logging (`src/trace_logger.py`).

## Documentation

- [REACT_CONTROLLER.md](REACT_CONTROLLER.md) — ReAct controller loop, parser, tool registry, and trace logger
- [SEARCH_TOOL.md](SEARCH_TOOL.md) — DuckDuckGo web search tool configuration, usage, and error handling

## Quick Start

```bash
pip install -r requirements.txt
python -m pytest -v
```
