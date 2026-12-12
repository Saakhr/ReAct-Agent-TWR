"""Hugging Face Spaces entry point for ReAct-Agent-TWR."""

from __future__ import annotations

try:
    import spaces  # noqa: F401
except ImportError:
    pass

from src.app import build_demo, main

demo = build_demo()

if __name__ == "__main__":
    main(demo=demo)
