"""Tool registry for registering and dispatching ReAct agent tools."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)


class ToolRegistryError(Exception):
    """Base exception for tool registry errors."""


class ToolNotFoundError(ToolRegistryError):
    """Raised when an unknown tool name is requested."""


class ToolExecutionError(ToolRegistryError):
    """Raised when a registered tool fails during execution."""


@dataclass(frozen=True)
class ToolSpec:
    """Metadata and callable for a registered tool."""

    name: str
    fn: Callable[[str], Any]
    description: str = ""
    arg_name: str = "input"


def _format_observation(result: Any) -> str:
    """Convert a tool return value into a concise string observation."""
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if isinstance(result, (dict, list)):
        return json.dumps(result, ensure_ascii=False)
    return str(result)


class ToolRegistry:
    """Registry mapping tool names to callables and descriptions."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(
        self,
        name: str,
        fn: Callable[[str], Any],
        description: str = "",
        arg_name: str = "input",
    ) -> None:
        """Register (or replace) a tool by name."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Tool name must not be empty.")
        clean_name = name.strip()
        if not callable(fn):
            raise TypeError(f"Tool '{clean_name}' must be callable.")
        self._tools[clean_name] = ToolSpec(
            name=clean_name,
            fn=fn,
            description=description.strip(),
            arg_name=arg_name.strip() or "input",
        )

    def unregister(self, name: str) -> None:
        """Remove a tool from the registry if present."""
        self._tools.pop(name, None)

    def has(self, name: str) -> bool:
        """Return True if a tool with ``name`` is registered."""
        return name in self._tools

    def get(self, name: str) -> ToolSpec:
        """Return the ``ToolSpec`` for ``name``, or raise ``ToolNotFoundError``."""
        if name not in self._tools:
            available = ", ".join(sorted(self._tools)) or "none"
            raise ToolNotFoundError(
                f"Unknown tool '{name}'. Available tools: {available}."
            )
        return self._tools[name]

    def execute(self, name: str, action_input: str) -> str:
        """Execute the named tool with ``action_input`` and return a string observation."""
        spec = self.get(name)
        try:
            raw_result = spec.fn(action_input)
        except Exception as exc:
            raise ToolExecutionError(f"Tool '{name}' failed: {exc}") from exc
        try:
            return _format_observation(raw_result)
        except (TypeError, ValueError) as exc:
            raise ToolExecutionError(
                f"Tool '{name}' returned a non-serializable result: {exc}"
            ) from exc

    def list_tools(self) -> list[ToolSpec]:
        """Return all registered tool specifications."""
        return list(self._tools.values())

    def format_descriptions(self) -> str:
        """Format registered tools as bullet lines for the system prompt."""
        if not self._tools:
            return "- (no tools registered)"
        lines = []
        for spec in self._tools.values():
            desc = f": {spec.description}" if spec.description else ""
            lines.append(f"- {spec.name}({spec.arg_name}){desc}")
        return "\n".join(lines)


_DEFAULT_TOOL_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    ("src.tools.search", "search", "search", "returns top-3 web results", "query"),
    (
        "src.tools.read",
        "read",
        "read",
        "reads a public web page URL and returns extracted text (truncated)",
        "url",
    ),
    ("src.tools.calc", "calc", "calc", "evaluates a math expression", "expression"),
)


def create_default_registry() -> ToolRegistry:
    """Create a ``ToolRegistry`` pre-populated with available project tools."""
    registry = ToolRegistry()

    for module_path, attr_name, tool_name, description, arg_name in _DEFAULT_TOOL_SPECS:
        try:
            module = importlib.import_module(module_path)
        except ModuleNotFoundError as exc:
            if exc.name and not exc.name.startswith("src.") and exc.name != "src":
                logger.warning(
                    "Skipping default tool '%s': missing third-party dependency '%s'.",
                    tool_name,
                    exc.name,
                )
                continue
            raise
        if not hasattr(module, attr_name):
            raise ImportError(f"Cannot import name '{attr_name}' from '{module_path}'.")
        registry.register(
            name=tool_name,
            fn=getattr(module, attr_name),
            description=description,
            arg_name=arg_name,
        )

    return registry
