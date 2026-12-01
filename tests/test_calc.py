"""Unit and integration tests for the Calculator Tool and ToolRegistry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import config
from src.agent import react
from src.tools.calc import calc
from src.tools.registry import (
    ToolExecutionError,
    ToolNotFoundError,
    ToolRegistry,
    create_default_registry,
)


@pytest.fixture(autouse=True)
def _default_calc_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure deterministic Calculator configuration for every test."""
    monkeypatch.setattr(config, "CALC_MAX_EXPRESSION_LENGTH", 200)
    monkeypatch.setattr(config, "CALC_MAX_AST_NODES", 100)
    monkeypatch.setattr(config, "CALC_MAX_AST_DEPTH", 20)
    monkeypatch.setattr(config, "CALC_MAX_ABS_VALUE", 1e15)
    monkeypatch.setattr(config, "CALC_MAX_EXPONENT", 1000.0)


class TestBasicAndComplexCalculations:
    """Tests for basic arithmetic, precedence, and decimals."""

    @pytest.mark.parametrize(
        ("expression", "expected"),
        [
            ("2 + 3", 5),
            ("10 - 4", 6),
            ("5 * 6", 30),
            ("20 / 4", 5.0),
            ("2 ** 3", 8),
            ("(5 + 3) * 4", 32),
            ("-5 + 10", 5),
            ("+5", 5),
            ("17 // 5", 3),
            ("17 % 5", 2),
            ("(2 + 3) * (4 - 1)", 15),
            ("10 + 2 * 3", 16),
            ("100 / (5 * 2)", 10.0),
            ("2 ** 3 ** 2", 512),
            ("0.5 + 0.25", 0.75),
            ("1.5 * 2", 3.0),
            ("1e-9 * 2", 2e-9),
            ("-10 * 3", -30),
        ],
    )
    def test_valid_expressions(self, expression: str, expected: int | float) -> None:
        res = calc(expression)
        assert set(res.keys()) == {"success", "expression", "result", "error"}
        assert res["success"] is True
        assert res["expression"] == expression
        assert res["result"] == expected
        assert res["error"] is None

    def test_float_precision_behavior(self) -> None:
        res = calc("0.1 + 0.2")
        assert res["success"] is True
        assert res["result"] == pytest.approx(0.3)


class TestInvalidInputsAndSecurity:
    """Tests for invalid inputs, disallowed AST nodes, and code-injection attempts."""

    @pytest.mark.parametrize(
        "bad_expr",
        [
            None,
            "",
            "   ",
            123,
            [1, 2],
            "2 +",
            "x + 5",
            "print('hello')",
            '__import__("os")',
            'open("file.txt")',
            "().__class__",
            "(1).__class__",
            "lambda: 1",
            "[x for x in range(10)]",
            "a[0]",
            '"hello"',
            "True + 1",
            "[1, 2, 3]",
            '{"a": 1}',
            "1 + 2j",
            "2 +\x00 3",
        ],
    )
    def test_invalid_and_unsafe_expressions_rejected(self, bad_expr) -> None:
        res = calc(bad_expr)
        assert set(res.keys()) == {"success", "expression", "result", "error"}
        assert res["success"] is False
        assert res["result"] is None
        assert res["error"]


class TestArithmeticAndResourceLimits:
    """Tests for arithmetic errors and resource exhaustion guards."""

    @pytest.mark.parametrize(
        "expr",
        [
            "10 / 0",
            "0 / 0",
            "10 // 0",
            "10 % 0",
            "0 ** -1",
            "(-4) ** 0.5",
        ],
    )
    def test_arithmetic_errors(self, expr: str) -> None:
        res = calc(expr)
        assert res["success"] is False
        assert res["result"] is None
        assert res["error"]

    def test_expression_exceeding_max_length_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(config, "CALC_MAX_EXPRESSION_LENGTH", 10)
        res = calc("1 + 2 + 3 + 4")
        assert res["success"] is False
        assert "length" in res["error"].lower()

    def test_excessive_ast_nodes_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(config, "CALC_MAX_AST_NODES", 5)
        res = calc("1 + 2 + 3 + 4")
        assert res["success"] is False
        assert "node" in res["error"].lower()

    def test_excessive_nesting_depth_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(config, "CALC_MAX_AST_DEPTH", 4)
        res = calc("-(-(-(-(1))))")
        assert res["success"] is False
        assert "depth" in res["error"].lower()

    @pytest.mark.parametrize(
        "expr",
        [
            "2 ** 100000000",
            "999999999 ** 999999999",
            "10 ** 10000",
            "10 ** 20",
            "1000000000000000000",
            "1e10 * 1e10",
        ],
    )
    def test_resource_exhaustion_and_magnitude_limits(self, expr: str) -> None:
        res = calc(expr)
        assert res["success"] is False
        assert res["result"] is None
        assert res["error"]

    def test_invalid_calc_config_returns_failure_dict(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(config, "CALC_MAX_EXPRESSION_LENGTH", 0)
        res = calc("1 + 1")
        assert res["success"] is False
        assert "configuration" in res["error"].lower()


class TestRegistryAudit:
    """Tests verifying ToolRegistry behavior, serialization, and default tools."""

    def test_default_registry_contains_search_read_and_calc(self) -> None:
        registry = create_default_registry()
        assert registry.has("search")
        assert registry.has("read")
        assert registry.has("calc")

        descriptions = registry.format_descriptions()
        assert "search(query)" in descriptions
        assert "read(url)" in descriptions
        assert "calc(expression)" in descriptions

    def test_registry_register_duplicate_and_unregister(self) -> None:
        registry = ToolRegistry()
        registry.register("demo", lambda x: f"v1:{x}", description="first")
        assert registry.execute("demo", "a") == "v1:a"

        registry.register("demo", lambda x: f"v2:{x}", description="second")
        assert registry.execute("demo", "a") == "v2:a"

        registry.unregister("demo")
        assert not registry.has("demo")
        registry.unregister("unknown")  # should not raise

    @pytest.mark.parametrize("bad_name", ["", "   ", None, 123])
    def test_registry_rejects_invalid_tool_name(self, bad_name) -> None:
        registry = ToolRegistry()
        with pytest.raises(ValueError):
            registry.register(bad_name, lambda x: x)

    def test_registry_rejects_non_callable(self) -> None:
        registry = ToolRegistry()
        with pytest.raises(TypeError):
            registry.register("bad", "not-callable")  # type: ignore[arg-type]

    def test_registry_empty_and_unknown_lookup(self) -> None:
        registry = ToolRegistry()
        assert registry.format_descriptions() == "- (no tools registered)"
        with pytest.raises(ToolNotFoundError):
            registry.get("missing")

    def test_registry_serialization_variants(self) -> None:
        registry = ToolRegistry()
        registry.register("dict_tool", lambda _: {"ok": True, "ar": "مرحبا", "n": None})
        registry.register("list_tool", lambda _: [1, 2.5, False])
        registry.register("int_tool", lambda _: 42)
        registry.register("none_tool", lambda _: None)
        registry.register("bad_json", lambda _: {"bad": {1, 2}})

        assert json.loads(registry.execute("dict_tool", "")) == {
            "ok": True,
            "ar": "مرحبا",
            "n": None,
        }
        assert json.loads(registry.execute("list_tool", "")) == [1, 2.5, False]
        assert registry.execute("int_tool", "") == "42"
        assert registry.execute("none_tool", "") == ""

        with pytest.raises(ToolExecutionError, match="non-serializable"):
            registry.execute("bad_json", "")


class TestCalcAgentIntegration:
    """Integration tests between ReActController, ToolRegistry, and calc."""

    def test_agent_solves_math_and_recovers_from_calc_error(
        self, tmp_path: Path
    ) -> None:
        responses = iter(
            [
                "Thought: Try dividing by zero.\nAction: calc\nAction Input: 10 / 0",
                "Thought: That failed, let's compute the valid expression.\nAction: calc\nAction Input: (10 + 5) * 4",
                "Thought: I now know the final answer.\nFinal Answer: 60",
            ]
        )

        result = react(
            question="What is (10 + 5) * 4?",
            llm_fn=lambda _: next(responses),
            registry=create_default_registry(),
            trace_dir=tmp_path,
            save_trace=False,
        )

        assert result.status == "success"
        assert result.answer == "60"
        assert result.steps_taken == 3

        err_obs = json.loads(result.trace["steps"][0]["observation"])
        assert err_obs["success"] is False
        assert "zero" in err_obs["error"].lower()

        ok_obs = json.loads(result.trace["steps"][1]["observation"])
        assert ok_obs == {
            "success": True,
            "expression": "(10 + 5) * 4",
            "result": 60,
            "error": None,
        }
