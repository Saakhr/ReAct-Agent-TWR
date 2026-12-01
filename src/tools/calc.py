"""Safe AST-based mathematical calculator tool for the ReAct agent."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import logging
import math
import operator
import unicodedata
from typing import Any, Callable

from src import config

logger = logging.getLogger(__name__)

_ALLOWED_BINARY_OPS: dict[type[ast.operator], Callable[[int | float, int | float], int | float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARY_OPS: dict[type[ast.unaryop], Callable[[int | float], int | float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_WHITESPACE_CONTROLS = frozenset({"\t", "\n", "\r"})


class CalcError(Exception):
    """Base exception for Calculator Tool errors."""


class CalcConfigurationError(CalcError):
    """Raised when Calculator configuration in ``src.config`` is missing or invalid."""


class CalcValidationError(CalcError):
    """Raised when the mathematical expression is missing or syntactically invalid."""


class CalcSecurityError(CalcError):
    """Raised when an expression uses disallowed Python syntax or exceeds resource limits."""


class CalcArithmeticError(CalcError):
    """Raised when evaluation encounters division by zero, overflow, or invalid math."""


@dataclass(frozen=True)
class _CalcConfig:
    """Validated runtime configuration for the Calculator Tool."""

    max_expression_length: int
    max_ast_nodes: int
    max_ast_depth: int
    max_abs_value: float
    max_exponent: float


def _get_config_value(name: str) -> Any:
    if not hasattr(config, name):
        raise CalcConfigurationError(f"Missing required calculator configuration: {name}.")
    return getattr(config, name)


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise CalcConfigurationError(
            f"Configuration '{name}' must be a positive integer, got {value!r}."
        )
    return value


def _validate_positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalcConfigurationError(
            f"Configuration '{name}' must be a positive number, got {value!r}."
        )
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise CalcConfigurationError(
            f"Configuration '{name}' must be a finite number > 0, got {value!r}."
        )
    return numeric


def _load_calc_config() -> _CalcConfig:
    """Load and validate Calculator settings from ``src.config``."""
    return _CalcConfig(
        max_expression_length=_validate_positive_int(
            _get_config_value("CALC_MAX_EXPRESSION_LENGTH"),
            "CALC_MAX_EXPRESSION_LENGTH",
        ),
        max_ast_nodes=_validate_positive_int(
            _get_config_value("CALC_MAX_AST_NODES"),
            "CALC_MAX_AST_NODES",
        ),
        max_ast_depth=_validate_positive_int(
            _get_config_value("CALC_MAX_AST_DEPTH"),
            "CALC_MAX_AST_DEPTH",
        ),
        max_abs_value=_validate_positive_number(
            _get_config_value("CALC_MAX_ABS_VALUE"),
            "CALC_MAX_ABS_VALUE",
        ),
        max_exponent=_validate_positive_number(
            _get_config_value("CALC_MAX_EXPONENT"),
            "CALC_MAX_EXPONENT",
        ),
    )


def _validate_expression_input(expression: Any, max_length: int) -> str:
    """Validate that ``expression`` is a non-empty string within length and char bounds."""
    if expression is None:
        raise CalcValidationError("Expression is required and cannot be None.")
    if not isinstance(expression, str):
        raise CalcValidationError(
            f"Expression must be a string, got {type(expression).__name__}."
        )

    for ch in expression:
        if unicodedata.category(ch) == "Cc" and ch not in _ALLOWED_WHITESPACE_CONTROLS:
            raise CalcValidationError("Expression contains invalid control characters.")

    clean_expr = expression.strip()
    if not clean_expr:
        raise CalcValidationError("Expression must not be empty or whitespace-only.")

    if len(clean_expr) > max_length:
        raise CalcValidationError(
            f"Expression exceeds maximum length of {max_length} characters."
        )

    return clean_expr


def _inspect_ast_safety(
    node: ast.AST,
    settings: _CalcConfig,
    depth: int = 1,
    node_count: list[int] | None = None,
) -> None:
    """Recursively verify AST node allowlist, depth, node count, and literal bounds."""
    if node_count is None:
        node_count = [0]

    node_count[0] += 1
    if node_count[0] > settings.max_ast_nodes:
        raise CalcSecurityError(
            f"Expression exceeds maximum AST node count ({settings.max_ast_nodes})."
        )
    if depth > settings.max_ast_depth:
        raise CalcSecurityError(
            f"Expression exceeds maximum nesting depth ({settings.max_ast_depth})."
        )

    if isinstance(node, ast.Expression):
        _inspect_ast_safety(node.body, settings, depth + 1, node_count)
        return

    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CalcSecurityError(
                f"Unsupported literal type '{type(value).__name__}'. Only numbers are allowed."
            )
        if not math.isfinite(value):
            raise CalcArithmeticError("Non-finite numeric literals are not allowed.")
        if abs(value) > settings.max_abs_value:
            raise CalcArithmeticError(
                f"Numeric literal exceeds maximum allowed magnitude ({settings.max_abs_value})."
            )
        return

    if isinstance(node, ast.UnaryOp):
        if type(node.op) not in _ALLOWED_UNARY_OPS:
            raise CalcSecurityError(
                f"Unsupported unary operator '{type(node.op).__name__}'."
            )
        _inspect_ast_safety(node.operand, settings, depth + 1, node_count)
        return

    if isinstance(node, ast.BinOp):
        if type(node.op) not in _ALLOWED_BINARY_OPS:
            raise CalcSecurityError(
                f"Unsupported binary operator '{type(node.op).__name__}'."
            )
        _inspect_ast_safety(node.left, settings, depth + 1, node_count)
        _inspect_ast_safety(node.right, settings, depth + 1, node_count)
        return

    raise CalcSecurityError(
        f"Unsupported expression syntax '{type(node).__name__}'."
    )


def _check_numeric_result(value: Any, max_abs_value: float) -> int | float:
    """Ensure evaluated numeric value is real, finite, and within magnitude bounds."""
    if isinstance(value, complex):
        raise CalcArithmeticError("Complex numbers are not supported.")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalcArithmeticError("Calculation produced a non-numeric result.")
    if not math.isfinite(value):
        raise CalcArithmeticError("Calculation produced a non-finite result (NaN or infinity).")
    if abs(value) > max_abs_value:
        raise CalcArithmeticError(
            f"Calculation result exceeds maximum allowed magnitude ({max_abs_value})."
        )
    return value


def _check_power_bounds(
    base: int | float,
    exponent: int | float,
    settings: _CalcConfig,
) -> None:
    """Validate exponentiation operands before computing ``base ** exponent``."""
    if base == 0 and exponent < 0:
        raise CalcArithmeticError("Zero cannot be raised to a negative power.")

    if base < 0 and isinstance(exponent, float) and not exponent.is_integer():
        raise CalcArithmeticError(
            "Negative base cannot be raised to a fractional exponent."
        )

    if abs(exponent) > settings.max_exponent:
        raise CalcArithmeticError(
            f"Exponent exceeds maximum allowed magnitude ({settings.max_exponent})."
        )

    abs_base = abs(base)
    if abs_base > 1 and exponent > 0:
        estimated_log10 = exponent * math.log10(abs_base)
        if estimated_log10 > math.log10(settings.max_abs_value):
            raise CalcArithmeticError(
                f"Exponentiation result would exceed maximum allowed magnitude ({settings.max_abs_value})."
            )


def _eval_ast(node: ast.AST, settings: _CalcConfig) -> int | float:
    """Safely evaluate a validated AST node."""
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, settings)

    if isinstance(node, ast.Constant):
        return node.value  # type: ignore[return-value]

    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast(node.operand, settings)
        op_fn = _ALLOWED_UNARY_OPS[type(node.op)]
        return _check_numeric_result(op_fn(operand), settings.max_abs_value)

    if isinstance(node, ast.BinOp):
        left = _eval_ast(node.left, settings)
        right = _eval_ast(node.right, settings)
        op_type = type(node.op)

        if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise CalcArithmeticError("Division by zero.")

        if op_type is ast.Pow:
            _check_power_bounds(left, right, settings)

        op_fn = _ALLOWED_BINARY_OPS[op_type]
        try:
            raw_result = op_fn(left, right)
        except ZeroDivisionError as exc:
            raise CalcArithmeticError("Division by zero.") from exc
        except OverflowError as exc:
            raise CalcArithmeticError("Arithmetic overflow occurred.") from exc
        except ValueError as exc:
            raise CalcArithmeticError(f"Invalid arithmetic operation: {exc}") from exc

        return _check_numeric_result(raw_result, settings.max_abs_value)

    raise CalcSecurityError(  # pragma: no cover
        f"Unsupported expression syntax '{type(node).__name__}'."
    )


def calc(expression: str | None = None) -> dict[str, Any]:
    """Safely evaluate a mathematical expression using an AST allowlist.

    Parameters
    ----------
    expression : str
        Mathematical expression string (supports ``+``, ``-``, ``*``, ``/``,
        ``//``, ``%``, ``**``, unary ``+``/``-``, and parentheses).

    Returns
    -------
    dict[str, Any]
        Structured result dictionary with keys:
        ``success`` (bool), ``expression`` (str), ``result`` (int | float | None),
        and ``error`` (str | None).
    """
    expr_str = expression.strip() if isinstance(expression, str) else ""

    try:
        settings = _load_calc_config()
        clean_expr = _validate_expression_input(expression, settings.max_expression_length)
        expr_str = clean_expr

        try:
            tree = ast.parse(clean_expr, mode="eval")
        except SyntaxError as exc:
            raise CalcValidationError("Invalid mathematical syntax.") from exc

        _inspect_ast_safety(tree, settings)
        result = _eval_ast(tree, settings)

        logger.info("Evaluated expression %r -> %r.", clean_expr, result)
        return {
            "success": True,
            "expression": clean_expr,
            "result": result,
            "error": None,
        }
    except CalcError as exc:
        logger.warning("Calculation failed for %r: %s", expr_str or "<invalid>", exc)
        return {
            "success": False,
            "expression": expr_str,
            "result": None,
            "error": str(exc),
        }
