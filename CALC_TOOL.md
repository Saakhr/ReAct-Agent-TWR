# ReAct Agent - Calculator Tool

## Overview

The Calculator Tool (`src/tools/calc.py`) safely evaluates mathematical expressions for the ReAct agent using Python's `ast` module with an explicit node allowlist—never `eval()` or `exec()`.

## Public Interface

```python
from src.tools.calc import calc

result = calc("10 * (5 + 2)")
```

## Output Format

Every call returns a dictionary with the exact same four keys:

### Success
```python
{
    "success": True,
    "expression": "10 * (5 + 2)",
    "result": 70,
    "error": None,
}
```

### Failure
```python
{
    "success": False,
    "expression": "10 / 0",
    "result": None,
    "error": "Division by zero.",
}
```

## Supported Operations & Syntax

- Integer and decimal/float literals
- Binary operators: `+`, `-`, `*`, `/`, `//`, `%`, `**`
- Unary operators: `+x`, `-x`
- Parentheses `(...)` with standard Python operator precedence and right-associative `**`

### Unsupported Syntax (Rejected)
- Variables, function calls, module imports, attribute access, indexing/subscripting
- Strings, booleans (`True`/`False`), complex numbers (`1j`), lists, dicts, sets, tuples, comprehensions, lambdas

## Safety & Resource Limits (`src/config.py`)

| Setting | Default | Description |
|---|---|---|
| `CALC_MAX_EXPRESSION_LENGTH` | `200` | Maximum input length in characters |
| `CALC_MAX_AST_NODES` | `100` | Maximum AST nodes allowed |
| `CALC_MAX_AST_DEPTH` | `20` | Maximum AST nesting depth allowed |
| `CALC_MAX_ABS_VALUE` | `1e15` | Maximum absolute magnitude for literals, intermediates, and results |
| `CALC_MAX_EXPONENT` | `1000.0` | Maximum exponent magnitude for `**` |

## Numerical Behavior & Error Handling

- **Division by zero** (`/`, `//`, `%`) and `0 ** -1` return `success: False`.
- **Negative base with fractional exponent** (e.g. `(-4) ** 0.5`) is rejected rather than returning a complex number.
- **Pre-check on `**`**: Large powers like `2 ** 100000000` and `10 ** 10000` are rejected before computation.
- **Floating-point precision**: Standard IEEE-754 float semantics apply (for example, `0.1 + 0.2` produces `0.30000000000000004`); non-finite (`NaN`/`inf`) values are rejected.

## Running Tests

```bash
python -m pytest tests/test_calc.py -v
```
