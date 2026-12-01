# ReAct Agent - Calculator Tool (`src/tools/calc.py`)

## 1. Purpose & Why the Project Needs It

Large language models frequently make arithmetic mistakes on multi-step calculations, decimals, and large numbers. The **Calculator Tool** (`src/tools/calc.py`) gives the ReAct agent a deterministic, safe way to evaluate mathematical expressions and receive exact results as structured `Observation`s.

**Responsibilities:**
- Receive a mathematical expression string from `ToolRegistry` / `ReActController`.
- Validate the input type, characters, and length.
- Parse and inspect the Abstract Syntax Tree (AST) using a strict allowlist.
- Enforce resource limits (AST nodes, depth, exponent size, numeric magnitude).
- Evaluate the expression and return a consistent structured dictionary.

---

## 2. Public Interface & Output Format

```python
from src.tools.calc import calc

result = calc("10 * (5 + 2)")
```

- **Signature**: `calc(expression: str | None = None) -> dict[str, Any]`
- **Registry name**: `calc` (registered in `create_default_registry()` with `arg_name="expression"`).

Every call—success or failure—returns a dictionary with the **exact same four keys**:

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

---

## 3. Supported & Rejected Operations

### Supported
- **Numeric literals**: integers (`42`, `0`) and floats (`0.5`, `1e-9`)
- **Binary operators**: `+` (add), `-` (subtract), `*` (multiply), `/` (true division), `//` (floor division), `%` (modulo), `**` (exponentiation, right-associative)
- **Unary operators**: `+x`, `-x`
- **Grouping**: parentheses `(...)` with standard Python operator precedence

### Rejected
- Variables and identifiers (`x + 5`)
- Function calls (`print(10)`, `open("file.txt")`, `__import__("os")`)
- Attribute access and indexing (`(1).__class__`, `a[0]`)
- Strings (`"hello"`), booleans (`True + 1`), complex numbers (`1 + 2j`)
- Collections and comprehensions (`[1, 2, 3]`, `{"a": 1}`, `[x for x in range(10)]`)
- Lambdas (`lambda: 1`) and any other Python syntax

---

## 4. How Safe AST Parsing & Evaluation Works

### Why `eval()` and `exec()` Are Not Used
Unrestricted `eval()` or `exec()` executes arbitrary Python code—meaning a malicious or hallucinated expression from an LLM or web page (like `__import__("os").system(...)`) could access the filesystem, network, or environment variables.

### AST Allowlist Pipeline
1. **Input validation (`_validate_expression_input`)**: Rejects `None`, non-strings, invalid control characters (Unicode `Cc` except `\t`, `\n`, `\r`), empty/whitespace strings, and expressions exceeding `CALC_MAX_EXPRESSION_LENGTH`.
2. **Parsing**: Calls `ast.parse(clean_expr, mode="eval")` (catches `SyntaxError` as `CalcValidationError`). Nothing is compiled or executed.
3. **AST Safety Walk (`_inspect_ast_safety`)**: Recursively traverses the tree before any math runs, verifying:
   - Node count `<= CALC_MAX_AST_NODES`
   - Tree depth `<= CALC_MAX_AST_DEPTH`
   - Every node is in the allowlist: `ast.Expression`, `ast.Constant` (strictly `int` or `float`, excluding `bool`, finite, `abs <= CALC_MAX_ABS_VALUE`), `ast.UnaryOp` (`ast.UAdd`, `ast.USub`), and `ast.BinOp` (`ast.Add`, `ast.Sub`, `ast.Mult`, `ast.Div`, `ast.FloorDiv`, `ast.Mod`, `ast.Pow`).
   - Any other AST node raises `CalcSecurityError`.
4. **Controlled Evaluation (`_eval_ast`)**: Evaluates each validated node recursively using Python's `operator` functions (`operator.add`, `operator.truediv`, etc.).

---

## 5. Resource Limits & Arithmetic Edge Cases

### Configuration (`src/config.py`)

| Setting | Default | Purpose |
|---|---|---|
| `CALC_MAX_EXPRESSION_LENGTH` | `200` | Maximum input string length in characters |
| `CALC_MAX_AST_NODES` | `100` | Maximum number of AST nodes allowed |
| `CALC_MAX_AST_DEPTH` | `20` | Maximum AST nesting depth allowed |
| `CALC_MAX_ABS_VALUE` | `1e15` | Maximum absolute magnitude for literals, intermediate results, and final results |
| `CALC_MAX_EXPONENT` | `1000.0` | Maximum exponent magnitude for `**` |

### Arithmetic & Overflow Protections
- **Division by zero**: Explicit check on `/`, `//`, and `%` when `right == 0` → `CalcArithmeticError("Division by zero.")`.
- **Zero to negative power**: `0 ** -1` → `CalcArithmeticError("Zero cannot be raised to a negative power.")`.
- **Negative base with fractional exponent**: `(-4) ** 0.5` is rejected before raising to avoid returning an unsupported `complex` result.
- **Exponentiation pre-check (`_check_power_bounds`)**: Rejects `abs(exponent) > CALC_MAX_EXPONENT` and estimates `exponent * math.log10(abs(base))` before computing `base ** exponent`, blocking DoS expressions like `2 ** 100000000`, `999999999 ** 999999999`, and `10 ** 10000` without allocating huge integers.
- **Intermediate & final checks (`_check_numeric_result`)**: Rejects `complex`, non-finite (`NaN`, `inf`, `-inf` via `math.isfinite()`), and values with `abs(value) > CALC_MAX_ABS_VALUE`.

---

## 6. Error Handling

Internal helpers raise typed `CalcError` subclasses:
- `CalcConfigurationError` — Missing or invalid `CALC_*` setting in `src/config.py`.
- `CalcValidationError` — `None`, wrong type, empty string, control chars, oversized expression, or `SyntaxError`.
- `CalcSecurityError` — Disallowed AST node, literal type, node count, or nesting depth.
- `CalcArithmeticError` — Division by zero, invalid power, complex result, `NaN`/`inf`, or magnitude overflow.

`calc()` catches `CalcError`, logs a warning, and returns `{"success": False, "expression": ..., "result": None, "error": str(exc)}` so `ToolRegistry` serializes it cleanly into an `Observation:` for the agent.

---

## 7. Examples

### Valid Expressions
```python
calc("2 + 3")               # -> {'success': True, 'expression': '2 + 3', 'result': 5, 'error': None}
calc("2 ** 3 ** 2")         # -> {'success': True, 'expression': '2 ** 3 ** 2', 'result': 512, 'error': None}
calc("(10 + 5) * 4")        # -> {'success': True, 'expression': '(10 + 5) * 4', 'result': 60, 'error': None}
calc("0.5 + 0.25")          # -> {'success': True, 'expression': '0.5 + 0.25', 'result': 0.75, 'error': None}
```

### Invalid or Dangerous Expressions
```python
calc("10 / 0")              # -> {'success': False, 'expression': '10 / 0', 'result': None, 'error': 'Division by zero.'}
calc('__import__("os")')    # -> {'success': False, ..., 'error': "Unsupported expression syntax 'Call'."}
calc("2 ** 100000000")      # -> {'success': False, ..., 'error': 'Exponent exceeds maximum allowed magnitude (1000.0).'}
calc("True + 1")            # -> {'success': False, ..., 'error': "Unsupported literal type 'bool'. Only numbers are allowed."}
```

---

## 8. Unit Tests & Known Limitations

### Test Coverage (`tests/test_calc.py`)
Run with:
```bash
python -m pytest tests/test_calc.py -v
```
- `TestBasicAndComplexCalculations` (19 tests): Arithmetic operators, precedence, associativity, decimals, and IEEE-754 float precision (`0.1 + 0.2`).
- `TestInvalidInputsAndSecurity` (21 tests): `None`, non-strings, syntax errors, variables, `__import__`, `open`, `__class__`, `lambda`, comprehensions, booleans, collections, complex literals, and control chars.
- `TestArithmeticAndResourceLimits` (17 tests): Division/modulo by zero, `0 ** -1`, `(-4) ** 0.5`, length/node/depth/exponent/magnitude limits, and invalid config handling.
- `TestRegistryAudit` (8 tests): Default registry (`search`, `read`, `calc`), duplicate registration, invalid names, non-callables, serialization variants, and non-serializable error wrapping.
- `TestCalcAgentIntegration` (1 test): End-to-end ReAct loop resolving `(10 + 5) * 4` after recovering from `10 / 0`.

### Known Limitations
- Uses standard IEEE-754 `float` arithmetic (e.g., `0.1 + 0.2` returns `0.30000000000000004`, not exact `Decimal`).
- Scientific functions (`sqrt`, `sin`, `log`) are not included to keep the AST allowlist minimal.
