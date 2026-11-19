"""calculator tool: exact arithmetic and common business formulas, deterministically.

LLMs make arithmetic mistakes (percent change, shares, averages of many numbers). This tool evaluates
an expression in code and returns the number. Expressions are parsed with `ast` and only a whitelist of
operators and functions is allowed - no names, attributes or calls outside the whitelist, so no `eval`.
Errors (division by zero, bad syntax) come back in `error` instead of raising, so an agent can react.
"""

import ast
import math
import operator
import statistics
from collections.abc import Callable, Sequence

from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError

from tool.base import ToolResult

MAX_EXPONENT = 1000
MAX_EXPR_LEN = 500

Number = int | float
Value = Number | list[Number]


class CalcError(ValueError):
    pass


def _flat(args: Sequence) -> list[Number]:
    """Aggregate functions accept either sum(a, b, c) or sum(series)."""
    out: list[Number] = []
    for a in args:
        out.extend(a if isinstance(a, list) else [a])
    if not out:
        raise CalcError("needs at least one value")
    return out


def pct_change(old: Number, new: Number) -> float:
    """Percent change from `old` to `new`: (new - old) / |old| * 100."""
    if old == 0:
        raise CalcError("pct_change: base value is 0")
    return (new - old) / abs(old) * 100


def share(part: Number, total: Number) -> float:
    """`part` as a percent of `total`."""
    if total == 0:
        raise CalcError("share: total is 0")
    return part / total * 100


def cagr(start: Number, end: Number, periods: Number) -> float:
    """Compound growth rate per period, in percent."""
    if start <= 0 or end < 0 or periods <= 0:
        raise CalcError("cagr: needs start > 0, end >= 0 and periods > 0")
    return ((end / start) ** (1 / periods) - 1) * 100


FUNCTIONS: dict[str, Callable] = {
    "sum": lambda *a: math.fsum(_flat(a)),
    "mean": lambda *a: statistics.fmean(_flat(a)),
    "median": lambda *a: statistics.median(_flat(a)),
    "min": lambda *a: min(_flat(a)),
    "max": lambda *a: max(_flat(a)),
    "count": lambda *a: len(_flat(a)),
    "stdev": lambda *a: statistics.stdev(_flat(a)) if len(_flat(a)) > 1 else 0.0,
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "pct_change": pct_change,
    "share": share,
    "cagr": cagr,
}

BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
          ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval(node: ast.AST, variables: dict[str, Value]):
    if isinstance(node, ast.Expression):
        return _eval(node.body, variables)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in variables:
            raise CalcError(f"unknown variable '{node.id}'")
        return variables[node.id]
    if isinstance(node, ast.List):
        return [_eval(e, variables) for e in node.elts]
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        return UNARY[type(node.op)](_eval(node.operand, variables))
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        left, right = _eval(node.left, variables), _eval(node.right, variables)
        if isinstance(left, list) or isinstance(right, list):
            raise CalcError("lists can only be passed to functions such as sum() or mean()")
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise CalcError("exponent too large")
        return BINARY[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        fn = FUNCTIONS.get(node.func.id)
        if fn is None:
            raise CalcError(f"unknown function '{node.func.id}'")
        return fn(*[_eval(a, variables) for a in node.args])
    raise CalcError(f"unsupported syntax: {ast.dump(node)[:40]}")


def evaluate(expression: str, variables: dict[str, Value] | None = None) -> Value:
    if len(expression) > MAX_EXPR_LEN:
        raise CalcError("expression too long")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as e:
        raise CalcError(f"invalid expression: {e.msg}") from e
    try:
        result = _eval(tree, variables or {})
    except ZeroDivisionError as e:
        raise CalcError("division by zero") from e
    except (ValueError, OverflowError, TypeError, statistics.StatisticsError) as e:
        raise CalcError(str(e)) from e
    if isinstance(result, float) and not math.isfinite(result):
        raise CalcError("result is not a finite number")
    return result


class CalculatorArgs(BaseModel):
    expression: str = Field(description=(
        "Arithmetic expression, e.g. '(120 - 100) / 100 * 100' or 'pct_change(old, new)'. "
        "Operators: + - * / // % ** and parentheses. Functions: sum, mean, median, min, max, count, stdev, "
        "abs, round, sqrt, pct_change(old, new) -> percent, share(part, total) -> percent, "
        "cagr(start, end, periods) -> percent. Aggregates take numbers or a list variable. "
        "No indexing, attributes, loops or comprehensions."))
    variables: dict[str, float | list[float]] = Field(
        default_factory=dict, description=(
            "Named numbers or flat number lists used in the expression, e.g. {\"orders\": [17, 18, 31]} "
            "with expression 'sum(orders)'. Never pass rows/objects; extract the numbers first."))


class CalculatorResult(ToolResult):
    expression: str
    value: float | list[float] | None = None  # None when `error` is set
    error: str | None = None


def run_calculator(expression: str, variables: dict[str, Value] | None = None) -> CalculatorResult:
    try:
        return CalculatorResult(expression=expression, value=evaluate(expression, variables))
    except CalcError as e:
        return CalculatorResult(expression=expression, error=str(e))


def _invalid_args_message(error: ValidationError) -> str:
    """Short, actionable feedback; the raw Pydantic dump (one line per list item) does not tell a model how
    to fix the call and bloats its context."""
    return ("Invalid calculator arguments: `variables` must map names to numbers or flat lists of numbers, "
            "e.g. {\"orders\": [17, 18, 31]} with expression 'sum(orders)'. Rows/objects, indexing and "
            "comprehensions are not supported. For totals or means over the dataset, prefer the data tools.")


@tool("calculator", args_schema=CalculatorArgs)
def calculator_tool(expression: str, variables: dict[str, Value] | None = None) -> CalculatorResult:
    """Evaluate arithmetic exactly (percent change, shares, growth rates, sums/means of number lists).

    Use it for every derived number you state instead of computing in your head.
    """
    return run_calculator(expression, variables)


calculator_tool.handle_validation_error = _invalid_args_message
