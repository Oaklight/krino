"""A small, safe expression evaluator used as the programmatic gold oracle.

A generator model must emit a *check expression* beside every question it writes.
The expression runs over the structured source records and its value is the gold
label.  The model's own declared label is never trusted: it is compared with the
program's value, and the program wins.

The grammar is a strict subset of Python expressions, validated on the AST before
anything is compiled:

* literals (str, int, float, bool, None), list/tuple, comparisons, ``and``/``or``/``not``
* ``+ - * / // %`` (no ``**``), subscripts with a constant key or index
* comprehensions and ``lambda`` (for ``key=``), conditional expressions
* calls to the whitelisted names in :data:`FUNCTIONS` only

There is no attribute access, no import, no name other than ``records`` and local
bindings, and a hard cap on expression size.
"""

from __future__ import annotations

import ast
from typing import Any

MAX_EXPR_CHARS = 600
MAX_NODES = 250

FUNCTIONS: dict[str, Any] = {
    "len": len,
    "sum": sum,
    "min": min,
    "max": max,
    "sorted": sorted,
    "abs": abs,
    "round": round,
    "any": any,
    "all": all,
    "set": set,
    "str": str,
    "int": int,
    "float": float,
    "lower": lambda s: str(s).lower(),
}

_ALLOWED_NODES = (
    ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.UAdd,
    ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.IfExp, ast.Constant, ast.List, ast.Tuple, ast.Subscript, ast.Slice,
    ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.comprehension,
    ast.Call, ast.keyword, ast.Lambda, ast.arguments, ast.arg,
    ast.Name, ast.Load, ast.Store,
)


class DslError(ValueError):
    """The expression is outside the grammar or failed to evaluate."""


def _validate(tree: ast.AST) -> set[str]:
    """Check the AST against the grammar; return the set of free names it reads."""
    bound: set[str] = {"records"}
    count = 0
    for node in ast.walk(tree):
        count += 1
        if count > MAX_NODES:
            raise DslError("expression too large")
        if not isinstance(node, _ALLOWED_NODES):
            raise DslError(f"disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Constant) and not isinstance(
            node.value, (str, int, float, bool, type(None))
        ):
            raise DslError("disallowed literal")
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
            and abs(node.value) > 10**9
        ):
            raise DslError("numeric literal too large")
        if isinstance(node, ast.Subscript):
            key = node.slice
            if not isinstance(key, (ast.Constant, ast.Slice, ast.UnaryOp)):
                raise DslError("subscript key must be a constant")
        if isinstance(node, ast.arg):
            bound.add(node.arg)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
                raise DslError("call to a function that is not whitelisted")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in bound and node.id not in FUNCTIONS:
                raise DslError(f"unknown name: {node.id}")
    return bound


def complexity(expr: str) -> dict[str, int]:
    """Structural size of an expression: AST nodes, subscript fields, aggregation."""
    tree = ast.parse(expr.strip(), mode="eval")
    nodes = sum(1 for _ in ast.walk(tree))
    fields = {
        n.slice.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Subscript)
        and isinstance(n.slice, ast.Constant)
        and isinstance(n.slice.value, str)
    }
    aggregates = sum(
        1
        for n in ast.walk(tree)
        if isinstance(n, (ast.ListComp, ast.GeneratorExp, ast.SetComp))
        or (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in {"sum", "min", "max", "len", "sorted"})
    )
    return {"nodes": nodes, "fields": len(fields), "aggregates": aggregates}


def structure_signature(expr: str) -> str:
    """Order-insensitive signature of the node-type multiset, for diversity counts."""
    tree = ast.parse(expr.strip(), mode="eval")
    kinds = sorted({type(n).__name__ for n in ast.walk(tree)} - {"Load", "Store", "Expression"})
    return "+".join(kinds)


def evaluate(expr: str, records: list[dict[str, Any]]) -> Any:
    """Evaluate ``expr`` over ``records`` under the restricted grammar.

    Raises:
        DslError: If the expression is outside the grammar or raises at runtime.
    """
    if not isinstance(expr, str) or not expr.strip():
        raise DslError("empty expression")
    if len(expr) > MAX_EXPR_CHARS:
        raise DslError("expression too long")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise DslError(f"syntax error: {exc.msg}") from exc
    _validate(tree)
    code = compile(tree, "<check>", "eval")
    try:
        return eval(code, {"__builtins__": {}}, {**FUNCTIONS, "records": records})  # noqa: S307
    except Exception as exc:  # the grammar is closed; any runtime failure is a bad check
        raise DslError(f"{type(exc).__name__}: {exc}") from exc
