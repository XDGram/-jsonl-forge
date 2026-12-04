"""A safe expression language for ``jf filter --where``.

Expressions look like Python but are never handed to ``eval``. The source is
parsed with :mod:`ast` and every node is checked against a whitelist; anything
outside it (imports, lambdas, comprehensions, dunder access, arbitrary calls,
``**``, walrus, f-strings, ...) is rejected at compile time with a message that
points at the offending column. Accepted trees are compiled into plain Python
closures, so evaluation costs a few function calls per row and has no access to
builtins, globals or object attributes.

Semantics, in short:

* A bare name is a field of the row; ``meta.lang`` and ``messages[0].role`` read
  nested values. Missing fields evaluate to ``None`` (null) instead of failing,
  so ``meta.lang == "en"`` is simply false for rows without ``meta``.
* ``and``/``or``/``not``, comparisons (including chains like ``0 < x <= 5``),
  ``in``/``not in``, ``is None``/``is not None`` and ``a if cond else b`` work as
  in Python.
* Arithmetic (``+ - * / // %``) works on numbers; ``+`` also joins two strings
  or two lists.
* Only the functions in :data:`FUNCTIONS` and the string methods in
  :data:`STRING_METHODS` can be called.

Errors while evaluating a row (comparing a string with a number, ``len(None)``)
raise :class:`EvalError`; the CLI drops such rows and reports how many.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable, Mapping
from typing import Any

__all__ = [
    "FUNCTIONS",
    "STRING_METHODS",
    "EvalError",
    "ExprError",
    "Predicate",
    "compile_expr",
    "compile_predicate",
    "evaluate",
]

MAX_LENGTH = 10_000
MAX_NODES = 2_000

Getter = Callable[[Mapping[str, Any]], Any]
Predicate = Callable[[Mapping[str, Any]], bool]


class ExprError(ValueError):
    """The expression is syntactically invalid or uses a forbidden construct."""

    def __init__(self, message: str, source: str = "", col: int | None = None) -> None:
        self.message = message
        self.source = source
        self.col = col
        super().__init__(self._render())

    def _render(self) -> str:
        if not self.source or self.col is None or "\n" in self.source:
            return self.message
        return f"{self.message}\n  {self.source}\n  {' ' * self.col}^"


class EvalError(ValueError):
    """The expression failed on a particular row (e.g. a type mismatch)."""


# --------------------------------------------------------------------------- functions


def _len(value: Any) -> int:
    if isinstance(value, (str, list, dict)):
        return len(value)
    raise EvalError(f"len() needs a string, array or object, got {_type_name(value)}")


def _require_str(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise EvalError(f"{name}() needs a string, got {_type_name(value)}")
    return value


def _lower(value: Any) -> str:
    return _require_str("lower", value).lower()


def _upper(value: Any) -> str:
    return _require_str("upper", value).upper()


def _strip(value: Any) -> str:
    return _require_str("strip", value).strip()


def _contains(container: Any, item: Any) -> bool:
    if isinstance(container, str):
        return _require_str("contains", item) in container
    if isinstance(container, (list, dict)):
        return item in container
    if container is None:
        return False
    raise EvalError(f"contains() needs a string, array or object, got {_type_name(container)}")


def _startswith(value: Any, prefix: Any) -> bool:
    return _require_str("startswith", value).startswith(_str_or_tuple("startswith", prefix))


def _endswith(value: Any, suffix: Any) -> bool:
    return _require_str("endswith", value).endswith(_str_or_tuple("endswith", suffix))


def _str_or_tuple(name: str, value: Any) -> str | tuple[str, ...]:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        return tuple(value)
    raise EvalError(f"{name}() needs a string or a list of strings")


def _word_count(value: Any) -> int:
    return len(_require_str("word_count", value).split())


def _exists(value: Any) -> bool:
    return value is not None


def _to_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise EvalError(f"int(): {exc}") from None


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise EvalError(f"float(): {exc}") from None


def _to_str(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _numeric(name: str, value: Any) -> int | float:
    if isinstance(value, (int, float)):
        return value
    raise EvalError(f"{name}() needs a number, got {_type_name(value)}")


def _abs(value: Any) -> int | float:
    return abs(_numeric("abs", value))


def _round(value: Any, ndigits: Any = 0) -> int | float:
    digits = _numeric("round", ndigits)
    if not isinstance(digits, int):
        raise EvalError("round() needs an integer number of digits")
    return round(_numeric("round", value), digits)


def _min(*values: Any) -> Any:
    return min(values[0] if len(values) == 1 else values)


def _max(*values: Any) -> Any:
    return max(values[0] if len(values) == 1 else values)


#: Functions callable from an expression, with their allowed argument counts.
FUNCTIONS: dict[str, tuple[Callable[..., Any], int, int]] = {
    "len": (_len, 1, 1),
    "lower": (_lower, 1, 1),
    "upper": (_upper, 1, 1),
    "strip": (_strip, 1, 1),
    "contains": (_contains, 2, 2),
    "startswith": (_startswith, 2, 2),
    "endswith": (_endswith, 2, 2),
    "word_count": (_word_count, 1, 1),
    "exists": (_exists, 1, 1),
    "int": (_to_int, 1, 1),
    "float": (_to_float, 1, 1),
    "str": (_to_str, 1, 1),
    "abs": (_abs, 1, 1),
    "round": (_round, 1, 2),
    "min": (_min, 1, 16),
    "max": (_max, 1, 16),
}

#: ``str`` methods callable as ``field.method(...)``, with allowed argument counts.
STRING_METHODS: dict[str, tuple[int, int]] = {
    "startswith": (1, 1),
    "endswith": (1, 1),
    "lower": (0, 0),
    "upper": (0, 0),
    "strip": (0, 1),
    "lstrip": (0, 1),
    "rstrip": (0, 1),
    "split": (0, 1),
    "count": (1, 1),
    "find": (1, 1),
    "isdigit": (0, 0),
    "isalpha": (0, 0),
    "isalnum": (0, 0),
    "isspace": (0, 0),
    "islower": (0, 0),
    "isupper": (0, 0),
}

_BIN_OPS: dict[type[ast.operator], tuple[str, Callable[[Any, Any], Any]]] = {
    ast.Add: ("+", operator.add),
    ast.Sub: ("-", operator.sub),
    ast.Mult: ("*", operator.mul),
    ast.Div: ("/", operator.truediv),
    ast.FloorDiv: ("//", operator.floordiv),
    ast.Mod: ("%", operator.mod),
}

_CMP_OPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

_FORBIDDEN_HINTS: dict[type[ast.AST], str] = {
    ast.Lambda: "lambda expressions are not allowed",
    ast.ListComp: "comprehensions are not allowed",
    ast.SetComp: "comprehensions are not allowed",
    ast.DictComp: "comprehensions are not allowed",
    ast.GeneratorExp: "generator expressions are not allowed",
    ast.NamedExpr: "assignment expressions (:=) are not allowed",
    ast.JoinedStr: "f-strings are not allowed",
    ast.Await: "await is not allowed",
    ast.Yield: "yield is not allowed",
    ast.YieldFrom: "yield is not allowed",
    ast.Starred: "starred arguments are not allowed",
    ast.Dict: "dict literals are not allowed",
    ast.Set: "set literals are not allowed",
}


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float))


# --------------------------------------------------------------------------- compiler


class _Compiler:
    def __init__(self, source: str) -> None:
        self.source = source

    def error(self, message: str, node: ast.AST | None = None) -> ExprError:
        col = getattr(node, "col_offset", None)
        return ExprError(message, self.source, col)

    def compile(self, node: ast.AST) -> Getter:
        method = getattr(self, f"_c_{type(node).__name__}", None)
        if method is None:
            hint = _FORBIDDEN_HINTS.get(type(node))
            if hint is None:
                hint = f"{_describe(node)} is not allowed"
            raise self.error(hint, node)
        result: Getter = method(node)
        return result

    # literals ---------------------------------------------------------------

    def _c_Constant(self, node: ast.Constant) -> Getter:  # noqa: N802
        value = node.value
        if value is not None and not isinstance(value, (bool, int, float, str)):
            raise self.error(f"{type(value).__name__} literals are not allowed", node)
        return lambda row: value

    def _c_Tuple(self, node: ast.Tuple) -> Getter:  # noqa: N802
        items = [self.compile(elt) for elt in node.elts]
        return lambda row: [item(row) for item in items]

    _c_List = _c_Tuple  # noqa: N815

    # field access -------------------------------------------------------------

    def _check_name(self, name: str, node: ast.AST) -> None:
        if name.startswith("__"):
            raise self.error(f"names starting with '__' are not allowed: {name!r}", node)

    def _c_Name(self, node: ast.Name) -> Getter:  # noqa: N802
        name = node.id
        self._check_name(name, node)
        if name in FUNCTIONS:
            raise self.error(f"{name!r} is a function; call it like {name}(...)", node)
        return lambda row: row.get(name)

    def _c_Attribute(self, node: ast.Attribute) -> Getter:  # noqa: N802
        attr = node.attr
        self._check_name(attr, node)
        base = self.compile(node.value)

        def get(row: Mapping[str, Any]) -> Any:
            value = base(row)
            if isinstance(value, dict):
                return value.get(attr)
            if value is None:
                return None
            raise EvalError(f"cannot read field {attr!r} of a {_type_name(value)}")

        return get

    def _c_Subscript(self, node: ast.Subscript) -> Getter:  # noqa: N802
        base = self.compile(node.value)
        if isinstance(node.slice, ast.Slice):
            return self._slice(base, node.slice)
        index = self.compile(node.slice)

        def get(row: Mapping[str, Any]) -> Any:
            value = base(row)
            key = index(row)
            if value is None:
                return None
            if isinstance(value, dict):
                if not isinstance(key, str):
                    raise EvalError("object keys must be strings")
                return value.get(key)
            if isinstance(value, (list, str)):
                if not isinstance(key, int) or isinstance(key, bool):
                    raise EvalError(f"{_type_name(value)} index must be an integer")
                return value[key] if -len(value) <= key < len(value) else None
            raise EvalError(f"cannot index a {_type_name(value)}")

        return get

    def _slice(self, base: Getter, node: ast.Slice) -> Getter:
        parts = [
            None if p is None else self.compile(p) for p in (node.lower, node.upper, node.step)
        ]

        def get(row: Mapping[str, Any]) -> Any:
            value = base(row)
            if value is None:
                return None
            if not isinstance(value, (list, str)):
                raise EvalError(f"cannot slice a {_type_name(value)}")
            bounds = [None if p is None else p(row) for p in parts]
            for b in bounds:
                if b is not None and (not isinstance(b, int) or isinstance(b, bool)):
                    raise EvalError("slice bounds must be integers")
            if bounds[2] == 0:
                raise EvalError("slice step cannot be zero")
            return value[bounds[0] : bounds[1] : bounds[2]]

        return get

    # operators -------------------------------------------------------------

    def _c_BoolOp(self, node: ast.BoolOp) -> Getter:  # noqa: N802
        values = [self.compile(v) for v in node.values]
        if isinstance(node.op, ast.And):

            def all_of(row: Mapping[str, Any]) -> Any:
                result: Any = True
                for v in values:
                    result = v(row)
                    if not result:
                        return result
                return result

            return all_of

        def any_of(row: Mapping[str, Any]) -> Any:
            result: Any = False
            for v in values:
                result = v(row)
                if result:
                    return result
            return result

        return any_of

    def _c_UnaryOp(self, node: ast.UnaryOp) -> Getter:  # noqa: N802
        operand = self.compile(node.operand)
        if isinstance(node.op, ast.Not):
            return lambda row: not operand(row)
        if isinstance(node.op, (ast.USub, ast.UAdd)):
            negate = isinstance(node.op, ast.USub)

            def sign(row: Mapping[str, Any]) -> Any:
                value = operand(row)
                if not _is_number(value):
                    raise EvalError(f"unary minus/plus needs a number, got {_type_name(value)}")
                return -value if negate else +value

            return sign
        raise self.error(f"operator {_describe(node.op)} is not allowed", node)

    def _c_BinOp(self, node: ast.BinOp) -> Getter:  # noqa: N802
        op_info = _BIN_OPS.get(type(node.op))
        if op_info is None:
            raise self.error(f"operator {_describe(node.op)} is not allowed", node)
        symbol, func = op_info
        left = self.compile(node.left)
        right = self.compile(node.right)
        concat = isinstance(node.op, ast.Add)

        def binop(row: Mapping[str, Any]) -> Any:
            a = left(row)
            b = right(row)
            if _is_number(a) and _is_number(b):
                try:
                    return func(a, b)
                except ZeroDivisionError:
                    raise EvalError("division by zero") from None
                except OverflowError:
                    raise EvalError("numeric overflow") from None
            if concat and isinstance(a, str) and isinstance(b, str):
                return a + b
            if concat and isinstance(a, list) and isinstance(b, list):
                return a + b
            raise EvalError(
                f"unsupported operand types for {symbol}: {_type_name(a)} and {_type_name(b)}"
            )

        return binop

    def _c_Compare(self, node: ast.Compare) -> Getter:  # noqa: N802
        left = self.compile(node.left)
        steps: list[tuple[Callable[[Any, Any], bool], Getter]] = []
        for op, comparator in zip(node.ops, node.comparators, strict=False):
            steps.append((self._cmp_func(op, comparator), self.compile(comparator)))

        def compare(row: Mapping[str, Any]) -> bool:
            a = left(row)
            for func, get_b in steps:
                b = get_b(row)
                if not func(a, b):
                    return False
                a = b
            return True

        return compare

    def _cmp_func(self, op: ast.cmpop, comparator: ast.expr) -> Callable[[Any, Any], bool]:
        if isinstance(op, (ast.Is, ast.IsNot)):
            if not (isinstance(comparator, ast.Constant) and comparator.value is None):
                raise self.error("'is' / 'is not' can only be used with None", comparator)
            if isinstance(op, ast.Is):
                return lambda a, b: a is None
            return lambda a, b: a is not None
        if isinstance(op, (ast.In, ast.NotIn)):
            negate = isinstance(op, ast.NotIn)

            def membership(a: Any, b: Any) -> bool:
                if b is None:
                    found = False
                elif isinstance(b, str):
                    if not isinstance(a, str):
                        raise EvalError(f"'in <string>' needs a string, got {_type_name(a)}")
                    found = a in b
                elif isinstance(b, (list, dict)):
                    try:
                        found = a in b
                    except TypeError:  # unhashable value tested against an object
                        found = False
                else:
                    raise EvalError(f"'in' needs a string, array or object, got {_type_name(b)}")
                return found != negate

            return membership
        func = _CMP_OPS.get(type(op))
        if func is None:  # pragma: no cover - every cmpop is handled above
            raise self.error(f"comparison {_describe(op)} is not allowed", comparator)
        ordering = not isinstance(op, (ast.Eq, ast.NotEq))
        cmp = func

        def comparison(a: Any, b: Any) -> bool:
            if ordering:
                same_kind = (_is_number(a) and _is_number(b)) or (
                    type(a) is type(b) and isinstance(a, (str, list))
                )
                if not same_kind:
                    raise EvalError(f"cannot compare {_type_name(a)} with {_type_name(b)}")
            return bool(cmp(a, b))

        return comparison

    def _c_IfExp(self, node: ast.IfExp) -> Getter:  # noqa: N802
        test = self.compile(node.test)
        body = self.compile(node.body)
        orelse = self.compile(node.orelse)
        return lambda row: body(row) if test(row) else orelse(row)

    # calls -----------------------------------------------------------------

    def _c_Call(self, node: ast.Call) -> Getter:  # noqa: N802
        if node.keywords:
            raise self.error("keyword arguments are not allowed", node.keywords[0].value)
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                raise self.error("starred arguments are not allowed", arg)
        args = [self.compile(a) for a in node.args]
        func_node = node.func

        if isinstance(func_node, ast.Name):
            name = func_node.id
            spec = FUNCTIONS.get(name)
            if spec is None:
                allowed = ", ".join(sorted(FUNCTIONS))
                raise self.error(
                    f"function {name!r} is not allowed; allowed functions: {allowed}", func_node
                )
            func, lo, hi = spec
            self._check_arity(name, len(args), lo, hi, node)
            return _make_call(func, args)

        if isinstance(func_node, ast.Attribute):
            method = func_node.attr
            self._check_name(method, func_node)
            arity = STRING_METHODS.get(method)
            if arity is None:
                allowed = ", ".join(sorted(STRING_METHODS))
                raise self.error(
                    f"method {method!r} is not allowed; allowed string methods: {allowed}",
                    func_node,
                )
            self._check_arity(f".{method}", len(args), *arity, node)
            receiver = self.compile(func_node.value)
            return _make_method_call(method, receiver, args)

        raise self.error("only named functions and string methods can be called", func_node)

    def _check_arity(self, name: str, n: int, lo: int, hi: int, node: ast.AST) -> None:
        if lo <= n <= hi:
            return
        expected = str(lo) if lo == hi else f"{lo} to {hi}"
        plural = "" if expected == "1" else "s"
        raise self.error(f"{name}() takes {expected} argument{plural}, got {n}", node)


def _make_call(func: Callable[..., Any], args: list[Getter]) -> Getter:
    if len(args) == 1:
        (only,) = args
        return lambda row: func(only(row))
    return lambda row: func(*(a(row) for a in args))


def _make_method_call(method: str, receiver: Getter, args: list[Getter]) -> Getter:
    def call(row: Mapping[str, Any]) -> Any:
        value = receiver(row)
        if not isinstance(value, str):
            raise EvalError(f".{method}() needs a string, got {_type_name(value)}")
        argv = [a(row) for a in args]
        if method in ("startswith", "endswith"):
            argv = [_str_or_tuple(method, argv[0])]
        elif any(v is not None and not isinstance(v, str) for v in argv):
            raise EvalError(f".{method}() arguments must be strings")
        return getattr(value, method)(*argv)

    return call


def _describe(node: ast.AST) -> str:
    names = {
        "Pow": "'**'",
        "BitAnd": "'&'",
        "BitOr": "'|'",
        "BitXor": "'^'",
        "LShift": "'<<'",
        "RShift": "'>>'",
        "MatMult": "'@'",
        "Invert": "'~'",
    }
    kind = type(node).__name__
    return names.get(kind, kind)


# --------------------------------------------------------------------------- public API


def compile_expr(source: str) -> Getter:
    """Compile ``source`` into a function of a row (a mapping) returning a value.

    Raises :class:`ExprError` if the expression is invalid or not allowed.
    """
    if not source or not source.strip():
        raise ExprError("expression is empty")
    if len(source) > MAX_LENGTH:
        raise ExprError(f"expression is longer than {MAX_LENGTH} characters")
    text = source.strip()
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        col = (exc.offset - 1) if exc.offset else None
        raise ExprError(f"syntax error: {exc.msg}", text, col) from None
    except (RecursionError, MemoryError, ValueError):
        raise ExprError("expression is too deeply nested or invalid") from None
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise ExprError(f"expression has more than {MAX_NODES} syntax nodes")
    compiler = _Compiler(text)
    try:
        body = compiler.compile(tree.body)
    except RecursionError:
        raise ExprError("expression is too deeply nested") from None

    def run(row: Mapping[str, Any]) -> Any:
        try:
            return body(row)
        except EvalError:
            raise
        except (TypeError, ValueError, AttributeError, OverflowError, RecursionError) as exc:
            raise EvalError(str(exc)) from None

    return run


def compile_predicate(source: str) -> Predicate:
    """Like :func:`compile_expr` but the result is coerced to ``bool``."""
    getter = compile_expr(source)
    return lambda row: bool(getter(row))


def evaluate(source: str, row: Mapping[str, Any]) -> Any:
    """Compile and evaluate ``source`` against one row (convenient, not fast)."""
    return compile_expr(source)(row)
