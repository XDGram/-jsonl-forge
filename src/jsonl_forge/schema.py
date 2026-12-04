"""Validation against a practical subset of JSON Schema.

Supported keywords (anything else raises :class:`SchemaError` when the schema is
loaded, so a typo like ``"minLenght"`` never silently passes):

=====================  ===============================================================
``type``               ``string``, ``integer``, ``number``, ``boolean``, ``object``,
                       ``array``, ``null``, or a list of these. ``integer`` accepts
                       ``3`` and ``3.0``; booleans are never numbers.
``enum``               value must equal one of the listed values (JSON equality).
``const``              value must equal this value.
``required``           list of property names that must be present (objects).
``properties``         per-property subschemas (objects), nested to any depth.
``additionalProperties``  ``false`` forbids unlisted properties; a schema validates them.
``minLength``          minimum string length in Unicode code points.
``maxLength``          maximum string length in Unicode code points.
``minimum``            inclusive lower bound (numbers).
``maximum``            inclusive upper bound (numbers).
``exclusiveMinimum``   exclusive lower bound (numbers, draft 6+ numeric form).
``exclusiveMaximum``   exclusive upper bound (numbers, draft 6+ numeric form).
``items``              a schema every array element must match.
``minItems``           minimum array length.
``maxItems``           maximum array length.
=====================  ===============================================================

Annotation keywords (``$schema``, ``$id``, ``$comment``, ``title``,
``description``, ``default``, ``examples``) are accepted and ignored. Not
supported: ``$ref``, ``allOf``/``anyOf``/``oneOf``/``not``, ``pattern``,
``format``, ``patternProperties``, ``dependencies``, ``if``/``then``/``else``,
tuple-form ``items`` and ``uniqueItems``.
"""

from __future__ import annotations

import json
import math
import operator
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ANNOTATIONS",
    "SUPPORTED_KEYWORDS",
    "SchemaError",
    "Validator",
    "Violation",
    "load_schema",
]

SUPPORTED_KEYWORDS = frozenset(
    {
        "type",
        "enum",
        "const",
        "required",
        "properties",
        "additionalProperties",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "items",
        "minItems",
        "maxItems",
    }
)
ANNOTATIONS = frozenset(
    {"$schema", "$id", "$comment", "title", "description", "default", "examples"}
)
_TYPES = frozenset({"string", "integer", "number", "boolean", "object", "array", "null"})


class SchemaError(ValueError):
    """The schema itself is invalid or uses an unsupported keyword."""


@dataclass(frozen=True)
class Violation:
    """One reason a value does not match the schema."""

    path: str
    keyword: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


def _type_of(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "integer":
        if isinstance(value, bool):
            return False
        return isinstance(value, int) or (
            isinstance(value, float) and math.isfinite(value) and value.is_integer()
        )
    return _type_of(value) == expected


def _json_equal(a: Any, b: Any) -> bool:
    """Equality with JSON semantics: ``1 == 1.0`` but ``1 != true``."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b, strict=False))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def _child(path: str, key: str | int) -> str:
    if isinstance(key, int):
        return f"{path}[{key}]"
    if key.isidentifier():
        return f"{path}.{key}"
    return f"{path}[{json.dumps(key)}]"


Check = Callable[[Any, str, list[Violation]], None]


class _Compiler:
    """Turns a schema dict into a list of check functions, validating it on the way."""

    def compile(self, schema: Any, where: str) -> list[Check]:
        if schema is True or schema == {}:
            return []
        if schema is False:
            return [_never]
        if not isinstance(schema, dict):
            raise SchemaError(f"{where}: a schema must be an object or a boolean")
        unknown = set(schema) - SUPPORTED_KEYWORDS - ANNOTATIONS
        if unknown:
            supported = ", ".join(sorted(SUPPORTED_KEYWORDS))
            raise SchemaError(
                f"{where}: unsupported keyword(s) {', '.join(sorted(unknown))}; "
                f"supported: {supported}"
            )
        checks: list[Check] = []
        if "type" in schema:
            checks.append(self._type(schema["type"], where))
        if "enum" in schema:
            checks.append(self._enum(schema["enum"], where))
        if "const" in schema:
            checks.append(self._const(schema["const"]))
        for keyword in ("minLength", "maxLength", "minItems", "maxItems"):
            if keyword in schema:
                checks.append(self._size(keyword, schema[keyword], where))
        for keyword in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
            if keyword in schema:
                checks.append(self._bound(keyword, schema[keyword], where))
        if "required" in schema:
            checks.append(self._required(schema["required"], where))
        if "properties" in schema or "additionalProperties" in schema:
            checks.append(
                self._properties(
                    schema.get("properties", {}), schema.get("additionalProperties", True), where
                )
            )
        if "items" in schema:
            checks.append(self._items(schema["items"], where))
        return checks

    def _type(self, spec: Any, where: str) -> Check:
        names = [spec] if isinstance(spec, str) else spec
        if not isinstance(names, list) or not names or not all(n in _TYPES for n in names):
            raise SchemaError(
                f"{where}.type: must be one of {', '.join(sorted(_TYPES))} or a list of them"
            )
        label = names[0] if len(names) == 1 else " or ".join(names)

        def check(value: Any, path: str, out: list[Violation]) -> None:
            if not any(_matches_type(value, n) for n in names):
                out.append(Violation(path, "type", f"expected {label}, got {_type_of(value)}"))

        return check

    def _enum(self, options: Any, where: str) -> Check:
        if not isinstance(options, list) or not options:
            raise SchemaError(f"{where}.enum: must be a non-empty array")
        shown = json.dumps(options, ensure_ascii=False)
        if len(shown) > 80:
            shown = shown[:77] + "..."

        def check(value: Any, path: str, out: list[Violation]) -> None:
            if not any(_json_equal(value, option) for option in options):
                got = json.dumps(value, ensure_ascii=False)
                if len(got) > 40:
                    got = got[:37] + "..."
                out.append(Violation(path, "enum", f"{got} is not one of {shown}"))

        return check

    def _const(self, expected: Any) -> Check:
        def check(value: Any, path: str, out: list[Violation]) -> None:
            if not _json_equal(value, expected):
                out.append(Violation(path, "const", f"must equal {json.dumps(expected)}"))

        return check

    def _size(self, keyword: str, limit: Any, where: str) -> Check:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise SchemaError(f"{where}.{keyword}: must be a non-negative integer")
        is_string = keyword.endswith("Length")
        kind = str if is_string else list
        is_min = keyword.startswith("min")
        noun = "string" if is_string else "array"
        unit = "characters" if is_string else "items"

        def check(value: Any, path: str, out: list[Violation]) -> None:
            if not isinstance(value, kind):
                return
            n = len(value)
            if (n < limit) if is_min else (n > limit):
                relation = "shorter" if is_min else "longer"
                bound = "at least" if is_min else "at most"
                out.append(
                    Violation(
                        path,
                        keyword,
                        f"{noun} is {relation} than allowed: {n} {unit}, {bound} {limit} required",
                    )
                )

        return check

    def _bound(self, keyword: str, limit: Any, where: str) -> Check:
        if isinstance(limit, bool) or not isinstance(limit, (int, float)):
            raise SchemaError(f"{where}.{keyword}: must be a number")
        symbols: dict[str, tuple[str, Callable[[Any, Any], bool]]] = {
            "minimum": (">=", operator.ge),
            "maximum": ("<=", operator.le),
            "exclusiveMinimum": (">", operator.gt),
            "exclusiveMaximum": ("<", operator.lt),
        }
        symbol, compare = symbols[keyword]

        def check(value: Any, path: str, out: list[Violation]) -> None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return
            if not compare(value, limit):
                out.append(Violation(path, keyword, f"{value} is not {symbol} {limit}"))

        return check

    def _required(self, names: Any, where: str) -> Check:
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise SchemaError(f"{where}.required: must be an array of strings")

        def check(value: Any, path: str, out: list[Violation]) -> None:
            if not isinstance(value, dict):
                return
            for name in names:
                if name not in value:
                    out.append(Violation(path, "required", f"missing required property {name!r}"))

        return check

    def _properties(self, props: Any, additional: Any, where: str) -> Check:
        if not isinstance(props, dict):
            raise SchemaError(f"{where}.properties: must be an object")
        compiled = {
            name: self.compile(sub, f"{where}.properties.{name}") for name, sub in props.items()
        }
        if additional is True:
            extra: list[Check] | None = None
        elif additional is False:
            extra = [_never]
        else:
            extra = self.compile(additional, f"{where}.additionalProperties")

        def check(value: Any, path: str, out: list[Violation]) -> None:
            if not isinstance(value, dict):
                return
            for name, checks in compiled.items():
                if checks and name in value:
                    child = _child(path, name)
                    for c in checks:
                        c(value[name], child, out)
            if extra is None:
                return
            for name in value:
                if name in compiled:
                    continue
                if extra and extra[0] is _never:
                    out.append(
                        Violation(path, "additionalProperties", f"unexpected property {name!r}")
                    )
                    continue
                child = _child(path, name)
                for c in extra:
                    c(value[name], child, out)

        return check

    def _items(self, item_schema: Any, where: str) -> Check:
        if isinstance(item_schema, list):
            raise SchemaError(f"{where}.items: tuple-form items is not supported")
        checks = self.compile(item_schema, f"{where}.items")

        def check(value: Any, path: str, out: list[Violation]) -> None:
            if not isinstance(value, list) or not checks:
                return
            for i, item in enumerate(value):
                child = _child(path, i)
                for c in checks:
                    c(item, child, out)

        return check


def _never(value: Any, path: str, out: list[Violation]) -> None:
    out.append(Violation(path, "false", "no value is allowed here"))


class Validator:
    """A compiled schema. ``Validator(schema).errors(row)`` lists violations."""

    def __init__(self, schema: Any) -> None:
        self.schema = schema
        self._checks = _Compiler().compile(schema, "$")

    def errors(self, instance: Any) -> list[Violation]:
        out: list[Violation] = []
        for check in self._checks:
            check(instance, "$", out)
        return out

    def is_valid(self, instance: Any) -> bool:
        return not self.errors(instance)


def load_schema(path: str | os.PathLike[str]) -> Validator:
    """Read a JSON schema file and compile it."""
    try:
        with open(path, encoding="utf-8") as handle:
            schema = json.load(handle)
    except OSError as exc:
        raise SchemaError(f"cannot read schema {os.fspath(path)!r}: {exc.strerror}") from None
    except json.JSONDecodeError as exc:
        raise SchemaError(
            f"schema {os.fspath(path)!r} is not valid JSON: {exc.msg} "
            f"(line {exc.lineno}, column {exc.colno})"
        ) from None
    return Validator(schema)
