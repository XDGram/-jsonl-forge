"""Field paths and record keys shared by several commands."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["MISSING", "canonical", "get_path", "key_of", "parse_fields"]


class _Missing:
    """Sentinel for a field that is absent (as opposed to present and ``null``)."""

    _instance: _Missing | None = None

    def __new__(cls) -> _Missing:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "MISSING"

    def __bool__(self) -> bool:
        return False


MISSING: Any = _Missing()


def get_path(data: Mapping[str, Any], path: str) -> Any:
    """Return the value at a dotted ``path`` such as ``meta.lang``, or :data:`MISSING`.

    A key that itself contains dots is found too: ``get_path(row, "a.b")`` first
    tries the literal key ``"a.b"``.
    """
    if path in data:
        return data[path]
    current: Any = data
    for part in path.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.lstrip("-").isdigit():
            index = int(part)
            if -len(current) <= index < len(current):
                current = current[index]
            else:
                return MISSING
        else:
            return MISSING
    return current


def canonical(value: Any) -> str:
    """Stable JSON text for ``value``: object keys sorted, no whitespace."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def key_of(data: Mapping[str, Any], fields: Sequence[str]) -> str | None:
    """Canonical key for ``fields`` of ``data``, or ``None`` if any field is missing."""
    values = []
    for name in fields:
        value = get_path(data, name)
        if value is MISSING:
            return None
        values.append(value)
    return canonical(values[0] if len(values) == 1 else values)


def parse_fields(specs: Sequence[str] | None) -> list[str]:
    """Flatten ``--key a --key b,c`` style options into ``["a", "b", "c"]``."""
    out: list[str] = []
    for spec in specs or ():
        out.extend(part.strip() for part in spec.split(",") if part.strip())
    return out
