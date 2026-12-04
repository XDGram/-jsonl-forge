"""Single-pass dataset profiling for ``jf stats``.

Everything is computed in one streaming pass with bounded memory:

* types and null rates are plain counters;
* string and array lengths go into a ``Counter`` keyed by length, which gives
  *exact* percentiles while using memory proportional to the number of distinct
  lengths (small in practice) rather than the number of rows;
* top values use a pruned counter: exact while a field has at most
  ``capacity`` distinct values, approximate (and flagged as such) beyond that.

Nested objects are flattened into dotted paths (``meta.lang``) up to ``max_depth``.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .io import Row
from .report import fmt_int, render_table, truncate

__all__ = ["DatasetStats", "FieldStats", "TopValues", "compute_stats", "json_type"]

PERCENTILES = (50, 90, 99)
_MAX_TRACKED_LEN = 200


def json_type(value: Any) -> str:
    """The JSON type name of a parsed value."""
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


class TopValues:
    """Frequency counter with bounded memory.

    Counts are exact until more than ``2 * capacity`` distinct values have been
    seen; then the counter is pruned to the ``capacity`` most frequent values and
    marked approximate (surviving counts become lower bounds).
    """

    def __init__(self, capacity: int = 1000) -> None:
        self.capacity = capacity
        self.counts: Counter[tuple[str, Any]] = Counter()
        self.approximate = False

    def add(self, key: tuple[str, Any]) -> None:
        counts = self.counts
        counts[key] += 1
        if len(counts) > 2 * self.capacity:
            self.counts = Counter(dict(counts.most_common(self.capacity)))
            self.approximate = True

    @property
    def distinct(self) -> int | None:
        """Exact number of distinct values, or ``None`` once pruning kicked in."""
        return None if self.approximate else len(self.counts)

    def most_common(self, n: int) -> list[tuple[Any, int]]:
        return [(value, count) for (_, value), count in self.counts.most_common(n)]


@dataclass
class FieldStats:
    """Statistics for one (possibly nested) field."""

    path: str
    present: int = 0
    types: Counter[str] = field(default_factory=Counter)
    lengths: Counter[int] = field(default_factory=Counter)
    num_count: int = 0
    num_min: float = math.inf
    num_max: float = -math.inf
    num_sum: float = 0.0
    top: TopValues = field(default_factory=TopValues)

    @property
    def nulls(self) -> int:
        return self.types.get("null", 0)

    def add(self, value: Any) -> None:
        self.present += 1
        kind = json_type(value)
        self.types[kind] += 1
        if kind == "string":
            self.lengths[len(value)] += 1
            if len(value) <= _MAX_TRACKED_LEN:
                self.top.add(("s", value))
        elif kind == "array":
            self.lengths[len(value)] += 1
        elif kind in ("integer", "number"):
            self.num_count += 1
            self.num_sum += value
            self.num_min = min(self.num_min, value)
            self.num_max = max(self.num_max, value)
            self.top.add(("n", value))
        elif kind == "boolean":
            self.top.add(("b", value))

    def length_summary(self) -> dict[str, float] | None:
        total = sum(self.lengths.values())
        if not total:
            return None
        ordered = sorted(self.lengths.items())
        out: dict[str, float] = {
            "min": ordered[0][0],
            "mean": round(sum(k * c for k, c in ordered) / total, 2),
        }
        for p in PERCENTILES:
            out[f"p{p}"] = _percentile(ordered, total, p)
        out["max"] = ordered[-1][0]
        return out

    def to_dict(self, rows: int, top: int) -> dict[str, Any]:
        out: dict[str, Any] = {
            "path": self.path,
            "present": self.present,
            "missing": rows - self.present,
            "nulls": self.nulls,
            "null_rate": round(self.nulls / rows, 6) if rows else 0.0,
            "missing_rate": round((rows - self.present) / rows, 6) if rows else 0.0,
            "types": dict(self.types.most_common()),
        }
        lengths = self.length_summary()
        if lengths is not None:
            out["length"] = lengths
        if self.num_count:
            out["numeric"] = {
                "min": self.num_min,
                "mean": round(self.num_sum / self.num_count, 6),
                "max": self.num_max,
            }
        if self.top.counts:
            out["distinct"] = self.top.distinct
            out["top_values"] = [
                {"value": value, "count": count} for value, count in self.top.most_common(top)
            ]
            out["top_values_approximate"] = self.top.approximate
        return out


def _percentile(ordered: list[tuple[int, int]], total: int, p: int) -> int:
    """Nearest-rank percentile over a sorted ``(value, count)`` histogram."""
    rank = max(1, math.ceil(p / 100 * total))
    seen = 0
    for value, count in ordered:
        seen += count
        if seen >= rank:
            return value
    return ordered[-1][0]  # pragma: no cover - rank <= total always hits above


@dataclass
class DatasetStats:
    """Result of :func:`compute_stats`."""

    rows: int = 0
    fields: dict[str, FieldStats] = field(default_factory=dict)
    malformed: int = 0
    top: int = 5

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "malformed_lines": self.malformed,
            "fields": [f.to_dict(self.rows, self.top) for f in self.fields.values()],
        }

    def render(self, width: int = 48) -> str:
        header = (
            f"rows: {fmt_int(self.rows)}   fields: {len(self.fields)}   "
            f"malformed lines: {fmt_int(self.malformed)}"
        )
        if not self.fields:
            return header
        table_rows = []
        for f in self.fields.values():
            types = _format_types(f.types, f.present)
            present = _pct(f.present, self.rows)
            nulls = _pct(f.nulls, self.rows)
            lengths = f.length_summary()
            if lengths and sum(f.lengths.values()) >= f.num_count:
                length_text = "{p50:g} / {p90:g} / {p99:g} / {max:g}".format(**lengths)
            elif f.num_count:
                length_text = f"{_num(f.num_min)} … {_num(f.num_max)}"
            else:
                length_text = "-"
            top = f.top.most_common(self.top)
            if top and top[0][1] > 1:
                prefix = "~" if f.top.approximate else ""
                top_text = ", ".join(f"{_value_text(v)} ({prefix}{fmt_int(c)})" for v, c in top)
            elif top:
                top_text = "(all unique)" if f.top.distinct else "(mostly unique)"
            else:
                top_text = "-"
            table_rows.append(
                [f.path, types, present, nulls, length_text, truncate(top_text, width)]
            )
        table = render_table(
            ["field", "types", "present", "null", "len p50/p90/p99/max | range", "top values"],
            table_rows,
            align="llrrrl",
        )
        return f"{header}\n\n{table}"


def _num(value: float) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def _value_text(value: Any) -> str:
    if isinstance(value, str):
        return repr(truncate(value, 24))
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "-"


def _format_types(types: Counter[str], present: int) -> str:
    if len(types) == 1:
        return next(iter(types))
    return ", ".join(f"{t} {100 * n / present:.0f}%" for t, n in types.most_common())


def compute_stats(rows: Iterable[Row], *, top: int = 5, max_depth: int = 3) -> DatasetStats:
    """Profile ``rows`` in a single pass."""
    result = DatasetStats(top=top)
    fields = result.fields

    def visit(obj: dict[str, Any], prefix: str, depth: int) -> None:
        for key, value in obj.items():
            path = f"{prefix}{key}"
            stats = fields.get(path)
            if stats is None:
                stats = fields[path] = FieldStats(path)
            stats.add(value)
            if depth < max_depth and isinstance(value, dict):
                visit(value, f"{path}.", depth + 1)

    for row in rows:
        result.rows += 1
        visit(row.data, "", 1)
    return result
