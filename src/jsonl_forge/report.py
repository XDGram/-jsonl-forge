"""Run summaries and plain-text tables for terminal output."""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import IO, Any

__all__ = ["Summary", "fmt_int", "render_table", "truncate"]


def fmt_int(n: int) -> str:
    return f"{n:,}"


def truncate(text: str, width: int) -> str:
    """Single-line, width-limited version of ``text``."""
    text = " ".join(text.split())
    if len(text) <= width:
        return text
    return text[: max(width - 1, 0)] + "…"


def render_table(
    headers: Sequence[str], rows: Sequence[Sequence[str]], *, align: str | None = None
) -> str:
    """Render an aligned plain-text table.

    ``align`` is one character per column: ``l`` (left) or ``r`` (right).
    """
    align = align or "l" * len(headers)
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt(cells: Sequence[str]) -> str:
        parts = [
            cell.rjust(widths[i]) if align[i] == "r" else cell.ljust(widths[i])
            for i, cell in enumerate(cells)
        ]
        return "  ".join(parts).rstrip()

    lines = [fmt(headers), "  ".join("─" * w for w in widths)]
    lines.extend(fmt(row) for row in rows)
    return "\n".join(lines)


@dataclass
class Summary:
    """What a command did: rows in, rows out, and why rows were dropped."""

    command: str
    rows_in: int = 0
    rows_out: int = 0
    dropped: Counter[str] = field(default_factory=Counter)
    errors: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def drop(self, reason: str, n: int = 1) -> None:
        self.dropped[reason] += n

    @property
    def total_dropped(self) -> int:
        return sum(self.dropped.values())

    def line(self) -> str:
        text = (
            f"jf {self.command}: {fmt_int(self.rows_in)} rows in, "
            f"{fmt_int(self.rows_out)} out, {fmt_int(self.total_dropped)} dropped"
        )
        if self.dropped:
            reasons = ", ".join(
                f"{fmt_int(n)} {reason}" for reason, n in self.dropped.most_common()
            )
            text += f" ({reasons})"
        return text

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "command": self.command,
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "rows_dropped": self.total_dropped,
            "dropped": dict(self.dropped.most_common()),
        }
        out.update(self.extra)
        if self.errors:
            out["errors"] = self.errors
        return out

    def emit(self, *, as_json: bool, stream: IO[str] | None = None) -> None:
        stream = stream or sys.stderr
        if as_json:
            stream.write(json.dumps(self.to_dict(), ensure_ascii=False) + "\n")
        else:
            stream.write(self.line() + "\n")
        stream.flush()
