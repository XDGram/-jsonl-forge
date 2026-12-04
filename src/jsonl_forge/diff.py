"""Row-level diff of two JSONL files keyed by one or more fields.

Memory: one 16-byte digest and a line number per key of the *old* file, plus
the rows that changed. Rows are compared as canonical JSON (object key order
does not matter). Three passes: index ``a``, stream ``b`` against the index,
then re-read ``a`` to fetch old versions of removed and changed rows.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .fields import canonical, get_path, key_of
from .io import Row

__all__ = ["DiffEntry", "DiffResult", "diff_files", "field_changes"]


@dataclass
class DiffEntry:
    op: str  # "added", "removed" or "changed"
    key: Any
    line_a: int | None = None
    line_b: int | None = None
    old: dict[str, Any] | None = None
    new: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op": self.op, "key": self.key}
        if self.line_a is not None:
            out["line_a"] = self.line_a
        if self.line_b is not None:
            out["line_b"] = self.line_b
        if self.op == "changed" and self.old is not None and self.new is not None:
            out["changes"] = field_changes(self.old, self.new)
        elif self.op == "added":
            out["row"] = self.new
        elif self.op == "removed":
            out["row"] = self.old
        return out


@dataclass
class DiffResult:
    added: list[DiffEntry] = field(default_factory=list)
    removed: list[DiffEntry] = field(default_factory=list)
    changed: list[DiffEntry] = field(default_factory=list)
    unchanged: int = 0
    rows_a: int = 0
    rows_b: int = 0
    missing_key_a: int = 0
    missing_key_b: int = 0
    duplicate_keys_a: int = 0
    duplicate_keys_b: int = 0

    def entries(self) -> list[DiffEntry]:
        return [*self.removed, *self.changed, *self.added]

    def summary(self) -> dict[str, int]:
        return {
            "rows_a": self.rows_a,
            "rows_b": self.rows_b,
            "added": len(self.added),
            "removed": len(self.removed),
            "changed": len(self.changed),
            "unchanged": self.unchanged,
            "missing_key_a": self.missing_key_a,
            "missing_key_b": self.missing_key_b,
            "duplicate_keys_a": self.duplicate_keys_a,
            "duplicate_keys_b": self.duplicate_keys_b,
        }


def _digest(data: dict[str, Any], ignore: frozenset[str]) -> bytes:
    if ignore:
        data = {k: v for k, v in data.items() if k not in ignore}
    return hashlib.blake2b(canonical(data).encode("utf-8"), digest_size=16).digest()


def field_changes(old: dict[str, Any], new: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Top-level fields whose values differ. A side is omitted when the field is absent."""
    changes: dict[str, dict[str, Any]] = {}
    for name in [*old, *(k for k in new if k not in old)]:
        in_old, in_new = name in old, name in new
        if in_old and in_new and canonical(old[name]) == canonical(new[name]):
            continue
        change: dict[str, Any] = {}
        if in_old:
            change["old"] = old[name]
        if in_new:
            change["new"] = new[name]
        changes[name] = change
    return changes


def diff_files(
    path_a: str,
    path_b: str,
    keys: Sequence[str],
    *,
    read: Callable[[str], Iterable[Row]],
    ignore: Sequence[str] = (),
) -> DiffResult:
    """Diff two re-readable files. ``read`` turns a path into rows."""
    if not keys:
        raise ValueError("at least one key field is required")
    ignored = frozenset(ignore)
    result = DiffResult()

    index: dict[str, tuple[int, bytes]] = {}
    for row in read(path_a):
        result.rows_a += 1
        key = key_of(row.data, keys)
        if key is None:
            result.missing_key_a += 1
            continue
        if key in index:
            result.duplicate_keys_a += 1
            continue
        index[key] = (row.line_no, _digest(row.data, ignored))

    seen_b: set[str] = set()
    pending_old: dict[str, DiffEntry] = {}
    for row in read(path_b):
        result.rows_b += 1
        key = key_of(row.data, keys)
        if key is None:
            result.missing_key_b += 1
            continue
        if key in seen_b:
            result.duplicate_keys_b += 1
            continue
        seen_b.add(key)
        found = index.get(key)
        key_value = _key_value(row.data, keys)
        if found is None:
            result.added.append(DiffEntry("added", key_value, line_b=row.line_no, new=row.data))
        elif found[1] == _digest(row.data, ignored):
            result.unchanged += 1
        else:
            entry = DiffEntry(
                "changed", key_value, line_a=found[0], line_b=row.line_no, new=row.data
            )
            result.changed.append(entry)
            pending_old[key] = entry

    removed_keys = {k for k in index if k not in seen_b}
    del seen_b
    if removed_keys or pending_old:
        for row in read(path_a):
            key = key_of(row.data, keys)
            if key is None or index.get(key, (0,))[0] != row.line_no:
                continue
            if key in removed_keys:
                result.removed.append(
                    DiffEntry(
                        "removed", _key_value(row.data, keys), line_a=row.line_no, old=row.data
                    )
                )
            elif key in pending_old:
                pending_old[key].old = row.data
                if ignored:
                    pending_old[key].old = {k: v for k, v in row.data.items() if k not in ignored}
                    entry = pending_old[key]
                    entry.new = {k: v for k, v in (entry.new or {}).items() if k not in ignored}
    return result


def _key_value(data: dict[str, Any], keys: Sequence[str]) -> Any:
    values = [get_path(data, k) for k in keys]
    return values[0] if len(values) == 1 else values
