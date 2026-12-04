from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pytest

from jsonl_forge.diff import diff_files, field_changes
from jsonl_forge.io import Row, read_rows

from .conftest import write_jsonl


def _read(path: str) -> Iterable[Row]:
    return read_rows(path)


def test_added_removed_changed(tmp_path: Path) -> None:
    a = write_jsonl(
        tmp_path / "a.jsonl",
        [
            {"id": 1, "t": "same"},
            {"id": 2, "t": "old", "x": 1},
            {"id": 3, "t": "gone"},
            {"t": "no key"},
            {"id": 1, "t": "duplicate key"},
        ],
    )
    b = write_jsonl(
        tmp_path / "b.jsonl",
        [
            {"t": "same", "id": 1},  # key order does not matter
            {"id": 2, "t": "new", "y": 2},
            {"id": 4, "t": "fresh"},
            {"id": 4, "t": "dup in b"},
        ],
    )
    result = diff_files(str(a), str(b), ["id"], read=_read)
    assert result.summary() == {
        "rows_a": 5,
        "rows_b": 4,
        "added": 1,
        "removed": 1,
        "changed": 1,
        "unchanged": 1,
        "missing_key_a": 1,
        "missing_key_b": 0,
        "duplicate_keys_a": 1,
        "duplicate_keys_b": 1,
    }
    (changed,) = result.changed
    assert changed.to_dict() == {
        "op": "changed",
        "key": 2,
        "line_a": 2,
        "line_b": 2,
        "changes": {"t": {"old": "old", "new": "new"}, "x": {"old": 1}, "y": {"new": 2}},
    }
    assert result.removed[0].to_dict() == {
        "op": "removed",
        "key": 3,
        "line_a": 3,
        "row": {"id": 3, "t": "gone"},
    }
    assert result.added[0].to_dict() == {
        "op": "added",
        "key": 4,
        "line_b": 3,
        "row": {"id": 4, "t": "fresh"},
    }
    assert [e.op for e in result.entries()] == ["removed", "changed", "added"]


def test_composite_keys_and_ignore(tmp_path: Path) -> None:
    a = write_jsonl(tmp_path / "a.jsonl", [{"u": 1, "v": "a", "ts": 1, "t": "x"}])
    b = write_jsonl(tmp_path / "b.jsonl", [{"u": 1, "v": "a", "ts": 2, "t": "x"}])
    assert len(diff_files(str(a), str(b), ["u", "v"], read=_read).changed) == 1
    result = diff_files(str(a), str(b), ["u", "v"], read=_read, ignore=["ts"])
    assert result.unchanged == 1
    b2 = write_jsonl(tmp_path / "b2.jsonl", [{"u": 1, "v": "a", "ts": 3, "t": "y"}])
    (entry,) = diff_files(str(a), str(b2), ["u", "v"], read=_read, ignore=["ts"]).changed
    assert entry.key == [1, "a"]
    assert entry.to_dict()["changes"] == {"t": {"old": "x", "new": "y"}}


def test_identical_files(tmp_path: Path) -> None:
    a = write_jsonl(tmp_path / "a.jsonl", [{"id": i} for i in range(10)])
    result = diff_files(str(a), str(a), ["id"], read=_read)
    assert result.unchanged == 10
    assert result.entries() == []


def test_key_required() -> None:
    with pytest.raises(ValueError, match="key"):
        diff_files("a", "b", [], read=_read)


def test_field_changes_uses_json_semantics() -> None:
    assert field_changes({"a": {"x": 1, "y": 2}}, {"a": {"y": 2, "x": 1}}) == {}
    assert field_changes({"a": 1}, {"a": True}) == {"a": {"old": 1, "new": True}}
