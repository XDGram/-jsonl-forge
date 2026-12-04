from __future__ import annotations

import gzip
import io
import json
import os
import sys
import tracemalloc
from pathlib import Path

import pytest

from jsonl_forge.cli import main
from jsonl_forge.io import (
    JsonlReader,
    MalformedLineError,
    dumps,
    open_binary,
    open_writer,
    read_rows,
    seekable_input,
)

from .conftest import FakeStdin, read_jsonl, write_jsonl


def _set_stdin(monkeypatch: pytest.MonkeyPatch, data: bytes) -> None:
    monkeypatch.setattr(sys, "stdin", FakeStdin(io.BufferedReader(io.BytesIO(data))))


def test_reads_rows_with_line_numbers_and_raw_bytes(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "a.jsonl", [{"a": 1}, {"a": "é"}])
    rows = list(read_rows(path))
    assert [r.line_no for r in rows] == [1, 2]
    assert rows[1].data == {"a": "é"}
    assert rows[1].raw == json.dumps({"a": "é"}, ensure_ascii=False).encode()


def test_blank_lines_and_crlf_are_handled(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    path.write_bytes(b'{"a": 1}\r\n\r\n   \n{"a": 2}')  # no trailing newline
    reader = JsonlReader(path)
    rows = list(reader)
    assert [r.data["a"] for r in rows] == [1, 2]
    assert [r.line_no for r in rows] == [1, 4]
    assert reader.stats.blank == 2
    assert rows[0].raw == b'{"a": 1}'


def test_malformed_lines_are_reported_and_skipped(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    path.write_bytes(b'{"a": 1}\n{"a": \n[1, 2]\n"x"\n\xff\xfe\n{"a": 2}\n')
    seen: list[MalformedLineError] = []
    reader = JsonlReader(path, on_error=seen.append)
    assert [r.data["a"] for r in reader] == [1, 2]
    assert reader.stats.malformed == 4
    assert [e.line_no for e in seen] == [2, 3, 4, 5]
    assert "invalid JSON" in seen[0].reason
    assert "expected a JSON object, got array" in seen[1].reason
    assert "got string" in seen[2].reason
    assert "invalid UTF-8" in seen[3].reason
    assert str(seen[0]).startswith(f"{path}: line 2:")


def test_strict_stops_at_first_malformed_line(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    path.write_bytes(b'{"a": 1}\nnope\n{"a": 2}\n')
    reader = JsonlReader(path, strict=True)
    got: list[dict[str, object]] = []
    with pytest.raises(MalformedLineError) as info:
        got.extend(row.data for row in reader)
    assert got == [{"a": 1}]
    assert info.value.line_no == 2


def test_deeply_nested_line_is_malformed_not_a_crash(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    path.write_bytes(b'{"a": ' + b"[" * 100_000 + b"]" * 100_000 + b"}\n" + b'{"a": 1}\n')
    reader = JsonlReader(path)
    assert [r.data for r in reader] == [{"a": 1}]
    assert reader.stats.malformed == 1


@pytest.mark.parametrize("name", ["a.jsonl.gz", "no_suffix.jsonl"])
def test_gzip_input_detected_by_suffix_or_magic(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    with gzip.open(path, "wb") as handle:
        handle.write(b'{"a": 1}\n{"a": 2}\n')
    assert [r.data["a"] for r in read_rows(path)] == [1, 2]


def test_corrupt_gzip_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl.gz"
    data = gzip.compress(b'{"a": 1}\n' * 1000)
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(MalformedLineError, match="corrupt gzip"):
        list(read_rows(path))


def test_stdin_plain_and_gzip(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_stdin(monkeypatch, b'{"a": 1}\n')
    assert [r.data for r in read_rows("-")] == [{"a": 1}]
    _set_stdin(monkeypatch, gzip.compress(b'{"a": 2}\n'))
    assert [r.data for r in read_rows(None)] == [{"a": 2}]


def test_stdin_is_not_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_stdin(monkeypatch, b'{"a": 1}\n')
    list(read_rows("-"))
    assert not sys.stdin.buffer.closed
    handle = open_binary("-")
    handle.close()
    assert not sys.stdin.buffer.closed


def test_writer_is_atomic_and_leaves_no_temp_files(tmp_path: Path) -> None:
    target = tmp_path / "out" / "x.jsonl"
    with open_writer(target) as out:
        out.write_obj({"a": 1})
        out.write_raw(b'{"b":2}')
        assert not target.exists()  # nothing visible until the writer closes
    assert read_jsonl(target) == [{"a": 1}, {"b": 2}]
    assert os.listdir(target.parent) == ["x.jsonl"]


def test_writer_failure_keeps_previous_file(tmp_path: Path) -> None:
    target = tmp_path / "x.jsonl"
    target.write_text('{"old": true}\n')

    def write_then_fail() -> None:
        with open_writer(target) as out:
            out.write_obj({"new": True})
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        write_then_fail()
    assert read_jsonl(target) == [{"old": True}]
    assert os.listdir(tmp_path) == ["x.jsonl"]


def test_writer_gzip_roundtrip(tmp_path: Path) -> None:
    target = tmp_path / "x.jsonl.gz"
    with open_writer(target) as out:
        out.write_obj({"a": "ü"})
    assert gzip.decompress(target.read_bytes()) == '{"a":"ü"}\n'.encode()
    assert [r.data for r in read_rows(target)] == [{"a": "ü"}]


def test_writer_stdout(capsysbinary: pytest.CaptureFixture[bytes]) -> None:
    with open_writer("-") as out:
        out.write_obj({"a": 1})
        out.flush()
    assert capsysbinary.readouterr().out == b'{"a":1}\n'


def test_in_place_rewrite_is_safe(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "x.jsonl", [{"n": i} for i in range(100)])
    assert main(["filter", str(path), "--where", "n % 2 == 0", "-o", str(path), "-q"]) == 0
    assert [r["n"] for r in read_jsonl(path)] == list(range(0, 100, 2))


def test_seekable_input_spools_stdin(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _set_stdin(monkeypatch, gzip.compress(b'{"a": 1}\n'))
    with seekable_input("-") as path:
        assert [r.data for r in read_rows(path)] == [{"a": 1}]
        assert [r.data for r in read_rows(path)] == [{"a": 1}]
        spooled = path
    assert not os.path.exists(spooled)
    real = write_jsonl(tmp_path / "r.jsonl", [{"a": 1}])
    with seekable_input(real) as path:
        assert path == str(real)


def test_dumps_is_compact_and_unicode() -> None:
    assert dumps({"a": [1, "é"]}) == '{"a":[1,"é"]}'.encode()


def _peak_filter_memory(tmp_path: Path, n: int) -> int:
    path = tmp_path / f"big{n}.jsonl"
    line = json.dumps({"id": 0, "text": "lorem ipsum dolor sit amet " * 8, "label": "a"})
    with open(path, "w") as handle:
        for i in range(n):
            handle.write(line.replace('"id": 0', f'"id": {i}', 1) + "\n")
    out = tmp_path / f"out{n}.jsonl"
    tracemalloc.start()
    try:
        code = main(["filter", str(path), "--where", "id % 3 != 0", "-o", str(out), "-q"])
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert code == 0
    return peak


def test_streaming_memory_stays_flat(tmp_path: Path) -> None:
    """Peak memory for 10x more rows stays essentially the same (streaming, not loading)."""
    small = _peak_filter_memory(tmp_path, 5_000)
    large = _peak_filter_memory(tmp_path, 50_000)
    # The 50k-row file is ~12 MB; loading it would grow the peak by >10 MB.
    assert large < small + 512 * 1024, (small, large)


def test_utf8_bom_on_first_line_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "bom.jsonl"
    path.write_bytes(b'\xef\xbb\xbf{"a": 1}\n{"a": 2}\n')
    rows = list(read_rows(path))
    assert [r.data["a"] for r in rows] == [1, 2]
    assert rows[0].raw == b'{"a": 1}'
