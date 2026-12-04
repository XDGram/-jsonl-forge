from __future__ import annotations

import gzip
import io
import json
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from jsonl_forge.cli import main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def write_jsonl(path: Path, rows: Iterable[Any], *, gz: bool = False) -> Path:
    text = "".join(
        (row if isinstance(row, str) else json.dumps(row, ensure_ascii=False)) + "\n"
        for row in rows
    )
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener: Callable[..., Any] = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_lines(data: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in data.splitlines() if line.strip()]


class FakeStdin(io.TextIOWrapper):
    def isatty(self) -> bool:
        return False


@dataclass
class Result:
    code: int
    stdout: bytes
    stderr: str

    @property
    def rows(self) -> list[dict[str, Any]]:
        return parse_lines(self.stdout)

    @property
    def json(self) -> Any:
        return json.loads(self.stdout)

    @property
    def summary(self) -> dict[str, Any]:
        """The JSON summary line a streaming command writes to stderr with --json."""
        return json.loads(self.stderr.strip().splitlines()[-1])


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Result]:
    """Run ``jf`` in-process with optional stdin bytes, capturing stdout/stderr."""

    def _run(*argv: str, stdin: bytes | str = b"") -> Result:
        if isinstance(stdin, str):
            stdin = stdin.encode("utf-8")
        fake_in = FakeStdin(io.BufferedReader(io.BytesIO(stdin)), encoding="utf-8")
        out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", write_through=True)
        err = io.StringIO()
        monkeypatch.setattr(sys, "stdin", fake_in)
        monkeypatch.setattr(sys, "stdout", out)
        monkeypatch.setattr(sys, "stderr", err)
        code = main(list(argv))
        out.flush()
        assert isinstance(out.buffer, io.BytesIO)
        return Result(code, out.buffer.getvalue(), err.getvalue())

    return _run


@pytest.fixture
def rows_file(tmp_path: Path) -> Callable[..., Path]:
    counter = iter(range(10_000))

    def _make(rows: Iterable[Any], *, name: str | None = None, gz: bool = False) -> Path:
        filename = name or f"data{next(counter)}.jsonl" + (".gz" if gz else "")
        return write_jsonl(tmp_path / filename, rows, gz=gz)

    return _make
