"""Streaming JSONL input and output.

Everything in jsonl-forge flows through this module. Input is read as bytes, one
line at a time, so memory stays flat regardless of file size, and a bad byte or
a truncated line only affects that line. Gzip is detected from the ``.gz``
suffix or, for stdin, from the gzip magic number, so ``zcat`` is never needed.

Output is written atomically when going to a file: rows are streamed to a
temporary file next to the target, which is renamed into place only when the
command succeeds. That makes ``jf filter data.jsonl -o data.jsonl`` safe and
means a crashed run never leaves a half-written dataset behind.
"""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import os
import shutil
import sys
import tempfile
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import IO, Any, NamedTuple, cast

__all__ = [
    "STDIO",
    "JsonlReader",
    "JsonlWriter",
    "MalformedLineError",
    "ReadStats",
    "Row",
    "dumps",
    "is_stdio",
    "open_binary",
    "open_writer",
    "read_rows",
    "seekable_input",
]

STDIO = "-"
_GZIP_MAGIC = b"\x1f\x8b"
_UTF8_BOM = b"\xef\xbb\xbf"
_BUFFER_SIZE = 1 << 20


class Row(NamedTuple):
    """One parsed JSONL record.

    ``raw`` holds the original line bytes (without the newline) so commands that
    pass rows through unchanged can write them back byte-for-byte, which is both
    faster and lossless (no float or unicode re-formatting).
    """

    line_no: int
    data: dict[str, Any]
    raw: bytes


class MalformedLineError(ValueError):
    """A line that is not a valid JSON object."""

    def __init__(self, line_no: int, reason: str, source: str = STDIO) -> None:
        self.line_no = line_no
        self.reason = reason
        self.source = source
        super().__init__(f"{_display_name(source)}: line {line_no}: {reason}")


@dataclass
class ReadStats:
    """Counters collected while reading a JSONL stream."""

    lines: int = 0
    rows: int = 0
    blank: int = 0
    malformed: int = 0
    errors: list[MalformedLineError] = field(default_factory=list)

    #: Keep at most this many errors in memory; the counter keeps counting.
    max_errors: int = 1000

    def record(self, error: MalformedLineError) -> None:
        self.malformed += 1
        if len(self.errors) < self.max_errors:
            self.errors.append(error)


def is_stdio(path: str | os.PathLike[str] | None) -> bool:
    return path is None or os.fspath(path) == STDIO


def _display_name(path: str | os.PathLike[str] | None) -> str:
    return "<stdin>" if is_stdio(path) else os.fspath(path)  # type: ignore[arg-type]


def open_binary(path: str | os.PathLike[str] | None) -> io.BufferedIOBase:
    """Open ``path`` (or stdin for ``-``/``None``) for binary reading, decompressing gzip.

    Closing the returned handle never closes the process's stdin.
    """
    if is_stdio(path):
        stdin: IO[bytes] = sys.stdin.buffer
        peekable = stdin if isinstance(stdin, io.BufferedReader) else None
        if peekable is not None and peekable.peek(2)[:2] == _GZIP_MAGIC:
            return gzip.GzipFile(fileobj=peekable, mode="rb")
        return _Unclosable(stdin)
    fspath = os.fspath(path)  # type: ignore[arg-type]
    handle = cast(io.BufferedReader, open(fspath, "rb", buffering=_BUFFER_SIZE))  # noqa: SIM115
    if fspath.endswith(".gz") or handle.peek(2)[:2] == _GZIP_MAGIC:
        handle.close()
        return gzip.GzipFile(fspath, "rb")
    return handle


class _Unclosable(io.BufferedIOBase):
    """Read-through wrapper whose ``close`` leaves the wrapped stream open."""

    def __init__(self, inner: IO[bytes]) -> None:
        super().__init__()
        self._inner = inner

    def readable(self) -> bool:
        return True

    def read(self, size: int | None = -1) -> bytes:
        return self._inner.read(-1 if size is None else size)

    def read1(self, size: int = -1) -> bytes:
        read1 = getattr(self._inner, "read1", None)
        if read1 is not None:
            return bytes(read1(size))
        return self._inner.read(size)

    def readline(self, size: int | None = -1) -> bytes:
        return self._inner.readline(-1 if size is None else size)

    def __iter__(self) -> Iterator[bytes]:
        return iter(self._inner)


def _parse_line(line: bytes) -> dict[str, Any]:
    """Parse one line, raising ``ValueError`` with a short reason on failure."""
    try:
        # Decode explicitly: json.loads(bytes) would guess UTF-16/32 from the first bytes.
        text = line.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid UTF-8 at byte {exc.start}") from None
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg} (column {exc.colno})") from None
    except RecursionError:
        raise ValueError("invalid JSON: nested too deeply") from None
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object, got {_json_type(value)}")
    return value


def _json_type(value: Any) -> str:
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


class JsonlReader:
    """Iterate over the JSON objects in a JSONL file or stream.

    Malformed lines are recorded in :attr:`stats` and passed to ``on_error`` (if
    given), then skipped. With ``strict=True`` the first malformed line raises
    :class:`MalformedLineError` instead. Blank lines are ignored.
    """

    def __init__(
        self,
        path: str | os.PathLike[str] | None = STDIO,
        *,
        strict: bool = False,
        on_error: Callable[[MalformedLineError], None] | None = None,
        name: str | None = None,
    ) -> None:
        self.path = STDIO if path is None else os.fspath(path)
        #: Name used in error messages (defaults to the path; ``-`` means stdin).
        self.name = self.path if name is None else name
        self.strict = strict
        self.on_error = on_error
        self.stats = ReadStats()

    def __iter__(self) -> Iterator[Row]:
        stats = self.stats
        handle = open_binary(self.path)
        try:
            for line_no, line in enumerate(handle, start=1):
                stats.lines += 1
                stripped = line.rstrip(b"\r\n")
                if line_no == 1 and stripped.startswith(_UTF8_BOM):
                    stripped = stripped[len(_UTF8_BOM) :]
                if not stripped.strip():
                    stats.blank += 1
                    continue
                try:
                    data = _parse_line(stripped)
                except ValueError as exc:
                    error = MalformedLineError(line_no, str(exc), self.name)
                    if self.strict:
                        raise error from None
                    stats.record(error)
                    if self.on_error is not None:
                        self.on_error(error)
                    continue
                stats.rows += 1
                yield Row(line_no, data, stripped)
        except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
            raise MalformedLineError(
                stats.lines + 1, f"corrupt gzip stream: {exc}", self.name
            ) from None
        finally:
            handle.close()


def read_rows(
    path: str | os.PathLike[str] | None = STDIO, *, strict: bool = False
) -> Iterator[Row]:
    """Convenience wrapper: iterate rows of ``path``, skipping malformed lines."""
    return iter(JsonlReader(path, strict=strict))


def dumps(obj: Any) -> bytes:
    """Serialise one record as a compact UTF-8 JSON line (without newline)."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class JsonlWriter:
    """Write rows to a binary stream. Use :func:`open_writer` to create one."""

    def __init__(self, stream: IO[bytes]) -> None:
        self._stream = stream
        self.count = 0

    def write_raw(self, raw: bytes) -> None:
        self._stream.write(raw)
        self._stream.write(b"\n")
        self.count += 1

    def write_row(self, row: Row) -> None:
        """Write a row unchanged (its original bytes)."""
        self.write_raw(row.raw)

    def write_obj(self, obj: Any) -> None:
        self.write_raw(dumps(obj))

    def flush(self) -> None:
        self._stream.flush()


@contextlib.contextmanager
def open_writer(path: str | os.PathLike[str] | None = STDIO) -> Iterator[JsonlWriter]:
    """Open a JSONL writer for ``path`` (stdout for ``-``/``None``).

    Paths ending in ``.gz`` are gzip-compressed. File output is atomic: data is
    written to a temporary file in the same directory and renamed on success.
    """
    if is_stdio(path):
        stdout = sys.stdout.buffer
        writer = JsonlWriter(stdout)
        try:
            yield writer
        finally:
            with contextlib.suppress(BrokenPipeError, ValueError):
                stdout.flush()
        return

    target = os.fspath(path)  # type: ignore[arg-type]
    directory = os.path.dirname(os.path.abspath(target))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(target)}.", suffix=".tmp", dir=directory
    )
    try:
        with os.fdopen(fd, "wb", buffering=_BUFFER_SIZE) as handle:
            if target.endswith(".gz"):
                with gzip.GzipFile(
                    filename="", fileobj=handle, mode="wb", compresslevel=6, mtime=0
                ) as gz:
                    yield JsonlWriter(gz)  # type: ignore[arg-type]
            else:
                yield JsonlWriter(handle)
        os.replace(tmp_path, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


@contextlib.contextmanager
def seekable_input(path: str | os.PathLike[str] | None) -> Iterator[str]:
    """Yield a path that can be read more than once.

    Commands that need two passes (``split``, ``diff``) call this. Real files are
    returned as-is; stdin is spooled to a temporary file first (on disk, not in
    memory) and removed afterwards.
    """
    if not is_stdio(path):
        yield os.fspath(path)  # type: ignore[arg-type]
        return
    fd, tmp_path = tempfile.mkstemp(prefix="jf-stdin-", suffix=".jsonl")
    try:
        with os.fdopen(fd, "wb") as out, contextlib.closing(open_binary(STDIO)) as source:
            shutil.copyfileobj(source, out, _BUFFER_SIZE)
        yield tmp_path
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
