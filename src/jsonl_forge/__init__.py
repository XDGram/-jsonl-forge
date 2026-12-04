"""jsonl-forge: inspect, clean and split JSONL datasets for AI training and evaluation.

The command-line tool is ``jf``; the same building blocks are importable::

    from jsonl_forge import JsonlReader, compile_expr, dedupe_rows

    keep = compile_expr("len(prompt) > 20 and label in ('good', 'bad')")
    rows = (row for row in JsonlReader("data.jsonl") if keep(row.data))
    unique = list(dedupe_rows(rows, keys=["prompt"], near=0.9))
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from .convert import ConvertError, ConvertOptions, convert_record
from .dedupe import MinHasher, NearDeduper, dedupe_rows
from .diff import diff_files
from .expr import EvalError, ExprError, compile_expr, compile_predicate
from .io import JsonlReader, MalformedLineError, Row, open_writer, read_rows
from .sample import reservoir_sample
from .schema import SchemaError, Validator, load_schema
from .split import plan_split, write_split
from .stats import compute_stats

try:
    __version__ = version("jsonl-forge")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0.0.0+unknown"

__all__ = [
    "ConvertError",
    "ConvertOptions",
    "EvalError",
    "ExprError",
    "JsonlReader",
    "MalformedLineError",
    "MinHasher",
    "NearDeduper",
    "Row",
    "SchemaError",
    "Validator",
    "__version__",
    "compile_expr",
    "compile_predicate",
    "compute_stats",
    "convert_record",
    "dedupe_rows",
    "diff_files",
    "load_schema",
    "open_writer",
    "plan_split",
    "read_rows",
    "reservoir_sample",
    "write_split",
]
