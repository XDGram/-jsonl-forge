"""The ``jf`` command-line interface.

Every command reads a file or stdin (``-``) and, where it produces rows, writes
a file or stdout, so commands compose with pipes. Data goes to stdout; the
one-line run summary and warnings go to stderr. ``--json`` switches reports to
JSON: on stdout for report commands (stats, validate, split, diff) and on stderr
for streaming commands (filter, dedupe, sample, convert), whose stdout is data.

Exit codes: 0 success, 1 data problems (invalid rows in ``validate``, a
malformed line with ``--strict``, differences with ``diff --exit-code``),
2 usage errors (bad arguments, invalid expression or schema).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from typing import Any, NoReturn

from . import __version__
from .convert import FORMATS, ConvertError, ConvertOptions, convert_record
from .dedupe import DedupeResult, dedupe_rows
from .diff import DiffEntry, diff_files, field_changes
from .expr import EvalError, ExprError, compile_expr
from .fields import parse_fields
from .io import STDIO, JsonlReader, MalformedLineError, Row, is_stdio, open_writer, seekable_input
from .report import Summary, fmt_int, render_table, truncate
from .sample import bernoulli_sample, reservoir_sample
from .schema import SchemaError, load_schema
from .split import SPLIT_NAMES, plan_split, write_split
from .stats import compute_stats

__all__ = ["build_parser", "main"]

_MAX_WARNINGS = 10
_MAX_JSON_ERRORS = 100


class UsageError(Exception):
    """Invalid user input detected after argument parsing (exit code 2)."""


class DataError(Exception):
    """A data problem that aborts the command (exit code 1)."""


# --------------------------------------------------------------------------- helpers


class _Context:
    """Per-invocation state: options shared by all commands plus the summary."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.as_json: bool = args.json
        self.quiet: bool = args.quiet
        self.strict: bool = args.strict
        self.summary = Summary(args.command)
        self._warned = 0

    def warn(self, message: str) -> None:
        if self.as_json or self.quiet:
            return
        if self._warned < _MAX_WARNINGS:
            sys.stderr.write(f"jf: warning: {message}\n")
        self._warned += 1

    def record_error(self, line: int, message: str, source: str | None = None) -> None:
        if len(self.summary.errors) < _MAX_JSON_ERRORS:
            entry: dict[str, Any] = {"line": line, "error": message}
            if source is not None:
                entry["file"] = source
            self.summary.errors.append(entry)

    def reader(self, path: str, name: str | None = None) -> JsonlReader:
        _check_input(path)

        def on_error(error: MalformedLineError) -> None:
            prefix = "" if is_stdio(error.source) else f"{error.source}: "
            self.warn(f"{prefix}line {error.line_no}: {error.reason}")
            self.record_error(error.line_no, error.reason)

        return JsonlReader(path, strict=self.strict, on_error=on_error, name=name)

    def finish_reading(self, reader: JsonlReader) -> None:
        stats = reader.stats
        self.summary.rows_in += stats.rows + stats.malformed
        if stats.malformed:
            self.summary.drop("malformed", stats.malformed)

    def done(self) -> None:
        if self._warned > _MAX_WARNINGS:
            sys.stderr.write(f"jf: warning: … and {self._warned - _MAX_WARNINGS} more\n")
        if not self.quiet:
            self.summary.emit(as_json=self.as_json)


def _check_input(path: str) -> None:
    if is_stdio(path):
        if sys.stdin is None or (sys.stdin.isatty() if hasattr(sys.stdin, "isatty") else False):
            raise UsageError(
                "no input file given and stdin is a terminal (pipe data in or pass a path)"
            )
    elif not os.path.exists(path):
        raise UsageError(f"input file not found: {path}")


def _print(text: str) -> None:
    sys.stdout.write(text + "\n")


def _print_json(obj: Any) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def _write_json_file(path: str, obj: Any) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- commands


def cmd_stats(ctx: _Context) -> int:
    args = ctx.args
    reader = ctx.reader(args.input)
    result = compute_stats(reader, top=args.top, max_depth=args.depth)
    ctx.finish_reading(reader)
    result.malformed = reader.stats.malformed
    ctx.summary.rows_out = result.rows
    if ctx.as_json:
        _print_json(result.to_dict())
    else:
        _print(result.render())
    ctx.summary.extra["fields"] = len(result.fields)
    return 0


def cmd_validate(ctx: _Context) -> int:
    args = ctx.args
    try:
        validator = load_schema(args.schema)
    except SchemaError as exc:
        raise UsageError(f"invalid schema: {exc}") from None
    reader = ctx.reader(args.input)
    report_to_stderr = args.output is not None and is_stdio(args.output)
    out = sys.stderr if report_to_stderr else sys.stdout
    problems: Counter[tuple[str, str]] = Counter()
    examples: dict[tuple[str, str], str] = {}
    invalid_lines: list[dict[str, Any]] = []
    invalid = 0
    shown = 0

    with contextlib.ExitStack() as stack:
        valid_out = stack.enter_context(open_writer(args.output)) if args.output else None
        bad_out = (
            stack.enter_context(open_writer(args.invalid_output)) if args.invalid_output else None
        )
        for row in reader:
            errors = validator.errors(row.data)
            if not errors:
                if valid_out is not None:
                    valid_out.write_row(row)
                ctx.summary.rows_out += 1
                continue
            invalid += 1
            ctx.summary.drop("invalid")
            if bad_out is not None:
                bad_out.write_row(row)
            for error in errors:
                key = (error.path, error.keyword)
                problems[key] += 1
                examples.setdefault(key, error.message)
            if len(invalid_lines) < args.max_errors:
                invalid_lines.append({"line": row.line_no, "errors": [str(e) for e in errors]})
            if not ctx.as_json and shown < args.max_errors:
                shown += 1
                out.write(f"line {row.line_no}: {'; '.join(str(e) for e in errors)}\n")
            if ctx.strict:
                raise DataError(f"line {row.line_no}: {errors[0]}")
    ctx.finish_reading(reader)
    malformed = reader.stats.malformed
    total = reader.stats.rows + malformed
    ok = invalid == 0 and malformed == 0

    if ctx.as_json:
        payload = {
            "valid": ok,
            "rows": total,
            "valid_rows": ctx.summary.rows_out,
            "invalid_rows": invalid,
            "malformed_lines": malformed,
            "problems": [
                {"path": path, "keyword": kw, "count": n, "example": examples[(path, kw)]}
                for (path, kw), n in problems.most_common()
            ],
            "invalid": invalid_lines,
            "malformed": ctx.summary.errors,
        }
        out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        return 0 if ok else 1

    if invalid > shown:
        out.write(f"… {fmt_int(invalid - shown)} more invalid rows not shown (--max-errors)\n")
    if ok:
        out.write(f"✓ all {fmt_int(total)} rows are valid\n")
        return 0
    pct = 100 * (invalid + malformed) / total if total else 0.0
    out.write(
        f"\n✗ {fmt_int(invalid)} of {fmt_int(total)} rows invalid, "
        f"{fmt_int(malformed)} malformed lines ({pct:.1f}% failing)\n"
    )
    if problems:
        rows = [
            [fmt_int(n), path, kw, truncate(examples[(path, kw)], 60)]
            for (path, kw), n in problems.most_common(15)
        ]
        out.write("\n" + render_table(["count", "path", "keyword", "example"], rows, align="rlll"))
        out.write("\n")
    return 1


def cmd_filter(ctx: _Context) -> int:
    args = ctx.args
    try:
        predicate = compile_expr(args.where)
    except ExprError as exc:
        raise UsageError(f"invalid --where expression: {exc}") from None
    reader = ctx.reader(args.input)
    with open_writer(args.output) as out:
        for row in reader:
            try:
                keep = bool(predicate(row.data))
            except EvalError as exc:
                if ctx.strict:
                    raise DataError(f"line {row.line_no}: {exc}") from None
                ctx.summary.drop("expression error")
                ctx.warn(f"line {row.line_no}: {exc}")
                ctx.record_error(row.line_no, str(exc))
                continue
            if keep:
                out.write_row(row)
            else:
                ctx.summary.drop("did not match")
        ctx.summary.rows_out = out.count
    ctx.finish_reading(reader)
    return 0


def cmd_dedupe(ctx: _Context) -> int:
    args = ctx.args
    keys = parse_fields(args.key)
    if args.near is not None and not 0.0 < args.near <= 1.0:
        raise UsageError("--near must be a similarity threshold in (0, 1]")
    if args.num_perm < 2:
        raise UsageError("--num-perm must be at least 2")
    if args.shingle_size < 1:
        raise UsageError("--shingle-size must be at least 1")
    reader = ctx.reader(args.input)
    result = DedupeResult()
    with open_writer(args.output) as out:
        for row in dedupe_rows(
            reader,
            keys=keys,
            near=args.near,
            num_perm=args.num_perm,
            shingle_size=args.shingle_size,
            seed=args.seed,
            normalize=args.normalize,
            collect_clusters=args.report is not None,
            result=result,
        ):
            out.write_row(row)
        ctx.summary.rows_out = out.count
    ctx.finish_reading(reader)
    if result.duplicates:
        ctx.summary.drop(
            "near duplicate" if args.near is not None else "duplicate", result.duplicates
        )
    ctx.summary.extra.update(result.params)
    ctx.summary.extra["missing_key"] = result.missing_key
    if result.missing_key:
        ctx.warn(f"{fmt_int(result.missing_key)} rows had no {'/'.join(keys)} field and were kept")
    if args.report:
        report = result.report()
        _write_json_file(args.report, report)
        ctx.summary.extra["clusters"] = len(report["clusters"])
        ctx.summary.extra["report"] = args.report
    return 0


def cmd_split(ctx: _Context) -> int:
    args = ctx.args
    ratios = (args.train, args.val, args.test)
    if any(r < 0 for r in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
        raise UsageError(
            f"--train, --val and --test must be non-negative and sum to 1 (got {sum(ratios):g})"
        )
    _check_input(args.input)
    suffix = ".jsonl.gz" if args.gzip else ".jsonl"
    with seekable_input(args.input) as path:
        first = ctx.reader(path, name=args.input)
        plan = plan_split(
            first, ratios=ratios, seed=args.seed, stratify=args.stratify, group_by=args.group_by
        )
        ctx.finish_reading(first)
        # The second pass sees the same malformed lines; don't warn twice.
        second = JsonlReader(path, strict=ctx.strict, name=args.input)
        report = write_split(second, plan, args.out_dir, suffix=suffix)
    report_path = os.path.join(args.out_dir, "split_report.json")
    _write_json_file(report_path, report)
    ctx.summary.rows_out = report["rows"]
    ctx.summary.extra.update(
        {name: report["splits"][name]["rows"] for name in SPLIT_NAMES} | {"report": report_path}
    )
    if ctx.as_json:
        _print_json(report)
    else:
        _print(_render_split(report))
    return 0


def _render_split(report: dict[str, Any]) -> str:
    splits = report["splits"]
    labels = list(report.get("labels", {}))[:6]
    headers = ["split", "rows", "fraction", "target"]
    align = "lrrr"
    if report.get("group_by"):
        headers.append("groups")
        align += "r"
    headers.extend(labels)
    align += "r" * len(labels)
    rows = []
    for name in SPLIT_NAMES:
        s = splits[name]
        row = [name, fmt_int(s["rows"]), f"{s['fraction']:.3f}", f"{s['target']:.3f}"]
        if report.get("group_by"):
            row.append(fmt_int(s["groups"]))
        for label in labels:
            info = s.get("labels", {}).get(label)
            row.append(f"{100 * info['fraction']:.1f}%" if info else "0.0%")
        rows.append(row)
    if labels:
        overall = ["all", fmt_int(report["rows"]), "1.000", "1.000"]
        if report.get("group_by"):
            overall.append(fmt_int(report["groups"]))
        overall.extend(f"{100 * report['labels'][lb]['fraction']:.1f}%" for lb in labels)
        rows.append(overall)
    text = render_table(headers, rows, align=align)
    notes = [f"seed {report['seed']}"]
    if report.get("group_by"):
        leaks = report["groups_in_multiple_splits"]
        notes.append(f"groups in more than one split: {leaks}")
        if report["rows_without_group"]:
            notes.append(
                f"rows without {report['group_by']}: {fmt_int(report['rows_without_group'])}"
            )
    files = ", ".join(splits[n]["file"] for n in SPLIT_NAMES)
    return f"{text}\n\n{'; '.join(notes)}\nwrote {files}"


def cmd_sample(ctx: _Context) -> int:
    args = ctx.args
    if (args.n is None) == (args.fraction is None):
        raise UsageError("pass exactly one of -n/--size or --fraction")
    if args.n is not None and args.n < 0:
        raise UsageError("-n must not be negative")
    if args.fraction is not None and not 0.0 <= args.fraction <= 1.0:
        raise UsageError("--fraction must be between 0 and 1")
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**32)
    rng = random.Random(seed)
    reader = ctx.reader(args.input)
    with open_writer(args.output) as out:
        if args.n is not None:
            chosen: list[Row] = reservoir_sample(reader, args.n, rng)
            if not args.shuffle:
                chosen.sort(key=lambda r: r.line_no)
            for row in chosen:
                out.write_row(row)
        else:
            for row in bernoulli_sample(reader, args.fraction, rng):
                out.write_row(row)
        ctx.summary.rows_out = out.count
    ctx.finish_reading(reader)
    not_sampled = reader.stats.rows - ctx.summary.rows_out
    if not_sampled:
        ctx.summary.drop("not sampled", not_sampled)
    ctx.summary.extra["seed"] = seed
    return 0


def cmd_convert(ctx: _Context) -> int:
    args = ctx.args
    options = ConvertOptions(
        prompt_field=args.prompt_field,
        completion_field=args.completion_field,
        messages_field=args.messages_field,
        system=args.system,
        flatten=args.flatten,
    )
    reader = ctx.reader(args.input)
    converted = passed = 0
    with open_writer(args.output) as out:
        for row in reader:
            try:
                new = convert_record(row.data, args.to, options)
            except ConvertError as exc:
                if ctx.strict:
                    raise DataError(f"line {row.line_no}: {exc}") from None
                ctx.summary.drop("not convertible")
                ctx.warn(f"line {row.line_no}: {exc}")
                ctx.record_error(row.line_no, str(exc))
                continue
            if new is None:
                out.write_row(row)
                passed += 1
            else:
                out.write_obj(new)
                converted += 1
        ctx.summary.rows_out = out.count
    ctx.finish_reading(reader)
    ctx.summary.extra.update({"to": args.to, "converted": converted, "already_in_format": passed})
    return 0


def cmd_diff(ctx: _Context) -> int:
    args = ctx.args
    keys = parse_fields(args.key)
    if not keys:
        raise UsageError("--key is required")
    if is_stdio(args.a) and is_stdio(args.b):
        raise UsageError("only one of the two inputs can be stdin")
    for path in (args.a, args.b):
        _check_input(path)
    readers: list[JsonlReader] = []
    names = (args.a, args.b, args.a)  # diff reads a, then b, then a again

    def read(path: str) -> Iterator[Row]:
        name = names[len(readers)]
        if len(readers) < 2:
            reader = ctx.reader(path, name=name)
        else:  # the third pass sees the same malformed lines as the first: don't warn twice
            reader = JsonlReader(path, strict=ctx.strict, name=name)
        readers.append(reader)
        return iter(reader)

    with seekable_input(args.a) as path_a, seekable_input(args.b) as path_b:
        result = diff_files(path_a, path_b, keys, read=read, ignore=parse_fields(args.ignore))
    for reader in readers[:2]:
        ctx.finish_reading(reader)
    summary = result.summary()
    ctx.summary.rows_out = summary["added"] + summary["removed"] + summary["changed"]
    ctx.summary.extra.update(summary)
    if args.output:
        with open_writer(args.output) as out:
            for entry in result.entries():
                out.write_obj(entry.to_dict())
    if ctx.as_json:
        _print_json(
            {
                "summary": summary,
                "added": [e.to_dict() for e in result.added[: args.limit]],
                "removed": [e.to_dict() for e in result.removed[: args.limit]],
                "changed": [e.to_dict() for e in result.changed[: args.limit]],
            }
        )
    else:
        _print(_render_diff(args.a, args.b, result.summary(), result, args.limit))
    differs = bool(result.added or result.removed or result.changed)
    return 1 if args.exit_code and differs else 0


def _render_diff(a: str, b: str, summary: dict[str, int], result: Any, limit: int) -> str:
    name_a = "<stdin>" if is_stdio(a) else a
    name_b = "<stdin>" if is_stdio(b) else b
    lines = [
        f"a: {name_a} ({fmt_int(summary['rows_a'])} rows)",
        f"b: {name_b} ({fmt_int(summary['rows_b'])} rows)",
        "",
        f"+ {fmt_int(summary['added'])} added   - {fmt_int(summary['removed'])} removed   "
        f"~ {fmt_int(summary['changed'])} changed   = {fmt_int(summary['unchanged'])} unchanged",
    ]
    for label in ("missing_key", "duplicate_keys"):
        for side in ("a", "b"):
            n = summary[f"{label}_{side}"]
            if n:
                lines.append(f"  note: {fmt_int(n)} rows in {side} with {label.replace('_', ' ')}")
    entries: list[DiffEntry] = [
        *result.removed[:limit],
        *result.changed[:limit],
        *result.added[:limit],
    ]
    if entries:
        lines.append("")
    for entry in entries:
        key = json.dumps(entry.key, ensure_ascii=False)
        if entry.op == "added":
            lines.append(f"+ {key}  (b line {entry.line_b})")
        elif entry.op == "removed":
            lines.append(f"- {key}  (a line {entry.line_a})")
        else:
            changes = field_changes(entry.old or {}, entry.new or {})
            parts = []
            for name, change in changes.items():
                old = json.dumps(change["old"], ensure_ascii=False) if "old" in change else "∅"
                new = json.dumps(change["new"], ensure_ascii=False) if "new" in change else "∅"
                parts.append(f"{name}: {truncate(old, 30)} → {truncate(new, 30)}")
            lines.append(f"~ {key}  " + "; ".join(parts))
    hidden = sum(max(len(x) - limit, 0) for x in (result.added, result.removed, result.changed))
    if hidden:
        lines.append(f"… {fmt_int(hidden)} more (use -o to write every difference)")
    return "\n".join(lines)


# --------------------------------------------------------------------------- parser


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(2, f"jf: error: {message}\n")


def _ratio(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1: {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    common = _Parser(add_help=False)
    common.add_argument("--json", action="store_true", help="machine-readable JSON output")
    common.add_argument("--strict", action="store_true", help="stop at the first bad line")
    common.add_argument(
        "-q", "--quiet", action="store_true", help="no summary or warnings on stderr"
    )

    def with_input(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "input", nargs="?", default=STDIO, help="JSONL or JSONL.gz file (default: stdin)"
        )

    def with_output(p: argparse.ArgumentParser, what: str = "output file") -> None:
        p.add_argument(
            "-o", "--output", default=STDIO, help=f"{what}; .gz compresses (default: stdout)"
        )

    parser = _Parser(
        prog="jf",
        description="Inspect, clean and split JSONL datasets. Streams; reads stdin, writes stdout.",
        epilog="Run 'jf <command> --help' for command options.",
    )
    parser.add_argument("--version", action="version", version=f"jf {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>", parser_class=_Parser)
    sub.required = True

    p = sub.add_parser("stats", parents=[common], help="profile fields, types, lengths, values")
    with_input(p)
    p.add_argument("--top", type=int, default=5, help="top values per field (default: 5)")
    p.add_argument("--depth", type=int, default=3, help="nested object depth (default: 3)")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("validate", parents=[common], help="check rows against a JSON Schema")
    with_input(p)
    p.add_argument("--schema", required=True, help="JSON Schema file (supported subset)")
    p.add_argument("-o", "--output", default=None, help="write valid rows here")
    p.add_argument("--invalid-output", default=None, help="write invalid rows here")
    p.add_argument("--max-errors", type=int, default=20, help="invalid rows to list (default: 20)")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("filter", parents=[common], help="keep rows matching an expression")
    with_input(p)
    p.add_argument(
        "-w", "--where", required=True, help="filter expression, e.g. 'len(prompt) > 20'"
    )
    with_output(p)
    p.set_defaults(func=cmd_filter)

    p = sub.add_parser("dedupe", parents=[common], help="drop exact or near-duplicate rows")
    with_input(p)
    p.add_argument(
        "-k",
        "--key",
        action="append",
        help="field(s) to compare (repeat or comma-separate); default: the whole row",
    )
    p.add_argument("--near", type=float, metavar="THRESHOLD", help="Jaccard threshold, e.g. 0.9")
    p.add_argument("--num-perm", type=int, default=128, help="MinHash permutations (default: 128)")
    p.add_argument("--shingle-size", type=int, default=3, help="words per shingle (default: 3)")
    p.add_argument("--seed", type=int, default=1, help="MinHash seed (default: 1)")
    p.add_argument("--normalize", action="store_true", help="exact mode: ignore case/whitespace")
    p.add_argument("--report", metavar="PATH", help="write duplicate clusters as JSON")
    with_output(p)
    p.set_defaults(func=cmd_dedupe)

    p = sub.add_parser("split", parents=[common], help="train/val/test split without leakage")
    with_input(p)
    p.add_argument("--train", type=_ratio, default=0.8, help="train fraction (default: 0.8)")
    p.add_argument("--val", type=_ratio, default=0.1, help="validation fraction (default: 0.1)")
    p.add_argument("--test", type=_ratio, default=0.1, help="test fraction (default: 0.1)")
    p.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    p.add_argument("--stratify", metavar="FIELD", help="keep this label's proportions per split")
    p.add_argument("--group-by", metavar="FIELD", help="keep rows sharing this key together")
    p.add_argument("-d", "--out-dir", default=".", help="output directory (default: .)")
    p.add_argument("--gzip", action="store_true", help="write .jsonl.gz files")
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("sample", parents=[common], help="uniform random sample (reservoir)")
    with_input(p)
    p.add_argument("-n", "--size", dest="n", type=int, help="number of rows to sample")
    p.add_argument("--fraction", type=float, help="keep each row with this probability")
    p.add_argument("--seed", type=int, help="random seed (default: random, reported in summary)")
    p.add_argument(
        "--shuffle", action="store_true", help="random output order (default: input order)"
    )
    with_output(p)
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("convert", parents=[common], help="prompt/completion <-> chat messages")
    with_input(p)
    p.add_argument("--to", required=True, choices=FORMATS, help="target format")
    p.add_argument("--prompt-field", default="prompt")
    p.add_argument("--completion-field", default="completion")
    p.add_argument("--messages-field", default="messages")
    p.add_argument("--system", help="system message to add when converting to chat")
    p.add_argument("--flatten", action="store_true", help="render multi-turn chats into the prompt")
    with_output(p)
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("diff", parents=[common], help="added, removed and changed rows by key")
    p.add_argument("a", help="old file (or - for stdin)")
    p.add_argument("b", help="new file (or - for stdin)")
    p.add_argument("-k", "--key", action="append", required=True, help="key field(s)")
    p.add_argument("--ignore", action="append", help="fields to ignore when comparing")
    p.add_argument("-o", "--output", default=None, help="write every difference as JSONL")
    p.add_argument(
        "--limit", type=int, default=10, help="differences to show per kind (default: 10)"
    )
    p.add_argument("--exit-code", action="store_true", help="exit 1 if the files differ")
    p.set_defaults(func=cmd_diff)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``jf`` with ``argv`` (default: ``sys.argv[1:]``) and return the exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2
    ctx = _Context(args)
    func: Callable[[_Context], int] = args.func
    try:
        code = func(ctx)
    except UsageError as exc:
        sys.stderr.write(f"jf {args.command}: error: {exc}\n")
        return 2
    except (DataError, MalformedLineError) as exc:
        sys.stderr.write(f"jf {args.command}: error: {exc}\n")
        return 1
    except BrokenPipeError:
        # Downstream closed the pipe (e.g. `| head`). Silence the flush-at-exit error.
        with contextlib.suppress(OSError, ValueError):
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
        return 0
    except KeyboardInterrupt:
        sys.stderr.write("jf: interrupted\n")
        return 130
    ctx.done()
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
