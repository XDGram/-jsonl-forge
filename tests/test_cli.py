from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from jsonl_forge import __version__
from jsonl_forge.cli import main

from .conftest import EXAMPLES, Result, read_jsonl

Run = Callable[..., Result]
PROMPTS = str(EXAMPLES / "prompts.jsonl")
PROMPTS_V2 = str(EXAMPLES / "prompts_v2.jsonl")
CHAT = str(EXAMPLES / "chat.jsonl")
SCHEMA = str(EXAMPLES / "schema.json")

ROWS: list[dict[str, Any]] = [
    {"id": 1, "prompt": "Explain photosynthesis in simple terms", "label": "good"},
    {"id": 2, "prompt": "hi", "label": "bad"},
    {"id": 3, "prompt": "Explain photosynthesis in simple terms", "label": "good"},
    {"id": 4, "prompt": "Write a poem about the sea and the sky", "label": "neutral"},
]
RAW = "".join(json.dumps(r) + "\n" for r in ROWS)


# ---------------------------------------------------------------- general


def test_version_and_help(run: Run, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--version"]) == 0
    assert __version__ in capsys.readouterr().out
    assert main([]) == 2
    assert "required" in capsys.readouterr().err
    assert main(["stats", "--help"]) == 0


def test_unknown_command_and_bad_args(run: Run) -> None:
    assert run("nope").code == 2
    assert run("split", "--train", "1.5", stdin=RAW).code == 2
    assert run("split", "--train", "abc", stdin=RAW).code == 2


def test_missing_input_file(run: Run, tmp_path: Path) -> None:
    result = run("stats", str(tmp_path / "missing.jsonl"))
    assert result.code == 2
    assert "input file not found" in result.stderr


def test_terminal_stdin_is_rejected(monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    class Tty:
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, "stdin", Tty())
    assert main(["stats"]) == 2
    assert "stdin is a terminal" in capsys.readouterr().err


def test_malformed_lines_warn_and_strict_fails(run: Run) -> None:
    data = RAW + "{broken\n" + json.dumps({"id": 5, "prompt": "ok", "label": "good"}) + "\n"
    result = run("filter", "--where", "True", stdin=data)
    assert result.code == 0
    assert len(result.rows) == 5
    assert "line 5: invalid JSON" in result.stderr
    assert "1 malformed" in result.stderr
    strict = run("filter", "--where", "True", "--strict", stdin=data)
    assert strict.code == 1
    assert "line 5" in strict.stderr


def test_warnings_are_capped(run: Run) -> None:
    data = "nope\n" * 25
    result = run("stats", stdin=data)
    assert result.stderr.count("warning: line") == 10
    assert "… and 15 more" in result.stderr


def test_quiet_suppresses_stderr(run: Run) -> None:
    result = run("filter", "--where", "True", "-q", stdin=RAW + "bad\n")
    assert result.stderr == ""


# ---------------------------------------------------------------- stats


def test_stats_table_and_json(run: Run) -> None:
    table = run("stats", PROMPTS)
    assert table.code == 0
    text = table.stdout.decode()
    assert "rows: 93" in text
    assert "meta.lang" in text
    assert "'good'" in text
    as_json = run("stats", PROMPTS, "--json", "--top", "2")
    data = as_json.json
    assert data["rows"] == 93
    assert data["malformed_lines"] == 3
    label = next(f for f in data["fields"] if f["path"] == "label")
    assert [v["value"] for v in label["top_values"]] == ["good", "bad"]
    assert as_json.summary["rows_in"] == 96


# ---------------------------------------------------------------- validate


def test_validate_reports_bad_lines_and_exit_code(run: Run, tmp_path: Path) -> None:
    valid_out = tmp_path / "valid.jsonl"
    invalid_out = tmp_path / "invalid.jsonl"
    result = run(
        "validate",
        PROMPTS,
        "--schema",
        SCHEMA,
        "-o",
        str(valid_out),
        "--invalid-output",
        str(invalid_out),
    )
    assert result.code == 1
    out = result.stdout.decode()
    assert "line 19: $.label" in out
    assert "missing required property 'completion'" in out
    assert "3 of 96 rows invalid, 3 malformed lines" in out
    assert len(read_jsonl(valid_out)) == 90
    assert len(read_jsonl(invalid_out)) == 3
    assert "jf validate: 96 rows in, 90 out, 6 dropped" in result.stderr


def test_validate_json_and_all_valid(run: Run, tmp_path: Path) -> None:
    result = run("validate", PROMPTS, "--schema", SCHEMA, "--json")
    data = result.json
    assert result.code == 1
    assert data["valid"] is False
    assert (data["invalid_rows"], data["malformed_lines"]) == (3, 3)
    assert {p["keyword"] for p in data["problems"]} == {"enum", "minLength", "required", "type"}
    clean = tmp_path / "clean.jsonl"
    run("validate", PROMPTS, "--schema", SCHEMA, "-o", str(clean))
    ok = run("validate", str(clean), "--schema", SCHEMA)
    assert ok.code == 0
    assert "all 90 rows are valid" in ok.stdout.decode()
    assert run("validate", str(clean), "--schema", SCHEMA, "--json").json["valid"] is True


def test_validate_rows_to_stdout_moves_report_to_stderr(run: Run) -> None:
    result = run("validate", PROMPTS, "--schema", SCHEMA, "-o", "-", "--max-errors", "1")
    assert len(result.rows) == 90
    assert "line 6:" in result.stderr
    assert "more invalid rows not shown" in result.stderr


def test_validate_strict_and_bad_schema(run: Run, tmp_path: Path) -> None:
    assert run("validate", PROMPTS, "--schema", SCHEMA, "--strict").code == 1
    bad = tmp_path / "bad.json"
    bad.write_text('{"type": "object", "pattern": "x"}')
    result = run("validate", PROMPTS, "--schema", str(bad))
    assert result.code == 2
    assert "unsupported keyword" in result.stderr


# ---------------------------------------------------------------- filter


def test_filter(run: Run, tmp_path: Path) -> None:
    out = tmp_path / "f.jsonl"
    result = run(
        "filter",
        PROMPTS,
        "--where",
        'len(prompt) > 20 and label in ("good","bad")',
        "-o",
        str(out),
    )
    assert result.code == 0
    rows = read_jsonl(out)
    assert rows
    assert all(len(r["prompt"]) > 20 and r["label"] in ("good", "bad") for r in rows)
    assert "did not match" in result.stderr


def test_filter_preserves_original_bytes(run: Run) -> None:
    line = '{"b": 1.50, "a": "\\u00e9"}'
    result = run("filter", "--where", "b > 1", stdin=line + "\n")
    assert result.stdout == line.encode() + b"\n"


def test_filter_nested_and_eval_errors(run: Run) -> None:
    data = RAW + json.dumps({"id": 9, "prompt": 5, "label": "x"}) + "\n"
    result = run("filter", "--where", "len(prompt) > 3", "--json", stdin=data)
    assert [r["id"] for r in result.rows] == [1, 3, 4]
    summary = result.summary
    assert summary["dropped"] == {"did not match": 1, "expression error": 1}
    assert summary["errors"][0]["line"] == 5
    assert run("filter", "--where", "len(prompt) > 3", "--strict", stdin=data).code == 1


def test_filter_rejects_unsafe_expression(run: Run) -> None:
    result = run("filter", "--where", "__import__('os').system('true')", stdin=RAW)
    assert result.code == 2
    assert "invalid --where expression" in result.stderr
    assert result.stdout == b""


# ---------------------------------------------------------------- dedupe


def test_dedupe_exact(run: Run) -> None:
    result = run("dedupe", "--key", "prompt", "--json", stdin=RAW)
    assert [r["id"] for r in result.rows] == [1, 2, 4]
    assert result.summary["dropped"] == {"duplicate": 1}
    assert result.summary["mode"] == "exact"


def test_dedupe_near_with_report(run: Run, tmp_path: Path) -> None:
    report = tmp_path / "clusters.json"
    out = tmp_path / "d.jsonl"
    result = run(
        "dedupe",
        PROMPTS,
        "--key",
        "prompt",
        "--near",
        "0.7",
        "--report",
        str(report),
        "-o",
        str(out),
    )
    assert result.code == 0
    data = json.loads(report.read_text())
    assert data["mode"] == "near"
    assert data["threshold"] == 0.7
    assert data["kept"] == len(read_jsonl(out))
    assert sum(c["size"] - 1 for c in data["clusters"]) == data["duplicates"]
    assert any(d["similarity"] < 1.0 for c in data["clusters"] for d in c["duplicates"])
    assert "near duplicate" in result.stderr


def test_dedupe_missing_key_warning_and_validation(run: Run) -> None:
    result = run("dedupe", "--key", "nope", stdin=RAW)
    assert len(result.rows) == 4
    assert "had no nope field" in result.stderr
    assert run("dedupe", "--near", "1.5", stdin=RAW).code == 2
    assert run("dedupe", "--near", "0.9", "--num-perm", "1", stdin=RAW).code == 2
    assert run("dedupe", "--near", "0.9", "--shingle-size", "0", stdin=RAW).code == 2


# ---------------------------------------------------------------- split


def test_split_writes_files_and_report(run: Run, tmp_path: Path) -> None:
    out_dir = tmp_path / "splits"
    result = run(
        "split",
        PROMPTS,
        "--train",
        "0.8",
        "--val",
        "0.1",
        "--test",
        "0.1",
        "--seed",
        "42",
        "--stratify",
        "label",
        "--group-by",
        "conversation_id",
        "-d",
        str(out_dir),
    )
    assert result.code == 0
    text = result.stdout.decode()
    assert "groups in more than one split: 0" in text
    report = json.loads((out_dir / "split_report.json").read_text())
    parts = {n: read_jsonl(out_dir / f"{n}.jsonl") for n in ("train", "val", "test")}
    assert sum(len(p) for p in parts.values()) == report["rows"] == 93
    assert report["groups_in_multiple_splits"] == 0
    convs = [{r["conversation_id"] for r in p} for p in parts.values()]
    assert not convs[0] & convs[1]
    assert not convs[0] & convs[2]
    assert not convs[1] & convs[2]

    again = tmp_path / "again"
    run(
        "split",
        PROMPTS,
        "--seed",
        "42",
        "--stratify",
        "label",
        "--group-by",
        "conversation_id",
        "-d",
        str(again),
        "--json",
    )
    for name in ("train", "val", "test"):
        assert (again / f"{name}.jsonl").read_bytes() == (out_dir / f"{name}.jsonl").read_bytes()


def test_split_from_stdin_gzip_output_and_json(run: Run, tmp_path: Path) -> None:
    data = "".join(json.dumps({"id": i, "y": i % 2}) + "\n" for i in range(100))
    result = run("split", "-d", str(tmp_path), "--gzip", "--json", stdin=data)
    report = result.json
    assert [report["splits"][n]["rows"] for n in ("train", "val", "test")] == [80, 10, 10]
    with gzip.open(tmp_path / "train.jsonl.gz", "rt") as handle:
        assert len(handle.readlines()) == 80


def test_split_ratio_validation(run: Run, tmp_path: Path) -> None:
    result = run("split", "--train", "0.5", "-d", str(tmp_path), stdin=RAW)
    assert result.code == 2
    assert "sum to 1" in result.stderr


# ---------------------------------------------------------------- sample


def test_sample_reservoir_is_reproducible(run: Run) -> None:
    a = run("sample", PROMPTS, "-n", "10", "--seed", "7", "-q")
    b = run("sample", PROMPTS, "-n", "10", "--seed", "7", "-q")
    assert a.stdout == b.stdout
    assert len(a.rows) == 10
    ids = [r["id"] for r in a.rows]
    lines = [json.loads(line)["id"] for line in a.stdout.splitlines()]
    assert ids == lines


def test_sample_options(run: Run) -> None:
    shuffled = run("sample", PROMPTS, "-n", "50", "--seed", "1", "--shuffle", "-q")
    ordered = run("sample", PROMPTS, "-n", "50", "--seed", "1", "-q")
    assert sorted(r["id"] for r in shuffled.rows) == sorted(r["id"] for r in ordered.rows)
    frac = run("sample", PROMPTS, "--fraction", "0.5", "--seed", "3", "--json")
    assert 20 < len(frac.rows) < 75
    assert frac.summary["seed"] == 3
    random_seed = run("sample", PROMPTS, "-n", "3", "--json")
    assert isinstance(random_seed.summary["seed"], int)
    assert run("sample", PROMPTS).code == 2
    assert run("sample", PROMPTS, "-n", "1", "--fraction", "0.1").code == 2
    assert run("sample", PROMPTS, "-n", "-1").code == 2
    assert run("sample", PROMPTS, "--fraction", "2").code == 2


# ---------------------------------------------------------------- convert


def test_convert_both_directions(run: Run) -> None:
    to_chat = run(
        "convert",
        "--to",
        "chat",
        "--system",
        "Be nice.",
        stdin=RAW.replace('"label"', '"completion": "ok", "label"'),
    )
    rows = to_chat.rows
    assert rows[0]["messages"][0] == {"role": "system", "content": "Be nice."}
    back = run("convert", "--to", "prompt-completion", stdin=to_chat.stdout)
    assert back.rows[0]["prompt"] == ROWS[0]["prompt"]
    assert back.rows[0]["system"] == "Be nice."


def test_convert_chat_examples(run: Run) -> None:
    result = run("convert", CHAT, "--to", "prompt-completion", "--json")
    assert len(result.rows) == 8
    assert result.summary["dropped"] == {"not convertible": 2}
    flat = run("convert", CHAT, "--to", "prompt-completion", "--flatten", "-q")
    assert len(flat.rows) == 9
    assert run("convert", CHAT, "--to", "prompt-completion", "--strict").code == 1
    passthrough = run("convert", CHAT, "--to", "chat", "--json")
    assert passthrough.summary["already_in_format"] == 10


# ---------------------------------------------------------------- diff


def test_diff_examples(run: Run, tmp_path: Path) -> None:
    ops = tmp_path / "ops.jsonl"
    result = run("diff", PROMPTS, PROMPTS_V2, "--key", "id", "-o", str(ops))
    assert result.code == 0
    text = result.stdout.decode()
    assert "+ 2 added   - 6 removed   ~ 5 changed   = 82 unchanged" in text
    assert '~ 19  label: "good" → "neutral"' in text
    entries = read_jsonl(ops)
    assert [e["op"] for e in entries].count("changed") == 5
    as_json = run("diff", PROMPTS, PROMPTS_V2, "--key", "id", "--json", "--limit", "1")
    data = as_json.json
    assert data["summary"]["added"] == 2
    assert len(data["changed"]) == 1
    assert run("diff", PROMPTS, PROMPTS_V2, "--key", "id", "--exit-code").code == 1
    assert run("diff", PROMPTS, PROMPTS, "--key", "id", "--exit-code").code == 0


def test_diff_stdin_and_limits(run: Run) -> None:
    v2 = Path(PROMPTS_V2).read_bytes()
    result = run("diff", PROMPTS, "-", "--key", "id", "--limit", "1", stdin=v2)
    assert "more (use -o" in result.stdout.decode()
    assert run("diff", "-", "-", "--key", "id").code == 2
    assert run("diff", PROMPTS, PROMPTS, "--key", "").code == 2


def test_diff_notes_missing_and_duplicate_keys(run: Run, tmp_path: Path) -> None:
    a = tmp_path / "a.jsonl"
    a.write_text('{"id": 1, "x": 1}\n{"x": 2}\n{"id": 1, "x": 3}\n')
    b = tmp_path / "b.jsonl"
    b.write_text('{"id": 1}\n')
    text = run("diff", str(a), str(b), "--key", "id").stdout.decode()
    assert "1 rows in a with missing key" in text
    assert "1 rows in a with duplicate keys" in text
    assert "x: 1 → ∅" in text


# ---------------------------------------------------------------- pipes


def test_in_process_pipeline(run: Run) -> None:
    raw = Path(PROMPTS).read_bytes()
    step1 = run("filter", "--where", 'label != "bad"', "-q", stdin=raw)
    step2 = run("dedupe", "--key", "prompt", "-q", stdin=step1.stdout)
    step3 = run("sample", "-n", "5", "--seed", "1", "-q", stdin=step2.stdout)
    step4 = run("convert", "--to", "chat", "-q", stdin=step3.stdout)
    rows = step4.rows
    assert len(rows) == 5
    assert all(r["label"] != "bad" and "messages" in r for r in rows)
    prompts = [r["messages"][-2]["content"] for r in rows]
    assert len(set(prompts)) == 5


def _jf(*args: str) -> list[str]:
    return [sys.executable, "-m", "jsonl_forge", *args]


def test_real_shell_pipeline(tmp_path: Path) -> None:
    """`cat raw | jf filter | jf dedupe > clean` through real OS pipes."""
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    raw = Path(PROMPTS).read_bytes()
    gz = gzip.compress(raw)
    p1 = subprocess.Popen(
        _jf("filter", "--where", "len(prompt) > 20"),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    p2 = subprocess.Popen(
        _jf("dedupe", "--key", "prompt"),
        stdin=p1.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert p1.stdout is not None
    assert p1.stdin is not None
    p1.stdout.close()
    p1.stdin.write(gz)  # gzip on stdin is detected automatically
    p1.stdin.close()
    out, err2 = p2.communicate(timeout=60)
    assert p1.wait(timeout=60) == 0
    assert p2.returncode == 0
    rows = [json.loads(line) for line in out.splitlines()]
    assert rows
    assert len({r["prompt"] for r in rows}) == len(rows)
    assert all(len(r["prompt"]) > 20 for r in rows)
    assert b"jf dedupe:" in err2


def test_broken_pipe_is_silent(tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    big = tmp_path / "big.jsonl"
    big.write_text("".join(json.dumps({"i": i, "pad": "x" * 200}) + "\n" for i in range(50_000)))
    proc = subprocess.Popen(
        _jf("filter", str(big), "--where", "True"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert proc.stdout is not None
    proc.stdout.readline()
    proc.stdout.close()
    _, err = proc.communicate(timeout=60)
    assert proc.returncode == 0
    assert b"Traceback" not in err


def test_spooled_stdin_is_named_stdin_in_warnings(run: Run, tmp_path: Path) -> None:
    result = run("split", "-d", str(tmp_path), stdin=RAW + "oops\n")
    assert "warning: line 5:" in result.stderr
    assert "jf-stdin" not in result.stderr
    assert result.stderr.count("warning") == 1  # the second pass does not warn again


def test_stats_shows_range_for_mostly_numeric_fields(run: Run) -> None:
    data = "".join(json.dumps({"n": i}) + "\n" for i in range(9)) + '{"n": "six"}\n'
    assert "0 … 8" in run("stats", stdin=data).stdout.decode()
