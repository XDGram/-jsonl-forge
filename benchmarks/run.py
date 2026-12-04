"""Generate a synthetic dataset and time every ``jf`` command on it.

    python benchmarks/run.py                 # 1,000,000 rows (default)
    python benchmarks/run.py --rows 100000   # quicker run
    python benchmarks/run.py --only dedupe-near --markdown results.md

The dataset mimics a prompt/completion training set: imbalanced labels,
conversations of several rows, nested metadata, ~5% exact duplicates and ~5%
near-duplicates (one or two words changed). A second file with a few percent of
rows changed, removed and added is generated for ``jf diff``.

Each command runs in a fresh subprocess. Wall time is measured around it and
peak memory (max RSS) comes from ``os.wait4`` for that child alone. Results are
printed as a Markdown table together with the machine spec.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

TOPICS = [
    "photosynthesis",
    "binary search",
    "the french revolution",
    "neural networks",
    "compound interest",
    "climate change",
    "the immune system",
    "black holes",
    "sorting algorithms",
    "supply and demand",
    "plate tectonics",
    "quantum computing",
    "the water cycle",
    "database indexes",
    "public key cryptography",
    "vaccines",
    "inflation",
    "volcanoes",
    "garbage collection",
    "the roman empire",
]
TEMPLATES = [
    "Explain {t} to a {a} in simple terms",
    "Write a short {f} about {t} for a {a}",
    "What are the three most important facts about {t}",
    "Summarise the history of {t} in {n} sentences",
    "Give me {n} practical examples of {t} and explain each one",
    "Compare {t} with {u} and list the main differences",
    "Why does {t} matter and what are common misconceptions about it",
]
AUDIENCES = ["child", "student", "beginner", "manager", "engineer", "teacher", "nurse"]
FORMS = ["poem", "story", "summary", "dialogue", "lesson plan", "blog post"]
FILLER = [
    "the",
    "a",
    "of",
    "to",
    "and",
    "in",
    "is",
    "that",
    "it",
    "for",
    "on",
    "with",
    "as",
    "this",
    "are",
    "be",
    "by",
    "from",
    "at",
    "or",
    "an",
    "which",
    "can",
    "also",
    "more",
    "most",
    "into",
    "its",
    "these",
    "their",
    "they",
    "there",
    "when",
    "where",
    "how",
    "what",
    "because",
    "about",
    "energy",
    "system",
    "process",
    "model",
    "data",
    "value",
    "change",
    "example",
    "result",
    "important",
    "simple",
    "process",
    "structure",
    "common",
    "rate",
    "time",
    "number",
    "important",
    "small",
    "large",
    "first",
    "second",
]
LABELS = ["good"] * 70 + ["bad"] * 20 + ["neutral"] * 10
LANGS = ["en"] * 8 + ["de", "fr"]
SOURCES = ["forum", "support", "synthetic", "docs"]

SCHEMA = {
    "type": "object",
    "required": ["id", "prompt", "completion", "label"],
    "properties": {
        "id": {"type": "integer", "minimum": 0},
        "conversation_id": {"type": "string"},
        "prompt": {"type": "string", "minLength": 5},
        "completion": {"type": "string", "minLength": 1},
        "label": {"enum": ["good", "bad", "neutral"]},
        "meta": {
            "type": "object",
            "required": ["lang"],
            "properties": {
                "lang": {"type": "string", "maxLength": 5},
                "tokens": {"type": "integer", "minimum": 0},
            },
        },
    },
}


def make_prompt(rng: random.Random) -> str:
    return (
        rng.choice(TEMPLATES).format(
            t=rng.choice(TOPICS),
            u=rng.choice(TOPICS),
            a=rng.choice(AUDIENCES),
            f=rng.choice(FORMS),
            n=rng.randint(2, 9),
        )
        + " "
        + " ".join(rng.choices(FILLER, k=rng.randint(4, 14)))
    )


def make_completion(rng: random.Random) -> str:
    return " ".join(rng.choices(FILLER, k=rng.randint(20, 60))).capitalize() + "."


def near_variant(rng: random.Random, text: str) -> str:
    words = text.split()
    for _ in range(rng.randint(1, 2)):
        words[rng.randrange(len(words))] = rng.choice(FILLER)
    return " ".join(words)


def generate(path: Path, path_b: Path, rows: int, seed: int = 0) -> None:
    rng = random.Random(seed)
    recent: list[str] = []
    dumps = json.dumps
    with open(path, "w", encoding="utf-8") as out, open(path_b, "w", encoding="utf-8") as out_b:
        conv = 0
        for i in range(rows):
            if rng.random() < 0.3:
                conv += 1
            roll = rng.random()
            if recent and roll < 0.05:
                prompt = rng.choice(recent)  # exact duplicate
            elif recent and roll < 0.10:
                prompt = near_variant(rng, rng.choice(recent))  # near duplicate
            else:
                prompt = make_prompt(rng)
                recent.append(prompt)
                if len(recent) > 5000:
                    recent.pop(rng.randrange(len(recent)))
            completion = make_completion(rng)
            row = {
                "id": i,
                "conversation_id": f"conv-{conv}",
                "prompt": prompt,
                "completion": completion,
                "label": rng.choice(LABELS),
                "meta": {
                    "lang": rng.choice(LANGS),
                    "source": rng.choice(SOURCES),
                    "tokens": len(prompt.split()) + len(completion.split()),
                },
            }
            out.write(dumps(row) + "\n")
            change = rng.random()
            if change < 0.01:
                continue  # removed in b
            if change < 0.03:
                row["label"] = rng.choice(LABELS)
                row["completion"] = completion + " Revised."
            out_b.write(dumps(row) + "\n")
            if change > 0.99:
                out_b.write(dumps({**row, "id": rows + i}) + "\n")  # added in b


def machine_spec() -> dict[str, str]:
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    mem = "unknown"
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            kb = int(fh.readline().split()[1])
            mem = f"{kb / 1024 / 1024:.1f} GiB"
    except (OSError, ValueError, IndexError):
        pass
    return {
        "cpu": cpu,
        "cores": str(os.cpu_count()),
        "memory": mem,
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }


def run_one(argv: list[str], stdout_path: Path | None) -> tuple[float, float, int]:
    """Run ``argv``; return (seconds, peak RSS in MiB, exit code)."""
    out = open(stdout_path, "wb") if stdout_path else subprocess.DEVNULL  # noqa: SIM115
    try:
        start = time.perf_counter()
        proc = subprocess.Popen(argv, stdout=out, stderr=subprocess.PIPE)
        assert proc.stderr is not None
        err = proc.stderr.read()
        _, status, usage = os.wait4(proc.pid, 0)
        elapsed = time.perf_counter() - start
        proc.returncode = os.waitstatus_to_exitcode(status)
    finally:
        if stdout_path:
            out.close()  # type: ignore[union-attr]
    if proc.returncode not in (0, 1):
        sys.stderr.write(err.decode(errors="replace"))
        raise SystemExit(f"command failed: {' '.join(argv)}")
    rss_kib = usage.ru_maxrss if sys.platform != "darwin" else usage.ru_maxrss / 1024
    return elapsed, rss_kib / 1024, proc.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    parser.add_argument("--only", action="append", help="run only these benchmarks")
    parser.add_argument("--markdown", type=Path, help="also write the results table here")
    parser.add_argument("--keep", action="store_true", help="keep generated data")
    args = parser.parse_args()

    data = args.data_dir
    out = data / "out"
    data.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)
    a = data / f"bench_{args.rows}.jsonl"
    b = data / f"bench_{args.rows}_v2.jsonl"
    if not a.exists() or not b.exists():
        print(f"generating {args.rows:,} rows ...", flush=True)
        t = time.perf_counter()
        generate(a, b, args.rows)
        print(f"  done in {time.perf_counter() - t:.1f}s", flush=True)
    gz = a.with_suffix(".jsonl.gz")
    if not gz.exists():
        with open(a, "rb") as src, gzip.open(gz, "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
    schema = data / "schema.json"
    schema.write_text(json.dumps(SCHEMA))

    jf = [sys.executable, "-m", "jsonl_forge"]
    benches: list[tuple[str, list[str], Path | None]] = [
        ("stats", [*jf, "stats", str(a), "--json"], None),
        ("validate", [*jf, "validate", str(a), "--schema", str(schema), "--json"], None),
        (
            "filter",
            [
                *jf,
                "filter",
                str(a),
                "--where",
                'len(prompt) > 40 and label in ("good", "bad") and meta.lang == "en"',
            ],
            out / "filter.jsonl",
        ),
        (
            "filter (gzip in)",
            [*jf, "filter", str(gz), "--where", "meta.tokens > 30"],
            out / "filter_gz.jsonl",
        ),
        ("dedupe exact", [*jf, "dedupe", str(a), "--key", "prompt"], out / "dedupe.jsonl"),
        (
            "dedupe-near 0.9",
            [*jf, "dedupe", str(a), "--key", "prompt", "--near", "0.9"],
            out / "dedupe_near.jsonl",
        ),
        (
            "split",
            [
                *jf,
                "split",
                str(a),
                "--seed",
                "42",
                "--stratify",
                "label",
                "--group-by",
                "conversation_id",
                "-d",
                str(out / "split"),
                "--json",
            ],
            None,
        ),
        ("sample", [*jf, "sample", str(a), "-n", "1000", "--seed", "7"], out / "sample.jsonl"),
        ("convert", [*jf, "convert", str(a), "--to", "chat"], out / "chat.jsonl"),
        (
            "diff",
            [*jf, "diff", str(a), str(b), "--key", "id", "--json", "-o", str(out / "diff.jsonl")],
            None,
        ),
    ]
    if args.only:
        wanted = {w.lower() for w in args.only}
        benches = [x for x in benches if any(w in x[0].lower() for w in wanted)]

    size_mb = a.stat().st_size / 1024 / 1024
    spec = machine_spec()
    lines = [
        f"Dataset: {args.rows:,} rows, {size_mb:,.0f} MiB "
        f"(gzip: {gz.stat().st_size / 1024 / 1024:,.0f} MiB)",
        f"Machine: {spec['cpu']}, {spec['cores']} cores, {spec['memory']} RAM, "
        f"{spec['os']}, Python {spec['python']}",
        "",
        "| command | time | rows/s | peak memory |",
        "|---|---:|---:|---:|",
    ]
    print("\n".join(lines[:2]), flush=True)
    for name, argv, stdout in benches:
        seconds, rss, _ = run_one(argv, stdout)
        row = f"| `{name}` | {seconds:.1f} s | {args.rows / seconds:,.0f} | {rss:,.0f} MiB |"
        lines.append(row)
        print(
            f"  {name:<18} {seconds:7.1f} s  {args.rows / seconds:>10,.0f} rows/s  {rss:7,.0f} MiB",
            flush=True,
        )
    table = "\n".join(lines)
    print("\n" + table)
    if args.markdown:
        args.markdown.write_text(table + "\n", encoding="utf-8")
    if not args.keep:
        shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    main()
