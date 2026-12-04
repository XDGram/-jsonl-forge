# jsonl-forge

**Inspect, clean and split JSONL datasets for AI training and evaluation: fast, streaming, and dependency-free.**

[![CI](https://github.com/XDGram/-jsonl-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/XDGram/-jsonl-forge/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/XDGram/-jsonl-forge?sort=semver)](https://github.com/XDGram/-jsonl-forge/releases)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![Typed](https://img.shields.io/badge/mypy-strict-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

```console
$ jf stats examples/prompts.jsonl
jf: warning: examples/prompts.jsonl: line 12: invalid JSON: Unterminated string starting at (column 58)
jf: warning: examples/prompts.jsonl: line 49: expected a JSON object, got string
jf: warning: examples/prompts.jsonl: line 72: invalid JSON: Illegal trailing comma before end of object (column 55)
rows: 93   fields: 9   malformed lines: 3

field            types                   present  null  len p50/p90/p99/max | range  top values
───────────────  ──────────────────────  ───────  ────  ───────────────────────────  ────────────────────────────────────────────────
id               integer                  100.0%  0.0%                      1 … 902  (all unique)
conversation_id  string                   100.0%  0.0%                4 / 4 / 4 / 4  'c004' (3), 'c000' (3), 'c015' (3), 'c029' (3),…
prompt           string                   100.0%  0.0%            43 / 63 / 69 / 69  'What is overfitting in …' (4), 'How do I rever…
completion       string                    98.9%  0.0%        107 / 160 / 199 / 199  'lorem ipsum dolor sit a…' (5), 'As an AI I can…
label            string                   100.0%  0.0%                4 / 7 / 7 / 7  'good' (65), 'bad' (16), 'neutral' (11), 'meh' …
meta             object                   100.0%  0.0%                            -  -
meta.lang        string                   100.0%  0.0%                2 / 2 / 2 / 2  'en' (74), 'fr' (11), 'de' (8)
meta.source      string                   100.0%  0.0%                7 / 9 / 9 / 9  'synthetic' (26), 'support' (25), 'forum' (23),…
meta.tokens      integer 99%, string 1%   100.0%  0.0%                       5 … 41  32 (8), 12 (8), 29 (7), 31 (7), 15 (6)
jf stats: 96 rows in, 93 out, 3 dropped (3 malformed)
```

`jf` is one small command with eight subcommands that pipe together:

```bash
cat raw.jsonl.gz | jf filter --where 'len(prompt) > 20' | jf dedupe --key prompt --near 0.9 > clean.jsonl
jf split clean.jsonl --stratify label --group-by conversation_id --seed 42
```

## Why

Most dataset bugs are boring: duplicated prompts that leak from train into test,
a label that is 2% of the data and vanishes from the validation split, a scraper
that wrote `"label": "meh"` into 300 rows, a truncated line in the middle of a
4 GB file that crashes your loader at hour three. The usual fixes are a pandas
notebook that needs 3x the file size in RAM, or a heavyweight framework.

`jsonl-forge` is the boring, reliable tool for those jobs:

- **Streams everything.** Rows are read and written one line at a time, so memory
  stays flat on multi-gigabyte files. Commands that need state (dedupe, split,
  diff) keep 16-byte hashes or tiny per-key records, never rows.
- **Never dies on a bad line.** Malformed lines are reported with their line
  number and skipped; `--strict` makes the first one fatal instead.
- **Prevents leakage.** Near-duplicate removal (MinHash + LSH) and group-aware,
  stratified splitting are first-class.
- **Safe to script.** `--where` expressions are parsed, not `eval`ed. Every
  command has `--json` output and a one-line summary of what was dropped and why.
- **Zero dependencies.** Pure standard library, Python 3.10+, fully typed
  (`mypy --strict`), no network access, no API keys.

## Install

```bash
pip install git+https://github.com/XDGram/-jsonl-forge.git
```

or from a clone, for development:

```bash
git clone https://github.com/XDGram/-jsonl-forge.git && cd -- -jsonl-forge
pip install -e ".[dev]"
```

This installs the `jf` command (also runnable as `python -m jsonl_forge`).

## Commands

Every command reads a file or stdin (`-`, the default) and, if it produces rows,
writes `-o FILE` or stdout. `.jsonl.gz` is read and written transparently (gzip
on stdin is detected from its magic bytes). Common flags:

| flag | meaning |
|---|---|
| `--json` | machine-readable output: reports go to stdout for `stats`, `validate`, `split`, `diff`; for streaming commands (`filter`, `dedupe`, `sample`, `convert`) stdout is data, so the summary on stderr becomes JSON |
| `--strict` | stop at the first malformed line (or invalid/unconvertible row) with exit code 1 |
| `-q`, `--quiet` | no summary line or warnings on stderr |

Exit codes: `0` success, `1` data problems (invalid rows in `validate`, a bad
line with `--strict`, differences with `diff --exit-code`), `2` usage errors
(bad arguments, invalid expression or schema).

The stderr summary always says what happened:

```text
jf filter: 96 rows in, 89 out, 7 dropped (4 did not match, 3 malformed)
jf dedupe: 89 rows in, 33 out, 56 dropped (56 duplicate)
```

### `jf stats` — profile a dataset

```bash
jf stats data.jsonl [--top 5] [--depth 3] [--json]
```

Rows, then for every field (nested objects are flattened to `meta.lang`): JSON
types, how often it is present and null, string/array length percentiles
(p50/p90/p99/max, exact), numeric ranges and the most common values. Length
percentiles are exact, computed from a histogram of lengths rather than from
the rows. Top values are exact up to 2,000 distinct values per field, then
approximate (marked `~`).

### `jf validate` — check rows against a schema

```bash
jf validate data.jsonl --schema schema.json [-o valid.jsonl] [--invalid-output bad.jsonl]
```

```console
$ jf validate examples/prompts.jsonl --schema examples/schema.json
line 6: $.prompt: string is shorter than allowed: 2 characters, at least 5 required
jf: warning: examples/prompts.jsonl: line 12: invalid JSON: Unterminated string starting at (column 58)
line 19: $.label: "meh" is not one of ["good", "bad", "neutral"]
line 35: $: missing required property 'completion'; $.meta.tokens: expected integer, got string
jf: warning: examples/prompts.jsonl: line 49: expected a JSON object, got string
jf: warning: examples/prompts.jsonl: line 72: invalid JSON: Illegal trailing comma before end of object (column 55)

✗ 3 of 96 rows invalid, 3 malformed lines (6.2% failing)

count  path           keyword    example
─────  ─────────────  ─────────  ────────────────────────────────────────────────────────────
    1  $.prompt       minLength  string is shorter than allowed: 2 characters, at least 5 re…
    1  $.label        enum       "meh" is not one of ["good", "bad", "neutral"]
    1  $              required   missing required property 'completion'
    1  $.meta.tokens  type       expected integer, got string
jf validate: 96 rows in, 90 out, 6 dropped (3 invalid, 3 malformed)
```

Supported JSON Schema subset (anything else is rejected when the schema loads,
so a typo such as `minLenght` cannot silently pass):

| keyword | applies to | notes |
|---|---|---|
| `type` | any | `string`, `integer`, `number`, `boolean`, `object`, `array`, `null`, or a list. `3.0` is an integer; booleans are never numbers |
| `enum`, `const` | any | JSON equality: `1 == 1.0`, `1 != true` |
| `required`, `properties` | objects | nested to any depth |
| `additionalProperties` | objects | `false`, or a schema for unlisted properties |
| `minLength`, `maxLength` | strings | counted in Unicode code points |
| `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` | numbers | numeric (draft 6+) form |
| `items`, `minItems`, `maxItems` | arrays | single-schema `items` only |

Annotations (`$schema`, `$id`, `$comment`, `title`, `description`, `default`,
`examples`) are accepted and ignored. Not supported: `$ref`, `allOf`/`anyOf`/
`oneOf`/`not`, `pattern`, `format`, `patternProperties`, `if`/`then`/`else`,
`dependencies`, tuple-form `items`, `uniqueItems`.

### `jf filter` — keep rows matching an expression

```bash
jf filter data.jsonl --where 'len(prompt) > 20 and label in ("good", "bad")' -o out.jsonl
jf filter data.jsonl --where 'meta.lang == "en" and not completion.startswith("As an AI")'
jf filter data.jsonl --where 'messages[-1].role == "assistant" and word_count(messages[-1].content) >= 5'
```

Rows are written back byte-for-byte as they were read. Rows where the expression
fails (say `len(prompt)` on a row whose `prompt` is a number) are dropped and
counted as `expression error`. See [the filter language](#the-filter-language).

### `jf dedupe` — remove exact and near duplicates

```bash
jf dedupe data.jsonl --key prompt                       # exact, on one field
jf dedupe data.jsonl --key prompt,completion --normalize  # exact, ignoring case and whitespace
jf dedupe data.jsonl                                    # exact, whole row (key order ignored)
jf dedupe data.jsonl --key prompt --near 0.9 --report clusters.json
```

The first row of every duplicate cluster is kept, in input order. Near-duplicate
options: `--near THRESHOLD` (Jaccard similarity of word shingles),
`--shingle-size` (words per shingle, default 3), `--num-perm` (MinHash
permutations, default 128) and `--seed`. `--report` writes every cluster: the
kept line, and each dropped line with its estimated similarity and text.

An excerpt of `clusters.json` from `jf dedupe examples/prompts.jsonl --key prompt --near 0.8 --report clusters.json`:

```json
{
  "mode": "near",
  "threshold": 0.8,
  "num_perm": 128,
  "bands": 14,
  "rows_per_band": 9,
  "kept": 32,
  "duplicates": 61,
  "clusters": [
    {
      "kept": { "line": 3, "text": "What does 'idempotent' mean for an API endpoint?" },
      "size": 4,
      "duplicates": [
        { "line": 30, "similarity": 1.0, "text": "What does 'idempotent' mean for an API endpoint?" },
        { "line": 56, "similarity": 0.8672, "text": "what does 'idempotent' mean for an API endpoint? Thanks!" },
        { "line": 95, "similarity": 1.0, "text": "What does 'idempotent' mean for an API endpoint?" }
      ]
    }
  ]
}
```

### `jf split` — train/val/test without leakage

```bash
jf split data.jsonl --train 0.8 --val 0.1 --test 0.1 --seed 42 \
    --stratify label --group-by conversation_id -d splits/
```

```console
$ jf split examples/prompts.jsonl --seed 42 --stratify label --group-by conversation_id -d splits/
split  rows  fraction  target  groups   good    bad  neutral   meh
─────  ────  ────────  ──────  ──────  ─────  ─────  ───────  ────
train    76     0.817   0.800      35  68.4%  17.1%    13.2%  1.3%
val       9     0.097   0.100       4  77.8%  22.2%     0.0%  0.0%
test      8     0.086   0.100       4  75.0%  12.5%    12.5%  0.0%
all      93     1.000   1.000      43  69.9%  17.2%    11.8%  1.1%

seed 42; groups in more than one split: 0
wrote splits/train.jsonl, splits/val.jsonl, splits/test.jsonl
```

Writes `train.jsonl`, `val.jsonl`, `test.jsonl` (or `.jsonl.gz` with `--gzip`) and
`split_report.json` with counts, fractions, label distributions per split,
group counts and a leakage check. See [splitting without leakage](#splitting-without-leakage).

### `jf sample` — uniform random sample

```bash
jf sample data.jsonl -n 1000 --seed 7         # exactly 1000 rows, constant memory
jf sample data.jsonl --fraction 0.05 --seed 7 # each row with probability 5%
```

Reservoir sampling (Algorithm L) keeps only `n` rows in memory whatever the
input size, and draws how many rows to *skip* rather than a random number per
row. Output keeps input order unless you pass `--shuffle`. Without `--seed` a
random seed is chosen and reported in the summary, so any sample can be
reproduced.

### `jf convert` — prompt/completion ⇄ chat messages

```bash
jf convert data.jsonl --to chat --system "You are a helpful assistant."
jf convert chats.jsonl --to prompt-completion [--flatten]
```

```console
$ head -1 examples/chat.jsonl | jf convert --to prompt-completion -q
{"system":"You are a concise, friendly assistant.","prompt":"Explain how photosynthesis converts light into chemical energy.","completion":"Plants capture light with chlorophyll, split water to release oxygen, and use the energy to turn carbon dioxide into glucose in the Calvin cycle.","id":"chat-1"}
```

Other fields are carried over; rows already in the target format pass through
untouched. A leading system message becomes a `system` field and back again, so
single-turn conversions are lossless. Multi-turn conversations are rejected
unless `--flatten`, which renders earlier turns into the prompt as
`User: …`/`Assistant: …`. Field names are configurable (`--prompt-field`,
`--completion-field`, `--messages-field`).

### `jf diff` — what changed between two versions

```bash
jf diff v1.jsonl v2.jsonl --key id [--ignore updated_at] [-o changes.jsonl] [--exit-code]
```

```console
$ jf diff examples/prompts.jsonl examples/prompts_v2.jsonl --key id --limit 3 -q
a: examples/prompts.jsonl (93 rows)
b: examples/prompts_v2.jsonl (89 rows)

+ 2 added   - 6 removed   ~ 5 changed   = 82 unchanged

- 900  (a line 6)
- 68  (a line 13)
- 32  (a line 14)
~ 19  label: "good" → "neutral"
~ 4  label: "good" → "neutral"
~ 26  label: "good" → "neutral"
+ 1000  (b line 88)
+ 1001  (b line 89)
… 5 more (use -o to write every difference)
```

Rows are compared as canonical JSON, so key order does not matter. `-o` writes
every difference as JSONL (`{"op": "changed", "key": …, "changes": {"label":
{"old": …, "new": …}}}`). Memory holds one 16-byte digest per key of the old
file plus the changed rows.

## The filter language

`--where` takes a Python-like expression. It is parsed with Python's `ast`
module and compiled from a whitelist into plain closures; it is **never passed
to `eval`**, has no access to builtins, globals or object attributes, and any
construct not listed here is rejected before a single row is read:

```console
$ jf filter data.jsonl --where "__import__('os').system('rm -rf ~')"
jf filter: error: invalid --where expression: names starting with '__' are not allowed: '__import__'
  __import__('os').system('rm -rf ~')
  ^
```

| construct | examples |
|---|---|
| fields | `label`, nested `meta.lang`, `meta["odd key"]`, `messages[0].role`, `messages[-1]`, slices `prompt[:50]` |
| literals | `"text"`, `42`, `0.5`, `True`, `False`, `None`, `("a", "b")`, `["a", "b"]` |
| comparisons | `==`, `!=`, `<`, `<=`, `>`, `>=`, chains like `10 < len(prompt) <= 500`, `x is None`, `x is not None` |
| logic | `and`, `or`, `not`, `a if cond else b` |
| membership | `label in ("good", "bad")`, `"error" in completion`, `"lang" in meta`, `not in` |
| arithmetic | `+ - * / // %` on numbers; `+` also joins two strings or two lists |
| functions | `len`, `lower`, `upper`, `strip`, `contains(haystack, needle)`, `startswith`, `endswith`, `word_count`, `exists`, `int`, `float`, `str`, `abs`, `round`, `min`, `max` |
| string methods | `.startswith()`, `.endswith()`, `.lower()`, `.upper()`, `.strip()`, `.lstrip()`, `.rstrip()`, `.split()`, `.count()`, `.find()`, `.isdigit()`, `.isalpha()`, `.isalnum()`, `.isspace()`, `.islower()`, `.isupper()` |

Missing fields evaluate to `None`, so `meta.lang == "en"` is simply false for a
row without `meta`. Rejected, each with a message pointing at the column:
imports and `__dunder__` names, any function or method not listed (`eval`,
`open`, `getattr`, `.format`, `.replace`…), lambdas, comprehensions and
generators, `:=`, f-strings, dict/set literals, `**` and bitwise operators,
keyword and starred arguments. `**` and string repetition are excluded so that a
short expression cannot allocate unbounded memory.

## How near-duplicate detection works

Comparing every pair of rows is O(n²), hopeless at a million rows. MinHash and
locality-sensitive hashing make it roughly linear:

1. **Shingles.** Each text is lower-cased, split into words, and turned into the
   set of its *k*-word runs (`--shingle-size`, default 3). Two texts are similar
   when their shingle sets overlap a lot: Jaccard similarity
   J(A, B) = |A ∩ B| / |A ∪ B|.
2. **MinHash.** Apply a random hash function *h* to every shingle and keep the
   minimum. For two sets, P[min h(A) = min h(B)] = J(A, B): the smallest element
   of A ∪ B is equally likely to be any element, and the minima agree exactly
   when it lies in A ∩ B. Doing this with 128 independent hash functions gives a
   128-number *signature*, and the fraction of matching positions estimates J.
3. **LSH banding.** Cut the signature into *b* bands of *r* numbers. Two rows
   become *candidates* if they agree on every number in at least one band, which
   happens with probability 1 − (1 − Jʳ)ᵇ: an S-curve that is near 0 for
   dissimilar pairs and near 1 for similar ones. Finding candidates is a hash
   table lookup per band, so no pairwise comparison is needed.
4. **Verify.** Each candidate is checked against the full signature and the row
   is dropped only if the estimated similarity to a kept row is ≥ the threshold.

`b` and `r` are chosen automatically by minimising the S-curve's error mass on
either side of the threshold, weighted 9:1 toward recall, since verification
already removes false candidates. For `--near 0.9` with 128 permutations that is
8 bands of 16.

Everything is implemented from scratch: shingles are hashed with BLAKE2b, and the
128 hash functions h(x) = (a·x + b) mod 2⁶⁴ are evaluated in **one** big-integer
multiply-add, with all the *a*ᵢ and *b*ᵢ packed into 128-bit lanes of a single
Python `int` and unpacked through a `memoryview`. That is about 3x faster than
looping over permutations in Python.

Quality is tested, with fixed seeds: at threshold 0.8, pairs whose true
shingle-Jaccard is at least 0.9 are found at least 95% of the time; pairs at or
below 0.6 are flagged in under 1% of cases (0 of 242 low-similarity pairs; 200 of 200 high-similarity pairs found in the test set); and 1,000
unrelated documents produce zero false merges.

## Splitting without leakage

Random row-level splits leak in two ways: rows from the same conversation,
document or user land in both train and test, and rare labels end up missing
from small splits. `jf split` avoids both in two streaming passes:

1. **Plan.** Every row is mapped to a *unit*: its `--group-by` value (all rows of
   `conversation_id = 17` form one unit) or, without grouping, the row itself.
   For each unit only its size and its `--stratify` label are kept (for groups,
   the most common label in the group).
2. **Assign.** Units are shuffled with `random.Random(seed)`, then, label by
   label and largest unit first, each unit goes to the split furthest below its
   target share of that label. Without groups this hits the requested
   proportions exactly within every label (8/1/1 of a label with 10 rows); with
   groups it is a greedy bin-packing that stays close.
3. **Write.** The input is read again and each row goes to its unit's file.
   (stdin is spooled to a temporary file first, so pipes work too.)

Because a group is assigned as a whole, no group can appear in two splits; the
report verifies this from the written output (`groups_in_multiple_splits: 0`).
The same input and seed always produce byte-identical files.

## Benchmarks

`benchmarks/run.py` generates a synthetic 1M-row prompt/completion dataset
(imbalanced labels, conversations, nested metadata, ~5% exact and ~5% near
duplicates) and times every command in a fresh process, measuring wall time and
peak memory (max RSS) of that process.

```bash
python benchmarks/run.py --rows 1000000
```

**Dataset:** 1,000,000 rows, 458 MiB (gzip: 84 MiB)  
**Machine** (cloud container, measured 2026-12-04): Intel(R) Xeon(R) Processor @ 2.30GHz, 4 cores, 15.7 GiB RAM, Linux 6.18.44-fc-v1252, Python 3.13.18

| command | time | rows/s | peak memory |
|---|---:|---:|---:|
| `stats` | 11.9 s | 83,914 | 24 MiB |
| `validate` | 9.3 s | 107,618 | 23 MiB |
| `filter` | 5.3 s | 189,801 | 23 MiB |
| `filter (gzip in)` | 6.0 s | 167,232 | 22 MiB |
| `dedupe exact` | 7.5 s | 133,970 | 159 MiB |
| `dedupe-near 0.9` | 160.1 s | 6,245 | 1,260 MiB |
| `split` | 8.4 s | 118,985 | 119 MiB |
| `sample` | 3.2 s | 311,257 | 24 MiB |
| `convert` | 10.1 s | 98,799 | 23 MiB |
| `diff` | 27.9 s | 35,804 | 396 MiB |

Notes: every command is single-threaded pure Python, so these numbers are
mostly JSON parsing; the commands that only stream (stats, validate, filter,
sample, convert) run in constant memory. `dedupe --near` is the expensive one
because it computes a 128-value MinHash signature per row in Python; its memory
is the stored signatures (512 bytes per kept row) plus the LSH tables.

## Library use

The same building blocks are importable:

```python
from jsonl_forge import JsonlReader, compile_expr, dedupe_rows, open_writer

keep = compile_expr("len(prompt) > 20 and label in ('good', 'bad')")
reader = JsonlReader("data.jsonl")  # skips malformed lines, see reader.stats
rows = (row for row in reader if keep(row.data))
with open_writer("clean.jsonl.gz") as out:
    for row in dedupe_rows(rows, keys=["prompt"], near=0.9):
        out.write_row(row)
print(reader.stats.malformed, "malformed lines")
```

## Roadmap

- `jf tokens`: token-length statistics with a pluggable tokenizer (optional extra).
- Multi-process parsing for `stats`, `validate` and `filter` on large files.
- `jf merge` / `jf join` by key, and `jf head`/`jf tail` with line numbers.
- Locale-aware shingling (character shingles for CJK text).
- Optional persistent dedupe index to deduplicate a new file against old ones.
- `$ref` and `anyOf`/`oneOf` in the schema subset.

## Authors

- [@XDGram](https://github.com/XDGram) — creator and maintainer
- Built with [Claude Code](https://claude.com/claude-code)

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup,
the checks CI runs (ruff, `mypy --strict`, pytest with ≥90% coverage) and the
automatic release process.

## License

[MIT](LICENSE)
