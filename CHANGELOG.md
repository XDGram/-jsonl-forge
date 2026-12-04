# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-04

First public release.

### Added

- `jf stats`: single-pass profile of every field (including nested `a.b` paths):
  types, presence and null rates, exact length percentiles, numeric ranges and
  top values.
- `jf validate`: check rows against a documented JSON Schema subset (`type`,
  `required`, `properties`, `additionalProperties`, `enum`, `const`,
  `minLength`/`maxLength`, `minimum`/`maximum` and their exclusive forms,
  `items`, `minItems`/`maxItems`), report bad lines with line numbers and JSON
  paths, and optionally write valid and invalid rows to separate files.
- `jf filter --where`: a safe expression language parsed with `ast` and
  compiled from a whitelist (no `eval`): comparisons, `and`/`or`/`not`, `in`,
  arithmetic, nested field access, string methods and a small set of functions.
- `jf dedupe`: exact deduplication on one or more keys (BLAKE2b digests, optional
  case/whitespace normalisation) and near-duplicate detection with MinHash and
  LSH implemented from scratch, with configurable shingle size, permutations and
  threshold, and a `--report` of duplicate clusters.
- `jf split`: deterministic train/val/test splits with `--stratify` to keep
  label proportions and `--group-by` to keep groups in one split; writes a
  `split_report.json` with counts, label distributions and a leakage check.
- `jf sample`: reservoir sampling (Algorithm L) with constant memory, plus
  Bernoulli sampling with `--fraction`.
- `jf convert`: prompt/completion ⇄ chat-messages conversion, with system
  messages and optional flattening of multi-turn conversations.
- `jf diff`: added, removed and changed rows between two files by key, with
  field-level changes and `--exit-code`.
- Streaming I/O for every command: constant memory, `.jsonl.gz` and gzip on
  stdin detected automatically, malformed lines reported and skipped (or fatal
  with `--strict`), atomic file output, `--json` output and a stderr summary of
  rows in, out and dropped by reason.
- Example datasets, a 1M-row benchmark script, CI on Python 3.10–3.13 and an
  automatic release workflow.

[Unreleased]: https://github.com/XDGram/-jsonl-forge/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/XDGram/-jsonl-forge/releases/tag/v0.1.0
