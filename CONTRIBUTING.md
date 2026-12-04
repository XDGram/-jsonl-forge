# Contributing

Thanks for helping! Bug reports, ideas and pull requests are all welcome.

## Development setup

```bash
git clone https://github.com/XDGram/-jsonl-forge.git
cd -- -jsonl-forge
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Before you open a pull request

Run the same checks as CI:

```bash
ruff check . && ruff format --check .
mypy --strict src
pytest --cov --cov-fail-under=90
```

- **No runtime dependencies.** The package must keep working with the Python
  standard library alone (3.10+). Dev tools are fine.
- **Stream.** Commands must not load whole files. If a command genuinely needs
  state (dedupe, split, diff), store hashes or small per-key records, never rows.
- **Tests.** New behaviour needs tests; bug fixes need a test that failed
  before. Randomised tests must use fixed seeds so they never flake.
- **Types.** `mypy --strict` must stay clean; avoid `Any` where a real type fits.
- **Filter language.** Anything added to `expr.py` must be safe to run on
  untrusted expressions: no attribute access on Python objects, no unbounded
  work from a short expression. Add both an "allowed" and a "rejected" test.

## Commit messages

We use [Conventional Commits](https://www.conventionalcommits.org/):
`feat:`, `fix:`, `perf:`, `test:`, `docs:`, `ci:`, `refactor:`, `chore:`.
Keep commits small and focused.

## Releasing

Releases are automatic. To cut one, in a single pull request:

1. bump `version` in `pyproject.toml` (plain `X.Y.Z`),
2. move the `Unreleased` notes in `CHANGELOG.md` under a new `## [X.Y.Z] - date`
   heading.

When it merges to `main`, the `Release` workflow runs the full CI suite and, if
it passes, creates the `vX.Y.Z` tag and a GitHub Release with that changelog
section and the built sdist and wheel attached. Never push tags by hand.
