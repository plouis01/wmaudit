# Project: wmaudit

Audits goal-reaching benchmarks for world models: what chance, memory and a perfect policy score on them, whether the
training data contains the answers, and how large a difference between two models has to be. See README.md.

## Stack

- Python 3.10+. The core needs only numpy.

## Commands

- Set up: `python3 -m venv .venv && .venv/bin/pip install -e ".[test]"`
- Test: `.venv/bin/python -m pytest`
- Lint and format: `ruff check src tests && ruff format src tests`
- Audit: `.venv/bin/wmaudit locks`
- Deploy: none yet. Not on PyPI, and no licence has been chosen.

## Architecture

- `Benchmark` (tasks, dynamics, success test) holds a `Recording` (training episodes) with one or more `View`s
  (features for comparing live states with recorded frames, in units of the success tolerance).
- `rollout` runs a `Policy` on a benchmark. `audit` runs the reference policies over many seeds and counts.
  Optional methods of a benchmark add policies: `rest_actions`, `straight_actions` (no planning), `best_actions`.
  `report` formats the counts and tests published model totals against them (Fisher's exact test, Holm-adjusted).
- Everything is batched over tasks (B). Recordings are padded to (episodes, frames, features).

## Conventions

- Plain numpy, type hints, shapes in docstrings, lines up to 120 characters.
- Every check needs a test where the right answer is known in advance: plant the flaw in `benchmarks/locks.py`.
- `tests/test_readme.py` runs the Python example in README.md, so keep it complete.

## Gotchas

- Scale features so that 1.0 is the success tolerance. Grid cells are 2 apart, so that neighbours never match.
- Distances in float32 lose matches when features span thousands of tolerances. Use float64 for states.
- `Distance` must put identical frames exactly 0 apart. Rounding errors in float32 used to decide ties between images,
  so the lookup's choices depended on the batch size, and counts could change by a task from run to run.
- Ties between recorded segments are common in small worlds. `Lookup` picks at random among those within `Lookup.TIE`.
  A fixed order is a hidden choice.
- `Lookup.search` skips episodes that cannot win. Its choices must stay those of the brute-force test, ties included.

## Key Files

- @src/wmaudit/audit.py - rollouts, checks, flag limits
- @src/wmaudit/report.py - the Markdown report, comparison with published scores
- @src/wmaudit/policies.py - the lookup and the other reference policies
- @src/wmaudit/benchmark.py - the interface for new benchmarks
