# Project: wmaudit

Audits goal-reaching benchmarks for world models: what chance, memory and a perfect policy score on them, whether the
training data contains the answers, and how large a difference between two models has to be. See README.md.

## Stack

- Python 3.10+. The core needs only numpy.
- The Grid9 adapter needs torch and `cleanjepa==0.3.1` (pinned: it reads undocumented attributes).

## Commands

- Set up: `python3 -m venv .venv && .venv/bin/pip install -e ".[grid9,test]"`
- Test: `.venv/bin/python -m pytest` (3 minutes, mostly rebuilding Grid9's training data)
- Fast tests: `.venv/bin/python -m pytest tests/test_stats.py tests/test_audit.py tests/test_cli.py` (20 seconds)
- Lint and format: `ruff check src tests && ruff format src tests`
- Audit: `.venv/bin/wmaudit grid9-l0` (the command that writes `reports/` is in README.md)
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
- An adapter needs tests against the original benchmark's own code or recordings, and against numbers that others
  published (see `tests/test_grid9.py`).
- Numbers in README.md come from `reports/*.json`. Regenerate the reports when the lookup or an adapter changes.
- `tests/test_readme.py` runs both Python examples in README.md, so keep them complete.

## Gotchas

- Scale features so that 1.0 is the success tolerance. Grid cells are 2 apart, so that neighbours never match.
- Distances in float32 lose matches when features span thousands of tolerances. Use float64 for states.
- `Distance` must put identical frames exactly 0 apart. Rounding errors in float32 used to decide ties between images,
  so the lookup's choices depended on the batch size, and counts could change by a task from run to run.
- Ties between recorded segments are common in small worlds. `Lookup` picks at random among those within `Lookup.TIE`.
  A fixed order is a hidden choice: on L4's published tasks, "first recorded wins" scored 90% and other orders 72-78%.
- `Lookup.search` skips episodes that cannot win. Its choices must stay those of the brute-force test, ties included.
- `benchmarks/cleanjepa_grid9/grid9_env.py` is an unmodified copy. Do not edit or format it.
- `Grid9PlanningWorld` draws its tasks from `seed` and its dynamics from `seed + 1`, so keep audit seeds far apart.

## Key Files

- @src/wmaudit/audit.py - rollouts, checks, flag limits
- @src/wmaudit/report.py - the Markdown report, comparison with published scores
- @src/wmaudit/policies.py - the lookup and the other reference policies
- @src/wmaudit/benchmark.py - the interface for new benchmarks
- @src/wmaudit/benchmarks/grid9.py - adapter for CleanJepa's Grid9, with an exact solver
- @scores/grid9-cleanjepa-2026-12-06.json - published totals of seven models (INTACT has two planners, so eight scores)
