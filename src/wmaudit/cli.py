"""Command line: `wmaudit grid9-l0` prints an audit; see `wmaudit --help`."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from wmaudit.audit import audit
from wmaudit.benchmarks import find
from wmaudit.report import Scores, markdown


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="wmaudit", description="Audit goal-reaching benchmarks for world models.")
    parser.add_argument("benchmarks", nargs="+", help="tworoom, grid9, grid9-l0 to grid9-l5, locks or module:function")
    parser.add_argument("--runs", type=int, default=20, help="draws of the tasks to average over (default: 20)")
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[], metavar="N", help="also try the lookups on the first N episodes"
    )
    parser.add_argument("--scores", type=Path, help="JSON file of published model scores to compare with")
    parser.add_argument("--out", type=Path, help="write OUT.md and OUT.json instead of printing the report")
    args = parser.parse_args(argv)
    if args.runs < 1 or min(args.sizes, default=1) < 1:
        parser.error("--runs and --sizes must be at least 1")
    try:
        makers = {name: make for benchmark in args.benchmarks for name, make in find(benchmark).items()}
        published = json.loads(args.scores.read_text()) if args.scores else {"tasks": 0, "solved": {}}
        scores = Scores(published["tasks"], published["solved"])
    except (ValueError, ImportError, AttributeError, OSError) as error:
        parser.error(str(error))
    except KeyError as error:
        parser.error(f"{args.scores} has no entry {error}")

    results = []
    for make in makers.values():
        # Far apart, because benchmarks may derive further seeds by adding small numbers to the one they get.
        result = audit(make, (1000 * (run + 1) for run in range(args.runs)), sizes=args.sizes)
        results.append(result)
        if args.scores and result.name not in scores.solved:
            print(f"warning: {args.scores} has no scores for {result.name}", file=sys.stderr)
        if args.out:
            flagged = [check.name.lower() for check in result.checks() if check.flagged]
            print(f"{result.name}: {', '.join(flagged) or 'no flags'}", flush=True)
    report = markdown(results, scores)
    if not args.out:
        print(report)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.out}.md").write_text(report)
    data = {"wmaudit": version("wmaudit"), "results": [asdict(result) for result in results]}
    Path(f"{args.out}.json").write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
