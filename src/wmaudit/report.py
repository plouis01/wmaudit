"""Turn audits into a Markdown report, with published model scores next to the reference policies."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from wmaudit import stats
from wmaudit.audit import Audit

SIGNIFICANT = 0.05


@dataclass(frozen=True)
class Scores:
    """Published results: how many of `tasks` tasks each model solved, by benchmark."""

    tasks: int = 0
    solved: dict[str, dict[str, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for benchmark, models in self.solved.items():
            for model, solved in models.items():
                if not 0 <= solved <= self.tasks:
                    raise ValueError(f"{model} on {benchmark}: {solved} solved, out of {self.tasks} tasks")


@dataclass(frozen=True)
class Verdict:
    """A model against a reference policy on one benchmark."""

    difference: float  # Success rate of the model minus that of the reference policy.
    p: float  # Holm-adjusted p-value of "they are equally good".

    @property
    def word(self) -> str:
        if self.p >= SIGNIFICANT:
            return "unclear"
        return "better" if self.difference > 0 else "worse"


# Reference policy -> (position of the benchmark in the report, model) -> verdict.
Verdicts = dict[str, dict[tuple[int, str], Verdict]]


def markdown(audits: list[Audit], scores: Scores | None = None) -> str:
    """A report on one or more benchmarks: a summary, then the details of each benchmark."""
    scores = scores or Scores()
    verdicts = judge(audits, scores)
    parts = ["# Benchmark audit", summary(audits)]
    if verdicts:
        parts.append(tally(verdicts))
    for i, audit in enumerate(audits):
        parts += [f"## {audit.name}", policies(audit), checks(audit)]
        if audit.by_size:
            parts.append(sizes(audit))
        if audit.name in scores.solved:
            own = {reference: {m: v for (j, m), v in pairs.items() if j == i} for reference, pairs in verdicts.items()}
            parts.append(models(audit, scores, own))
    return "\n\n".join(parts) + "\n"


def judge(audits: list[Audit], scores: Scores) -> Verdicts:
    """Compare every model with random actions, with heading straight for the goal and with each lookup.

    Each comparison is an exact test of the model's published tasks against the fresh tasks of the audit. The p-values
    for one reference policy are Holm-adjusted over all models and benchmarks in the report.
    """
    raw: dict[str, dict[tuple[int, str], tuple[float, float]]] = {}
    for i, audit in enumerate(audits):
        for model, solved in scores.solved.get(audit.name, {}).items():
            for reference in references(audit):
                difference = solved / scores.tasks - audit.rate(reference)
                p = stats.fisher(solved, scores.tasks, audit.solved[reference], audit.total)
                raw.setdefault(reference, {})[i, model] = difference, p
    verdicts = {}
    for reference, pairs in raw.items():
        adjusted = stats.holm([p for _, p in pairs.values()])
        verdicts[reference] = {key: Verdict(pairs[key][0], p) for key, p in zip(pairs, adjusted)}
    return verdicts


def references(audit: Audit) -> list[str]:
    """The policies to compare models with. Not the lookups that hide an episode: the models were trained on it."""
    names = [name for name in audit.solved if name.startswith(("random actions", "straight", "lookup"))]
    return [name for name in names if "hidden" not in name]


def table(header: list[str], rows: list[list[str]]) -> str:
    """A Markdown table, with columns of numbers aligned to the right."""
    number = re.compile(r"[\d.,]+%?( to [\d.,]+)?|n/a")
    align = ["---:" if all(number.fullmatch(cell) for cell in column) else "---" for column in zip(*rows)]
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, align, *rows])


def percent(rate: float) -> str:
    return f"{100 * rate:.1f}%"


def title(policy: str) -> str:
    return policy[0].upper() + policy[1:]


def summary(audits: list[Audit]) -> str:
    names = list(dict.fromkeys(name for audit in audits for name in audit.solved))
    rows = []
    for audit in audits:
        rates = [percent(audit.rate(name)) if name in audit.solved else "n/a" for name in names]
        flags = ", ".join(check.name.lower() for check in audit.checks() if check.flagged)
        rows.append([audit.name, *rates, percent(audit.recorded / audit.total), flags or "none"])
    header = ["Benchmark", *map(title, names), "Solution in training data", "Flags"]
    return "Share of tasks solved by policies that learn nothing:\n\n" + table(header, rows)


def tally(verdicts: Verdicts) -> str:
    rows = []
    for reference, pairs in verdicts.items():
        words = [verdict.word for verdict in pairs.values()]
        rows.append([f"Against {reference}", *(str(words.count(word)) for word in ("better", "unclear", "worse"))])
    total = len(next(iter(verdicts.values())))
    text = (
        f"How the {total} published model scores compare with them. Better and worse mean p < {SIGNIFICANT} in an "
        f"exact test, after Holm's correction for {total} comparisons:"
    )
    return text + "\n\n" + table(["", "Model better", "Unclear", "Model worse"], rows)


def policies(audit: Audit) -> str:
    rows = []
    for name, solved in audit.solved.items():
        low, high = stats.wilson(solved, audit.total)
        rows.append([title(name), percent(audit.rate(name)), f"{100 * low:.1f} to {100 * high:.1f}"])
    size = (
        f"{audit.runs} runs of {audit.tasks} tasks, budget of {audit.budget} steps, "
        f"{audit.episodes:,} training episodes ({audit.frames:,} frames)."
    )
    return size + "\n\n" + table(["Policy", "Solved", "95% interval"], rows)


def checks(audit: Audit) -> str:
    rows = [[check.name, "**flag**" if check.flagged else "ok", check.text] for check in audit.checks()]
    return table(["Check", "Verdict", "Finding"], rows)


def sizes(audit: Audit) -> str:
    lookups = list(next(iter(audit.by_size.values())))
    counts = {**audit.by_size, audit.episodes: audit.solved}
    rows = [[f"{size:,}", *(percent(counts[size][name] / audit.total) for name in lookups)] for size in sorted(counts)]
    return "With fewer training episodes:\n\n" + table(["Episodes", *map(title, lookups)], rows)


def models(audit: Audit, scores: Scores, verdicts: dict[str, dict[str, Verdict]]) -> str:
    rows = []
    solved = scores.solved[audit.name]
    for model in sorted(solved, key=solved.get, reverse=True):
        cells = []
        for reference in references(audit):
            verdict = verdicts[reference][model]
            p = "p < 0.001" if verdict.p < 0.001 else f"p = {verdict.p:.2g}"
            cells.append(f"{round(100 * verdict.difference):+d} points, {verdict.word} ({p})")
        rows.append([model, f"{100 * solved[model] / scores.tasks:.0f}%", *cells])
    header = ["Model", "Solved", *(f"Against {name}, {percent(audit.rate(name))}" for name in references(audit))]
    return f"Published model scores, on {scores.tasks} tasks each:\n\n" + table(header, rows)
