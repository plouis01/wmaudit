"""The charts of README.md: `python assets/make_figures.py`.

- `lewm`: what policies that learn nothing score in LeWM's four worlds, next to LeWM.
- `clear-lewm`: all published models on CLEAR-LeWM's protocols, next to them.
- `grid9`: the same on CleanJepa's Grid9.

All numbers come from `reports` and `scores`. Each chart is drawn twice, for GitHub's light and dark pages. That takes
matplotlib, which the package does not need (`pip install -e ".[figures]"`), and Arial, as on a Mac.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

HERE = Path(__file__).parent
FONTS = Path("/System/Library/Fonts/Supplemental")
WIDTH, SCALE = 1200, 2  # In design pixels; the files have SCALE times as many.
LEFT, ZERO, FULL = 40, 430, 1080  # Where the text starts, and where 0% and 100% are.

# LeWM's scores in Figure 6 of its paper, as in `scores/*-lewm-paper.json`.
PUBLISHED = {"tworoom": 87.33, "cube": 74.67, "pusht": 96.0, "reacher": 86.67}


@dataclass(frozen=True)
class Theme:
    """The colours of one of GitHub's two kinds of page. `page` is what the page itself has, as the ring around dots."""

    name: str
    page: str
    ink: str
    soft: str
    grid: str
    card: str
    copying: str
    model: str
    planning: str
    chance: str


THEMES = (
    Theme("light", "#ffffff", "#191919", "#666666", "#dddddd", "#f4f5f7", "#f47230", "#257de0", "#00b894", "#b5b5b5"),
    Theme("dark", "#0d1117", "#efefef", "#9c9c9c", "#30363d", "#161b22", "#e76624", "#338ced", "#00a888", "#6b6b6b"),
)


class Chart:
    """A page that is WIDTH wide, on which y grows downwards."""

    def __init__(self, height: int, theme: Theme):
        self.theme = theme
        self.figure = plt.figure(figsize=(WIDTH / 100, height / 100), dpi=100 * SCALE)
        self.axes = self.figure.add_axes([0, 0, 1, 1])
        self.axes.set(xlim=(0, WIDTH), ylim=(height, 0))
        self.axes.axis("off")

    def text(self, x: float, y: float, words: str, size: float, color: str | None = None, **options) -> None:
        options = {"ha": "left", "va": "center_baseline", "color": color or self.theme.ink, **options}
        self.axes.text(x, y, words, fontsize=size * 0.72, **options)

    def line(self, xs: tuple, ys: tuple, color: str, width: float = 1, zorder: int = 1) -> None:
        self.axes.plot(xs, ys, color=color, linewidth=width * 0.72, solid_capstyle="butt", zorder=zorder)

    def dot(self, x: float, y: float, color: str, size: float = 10) -> None:
        """A dot of a radius, with a ring around it in the colour of the page."""
        self.axes.add_patch(Circle((x, y), size + 2, facecolor=self.theme.page, linewidth=0, zorder=3))
        self.axes.add_patch(Circle((x, y), size, facecolor=color, linewidth=0, zorder=3))

    def crowd(self, scores: dict[str, int], tasks: int, y: float) -> None:
        """A small dot for the score of each model. Where many have the same, they are darker."""
        for solved in scores.values():
            place = position(100 * solved / tasks), y
            self.axes.add_patch(Circle(place, 6, facecolor=self.theme.model, alpha=0.6, linewidth=0, zorder=3))

    def tick(self, x: float, y: float, tall: float = 17) -> None:
        """A short upright line. It stands out behind a dot at the same place."""
        self.line((x, x), (y - tall, y + tall), self.theme.ink, 4, zorder=2)

    def head(self, title: str, subtitle: str, keys: list[tuple[str | None, str, float]]) -> None:
        """The title, what was measured, and what each mark stands for: a colour for a dot or None for a tick, its
        words, and how much room they take."""
        self.text(LEFT, 44, title, 40, fontweight="bold")
        self.text(LEFT, 92, subtitle, 24, self.theme.soft)
        x = LEFT + 10
        for color, words, wide in keys:
            self.tick(x, 148, 12) if color is None else self.dot(x, 148, color)
            self.text(x + 20, 149, words, 24)
            x += wide

    def scale(self, top: float, bottom: float) -> None:
        """The grid lines from 0% to 100%, and their numbers below."""
        for percent in (0, 25, 50, 75, 100):
            self.line((position(percent),) * 2, (top, bottom), self.theme.grid)
            self.text(position(percent), bottom + 22, f"{percent}%", 21, self.theme.soft, ha="center")

    def save(self, name: str) -> None:
        """On the ground of the page that it is for, not a transparent one, so that it can be read on any page."""
        self.figure.savefig(HERE / f"{name}-{self.theme.name}.png", facecolor=self.theme.page)
        plt.close(self.figure)


def position(percent: float) -> float:
    return ZERO + percent / 100 * (FULL - ZERO)


def audits(report: str) -> dict[str, dict]:
    """The audits of a report, by the name of the benchmark."""
    results = json.loads((HERE.parent / "reports" / f"{report}.json").read_text())["results"]
    return {audit["name"]: audit for audit in results}


def rate(audit: dict, policy: str) -> float:
    return 100 * audit["solved"][policy] / (audit["tasks"] * audit["runs"])


class Icon:
    """A small drawing of a world on a card, in a square of 100 x 100 whose upper left corner is at (x, y)."""

    def __init__(self, chart: Chart, x: float, y: float, side: float):
        self.axes, self.theme, self.x, self.y, self.unit = chart.axes, chart.theme, x, y, side / 100
        shape = "round,pad=0,rounding_size=10"
        self.axes.add_patch(FancyBboxPatch((x, y), side, side, shape, facecolor=self.theme.card, linewidth=0))

    def at(self, points: list) -> np.ndarray:
        return np.array(points, float) * self.unit + (self.x, self.y)

    def line(self, *points, width: float = 3, dashed: bool = False) -> None:
        style = {"linestyle": (0, (2.2, 1.6))} if dashed else {"solid_capstyle": "round", "solid_joinstyle": "round"}
        self.axes.plot(*self.at(points).T, color=self.theme.ink, linewidth=width * self.unit * 0.72, **style)

    def shape(self, *points, dashed: bool = False) -> None:
        if dashed:
            self.line(*points, points[0], width=3, dashed=True)
        else:
            self.axes.add_patch(Polygon(self.at(points), facecolor=self.theme.ink, linewidth=0))

    def spot(self, x: float, y: float, radius: float, dashed: bool = False) -> None:
        place = self.at([(x, y)])[0]
        if dashed:
            turn = np.linspace(0, 2 * np.pi, 60)
            self.line(*zip(x + radius * np.cos(turn), y + radius * np.sin(turn)), width=3, dashed=True)
        else:
            self.axes.add_patch(Circle(place, radius * self.unit, facecolor=self.theme.ink, linewidth=0))


def block(x: float, y: float, angle: float) -> list[tuple[float, float]]:
    """The corners of a T, turned by some degrees about the middle of its bar."""
    corners = np.array([(-24, -6), (24, -6), (24, 6), (6, 6), (6, 36), (-6, 36), (-6, 6), (-24, 6)], float)
    sin, cos = np.sin(np.radians(angle)), np.cos(np.radians(angle))
    return [tuple(p) for p in corners @ [[cos, sin], [-sin, cos]] + (x, y)]


def draw_tworoom(icon: Icon) -> None:
    icon.line((14, 14), (86, 14), (86, 86), (14, 86), (14, 14), width=4)
    icon.line((50, 14), (50, 32), width=4)
    icon.line((50, 52), (50, 86), width=4)
    icon.spot(30, 66, 7)
    icon.spot(70, 34, 8, dashed=True)


def draw_cube(icon: Icon) -> None:
    icon.line((12, 84), (88, 84), width=4)
    icon.line((24, 84), (24, 40), (54, 20), (54, 36), width=6)
    icon.line((44, 52), (44, 38), (64, 38), (64, 52), width=4)
    icon.shape((47, 46), (61, 46), (61, 60), (47, 60))
    icon.shape((70, 68), (84, 68), (84, 82), (70, 82), dashed=True)


def draw_pusht(icon: Icon) -> None:
    icon.shape(*block(36, 28, 20))
    icon.shape(*block(66, 56, -30), dashed=True)
    icon.spot(12, 48, 6)


def draw_reacher(icon: Icon) -> None:
    icon.line((50, 60), (30, 28), (14, 62), width=8)
    icon.line((50, 60), (70, 30), (88, 58), width=3, dashed=True)
    icon.spot(50, 60, 9)


# World -> its name, what its tasks are, how to draw it, and a lookup that does without the episode a task was cut from.
STATE, MOVED = "lookup (state, own episode hidden)", "lookup with moved pieces (state, own episode and copies hidden)"
WORLDS = {
    "tworoom": ("Two-Room", "Walk to a place", draw_tworoom, "lookup (pixels, own episode hidden)"),
    "cube": ("Cube", "Put a cube where it belongs", draw_cube, STATE),
    "pusht": ("Push-T", "Push a T into place", draw_pusht, MOVED),
    "reacher": ("Reacher", "Turn an arm to a pose", draw_reacher, STATE),
}
SIDE = 104  # Of an icon.


def percent(value: float) -> str:
    return f"{value:.1f}%".replace(".0%", "%")


def lewm(theme: Theme) -> None:
    """What policies that learn nothing score in LeWM's worlds, next to LeWM."""
    first, pitch = 220, 132
    chart = Chart(first + pitch * len(WORLDS) + 34, theme)
    chart.head(
        "What you can score without learning anything",
        "Tasks solved in LeWM's four worlds. The policies ran on 1,000 tasks per world, LeWM on 50.",
        [
            (theme.chance, "Random actions", 225),
            (None, "Straight to the goal", 270),
            (theme.copying, "Copying recordings", 270),
            (theme.model, "LeWM, as published", 0),
        ],
    )
    chart.scale(first - 8, first + pitch * len(WORLDS) - 20)
    for i, (world, (name, task, draw, copying)) in enumerate(WORLDS.items()):
        audit, top = audits(world)[world], first + pitch * i
        y = top + SIDE / 2
        draw(Icon(chart, LEFT, top, SIDE))
        chart.text(LEFT + SIDE + 22, y - 14, name, 28, fontweight="bold")
        chart.text(LEFT + SIDE + 22, y + 18, task, 18, theme.soft)
        chart.line((ZERO, FULL), (y, y), theme.grid)
        chart.dot(position(rate(audit, "random actions")), y, theme.chance)
        chart.tick(position(rate(audit, "straight to the goal")), y)
        chart.dot(position(PUBLISHED[world]), y, theme.model, 12)
        chart.text(position(PUBLISHED[world]), y - 32, f"{PUBLISHED[world]:.0f}%", 24, ha="center")
        chart.dot(position(rate(audit, copying)), y, theme.copying, 12)
        chart.text(FULL + 28, y + 1, percent(rate(audit, copying)), 28, fontweight="bold")
    chart.save("lewm")


def clear_lewm(theme: Theme) -> None:
    """Every published model on CLEAR-LeWM's protocols, next to policies that learn nothing."""
    first, pitch, apart = 220, 140, 58
    scores = json.loads((HERE.parent / "scores" / "clear-lewm-v1.json").read_text())
    chart = Chart(first + pitch * len(WORLDS) + 34, theme)
    chart.head(
        "No published model is clearly better than copying",
        "Tasks solved of 300 per row, with CLEAR-LeWM's two protocols. The numbers are those for copying.",
        [
            (theme.chance, "Random actions", 225),
            (None, "Straight to the goal", 270),
            (theme.copying, "Copying recordings", 270),
            (theme.model, "15 published models", 0),
        ],
    )
    chart.scale(first - 8, first + pitch * len(WORLDS) - 20)
    for i, (world, (name, _, draw, copying)) in enumerate(WORLDS.items()):
        top = first + pitch * i
        draw(Icon(chart, LEFT, top, SIDE))
        chart.text(LEFT + SIDE + 22, top + SIDE / 2 + 1, name, 28, fontweight="bold")
        for k, protocol in enumerate(("moderate", "strict")):
            audit, y = audits("clear-lewm")[f"{world}-{protocol}"], top + (SIDE - apart) / 2 + apart * k - 9
            chart.text(ZERO - 24, y + 1, protocol, 21, theme.soft, ha="right")
            chart.line((ZERO, FULL), (y, y), theme.grid)
            chart.dot(position(rate(audit, "random actions")), y, theme.chance)
            chart.tick(position(rate(audit, "straight to the goal")), y, 14)
            chart.dot(position(rate(audit, copying)), y, theme.copying)
            chart.text(FULL + 28, y + 1, percent(rate(audit, copying)), 24, fontweight="bold")
            chart.crowd(scores["solved"][audit["name"]], scores["tasks"], y + 21)
    chart.save("clear-lewm")


LEVELS = {
    "l0": "Empty board",
    "l1": "Maze",
    "l2": "Maze with distractors",
    "l3": "Pushing a block",
    "l4": "Half of all moves slip",
    "l5": "Hidden wind",
}


def grid9(theme: Theme) -> None:
    """Every published score on Grid9, next to policies that learn nothing."""
    first, pitch = 220, 62
    scores = json.loads(next((HERE.parent / "scores").glob("grid9-cleanjepa-*.json")).read_text())
    chart = Chart(first + pitch * len(LEVELS) + 44, theme)
    chart.head(
        "Remembered moves solve five of Grid9's six levels",
        "Tasks solved from images: 1,000 per level, 50 for the models. The numbers are those for planning.",
        [
            (theme.chance, "Random moves", 212),
            (theme.copying, "Copying recordings", 265),
            (theme.planning, "Planning on recorded moves", 356),
            (theme.model, "8 published scores", 0),
        ],
    )
    chart.scale(first - 8, first + pitch * len(LEVELS) - 4)
    for i, (level, name) in enumerate(LEVELS.items()):
        audit, y = audits("grid9")[f"grid9-{level}"], first + pitch * i + 20
        chart.text(LEFT, y + 1, level.upper(), 28, fontweight="bold")
        chart.text(LEFT + 60, y + 1, name, 24)
        chart.line((ZERO, FULL), (y, y), theme.grid)
        chart.dot(position(rate(audit, "random actions")), y, theme.chance)
        chart.dot(position(rate(audit, "lookup (pixels)")), y, theme.copying, 12)
        planned = rate(audit, "lookup with planning (pixels)")
        chart.dot(position(planned), y, theme.planning, 7)
        chart.text(FULL + 28, y + 1, percent(planned), 24, fontweight="bold")
        chart.crowd(scores["solved"][audit["name"]], scores["tasks"], y + 22)
    chart.save("grid9")


FIGURES: dict[str, Callable[[Theme], None]] = {"lewm": lewm, "clear-lewm": clear_lewm, "grid9": grid9}

if __name__ == "__main__":
    for file in ("Arial.ttf", "Arial Bold.ttf"):
        if (FONTS / file).exists():
            font_manager.fontManager.addfont(str(FONTS / file))
    plt.rcParams["font.family"] = "Arial"
    for figure in FIGURES.values():
        for theme in THEMES:
            figure(theme)
