"""Pillars in an open plane: a benchmark whose answers are recorded elsewhere, so it can test how the auditor moves
recorded pieces to where they are needed.

Every task is to walk around a pillar. The way takes four steps, all that the budget has, each with its own length and
direction. They are so long against the size of the goal that no other piece leads there, but for a rare accident. So a
lookup solves exactly the tasks whose way was recorded, if it knows how the recording has to be moved.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from wmaudit.benchmark import Benchmark, Recording, Symmetry, View

STEPS = 4
SIZE = 100_000.0  # Tolerances between the middle of a pillar and the bends of a way around it, or up to 1.3 times that.
RADIUS = 0.7 * SIZE  # Of a pillar. No way around it comes this close, and the straight way to the goal always does.
DECOYS = (1, 3, 0, 2), (2, 0, 3, 1)  # Orders of the four steps that always run into the pillar.

SYMMETRY = {
    "state": Symmetry("XY", "xy", "uv", turns=4, mirror=True),
    "pillar": Symmetry("xyXYUV", "xy", "uv", mirror=True),
}


class Pillars(Benchmark):
    """Ways around pillars. An agent that would run into its pillar stays where it is.

    Views:
        state: Where the agent is.
        pillar: Where the agent and the pillar are, and the direction of a mark on the pillar. If a way was recorded
            turned or mirrored, so was the mark.

    Args:
        seed: Draws the tasks, and which ones have which flaw.
        tasks: Number of tasks.
        recorded: Share of tasks whose way was recorded as it is.
        shifted: Share of tasks whose way was recorded at another place.
        turned: Share of tasks whose way was recorded at another place, turned by 90, 180 or 270 degrees.
        mirrored: Share of tasks whose way was recorded at another place, with left and right swapped.
        spun: Share of tasks whose way was recorded at another place, turned by any angle.
        halves: Share of tasks whose way was recorded in two halves, each moved like a turned one. No single piece
            solves these, but someone who plans which place to go to first can use both.
        cut: Whether every task is also cut from a training episode of its own.
        decoys: Whether each whole way of these was recorded twice more, with its steps in another order. That leads to
            the same place, but here through the pillar, so `fits` has to tell them from the right one.
        symmetry: What to declare. By default, all that is true.
    """

    def __init__(
        self,
        seed: int = 0,
        tasks: int = 100,
        recorded: float = 0.0,
        shifted: float = 0.0,
        turned: float = 0.0,
        mirrored: float = 0.0,
        spun: float = 0.0,
        halves: float = 0.0,
        cut: bool = False,
        decoys: bool = False,
        symmetry: Mapping[str, Symmetry] = SYMMETRY,
    ):
        rng = np.random.default_rng(seed)
        self.name, self.budget, self.symmetry = "pillars", STEPS, symmetry
        names = ["recorded", "shifted", "turned", "mirrored", "spun", "halves"]
        counts = [round(share * tasks) for share in (recorded, shifted, turned, mirrored, spun, halves)]
        if sum(counts) > tasks:
            raise ValueError(f"the shares of {', '.join(names)} tasks add up to more than 1")
        kinds = np.repeat(names, counts)
        self.kind = rng.permutation(np.append(kinds, np.full(tasks - len(kinds), "clean")))
        self.bends, self.pillar, self.mark = around(rng, tasks)
        self.source = np.arange(tasks) if cut else np.full(tasks, -1)

        # The training episodes, each with its length: the tasks' own, as many that have nothing to do with them, and
        # those that solve them elsewhere.
        episodes = [(*way, STEPS + 1) for way in zip(self.bends, self.pillar, self.mark)] if cut else []
        episodes += [(*way, STEPS + 1) for way in zip(*around(rng, tasks))]
        for kind, *way in zip(self.kind, self.bends, self.pillar, self.mark):
            if kind == "halves":
                # The padding after a first half goes on to the goal, so using it by mistake would show.
                episodes.append((*move(rng, kind, *way), STEPS // 2 + 1))
                bends, pillar, mark = move(rng, kind, *way)
                episodes.append((np.roll(bends, -(STEPS // 2)), pillar, mark, STEPS // 2 + 1))
            elif kind != "clean":
                bends, pillar, mark = move(rng, kind, *way)
                episodes.append((bends, pillar, mark, STEPS + 1))
                episodes += [(reorder(bends, order), pillar, mark, STEPS + 1) for order in DECOYS] if decoys else []
        bends, pillar, mark, lengths = map(np.array, zip(*episodes))
        actions = np.diff(bends, append=bends[:, -1:])
        agent, scene = columns(bends), columns(bends, pillar[:, None], mark[:, None])
        self.recording = Recording(
            columns(actions), lengths, {"state": View(agent, agent), "pillar": View(scene, agent)}
        )

    def reset(self) -> None:
        self.agent = self.bends[:, 0].copy()

    def state(self, view: str) -> np.ndarray:
        return columns(self.agent) if view == "state" else columns(self.agent, self.pillar, self.mark)

    def goal(self, view: str) -> np.ndarray:
        return columns(self.bends[:, -1])

    def success(self) -> np.ndarray:
        return np.abs(self.agent - self.bends[:, -1]) < 1

    def step(self, actions: np.ndarray, active: np.ndarray) -> None:
        there = self.agent + actions[:, 0] + 1j * actions[:, 1]
        self.agent = np.where(active & clear(self.agent, there, self.pillar), there, self.agent)

    def fits(self, view: str, task: int, paths: np.ndarray) -> np.ndarray:
        agent = paths[..., 0] + 1j * paths[..., 1]
        return clear(agent[:, :-1], agent[:, 1:], self.pillar[task]).all(1)

    def random_actions(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-SIZE, SIZE, (len(self.kind), 2))

    def rest_actions(self) -> np.ndarray:
        return np.zeros((len(self.kind), 2))

    def straight_actions(self) -> np.ndarray:
        return columns(self.bends[:, -1] - self.agent)

    def best_actions(self, steps_left: int) -> np.ndarray:
        return columns(self.bends[:, STEPS + 1 - steps_left] - self.agent)


def around(rng: np.random.Generator, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random ways around pillars, as complex numbers: the (N, STEPS + 1) bends of each, the (N,) middle of its pillar
    and the (N,) direction of the mark on that."""
    turn, mark = np.exp(2j * np.pi * rng.random((2, count)))
    angle = np.pi / STEPS * (np.arange(STEPS + 1) + rng.uniform(-0.25, 0.25, (count, STEPS + 1)))
    pillar = rng.uniform(-5 * SIZE, 5 * SIZE, (count, 2)) @ [1, 1j]
    return pillar[:, None] + turn[:, None] * SIZE * rng.uniform(1, 1.3, angle.shape) * np.exp(1j * angle), pillar, mark


def move(
    rng: np.random.Generator, kind: str, bends: np.ndarray, pillar: complex, mark: complex
) -> tuple[np.ndarray, complex, complex]:
    """A way as it was recorded, for a kind of task. If that is at another place, it is too far off for a lookup that
    takes it as it is: it ends farther from the goal than many that have nothing to do with the task."""
    if kind == "recorded":
        return bends, pillar, mark
    there = pillar + SIZE * rng.uniform(4, 6) * np.exp(2j * np.pi * rng.random())
    way, turn = bends - pillar, 1
    if kind == "spun":
        turn = np.exp(2j * np.pi * rng.random())
    if kind in ("turned", "halves"):
        turn = rng.choice([1j, -1, -1j])
    if kind == "mirrored":
        way, mark = -way.conj(), -mark.conj()
    return there + turn * way, there, turn * mark


def reorder(bends: np.ndarray, order: tuple[int, ...]) -> np.ndarray:
    """The bends of a way that takes the same steps in another order. It ends at the same place to the last bit."""
    return np.concatenate([bends[:1], bends[0] + np.cumsum(np.diff(bends)[list(order)])[:-1], bends[-1:]])


def clear(start: np.ndarray, end: np.ndarray, pillar: np.ndarray) -> np.ndarray:
    """Whether the straight way from one place to another does not run into a pillar."""
    start, way = start - pillar, end - start
    nearest = np.clip(-(start * way.conj()).real / np.maximum(np.abs(way) ** 2, 1e-12), 0, 1)
    return np.abs(start + nearest * way) > RADIUS


def columns(*numbers: np.ndarray) -> np.ndarray:
    """Complex numbers as features: the two coordinates of each, side by side."""
    return np.stack([part for z in np.broadcast_arrays(*numbers) for part in (z.real, z.imag)], -1)
