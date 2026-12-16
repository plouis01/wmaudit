"""Recorded pieces, moved to where they are needed. For benchmarks that declare a `Symmetry`.

A piece is a run of recorded actions and the states that they led through. The plane that it lies in is treated as the
complex numbers: a place is x + iy, so shifting it takes a sum, turning it a product, and mirroring it a change of sign.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from wmaudit.benchmark import Benchmark
from wmaudit.policies import groups


class Columns:
    """What the columns of some features are, by the letters of a `Symmetry`.

    Packed, D features are K complex numbers: one for each place and direction, and one for each other number.
    """

    def __init__(self, letters: str):
        parts = re.findall("xy|uv|[.]", letters.lower())
        self.letters = letters
        self.first = np.cumsum([0, *map(len, parts)])[:-1]  # (K,) the first column of each.
        self.place = np.array([part == "xy" for part in parts])
        self.plane = np.array([part != "." for part in parts])  # Places and directions.

    def pack(self, x: np.ndarray) -> np.ndarray:
        """(..., D) -> (..., K)"""
        if x.shape[-1] != len(self.letters):
            raise ValueError(f"the symmetry describes {len(self.letters)} columns as {self.letters}, not {x.shape[-1]}")
        z = x[..., self.first].astype(np.result_type(x, np.complex64))
        z.imag[..., self.plane] = x[..., self.first[self.plane] + 1]
        return z

    def unpack(self, z: np.ndarray) -> np.ndarray:
        """(..., K) -> (..., D)"""
        x = np.empty((*z.shape[:-1], len(self.letters)), z.real.dtype)
        x[..., self.first] = z.real
        x[..., self.first[self.plane] + 1] = z.imag[..., self.plane]
        return x


@dataclass(frozen=True)
class Motion:
    """P ways to move the plane: if `mirrored`, y becomes -y, then it is turned by the angle of `turn`, then shifted."""

    mirrored: np.ndarray
    turn: np.ndarray
    shift: np.ndarray

    def __getitem__(self, rows: np.ndarray) -> Motion:
        return Motion(self.mirrored[rows], self.turn[rows], self.shift[rows])

    def move(self, z: np.ndarray, columns: Columns) -> np.ndarray:
        """(P, ..., K) packed features -> the same once they are moved, each row in its own way."""
        mirrored, turn, shift = self.beside(z)
        return np.where(columns.plane, turn * np.where(mirrored, z.conj(), z) + shift * columns.place, z)

    def undo(self, z: np.ndarray, columns: Columns) -> np.ndarray:
        """(P, ..., K) packed features -> what `move` would make them from."""
        mirrored, turn, shift = self.beside(z)
        back = turn.conj() * (z - shift * columns.place)
        return np.where(columns.plane, np.where(mirrored, back.conj(), back), z)

    def beside(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        shape = (-1, *[1] * (z.ndim - 1))
        return self.mirrored.reshape(shape), self.turn.reshape(shape), self.shift.reshape(shape)


@dataclass
class Piece:
    """A recorded piece of L steps, moved to where things are.

    Attributes:
        path: (L + 1, D) the states that it leads through from the current one on, if it does here what it did there.
        actions: (L, A) its actions.
        end: (G,) where it ends, described like a goal.
        gap: How far the current state is from where the piece started.
        played: How many of its steps were played.
        solves: Whether it should end at the goal.
    """

    path: np.ndarray
    actions: np.ndarray
    end: np.ndarray
    gap: float
    played: int = 0
    solves: bool = False

    def reaches(self, state: np.ndarray, goal: np.ndarray) -> bool:
        """Whether it should still end at a goal: its gaps at the start, now and at the end add up to less than 1."""
        return self.gap + np.linalg.norm(state - self.path[self.played]) + np.linalg.norm(goal - self.end) < 1


class Pieces:
    """Every piece of a recording, for one view with a symmetry, and ways to search them for what a task needs.

    Args:
        bench: The benchmark.
        view: One of its views with a `symmetry`.
        rng: Breaks ties, and picks random pieces.
        skip_source: Leave out the episode a task was cut from, and its copies.
    """

    STARTS = 2**10, 2**13  # How many starts to compare first, and at most at a time. Affects the speed, not the choice.
    PATHS = 2**5, 2**11  # The same for the paths that `Benchmark.fits` gets.
    NUMBERS = 2**22  # How many numbers to work on at a time, about. Bounds the memory.

    def __init__(self, bench: Benchmark, view: str, rng: np.random.Generator, skip_source: bool = False):
        recording = bench.recording
        if view not in bench.symmetry:
            raise ValueError(f"the benchmark declares no symmetry for the view {view!r}")
        if view not in recording.views:
            raise ValueError(f"symmetry has an entry {view!r}, but the recording has no view of that name")
        self.bench, self.view, self.rng, self.symmetry = bench, view, rng, bench.symmetry[view]
        symmetry, recorded, frames = self.symmetry, recording.views[view], recording.actions.shape[1]
        self.state, self.goal, self.action = map(Columns, (symmetry.state, symmetry.goal, symmetry.action))
        self.states = self.state.pack(recorded.states).reshape(-1, len(self.state.first))
        self.goals = self.goal.pack(recorded.goals).reshape(-1, len(self.goal.first)).astype(np.complex64)
        self.actions = self.action.pack(recording.actions).reshape(-1, len(self.action.first))

        # The N frames that a piece can start at, in random order, so that the first of equals are a fair sample.
        left = recording.lengths[:, None] - 1 - np.arange(frames)  # (E, T) steps until each episode ends.
        self.rows = rng.permutation(np.flatnonzero((left > 0) & recording.training[:, None]))
        self.left, self.copies = left.ravel()[self.rows], groups(recording)[self.rows // frames]
        self.longest, self.skip_source = self.left.max(initial=0), skip_source
        self.at, self.facing = self.viewpoint(self.states[self.rows])
        here = Motion(np.zeros(len(self.rows), bool), self.facing, self.at)
        seen = self.state.unpack(here.undo(self.states[self.rows], self.state))
        self.starts = seen.T.astype(np.float32, order="C")  # (D, N) the states there, as seen from there.

        # The W ways to turn and mirror a piece. Mirroring makes y into -y: along UV, that swaps left and right. Without
        # UV, half a turn more makes it x that becomes -x.
        turn = np.array([turn_by(k, symmetry.turns) for k in range(symmetry.turns)])
        mirrored = (1 if "UV" in symmetry.state else -1) * turn
        self.turn = np.concatenate([turn, mirrored]) if symmetry.mirror else turn
        self.mirrored = np.arange(len(self.turn)) >= len(turn)

    def names(self) -> list[str]:
        """What each of the W ways does to a piece, in words."""
        turns, state, names = self.symmetry.turns, self.symmetry.state, []
        for way, mirrored in enumerate(self.mirrored):
            done = ["mirrored"] if mirrored else []
            if "UV" in state:
                done.append("turned")
            elif way % turns:
                done.append(f"turned by {360 * (way % turns) / turns:g} degrees")
            if "XY" in state:
                done.append("shifted")
            names.append(" and ".join(", ".join(done).rsplit(", ", 1)) or "left as they are")
        return names

    def viewpoint(self, states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(..., K) packed states -> (...) the place that pieces are seen from and the direction that they turn with."""
        letters, grid = re.findall("XY|UV|xy|uv|[.]", self.symmetry.state), self.symmetry.grid
        at, facing = np.zeros(states.shape[:-1], complex), np.ones(states.shape[:-1], complex)
        if "XY" in letters:
            at = states[..., letters.index("XY")].astype(complex)
        if grid is not None:  # The middle of the cell, so that a quarter turn leads from cells to cells.
            at = grid * ((np.floor(at.real / grid) + 0.5) + 1j * (np.floor(at.imag / grid) + 0.5))
        if "UV" in letters:
            way = states[..., letters.index("UV")].astype(complex)
            facing = np.divide(way, np.abs(way), out=facing, where=way != 0)
        return at, facing

    def nearest(self, task: int, state: np.ndarray, ways: np.ndarray, count: int) -> tuple[np.ndarray, ...]:
        """The pieces that start most like a state of a task, nearest first.

        Args:
            task: The number of the task.
            state: (K,) its packed state.
            ways: The ways to turn and mirror pieces that are allowed.
            count: How many pieces to find for each of these ways, on average.

        Returns:
            (P,) the rows where they start, (P,) their ways, and (P,) how far each start is from the state.
        """
        at, facing = self.viewpoint(state)
        seen = Motion(np.zeros(1, bool), facing[None], at[None]).undo(state[None], self.state)
        turns = Motion(self.mirrored[ways], self.turn[ways], np.zeros(len(ways)))
        seen = self.state.unpack(turns.undo(np.repeat(seen, len(ways), 0), self.state)).astype(np.float32)  # (W, D)
        squared = np.zeros((len(ways), len(self.rows)), np.float32)
        for recorded, now in zip(self.starts, seen.T):  # Not as a matrix product: its threads would take far longer.
            squared += (recorded - now[:, None]) ** 2
        if self.skip_source and self.bench.source[task] >= 0:
            squared[:, self.copies == groups(self.bench.recording)[self.bench.source[task]]] = np.inf
        squared, count = squared.ravel(), count * len(ways)
        found = np.flatnonzero((squared <= largest(squared, count)) & (squared < np.inf))
        way, row = np.divmod(found, len(self.rows))
        # Equals in the random order of the rows. That gives every way its share, even if all starts look the same.
        order = np.lexsort((row, squared[found]))[:count]
        return row[order], ways[way[order]], np.sqrt(squared[found[order]])

    def motion(self, row: np.ndarray, way: np.ndarray, state: np.ndarray) -> Motion:
        """How P pieces get to where a (K,) packed state is, each turned and mirrored in its own way."""
        at, facing = self.viewpoint(state)
        mirrored, there, faced = self.mirrored[way], self.at[row], self.facing[row]
        turn = facing * self.turn[way] * np.where(mirrored, faced, faced.conj())
        return Motion(mirrored, turn, at - turn * np.where(mirrored, there.conj(), there))

    def search(
        self,
        task: int,
        state: np.ndarray,
        goal: np.ndarray,
        lengths: np.ndarray,
        count: int,
        cost: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    ) -> Piece | None:
        """The cheapest piece that fits where a task is now, or None if there is none.

        Args:
            task: The number of the task.
            state: (D,) its current state.
            goal: (G,) its goal.
            lengths: (L,) the lengths to try, in steps.
            count: How many starts to try for each way to turn and mirror: those that are most like the state.
            cost: What a piece costs, given how far it starts from the state, how far it ends from the goal, and its
                length. Pieces that end at the goal must not get cheaper as they start farther away.
        """
        here, there = self.state.pack(state), self.goal.pack(goal)
        row, way, gap = self.nearest(task, here, np.arange(len(self.turn)), count)
        motion, lowest = self.motion(row, way, here), cost(gap, np.zeros(len(gap)), np.zeros(len(gap)))
        best, choice = np.inf, None
        for part in self.blocks(len(row), self.STARTS, len(lengths) * len(there)):
            if lowest[part.start] >= best:  # No piece that starts here or farther away can win.
                break
            miss = self.misses(row[part], lengths, motion[part], there)
            costs = cost(gap[part, None], miss, lengths).ravel()
            order = np.flatnonzero(costs < best)
            order = order[costs[order].argsort(kind="stable")]
            for some in self.blocks(len(order), self.PATHS, lengths[-1] * len(state)):
                start, length = np.divmod(order[some], len(lengths))
                start, length = start + part.start, lengths[length]
                fits = self.fits(task, self.paths(row[start], length, motion[start], state))
                if fits.any():
                    first = fits.argmax()
                    best, choice = costs[order[some][first]], (start[first], length[first])
                    break
        if choice is None:
            return None
        start, length = choice
        return self.piece(row[start], length, motion[start, None], state, gap[start])

    def closest(
        self, task: int, state: np.ndarray, goal: np.ndarray, lengths: np.ndarray, count: int, most: int, near: float
    ) -> list[Piece]:
        """The pieces that should come closest to the goal of a task from where it is now: the gaps at their start and
        their end add up to the least. From each start, only the length that ends closest to the goal counts, if it
        fits. The pieces then go on for as long as their episode and `lengths` allow.

        Args:
            task, state, goal, lengths, count: As in `search`.
            most: How many pieces to find, each from another episode. Copies of an episode count as the same one.
            near: Leave out pieces whose gaps add up to this or more.
        """
        here, there = self.state.pack(state), self.goal.pack(goal)
        row, way, gap = self.nearest(task, here, np.arange(len(self.turn)), count)
        motion = self.motion(row, way, here)
        off, length = gap.copy(), np.zeros(len(gap), int)  # (P,) the sum of the gaps, and the length, of each start.
        for part in self.blocks(int((gap < near).sum()), self.STARTS, len(lengths) * len(there)):
            miss = self.misses(row[part], lengths, motion[part], there)
            length[part] = lengths[miss.argmin(1)]
            off[part] += miss.min(1)
        order = np.flatnonzero(off < near)
        order, found = order[off[order].argsort(kind="stable")], {}
        for some in self.blocks(len(order), self.PATHS, lengths[-1] * len(state)):
            start = order[some]
            for i in start[self.fits(task, self.paths(row[start], length[start], motion[start], state))]:
                found.setdefault(self.copies[row[i]], i)
            if len(found) >= most:
                break
        steps = np.minimum(self.left[row], lengths[-1])
        return [self.piece(row[i], steps[i], motion[i, None], state, gap[i]) for i in list(found.values())[:most]]

    def sample(self, task: int, state: np.ndarray, length: int, alike: int, most: int) -> tuple[Piece | None, int]:
        """A random piece that fits where a task is now and should move things there by more than the tolerance, and the
        way in which it is turned and mirrored. None if there is no such piece.

        Args:
            task: The number of the task.
            state: (D,) its current state.
            length: Steps of the piece.
            alike: Draw from this many pieces, those that start most like the state.
            most: How many of them to try for each way.
        """
        here = self.state.pack(state)
        for way in self.rng.permutation(len(self.turn)):
            row, ways, gap = self.nearest(task, here, np.array([way]), alike)
            some = self.rng.permutation(np.flatnonzero(self.left[row] >= length))[:most]
            if len(some) == 0:
                continue
            motion = self.motion(row[some], ways[some], here)
            paths = self.paths(row[some], np.full(len(some), length), motion, state)
            far = np.flatnonzero(np.linalg.norm(paths[:, -1] - state, axis=1) > 1)
            good = far[self.fits(task, paths[far])] if len(far) else far
            if len(good):
                first = good[0]
                return self.piece(row[some[first]], length, motion[first, None], state, gap[some[first]]), int(way)
        return None, -1

    def strides(self, length: int) -> np.ndarray:
        """(P,) how far some pieces of a length move things, in tolerances. None if no episode is that long."""
        row = np.flatnonzero(self.left >= length)[: self.STARTS[0]]
        return np.linalg.norm(self.states[self.rows[row] + length] - self.states[self.rows[row]], axis=1)

    def misses(self, row: np.ndarray, lengths: np.ndarray, motion: Motion, goal: np.ndarray) -> np.ndarray:
        """(P, L) how far from a (K,) packed goal P pieces end with each of L lengths. Infinite beyond their episode."""
        goals = motion.undo(np.broadcast_to(goal, (len(row), len(goal))), self.goal)  # As if it was in the recording.
        late = lengths > self.left[row, None]
        ends = self.goals[self.rows[row, None] + np.where(late, 0, lengths)]  # (P, L, K)
        ends -= goals[:, None].astype(np.complex64)
        ends = ends.view(np.float32)
        miss = np.sqrt(np.einsum("ijk,ijk->ij", ends, ends))
        miss[late] = np.inf
        return miss

    def paths(self, row: np.ndarray, lengths: np.ndarray, motion: Motion, state: np.ndarray) -> np.ndarray:
        """(P, L + 1, D) the states that P pieces lead through from a (D,) state on. Those that are shorter than the
        longest, L, stay where they end."""
        steps = np.minimum(np.arange(lengths.max() + 1), lengths[:, None])
        paths = self.state.unpack(motion.move(self.states[self.rows[row, None] + steps], self.state))
        return paths + (state - paths[:, :1])

    def fits(self, task: int, paths: np.ndarray) -> np.ndarray:
        fits = np.asarray(self.bench.fits(self.view, int(task), paths))
        if fits.shape != (len(paths),) or fits.dtype != bool:
            raise ValueError(
                f"fits has to return {len(paths)} bools, one for each path, not {fits.dtype} of shape {fits.shape}"
            )
        return fits

    def piece(self, row: int, length: int, motion: Motion, state: np.ndarray, gap: float) -> Piece:
        frame, dtype = self.rows[row], self.bench.recording.actions.dtype
        path = self.paths(np.array([row]), np.array([length]), motion, state)[0]
        actions = self.action.unpack(motion.move(self.actions[None, frame : frame + length], self.action))[0]
        if not np.issubdtype(dtype, np.floating):
            actions = np.rint(actions)
        end = self.goal.unpack(motion.move(self.goals[None, frame + length], self.goal))[0]
        return Piece(path, actions.astype(dtype), end, float(gap))

    def blocks(self, count: int, sizes: tuple[int, int], numbers: int) -> Iterator[slice]:
        """Slices that cover `count` items, of which each takes some `numbers`. The first slice has `sizes[0]`, and each
        has four times as many as the one before, up to `sizes[1]`, or fewer if they would take too much memory."""
        largest = max(1, min(sizes[1], self.NUMBERS // int(numbers)))
        start, size = 0, min(sizes[0], largest)
        while start < count:
            yield slice(start, start + size)
            start, size = start + size, min(4 * size, largest)


def turn_by(k: int, turns: int) -> complex:
    """The number that turns the plane by k of `turns` equal parts of a full turn. Exact for quarter turns."""
    quarters, rest = divmod(4 * k, turns)
    return np.exp(2j * np.pi * k / turns) if rest else 1j**quarters


def largest(x: np.ndarray, count: int) -> float:
    """The largest of the `count` smallest of N numbers, or infinity if there are no more than that. A sample of them
    first sorts out most of the others, because looking at all takes long."""
    if count >= len(x):
        return np.inf
    sample, rank = x[::16], count // 14 + 100  # A bit more than a 16th, so that enough are left.
    if rank < len(sample):
        few = x[x <= np.partition(sample, rank)[rank]]
        x = few if len(few) >= count else x
    return np.partition(x, count - 1)[count - 1]


class MovedLookup:
    """Copy recorded pieces, moved to where they are needed: what can be solved by remembering the training data, for
    someone who also knows that the world works the same elsewhere.

    Looks for the piece that starts most like the current state and ends closest to the goal, once it is shifted, turned
    and mirrored as the benchmark's `symmetry` allows. The benchmark's `fits` says whether the world leaves room for it.
    If the piece should end at the goal, play it as long as it still should. Otherwise play its first steps. Then look
    again. If nothing fits, act at random. Ties are broken at random.

    It plans no further than one piece. To check that it copies well, let `Benchmark.goal` return the next sub-goal of a
    planner: the policy reads the goal again at every step, and should then solve nearly every task.

    Args:
        view: Which features to compare: a view with a symmetry.
        skip_source: Ignore the episode a task was cut from, and its copies, to see what the rest of the data gives
            away.
        seed: Breaks the ties, and draws the random actions.
    """

    START_COST = 4  # How much a gap at the start counts, against one at the end. The piece goes wrong from there on.
    STEP_COST = 0.01  # Tolerances per step: among equally good pieces, prefer the short one.
    TIE = 0.002  # Tolerances: pieces this close to the best are as good.
    COMMIT = 3  # How many steps of a piece to play before looking again.
    LONGEST = 50  # Steps of the longest piece.
    COUNT = 2**13  # How many starts to try for each way to turn and mirror a piece.
    LOOKS = 16  # How often to try that many for a task. Then only an eighth, or long tasks would take very long.

    def __init__(self, view: str = "state", skip_source: bool = False, seed: int = 0):
        self.view, self.skip_source, self.seed = view, skip_source, seed

    def start(self, bench: Benchmark) -> None:
        self.rng, self.ties = (np.random.default_rng([self.seed, stream]) for stream in (1, 2))
        self.pieces = Pieces(bench, self.view, self.ties, self.skip_source)
        self.lengths = spread(min(self.LONGEST, bench.budget, self.pieces.longest))
        self.playing: list[Piece | None] = [None] * len(bench.source)
        self.looks = np.zeros(len(bench.source), int)  # How often each task has looked for a piece.

    def act(self, bench: Benchmark, active: np.ndarray, steps_left: int) -> np.ndarray:
        state, goal, lengths = bench.state(self.view), bench.goal(self.view), self.lengths[self.lengths <= steps_left]
        chosen = bench.random_actions(self.rng).astype(bench.recording.actions.dtype)
        for task in np.flatnonzero(active):
            piece = self.playing[task]
            if piece is None or not self.go_on(piece, state[task], goal[task]):
                self.looks[task] += 1
                count = self.COUNT if self.looks[task] <= self.LOOKS else self.COUNT // 8
                piece = self.pieces.search(task, state[task], goal[task], lengths, count, self.cost)
                self.playing[task] = piece
                if piece is not None:
                    piece.solves = piece.reaches(state[task], goal[task])
            if piece is not None:
                chosen[task] = piece.actions[piece.played]
                piece.played += 1
        return chosen

    def cost(self, gap: np.ndarray, miss: np.ndarray, length: np.ndarray) -> np.ndarray:
        """What a piece costs. If its gaps add up to less than the tolerance, it solves the task, wherever it ends."""
        cost = np.where(gap + miss < 1, gap, self.START_COST * gap + miss) + self.STEP_COST * length
        return cost + self.TIE * self.ties.random(cost.shape)

    def go_on(self, piece: Piece, state: np.ndarray, goal: np.ndarray) -> bool:
        """Whether to play the next step of a piece, or else to look for another one."""
        if piece.played == len(piece.actions):
            return False
        return piece.reaches(state, goal) if piece.solves else piece.played < self.COMMIT


def spread(longest: int) -> np.ndarray:
    """Lengths from 1 to `longest`: all at first, then each a tenth longer than the one before."""
    lengths = [1.0]
    while lengths[-1] < longest:
        lengths.append(max(lengths[-1] + 1, 1.1 * lengths[-1]))
    return np.unique(np.minimum(np.round(lengths), longest).astype(int))


def play(bench: Benchmark, pieces: list[Piece | None]) -> tuple[np.ndarray, np.ndarray]:
    """Play one piece from the start of each task, to its end or until it solves the task.

    Returns:
        (B,) bool, the tasks that were solved, and (B,) how many steps were played.
    """
    bench.reset()
    recorded, lengths = bench.recording.actions, np.array([0 if p is None else len(p.actions) for p in pieces])
    solved, played = bench.success() & bench.start_counts & (lengths > 0), np.zeros(len(pieces), int)
    while (active := ~solved & (played < lengths)).any():
        actions = np.zeros((len(pieces), recorded.shape[-1]), recorded.dtype)
        for task in np.flatnonzero(active):
            actions[task] = pieces[task].actions[played[task]]
        bench.step(actions, active)
        played += active
        solved = solved | (active & bench.success())
    return solved, played


def moved_solutions(
    bench: Benchmark,
    view: str = "state",
    skip_source: bool = False,
    count: int = 2**16,
    tries: int = 5,
    near: float = 2,
) -> np.ndarray:
    """(B,) bool, the tasks that a single recorded piece solves when it is played from their start, once it is moved
    there as the benchmark's `symmetry` allows.

    Where a moved piece should end does not settle that, unlike in `recorded_solutions`. It may miss the goal because it
    slid along a wall where it was recorded, or be led there by a wall that it did not have. So this plays the pieces
    that should come closest to the goal within the budget, to the end of the budget, and counts what they solve.

    There can be more such tasks, because the search has limits.

    Args:
        bench: The benchmark.
        view: One of its views with a `symmetry`.
        skip_source: Ignore the episode a task was cut from, and its copies.
        count: How many starts to try for each way to turn and mirror pieces: those most like the task's start.
        tries: How many pieces to play for each task, from different episodes.
        near: Play a piece only if the gaps between its start and the task's and between its end and the goal add up to
            less than this many tolerances.
    """
    bench.reset()
    pieces = Pieces(bench, view, np.random.default_rng(0), skip_source)
    state, goal = (np.array(x, float) for x in (bench.state(view), bench.goal(view)))
    lengths, solved = np.arange(1, min(bench.budget, pieces.longest) + 1), np.zeros(len(state), bool)
    found = [pieces.closest(i, state[i], goal[i], lengths, count, tries, near) for i in range(len(state))]
    for k in range(max(map(len, found))):
        solved |= play(bench, [p[k] if k < len(p) and not done else None for p, done in zip(found, solved)])[0]
    return solved


def moved_as_declared(bench: Benchmark, view: str = "state", seed: int = 0, length: int = 10) -> dict[str, list[int]]:
    """Test the `symmetry` and the `fits` of a benchmark: do recorded pieces go the same way once they are moved?

    From the start of every task, play a random piece of another episode that fits there. It goes the same way if it
    ends closer to where it should than half as far as it should go. If it should go no farther than the tolerance, that
    shows nothing, so such pieces do not count.

    Args:
        bench: The benchmark.
        view: One of its views with a `symmetry`.
        seed: Draws the pieces.
        length: Steps of each piece. If most pieces this long move things by less than the tolerance, take longer ones.

    Returns:
        For each way to turn and mirror pieces, how many went the same way, and how many were played.
    """
    bench.reset()
    start = np.array(bench.state(view), float)
    pieces = Pieces(bench, view, np.random.default_rng([seed, 3]), skip_source=True)
    longest = min(bench.budget, int(np.median(pieces.left)))
    while length < longest and np.median(pieces.strides(length)) < 1:
        length *= 2
    length, alike = min(length, longest), min(2**10, max(2**5, len(pieces.rows) // 100))
    chosen = [pieces.sample(task, state, length, alike, most=2**8) for task, state in enumerate(start)]
    played = play(bench, [piece for piece, _ in chosen])[1]
    names, state = pieces.names(), bench.state(view)
    counts = {name: [0, 0] for name in names}
    for task, (piece, way) in enumerate(chosen):
        if piece is not None:
            end = piece.path[played[task]]
            far, off = np.linalg.norm(end - start[task]), np.linalg.norm(end - state[task])
            if far > 1:
                counts[names[way]][0] += int(off < far / 2)
                counts[names[way]][1] += 1
    return counts
