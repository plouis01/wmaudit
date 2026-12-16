"""Recorded pieces that are moved to where they are needed, in worlds where the right answer is known: hand-made
recordings in an open plane, ways around pillars that were recorded elsewhere, and small random recordings that a plain
search goes through one by one."""

from dataclasses import replace
from itertools import product
from typing import NamedTuple

import numpy as np
import pytest

from wmaudit import (
    Benchmark,
    Lookup,
    MovedLookup,
    Random,
    Recording,
    Symmetry,
    View,
    audit,
    moved_as_declared,
    moved_solutions,
    recorded_solutions,
    rollout,
)
from wmaudit.benchmarks.pillars import STEPS, Pillars, columns
from wmaudit.moved import Pieces, largest

SHIFT = Symmetry("XY", "xy", "uv")
ALL = Symmetry("XY", "xy", "uv", turns=4, mirror=True)


class Plane(Benchmark):
    """Walk from each of `starts` to one of `goals` in an open plane. Places are complex numbers, in tolerances."""

    name = "plane"

    def __init__(self, starts, goals, episodes, symmetry=SHIFT, budget=10, source=-1):
        """`episodes` are lists of visited places; the actions are the differences between them."""
        longest = max(map(len, episodes))
        # Padding looks like the first goal, so using it by mistake would show.
        padded = np.array([[*e, *[goals[0]] * (longest - len(e))] for e in episodes], complex)
        places, actions = columns(padded), columns(np.diff(padded, append=padded[:, -1:]))
        self.recording = Recording(actions, np.array([len(e) for e in episodes]), {"state": View(places, places)})
        self.symmetry, self.budget, self.source = {"state": symmetry}, budget, np.full(len(starts), source)
        self.starts, self.goals = np.array(starts, complex), np.array(goals, complex)

    def reset(self):
        self.place, self.path = self.starts.copy(), [self.starts[0]]

    def state(self, view):
        return columns(self.place)

    def goal(self, view):
        return columns(self.goals)

    def success(self):
        return np.abs(self.place - self.goals) < 1

    def step(self, actions, active):
        assert actions.dtype == self.recording.actions.dtype
        self.place = np.where(active, self.place + actions @ [1, 1j], self.place)
        self.path.append(self.place[0])

    def random_actions(self, rng):
        return rng.choice([-1.0, 1.0], (len(self.starts), 2))


def solved(bench, **options):
    """The tasks that the policy solves. Where none takes two pieces, a single piece has to solve the same ones."""
    alone = moved_solutions(bench, **options)
    tasks = rollout(bench, MovedLookup(**options))
    assert (tasks == alone).all()
    return tasks


WALK, ASIDE = [0, 10, 20 + 5j, 30], [0, 10j, 20j, 30j]


def test_a_piece_that_was_recorded_elsewhere_is_found():
    """The plain lookup takes the way that starts at the same place, though it leads somewhere else."""
    elsewhere = [500 + 500j + place for place in WALK]
    plane = Plane([0], [30], [elsewhere, ASIDE])
    assert not rollout(plane, Lookup()).any() and not recorded_solutions(plane).any()
    assert solved(plane).all()
    assert plane.path == WALK


@pytest.mark.parametrize("turns, mirror", [(1, False), (2, False), (4, False), (1, True), (2, True), (4, True)])
def test_pieces_are_turned_and_mirrored_only_as_declared(turns, mirror):
    """Each task needs the same way, turned by 0, 90, 180 or 270 degrees, as it was recorded or with x as -x."""
    ways = [(1j**k, mirrored) for mirrored in (False, True) for k in range(4)]
    goals = [turn * (-np.conj(50 + 20j) if mirrored else 50 + 20j) for turn, mirrored in ways]
    plane = Plane([0] * 8, goals, [[900, 950 + 20j]], Symmetry("XY", "xy", "uv", turns=turns, mirror=mirror))
    allowed = [turn in [1j ** (4 // turns * k) for k in range(turns)] and mirror >= m for turn, m in ways]
    assert solved(plane).tolist() == allowed
    assert sum(allowed) == turns * (1 + mirror)


def test_if_all_starts_look_the_same_every_way_to_turn_pieces_is_tried(monkeypatch):
    """As in a view that shows only where the agent is. The lookup compares 4 of 640 starts for each of the 8 ways, and
    each task needs another way."""
    monkeypatch.setattr(MovedLookup, "COUNT", 4)
    goals = [turn * way for turn in (1, 1j, -1, -1j) for way in (50 + 20j, -50 + 20j)]
    plane = Plane([0] * 8, goals, [[900 * k, 900 * k + 50 + 20j] for k in range(640)], ALL)
    assert rollout(plane, MovedLookup()).all()
    assert moved_solutions(plane, count=4).all()
    _, way, _ = Pieces(plane, "state", np.random.default_rng(0)).nearest(0, np.zeros(1, complex), np.arange(8), 4)
    assert np.bincount(way).tolist() == [4] * 8


def test_the_shortest_of_equally_good_pieces_is_played():
    detour, direct = [900, 900 + 30j, 910 + 30j, 930], [500, 515, 530]
    for episodes in ([detour, direct], [direct, detour]):
        plane = Plane([0], [30], episodes)
        assert solved(plane).all() and plane.path == [0, 15, 30]


def test_pieces_stay_within_their_episode():
    """The first one would reach the goal if it went on into the second, and the second if it went on into its padding,
    which looks like the goal."""
    plane = Plane([0], [30], [[498, 499, 500, 510 + 5j], [530, 0]], budget=2)
    assert not solved(plane).any()
    plane.recording.views["state"].states[plane.recording.padding] = np.nan
    assert not solved(plane).any()
    for episodes in ([[498, 499, 500, 510 + 5j, 530], [530, 0]], [[498, 499, 500, 510 + 5j], [530, 0, 30]]):
        assert solved(Plane([0], [30], episodes, budget=2)).all()


def test_a_piece_has_to_fit_in_the_budget():
    walk = [[500 + place for place in WALK]]
    assert solved(Plane([0], [30], walk, budget=3)).all()
    assert not solved(Plane([0], [30], walk, budget=2)).any()


def test_the_own_episode_and_its_copies_can_be_hidden():
    away = [500 + place for place in WALK]
    for episodes, copies, found in (
        ([WALK, ASIDE], None, False),
        ([WALK, ASIDE, away], None, True),
        ([WALK, ASIDE, away], [7, 8, 7], False),
        ([WALK, ASIDE, away], [7, 8, 8], True),
    ):
        plane = Plane([0], [30], episodes, source=0)
        plane.recording = replace(plane.recording, copies=None if copies is None else np.array(copies))
        assert solved(plane).all()
        assert solved(plane, skip_source=True).all() == found


def test_held_out_episodes_are_not_used():
    plane = Plane([0], [30], [[500 + place for place in WALK], ASIDE])
    for heldout, found in (([True, False], False), ([False, True], True)):
        plane.recording = replace(plane.recording, heldout=np.array(heldout))
        assert solved(plane).all() == found


def test_a_piece_that_goes_wrong_is_left_at_once():
    """The first step ends 50 to the side. From there, only a look at once leaves enough steps for the second piece."""

    class Pushed(Plane):
        def step(self, actions, active):
            super().step(actions, active)
            self.place = self.place + 50j * (len(self.path) == 2)

    whole, back = [500, 510, 520, 530, 540], [900, 910 - 20j, 920 - 40j, 930 - 50j]
    pushed = Pushed([0], [40], [whole, back], budget=4)
    assert rollout(pushed, MovedLookup()).all()
    assert not moved_solutions(pushed).any()  # It takes two pieces.


def test_a_piece_that_does_not_solve_the_task_is_played_for_three_steps(monkeypatch):
    """And one that solves it to its end."""
    searches, search = [], Pieces.search
    monkeypatch.setattr(Pieces, "search", lambda self, *args: searches.append(args) or search(self, *args))
    for goal, count in ((10_000, 3), (80, 1)):
        searches.clear()
        assert rollout(Plane([0], [goal], [500 + 10 * np.arange(9)], budget=8), MovedLookup()).all() == (count == 1)
        assert len(searches) == count


def test_after_many_looks_at_a_task_fewer_starts_are_tried(monkeypatch):
    """There is a look after every three steps. The first task is too far to walk, so it takes 20 looks. The second one
    takes 3, and each task has its own count, which starts anew in every run."""
    counts, search = {}, Pieces.search

    def counted(self, task, state, goal, lengths, count, cost):
        counts[task].append(count)
        return search(self, task, state, goal, lengths, count, cost)

    monkeypatch.setattr(Pieces, "search", counted)
    plane = Plane([0, 0], [10_000, 120], [500 + 10 * np.arange(9)], budget=60)
    many, few, looks, policy = MovedLookup.COUNT, MovedLookup.COUNT // 8, MovedLookup.LOOKS, MovedLookup()
    for _ in range(2):
        counts.update({0: [], 1: []})
        assert rollout(plane, policy).tolist() == [False, True]
        assert counts == {0: [many] * looks + [few] * (20 - looks), 1: [many] * 3}


def test_of_the_pieces_that_fit_in_the_steps_left_the_one_that_starts_most_alike_is_played():
    """A third number has to be alike as well. The way that starts most like the task takes 3 steps, the other one 2,
    and that ends closer to the goal."""

    class Third(Plane):
        """Every way has a third number, and the task's is 0. If `late`, the first action does nothing."""

        def __init__(self, numbers, late=False, **options):
            ways = [500 + 10j, 510, 520 - 10j, 530.5 + 10j], [900, 910 - 10j, 930]
            super().__init__([0], [30], ways, Symmetry("XY.", "xy", "uv"), **options)
            view, self.late = self.recording.views["state"], late
            third = np.broadcast_to(np.reshape(numbers, (2, 1, 1)), (2, 4, 1))
            views = {"state": View(np.concatenate([view.states, third], -1), view.goals)}
            self.recording = replace(self.recording, views=views)

        def state(self, view):
            return np.concatenate([super().state(view), [[0]]], -1)

        def step(self, actions, active):
            super().step(actions * (not self.late or len(self.path) > 1), active)

    for late, budget, steps in ((False, 3, 3), (False, 2, 2), (True, 3, 3)):
        plane = Third([0.1, 0.4], late, budget=budget)
        assert rollout(plane, MovedLookup()).all() and len(plane.path) == steps + 1


def test_a_single_piece_counts_if_it_solves_the_task_wherever_it_should_end():
    """Its way should end 1.5 from the goal: past it, where a border holds it back, or short of it, where it goes on."""

    class Bordered(Plane):
        border = 30.5

        def step(self, actions, active):
            super().step(actions, active)
            self.place = np.minimum(self.place.real, self.border) + 1j * self.place.imag

    past, short = [500, 510, 520, 531.5], [500, 510, 520, 528.5, 600]
    assert moved_solutions(Bordered([0], [30], [past])).all()
    assert not moved_solutions(Plane([0], [30], [past])).any() and not moved_solutions(Plane([0], [30], [short])).any()
    assert moved_solutions(Bordered([0], [30], [short])).all()
    assert not moved_solutions(Bordered([0], [30], [short[:4]])).any()  # Nothing follows in its episode,
    assert not moved_solutions(Bordered([0], [30], [short], budget=3)).any()  # or no step is left.
    assert not moved_solutions(Bordered([0], [30], [past[:3] + [532.5]])).any()  # Too far from the goal to be tried.
    assert moved_solutions(Bordered([0], [30], [past[:3] + [532.5]]), near=3).all()


def test_where_nothing_fits_it_acts_like_the_random_policy():
    plane = Plane([0], [30], [[500 + place for place in WALK]])
    plane.fits = lambda view, task, paths: np.zeros(len(paths), bool)
    for seed in range(3):
        assert not rollout(plane, MovedLookup(seed=seed)).any()
        walk = plane.path
        rollout(plane, Random(np.random.default_rng([seed, 1])))
        assert walk == plane.path
    assert not moved_solutions(plane).any()


def test_moved_actions_are_the_recorded_ones_to_the_last_bit():
    """Shifts and quarter turns do not round them."""
    way = np.cumsum(np.random.default_rng(0).normal(0, 100, (6, 2)) @ [1, 1j])
    for turn, mirrored, dtype in product([1, 1j, -1, -1j], [False, True], [np.float32, np.float64]):
        goal = turn * (-np.conj(way[-1] - way[0]) if mirrored else way[-1] - way[0])
        plane = Plane([0], [goal], [way], ALL)
        plane.recording = replace(plane.recording, actions=plane.recording.actions.astype(dtype))
        plane.reset()
        pieces = Pieces(plane, "state", np.random.default_rng(0))
        (piece,) = pieces.closest(0, plane.state("state")[0], plane.goal("state")[0], np.array([5]), 10, 10, near=1)
        x, y = plane.recording.actions[0, :5].T
        x = -x if mirrored else x
        expected = {1: (x, y), 1j: (-y, x), -1: (-x, -y), -1j: (y, -x)}[turn]
        assert piece.actions.dtype == dtype and (piece.actions == np.stack(expected, -1)).all()


def test_actions_can_be_whole_numbers():
    plane = Plane([0], [20j], [[500, 510, 520], ASIDE[:1] + [-10, -20]], ALL)
    plane.recording = replace(plane.recording, actions=plane.recording.actions.astype(int))
    plane.random_actions = lambda rng: rng.integers(-1, 2, (1, 2))
    assert solved(plane).all()


class Scene(Benchmark):
    """One task and a recording of random numbers, as a symmetry describes them. The task starts and ends anywhere, or
    if `near`, close to where a recorded piece does. Some paths do not fit."""

    name, budget, source = "scene", 6, np.array([-1])

    def __init__(self, symmetry, seed, near):
        rng, sizes = np.random.default_rng(seed), [len(x) for x in (symmetry.state, symmetry.goal, symmetry.action)]
        states, goals, actions = (rng.normal(0, 1.5, (8, 8, size)) for size in sizes)
        lengths, heldout = np.array([8, *rng.integers(1, 8, 7)]), np.arange(8) % 4 == 3
        states[np.arange(8) >= lengths[:, None]] = np.nan
        self.symmetry = {"state": symmetry}
        self.recording = Recording(actions, lengths, {"state": View(states, goals)}, heldout=heldout)
        self.here, self.there = (rng.normal(0, 0.05 if near else 1.5, size) for size in sizes[:2])
        if near:
            self.here, self.there = self.here + states[0, 2], self.there + goals[0, 5]

    def fits(self, view, task, paths):
        return (np.abs(paths).mean(-1) < 4).all(1)


class Moved(NamedTuple):
    start: tuple  # The episode, the frame, and the way to turn and mirror it.
    off: float  # The sum of its gaps.
    cost: float
    fits: bool
    path: np.ndarray
    actions: np.ndarray
    end: np.ndarray


def every_piece(scene, lengths):
    """Every piece, moved one by one, with 2x2 matrices."""
    symmetry, recording = scene.symmetry["state"], scene.recording
    view, pieces = recording.views["state"], []

    def matrix(angle):
        return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])

    def moved(x, letters, turn, here, there):
        """(N, D) features, each place and direction turned by a matrix, and places from `here` to `there`."""
        x = x.copy()
        for i, letter in enumerate(letters.lower()):
            if letter == "x":
                x[:, i : i + 2] = (x[:, i : i + 2] - here) @ turn.T + there
            if letter == "u":
                x[:, i : i + 2] = x[:, i : i + 2] @ turn.T
        return x

    def seen_from(state):
        """The place that a piece is seen from, and the angle that it turns with."""
        at, letters = np.zeros(2), symmetry.state
        if "XY" in letters:
            at = state[letters.index("X") :][:2]
            at = symmetry.grid * (at // symmetry.grid + 0.5) if symmetry.grid else at
        u, v = state[letters.index("U") :][:2] if "UV" in letters else (1, 0)
        return at, np.arctan2(v, u)

    now, facing = seen_from(scene.here)
    for episode, length in enumerate(recording.lengths):
        for first, steps in product(range(length), lengths):
            if first + steps >= length or recording.heldout[episode]:
                continue
            then, faced = seen_from(view.states[episode, first])
            for mirrored, k in product(range(1 + symmetry.mirror), range(symmetry.turns)):
                turn = matrix(2 * np.pi * k / symmetry.turns) @ np.diag([-1 if mirrored else 1, 1])
                if "UV" in symmetry.state:  # What was left of that direction is right of it.
                    turn = matrix(facing) @ np.diag([1, -1 if mirrored else 1]) @ matrix(-faced)
                frames = slice(first, first + steps + 1)
                path = moved(view.states[episode, frames], symmetry.state, turn, then, now)
                end = moved(view.goals[episode, frames], symmetry.goal, turn, then, now)[-1]
                actions = moved(recording.actions[episode, frames][:-1], symmetry.action, turn, then, now)
                gap, miss = np.linalg.norm(path[0] - scene.here), np.linalg.norm(end - scene.there)
                cost = (gap if gap + miss < 1 else MovedLookup.START_COST * gap + miss) + 0.01 * steps
                path += scene.here - path[0]
                fits = scene.fits("state", 0, path[None])[0]
                pieces.append(Moved((episode, first, mirrored, k), gap + miss, cost, fits, path, actions, end))
    return pieces


SCENES = {
    "shifted": Symmetry("XY", "xy", "uv"),
    "turned and mirrored": Symmetry("XY.uv", "xy", "uv.", turns=4, mirror=True),
    "in thirds": Symmetry(".XY", "uvxy.", ".uv", turns=3, mirror=True),
    "seen from an object": Symmetry("xyXYUVuv", "xyuvxy", "uv", mirror=True),
    "turned about a point": Symmetry("xyuv", "xy", "uv", turns=6),
    "turned with a direction": Symmetry("UV.xy", "uv", ".uv", mirror=True),
    "mirrored only": Symmetry("xy.", "xy", "uv", mirror=True),
    "from cell to cell": Symmetry("XYuv", "xy", "uv", turns=4, mirror=True, grid=1.2),
}


@pytest.mark.parametrize("name", SCENES)
def test_the_search_finds_what_trying_every_piece_finds(name, monkeypatch):
    count, lengths = 0, np.array([1, 2, 3, 5])
    for seed, near in product(range(10), (False, True)):
        if seed % 2:  # Compare only a few pieces at first, so that the search has to know when it may stop.
            monkeypatch.setattr(Pieces, "STARTS", (4, 8))
            monkeypatch.setattr(Pieces, "PATHS", (1, 4))
        scene, policy = Scene(SCENES[name], seed, near), MovedLookup()
        policy.TIE, policy.ties = 0, np.random.default_rng(seed)
        pieces, everything = Pieces(scene, "state", policy.ties), every_piece(scene, lengths)

        def same(x, y):
            return x.shape == y.shape and np.allclose(x, y, atol=1e-4)

        best = pieces.search(0, scene.here, scene.there, lengths, 1000, policy.cost)
        fitting = [other for other in everything if other.fits]
        lowest = min(other.cost for other in fitting)
        assert any(
            same(best.path, other.path) and same(best.actions, other.actions) and same(best.end, other.end)
            for other in fitting
            if other.cost < lowest + 1e-4
        )

        starts, episodes = {}, {}  # The best length from each start. And of those that fit, the best in each episode.
        for other in sorted(everything, key=lambda other: other.off):
            if starts.setdefault(other.start, other) is other and other.fits and other.off < 2:
                episodes.setdefault(other.start[0], other)
        for most in (1, 3, 100):
            closest = pieces.closest(0, scene.here, scene.there, lengths, 1000, most, near=2)
            assert len(closest) == min(most, len(episodes))
            for piece, other in zip(closest, episodes.values()):
                steps, (episode, first, *_) = len(other.actions), other.start
                assert same(piece.path[: steps + 1], other.path) and same(piece.actions[:steps], other.actions)
                assert len(piece.actions) == min(5, scene.recording.lengths[episode] - 1 - first)  # It goes on.
        count += len(episodes)
        monkeypatch.undo()
    assert count >= 10


@pytest.mark.parametrize("count", [1, 7, 500, 20_000, 49_999, 50_000, 60_000])
def test_the_largest_of_the_smallest_numbers_is_found(count):
    """Also where the sample of every 16th number says nothing about the others."""
    rng = np.random.default_rng(0)
    some = rng.random(50_000, np.float32)
    misleading = [np.where(np.arange(50_000) % 16 == 0, x, some) for x in (0, 1)]
    for x in (some, np.sort(some), -np.sort(-some), rng.integers(0, 3, 50_000), np.zeros(50_000), *misleading):
        assert largest(x, count) == (np.sort(x)[count - 1] if count < len(x) else np.inf)


KINDS = dict(recorded=0.1, shifted=0.15, turned=0.15, mirrored=0.15, spun=0.1, halves=0.2)  # The other 15% are clean.


@pytest.mark.parametrize(
    "view, symmetry, kinds",
    [
        ("state", SHIFT, {"recorded", "shifted"}),
        ("state", Symmetry("XY", "xy", "uv", turns=4), {"recorded", "shifted", "turned"}),
        ("state", Symmetry("XY", "xy", "uv", mirror=True), {"recorded", "shifted", "mirrored"}),
        ("state", ALL, {"recorded", "shifted", "turned", "mirrored"}),
        ("pillar", Symmetry("xyXYUV", "xy", "uv"), {"recorded", "shifted", "turned", "spun"}),
        ("pillar", Symmetry("xyXYUV", "xy", "uv", mirror=True), {"recorded", "shifted", "turned", "spun", "mirrored"}),
        ("pillar", Symmetry("XYxyuv", "xy", "uv", turns=4), {"recorded", "shifted", "turned"}),
        ("pillar", Symmetry("XY..uv", "xy", "uv", turns=4), {"recorded"}),  # The pillar has to be at the same place.
    ],
)
def test_moved_pieces_solve_the_tasks_that_were_recorded_elsewhere(view, symmetry, kinds):
    for options in ({}, {"decoys": True}):
        pillars = Pillars(3, **KINDS, **options, symmetry={view: symmetry})
        expected = np.isin(pillars.kind, list(kinds))
        assert (solved(pillars, view=view) == expected).all()
        assert (recorded_solutions(pillars) == (pillars.kind == "recorded")).all()
        if not options:
            assert (rollout(pillars, Lookup(view)) == (pillars.kind == "recorded")).all()


class Planned(Pillars):
    """Names the next place to go to: half way around the pillar, and from there on the goal."""

    def reset(self):
        super().reset()
        self.halfway = np.zeros(len(self.kind), bool)

    def goal(self, view):
        middle = self.bends[:, STEPS // 2]
        self.halfway |= np.abs(self.agent - middle) < 1
        return columns(np.where(self.halfway, self.bends[:, -1], middle))


def test_with_a_planner_the_same_policy_solves_every_task():
    """The control: a lookup that copies badly would miss these too, and make a benchmark look clean."""
    for view in ("state", "pillar"):
        assert not solved(Pillars(0, halves=1), view=view).any()
        assert rollout(Planned(0, halves=1), MovedLookup(view)).all()


def test_the_planner_shows_a_place_that_does_not_move_along():
    """The place of the pillar is declared as two plain numbers, so pieces have to come from a pillar at the same place.
    What they do is right, so the check of the symmetry finds nothing."""
    options = dict(halves=1, symmetry={"pillar": Symmetry("XY..uv", "xy", "uv", turns=4)})
    right, tried = np.sum(list(moved_as_declared(Pillars(0, **options), "pillar").values()), 0)
    assert right == tried == 100
    assert not rollout(Planned(0, **options), MovedLookup("pillar")).any()


def test_fits_tells_the_right_piece_from_one_that_is_in_the_way():
    """Each way was recorded in three orders of its steps, and two of them run into the pillar."""
    pillars = Pillars(0, shifted=0.5, turned=0.5, decoys=True)
    assert solved(pillars).all()
    pillars.fits = lambda view, task, paths: np.ones(len(paths), bool)
    assert 0.25 < rollout(pillars, MovedLookup()).mean() < 0.45
    assert moved_solutions(pillars).all()  # It plays what it finds, and pieces of up to five episodes.
    assert moved_solutions(pillars, tries=1).mean() < 0.45


def check(result, name):
    (found,) = [check for check in result.checks() if check.name == name]
    return found


def elsewhere(seed, symmetry):
    """80% of the ways were recorded, but none where it is needed."""
    return Pillars(seed, shifted=0.3, turned=0.3, mirrored=0.2, symmetry=symmetry)


def test_audit_counts_moved_pieces():
    result = audit(lambda seed: Pillars(seed, **KINDS, cut=True), [0, 1], sizes=[10])
    solved = {name: result.solved[name] for name in result.solved if name.startswith("lookup")}
    assert solved == {
        "lookup (state)": 200,
        "lookup (state, own episode hidden)": 20,
        "lookup (pillar)": 200,
        "lookup (pillar, own episode hidden)": 20,
        "lookup with moved pieces (state)": 200,
        "lookup with moved pieces (state, own episode hidden)": 110,
        "lookup with moved pieces (pillar)": 200,
        "lookup with moved pieces (pillar, own episode hidden)": 130,
    }
    assert (result.recorded, result.recorded_elsewhere) == (200, 20)
    assert (result.recorded_moved, result.recorded_moved_elsewhere) == (200, 110)
    assert list(result.by_size[10].values()) == [20, 20, 20, 20]
    assert check(result, "Tasks cut from training").text == (
        "100.0% of tasks were cut from training episodes. Without their own episode, 10.0% still have a recorded "
        "solution, and at least 55.0% if a piece may be moved."
    )


def test_moved_pieces_count_in_the_checks():
    """The same world passes both checks if nobody says how it can be moved."""
    silent, declared = (
        audit(lambda seed: elsewhere(seed, {}), [0]),
        audit(lambda seed: elsewhere(seed, {"state": ALL}), [0]),
    )
    for name in ("Lookup", "Recorded solutions"):
        assert not check(silent, name).flagged and check(declared, name).flagged
    assert check(declared, "Lookup").text == (
        "Copying recorded actions solves 0.0% (state), 0.0% (pillar). Moving recorded pieces to where they are needed "
        "solves 80.0% (state). Memory alone can explain a score up to that."
    )
    assert check(declared, "Recorded solutions").text == (
        "The training data contains a solution to 0.0% of tasks, and to at least 80.0% if a piece of it may be moved."
    )


class Skewed(Pillars):
    """Where actions lead is their direction times `skew`, or if `flip`, with up and down swapped."""

    skew, flip = 1, False

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        step = self.recording.actions @ [1, 1j] / self.skew
        self.recording = replace(self.recording, actions=columns(step.conj() if self.flip else step))

    def step(self, actions, active):
        step = actions @ [1, 1j]
        super().step(columns(self.skew * (step.conj() if self.flip else step)), active)


class Veering(Skewed):
    """Every step leads to the left of where its action points, so mirrored actions lead the wrong way."""

    skew = 1j


class UpsideDown(Skewed):
    """As in an image, the second number of a place counts down, but that of an action up."""

    flip = True


class Chaos(Pillars):
    """Every step leads in a random direction."""

    def reset(self):
        super().reset()
        self.rng = np.random.default_rng(0)

    def step(self, actions, active):
        super().step(columns(actions @ [1, 1j] * np.exp(2j * np.pi * self.rng.random(len(active)))), active)


class Cramped(Pillars):
    """No piece fits anywhere."""

    def fits(self, view, task, paths):
        return np.zeros(len(paths), bool)


def test_solutions_that_were_recorded_as_they_are_count_without_fitting():
    result = audit(lambda seed: Cramped(seed, recorded=0.5), [0])
    assert result.recorded == result.recorded_moved == 50
    assert result.solved["lookup (state)"] == 50 and result.solved["lookup with moved pieces (state)"] == 0


@pytest.mark.parametrize(
    "world, symmetry, flagged, text",
    [
        (Pillars, ALL, False, "Of 100 recorded pieces that were moved to a start and tried, 100.0% went where they "),
        (Veering, Symmetry("XY", "xy", "uv", turns=4), False, "100.0% went where they should."),
        (UpsideDown, Symmetry("XY", "xy", "uv", turns=2, mirror=True), False, "100.0% went where they should."),
        (Pillars, Symmetry("XY", "xy", "..", turns=4, mirror=True), True, ", and only 0.0% of the "),
        (Veering, ALL, True, " mirrored. `symmetry` or `fits` may be wrong"),
        (UpsideDown, ALL, True, " degrees and shifted. `symmetry` or `fits` may be wrong"),
        (Chaos, ALL, True, "or chance decides too much here. So moving pieces may solve more than this audit shows."),
        (Cramped, ALL, True, "Only 0 of 100 starts have room for a recorded piece that can test `symmetry`. `fits` "),
    ],
)
def test_a_wrong_symmetry_is_flagged(world, symmetry, flagged, text):
    """By playing random moved pieces. The scores alone would not show it: they only get lower."""
    result = audit(lambda seed: world(seed, shifted=0.8, symmetry={"state": symmetry}), [0])
    found = check(result, "Symmetry (state)")
    assert found.flagged == flagged and text in found.text


def test_each_view_has_its_own_symmetry_check():
    wrong = {**Pillars().symmetry, "state": Symmetry("XY", "xy", "..", turns=4)}
    result = audit(lambda seed: Pillars(seed, spun=0.5, symmetry=wrong), [0])
    assert check(result, "Symmetry (state)").flagged and not check(result, "Symmetry (pillar)").flagged
    assert result.solved["lookup with moved pieces (pillar)"] == 50


def test_in_a_slow_world_longer_pieces_test_the_symmetry():
    """Ten steps lead 0.3 tolerances away, which shows nothing. Forty lead 1.2 away, if the budget allows them."""
    walk = 0.03 * np.arange(200)
    for budget, tried in ((100, 8), (30, 0)):
        plane = Plane(range(8), range(100, 108), [500 + walk, 500 + 1j * walk], ALL, budget)
        assert np.sum(list(moved_as_declared(plane).values()), 0).tolist() == [tried, tried]


def test_pieces_that_pass_the_goal_test_the_symmetry_up_to_there():
    """A rollout stops at the goal. If that is less than a tolerance away from the start, it shows nothing."""
    for goal, step, tried in ((30, 10, 1), (1.5, 0.6, 0)):
        counts = moved_as_declared(Plane([0], [goal], [500 + step * np.arange(11)]))
        assert counts == {"shifted": [tried, tried]}


def test_the_own_episode_does_not_test_the_symmetry():
    """Played from where it was recorded, it always goes the same way."""
    walk = 10 * np.arange(20)
    for episodes, tried in (([walk], 0), ([walk, walk], 1)):
        counts = moved_as_declared(Plane([0], [100], episodes, source=0))
        assert counts == {"shifted": [tried, tried]}


MISTAKES = {
    "state='xz' has to describe every column": ("xz", "xy", "uv"),
    "goal='XY' has to describe every column": ("XY", "XY", "uv"),
    "more than one XY or UV": ("XYXY", "xy", "uv"),
    "turned with UV already": ("XYUV", "xy", "uv", 4),
    "moves nothing": ("xy", "xy", "uv"),
    "turns=0 has to be": ("XY", "xy", "uv", 0),
    "turns=1.5 has to be": ("XY", "xy", "uv", 1.5),
    "grid=0 has to be": ("XY", "xy", "uv", 1, False, 0),
    "mark a place with XY": ("xyUV", "xy", "uv", 1, False, 2.0),
    "no turns but quarter turns": ("XY", "xy", "uv", 3, False, 2.0),
}


@pytest.mark.parametrize("message", MISTAKES)
def test_mistakes_in_a_symmetry_are_explained(message):
    with pytest.raises(ValueError, match=message):
        Symmetry(*MISTAKES[message])


def test_a_symmetry_that_does_not_match_the_benchmark_is_explained():
    for symmetry, message in (
        ({"state": Symmetry("XY.", "xy", "uv")}, "describes 3 columns as XY., not 2"),
        ({"state": SHIFT, "pixels": SHIFT}, "no view of that name"),
    ):
        with pytest.raises(ValueError, match=message):
            audit(lambda seed, symmetry=symmetry: Pillars(seed, symmetry=symmetry), [0])
    with pytest.raises(ValueError, match="no symmetry for the view 'state'"):
        rollout(Pillars(symmetry={}), MovedLookup())
    pillars = Pillars()
    for wrong in (lambda view, task, paths: True, lambda view, task, paths: np.ones(len(paths))):
        pillars.fits = wrong
        with pytest.raises(ValueError, match="fits has to return"):
            rollout(pillars, MovedLookup())


def test_no_benchmark_can_change_the_symmetry_of_all():
    with pytest.raises(TypeError):
        Benchmark.symmetry["state"] = SHIFT
