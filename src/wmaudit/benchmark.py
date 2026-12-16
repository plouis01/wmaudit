"""What the auditor needs to know about a benchmark. Subclass `Benchmark` to audit your own."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True)
class View:
    """One way to compare live tasks with recorded frames, such as the true state or the pixels.

    Distances in a view are Euclidean, in units of the success tolerance: scale the features so that two
    states less than 1 apart count as the same state. Use float64, or float32 to save memory on pixel features;
    float32 rounds off matches once features span thousands of tolerances.

    Attributes:
        states: (E, T, D) every recorded frame, described the way `Benchmark.state` describes the current state.
        goals: (E, T, G) every recorded frame, described the way `Benchmark.goal` describes the goal.
    """

    states: np.ndarray
    goals: np.ndarray


@dataclass(frozen=True)
class Recording:
    """The training data: E recorded episodes, padded to a common length of T frames.

    Attributes:
        actions: (E, T, A) the action taken at each frame.
        lengths: (E,) frames in each episode; anything beyond is padding and never used.
        views: Features of the frames by view name. The audit measures overlap in the view called "state".
        copies: (E,) episodes with the same number are copies of one another, such as replays of one demonstration
            with different noise. Hiding the episode that a task was cut from hides its copies too. By default, no
            episode is a copy of another.
        heldout: (E,) bool, episodes held out of training. Tasks may be cut from them, but no lookup uses them, and the
            audit counts only the other episodes as training data. By default, every episode is training data.
    """

    actions: np.ndarray
    lengths: np.ndarray
    views: dict[str, View]
    copies: np.ndarray | None = None
    heldout: np.ndarray | None = None

    def __post_init__(self) -> None:
        episodes, frames = self.actions.shape[:2]
        if "state" not in self.views:
            raise ValueError('views needs an entry called "state"')
        if len(self.lengths) != episodes or self.lengths.max() > frames or self.lengths.max() < 2:
            raise ValueError("lengths needs one entry per episode, none above T, and an episode of at least 2 frames")
        if self.copies is not None and len(self.copies) != episodes:
            raise ValueError("copies needs one entry per episode")
        if self.heldout is not None and (len(self.heldout) != episodes or self.heldout.all()):
            raise ValueError("heldout needs one entry per episode, and an episode that is not held out")
        for name, view in self.views.items():
            if view.states.shape[:2] != (episodes, frames) or view.goals.shape[:2] != (episodes, frames):
                raise ValueError(f"view {name!r} does not have the (episodes, frames) shape of the actions")
            for features in (view.states, view.goals):
                if not np.isfinite(features.sum(-1)[~self.padding]).all():
                    raise ValueError(f"view {name!r} has frames with NaN or infinite features that are not padding")

    @property
    def padding(self) -> np.ndarray:
        """(E, T) bool, frames beyond the end of their episode."""
        return np.arange(self.actions.shape[1]) >= self.lengths[:, None]

    @property
    def training(self) -> np.ndarray:
        """(E,) bool, episodes that are training data."""
        return np.ones(len(self.lengths), bool) if self.heldout is None else ~self.heldout

    def first(self, episodes: int) -> Recording:
        """The recording cut down to its first few training episodes, and the held-out episodes among them."""
        end = int(np.searchsorted(np.cumsum(self.training), episodes)) + 1  # Just after the last one to keep.
        views = {name: View(view.states[:end], view.goals[:end]) for name, view in self.views.items()}
        copies = None if self.copies is None else self.copies[:end]
        heldout = None if self.heldout is None else self.heldout[:end]
        return Recording(self.actions[:end], self.lengths[:end], views, copies, heldout)


@dataclass(frozen=True)
class Symmetry:
    """How recorded pieces may be moved in a view without changing what their actions do.

    Three strings say what each column is, of the view's states, of its goals and of the actions:

    - `xy`, two columns: a place in the plane. It is shifted and turned with a piece.
    - `uv`, two columns: a direction, a speed or a step in the same plane. It is only turned. Give an angle as its
      cosine and sine.
    - `.`, one column: a number that stays the same, such as a height, or how far a hand is closed.

    In `state`, capitals mark what pieces are seen from. A piece is shifted so that its `XY` starts where that place is
    now, and turned so that its `UV` starts in the direction that this has now. With "xyXYUV" for an agent, a block and
    the block's direction, a recorded push is tried from the same side of the block, wherever that is and however it is
    turned. Without `XY`, pieces are not shifted, only turned and mirrored about (0, 0). Without `UV`, they are turned
    only as `turns` allows.

    All places need the same origin and the same unit. The view has to show everything that decides what actions do,
    such as speeds, or pieces that start alike go on differently. What depends on the place, such as its walls, is for
    `Benchmark.fits`.

    Attributes:
        state: The columns of `View.states`.
        goal: The columns of `View.goals`.
        action: The columns of `Recording.actions`.
        turns: In how many directions a piece may be turned, such as 4 for quarter turns. A turned action can be larger
            than the benchmark allows, so `Benchmark.step` has to clip it as it would clip a model's.
        mirror: Whether pieces may be mirrored as well: x becomes -x, or with `UV`, what was left of that direction is
            right of it. Not if another number would have to change its sign, such as an action that turns a hand.
        grid: The size of a cell, in a world where pieces may only be shifted by whole cells, such as a maze. One corner
            of a cell is at (0, 0).
    """

    state: str
    goal: str
    action: str
    turns: int = 1
    mirror: bool = False
    grid: float | None = None

    def __post_init__(self) -> None:
        for name, letters, known in (
            ("state", self.state, ("xy", "uv", ".", "XY", "UV")),
            ("goal", self.goal, ("xy", "uv", ".")),
            ("action", self.action, ("xy", "uv", ".")),
        ):
            if not re.fullmatch(f"({'|'.join(map(re.escape, known))})+", letters):
                raise ValueError(f"{name}={letters!r} has to describe every column with one of {' '.join(known)}")
        if self.state.count("XY") > 1 or self.state.count("UV") > 1:
            raise ValueError(f"state={self.state!r} marks more than one XY or UV, but pieces are seen from one thing")
        if self.turns < 1 or self.turns != int(self.turns):
            raise ValueError(f"turns={self.turns} has to be a whole number, 1 or more")
        if "UV" in self.state and self.turns > 1:
            raise ValueError("pieces are turned with UV already, so leave out turns")
        if not ("XY" in self.state or "UV" in self.state or self.turns > 1 or self.mirror):
            raise ValueError("this symmetry moves nothing: mark a place with XY or a direction with UV, or set turns")
        if self.grid is not None:
            if self.grid <= 0:
                raise ValueError(f"grid={self.grid} has to be the size of a cell")
            if "XY" not in self.state or "UV" in self.state or self.turns not in (1, 2, 4):
                raise ValueError("with a grid, mark a place with XY and allow no turns but quarter turns")


class Benchmark:
    """B goal-reaching tasks that run side by side, and the recording their models are trained on.

    A task counts as solved if `success` is true for it at any point within `budget` steps. Randomness in the dynamics
    must not depend on the policy, so that policies can be compared.

    Attributes:
        name: Shown in reports, and the key of this benchmark in a file of published scores.
        budget: Steps allowed per task.
        recording: The training data.
        source: (B,) the recorded episode each task was cut from, or -1 for a task that was drawn fresh.
        start_counts: Whether a task that starts at its goal is solved at once. If not, a step has to end there.
        discrete: Whether the world has a limited number of states and actions, like a grid, so that recorded frames
            repeat exactly. The audit then also tries a lookup that plans on the recorded moves.
        symmetry: How recorded pieces may be moved, by the name of the view that shows it. The audit then also tries a
            lookup that moves them to where they are needed.
    """

    name: str
    budget: int
    recording: Recording
    source: np.ndarray
    start_counts: bool = True
    discrete: bool = False
    symmetry: Mapping[str, Symmetry] = MappingProxyType({})

    def reset(self) -> None:
        """Put every task back at its start."""
        raise NotImplementedError

    def state(self, view: str) -> np.ndarray:
        """(B, D) the current states in a view of the recording."""
        raise NotImplementedError

    def goal(self, view: str) -> np.ndarray:
        """(B, G) the goals in a view of the recording."""
        raise NotImplementedError

    def success(self) -> np.ndarray:
        """(B,) bool, tasks that are at their goal now."""
        raise NotImplementedError

    def step(self, actions: np.ndarray, active: np.ndarray) -> None:
        """Apply (B, A) actions to the tasks where `active` (B,) is true."""
        raise NotImplementedError

    def random_actions(self, rng: np.random.Generator) -> np.ndarray:
        """(B, A) actions drawn uniformly from what the benchmark allows."""
        raise NotImplementedError

    def rest_actions(self) -> np.ndarray | None:
        """(B, A) actions that do nothing, or None if the benchmark has no such action."""
        return None

    def straight_actions(self) -> np.ndarray | None:
        """(B, A) actions that head straight for the goal as if nothing were in the way, or None if there are none."""
        return None

    def best_actions(self, steps_left: int) -> np.ndarray | None:
        """(B, A) actions of the best known policy, which may use hidden state, or None if there is none."""
        return None

    def fits(self, view: str, task: int, paths: np.ndarray) -> np.ndarray:
        """(N,) bool, whether the world of a task leaves room for N recorded pieces that were moved there.

        By default it always does. A world with walls needs its own test, or the audit tries pieces that run into them.

        Args:
            view: A view with a `symmetry`.
            task: The number of the task.
            paths: (N, L, D) the states that each piece leads through, as the view describes them. All start at the
                current state, and those that are shorter than L stay where they end.
        """
        return np.ones(len(paths), bool)
