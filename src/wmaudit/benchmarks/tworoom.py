"""Adapter for Two-Room as LeWM evaluates it (https://github.com/lucas-maes/le-wm).

An agent walks around two rooms joined by a door. A task is a piece of a random training episode: start at one of its
frames, and get within 16 pixels of where the agent was 25 steps later. The budget is 50 steps.

The tasks follow LeWM's `eval.py`, the rules and images stable-worldmodel's `TwoRoomEnv`, all rewritten in numpy. The
published data confirms them: they give back all its 920,809 positions exactly, and its images to within rounding.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np

from wmaudit.benchmark import Benchmark, Recording, View

SIZE = 224  # Width and height of the image. Positions are (x, y) in its pixels.
PATCH = 14  # The patch size of LeWM's encoder.
RADIUS = 7.0  # Of the agent.
SPEED = 5.0  # Pixels per step along each axis.
TOLERANCE = 16.0
RED = 85.0  # Brightness of the agent: the mean of (255, 0, 0).


class TwoRoom(Benchmark):
    """Two-Room with tasks drawn the way LeWM draws them. `TwoRoom(42)` has the 50 tasks of its `eval.py`.

    Views:
        state: The agent's position.
        pixels: The image, as the mean brightness of each patch of 14x14 pixels.

    Args:
        seed: Draws the tasks.
        tasks: Number of tasks.
        offset: Steps from the start of a task to its goal, in the episode that it is cut from.
        budget: Steps allowed per task.
    """

    start_counts = False

    def __init__(self, seed: int = 0, tasks: int = 50, offset: int = 25, budget: int = 50):
        self.name = "tworoom" if (offset, budget) == (25, 50) else f"tworoom-{offset}-{budget}"
        self.budget, self.recording = budget, training_data()
        positions, _, lengths = episodes()
        if offset >= positions.shape[1]:
            raise ValueError(f"no goal is {offset} steps ahead: the longest episode has {positions.shape[1]} frames")
        episode, frame = np.nonzero(np.arange(positions.shape[1]) < lengths[:, None] - offset)
        # The last possible start is never drawn. That is LeWM's choice, and dropping the -1 would change every task.
        chosen = np.sort(np.random.default_rng(seed).choice(len(episode) - 1, tasks, replace=False))
        self.source, self.frame = episode[chosen], frame[chosen]
        self.start, self.target = positions[self.source, self.frame], positions[self.source, self.frame + offset]

    def reset(self) -> None:
        self.position = self.start.copy()

    def state(self, view: str) -> np.ndarray:
        return features(self.position, view)

    def goal(self, view: str) -> np.ndarray:
        return features(self.target, view)

    def success(self) -> np.ndarray:
        return np.linalg.norm(self.position - self.target, axis=1) < TOLERANCE

    def step(self, actions: np.ndarray, active: np.ndarray) -> None:
        self.position = np.where(active[:, None], move(self.position, actions), self.position)

    def random_actions(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-1, 1, self.start.shape).astype(np.float32)

    def rest_actions(self) -> np.ndarray:
        return np.zeros_like(self.start)

    def straight_actions(self) -> np.ndarray:
        """Full speed along the line to the goal, as if there were no wall."""
        way = (self.target - self.position) / SPEED
        return way / np.maximum(np.abs(way).max(1, keepdims=True), 1)

    def best_actions(self, steps_left: int) -> np.ndarray:
        """The recorded actions of the episode that a task was cut from. They end exactly at its goal."""
        frame = self.frame + self.budget - steps_left
        return self.recording.actions[self.source, np.minimum(frame, self.recording.actions.shape[1] - 1)]


def move(positions: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """(N, 2) positions after one step, in float32 like the original.

    Only the new position decides whether the wall is in the way: an agent that would touch it, and is not level with
    the door, ends up next to it, on the side that it came from.
    """
    step = np.clip(np.asarray(actions, np.float32), -1, 1) * np.float32(SPEED)
    new = np.clip(positions + step, np.float32(21), np.float32(203))
    x, y, from_left = new[:, 0], new[:, 1], positions[:, 0] < 112
    blocked = (y < 33.25) | (y > 64.75)
    x[blocked & from_left & (x > 100)] = 99.5
    x[blocked & ~from_left & (x < 124)] = 124.5
    return new


@cache
def episodes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The training episodes: (E, T, 2) positions, (E, T, 2) actions and (E,) lengths."""
    with np.load(Path(__file__).parent / "lewm_tworoom" / "recording.npz") as data:
        starts, recorded, lengths = data["starts"], data["actions"], data["lengths"].astype(int)
    frames = lengths.max()
    actions = np.zeros((len(lengths), frames, 2), np.float32)
    actions[np.arange(frames) < lengths[:, None] - 1] = recorded  # No action follows the last frame of an episode.
    positions = np.empty_like(actions)
    positions[:, 0] = starts
    for t in range(1, frames):
        positions[:, t] = move(positions[:, t - 1], actions[:, t - 1])
    return positions, actions, lengths


@cache
def training_data() -> Recording:
    positions, actions, lengths = episodes()
    state = features(positions, "state")
    pixels = np.empty((*actions.shape[:2], (SIZE // PATCH) ** 2), np.float32)
    for t in range(actions.shape[1]):
        pixels[:, t] = features(positions[:, t], "pixels")
    return Recording(actions, lengths, {"state": View(state, state), "pixels": View(pixels, pixels)})


def features(positions: np.ndarray, view: str) -> np.ndarray:
    """Positions as a view describes them, in tolerances. On open floor, images of agents 16 pixels apart are about 1
    apart, like the agents themselves. Images of agents more than 30 pixels apart are all equally different."""
    return thumbnails(positions) / 145 if view == "pixels" else positions.astype(np.float64) / TOLERANCE


def thumbnails(positions: np.ndarray) -> np.ndarray:
    """(N, 2) positions -> (N, 256) mean brightness of each patch of the image, without the rounding to whole numbers.

    There are too many training images to render them all. But the agent's opacity is a product of a row and a column
    factor, and the empty rooms have only three kinds of rows: border, wall and door. So the mean of a patch is a sum
    of three products of means.
    """
    rooms, (down, across) = empty_rooms(), opacity(positions)
    rows, kind = np.unique(rooms, axis=0, return_inverse=True)
    mean = patches(patches(rooms).T).T[None]
    for k, row in enumerate(rows):
        mean = mean + patches(down * (kind == k))[:, :, None] * patches(across * (RED - row))[:, None]
    return mean.reshape(len(positions), -1)


def patches(x: np.ndarray) -> np.ndarray:
    """(N, 224) -> (N, 16) means over each run of 14."""
    return x.reshape(len(x), -1, PATCH).mean(-1)


def render(positions: np.ndarray) -> np.ndarray:
    """(N, 2) positions -> (N, 224, 224, 3) uint8 images, as a world model gets them."""
    down, across = opacity(positions)
    agent = down[:, :, None] * across[:, None]
    rooms = empty_rooms() * (1 - agent)
    return np.stack([rooms + 255 * agent, rooms, rooms], -1).astype(np.uint8)


def opacity(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The agent is a red blob. Its opacity at row y and column x of the image is `down[:, y] * across[:, x]`."""
    offset = np.arange(SIZE, dtype=np.float32) - positions[..., None].astype(np.float32)
    factor = np.exp(-(offset**2) / (2 * RADIUS**2))
    factor /= factor.max(-1, keepdims=True)
    return factor[:, 1], factor[:, 0]


@cache
def empty_rooms() -> np.ndarray:
    """(224, 224) the image without the agent: white floor (255), black border and wall (0)."""
    y, x = np.indices((SIZE, SIZE))
    wall = (abs(x - 112) <= 5) & (abs(y - 49) > 14)
    border = np.isin(x, [*range(10, 14), *range(210, 214)]) | np.isin(y, [*range(10, 14), *range(210, 214)])
    return np.where(wall | border, 0, 255).astype(np.float32)
