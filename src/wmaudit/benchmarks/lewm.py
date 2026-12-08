"""How LeWM's `eval.py` draws the tasks of every world (https://github.com/lucas-maes/le-wm)."""

from __future__ import annotations

import numpy as np


def draw(lengths: np.ndarray, seed: int, tasks: int, offset: int) -> tuple[np.ndarray, np.ndarray]:
    """The training episode that each task is cut from, and the frame that it starts at. Seed 42 is LeWM's.

    Args:
        lengths: (E,) frames in each episode.
        seed: Draws the tasks.
        tasks: Number of tasks.
        offset: Steps from the start of a task to its goal, in the same episode.
    """
    if offset >= lengths.max():
        raise ValueError(f"no goal is {offset} steps ahead: the longest episode has {lengths.max()} frames")
    episode, frame = np.nonzero(np.arange(lengths.max()) < lengths[:, None] - offset)
    # The last possible start is never drawn. That is LeWM's choice, and dropping the -1 would change every task.
    chosen = np.sort(np.random.default_rng(seed).choice(len(episode) - 1, tasks, replace=False))
    return episode[chosen], frame[chosen]
