"""The moving picture of README.md: `python assets/make_moved_push.py`.

Left, a push as LeWM's training data has it. Right, the same actions on a task that was cut from another demonstration,
shifted and turned to where its block is. The left side shows recorded states, and the right one what the physics of
`wmaudit` does with the actions. It is drawn twice, for GitHub's light and dark pages.

Takes the training data of Push-T, which `wmaudit pusht` fetches, pillow, and Arial, as on a Mac.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wmaudit.benchmarks.pusht import PushT, episodes
from wmaudit.moved import Piece, Pieces

HERE = Path(__file__).parent
FONTS = Path("/System/Library/Fonts/Supplemental")
SEED, TASK = 42, 42  # One of LeWM's 50 tasks, in which the block goes far and turns.

WIDTH, HEIGHT, FINER = 1200, 520, 2  # Of the file. Everything is drawn FINER times as large first, for smooth edges.
PANEL, TOP, LEFTS = (560, 420), 84, (20, 620)  # How large the two pictures of the table are, and where they start.
MARGIN = 26  # Pixels of the table around all that happens on it. Both pictures show the same part.
CORNERS = np.array([(-60, 0), (60, 0), (60, 30), (15, 30), (15, 120), (-15, 120), (-15, 30), (-60, 30)], float)
AGENT = 15  # Its radius, in pixels of the table.
THEMES = {  # Page, ink, soft ink, table, block, agent, and what is solved.
    "light": ("#ffffff", "#191919", "#666666", "#f4f5f7", "#8a929b", "#f47230", "#0a8a1f"),
    "dark": ("#0d1117", "#efefef", "#9c9c9c", "#161b22", "#8b949e", "#e76624", "#3fb950"),
}


class Traced(Pieces):
    """Remembers which recorded frame a piece starts at."""

    def piece(self, row: int, *args) -> Piece:
        piece = super().piece(row, *args)
        piece.frame = divmod(self.rows[row], self.bench.recording.actions.shape[1])  # Its episode, and the frame in it.
        return piece


def recorded_push() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(L + 1, 7) the states of a push as it was recorded, (L + 1, 7) those that it leads to on the task, and the (7,)
    goal of that."""
    bench = PushT(SEED)
    bench.reset()
    state, goal = bench.state("state")[TASK], bench.goal("state")[TASK]
    pieces = Traced(bench, "state", np.random.default_rng(0), skip_source=True)
    lengths, only = np.arange(1, bench.budget + 1), np.arange(len(bench.source)) == TASK
    for piece in pieces.closest(TASK, state, goal, lengths, count=2**16, most=5, near=2):
        bench.reset()
        path = [bench.states[TASK]]
        for action in piece.actions:
            bench.step(np.tile(action, (len(only), 1)), only)
            path.append(bench.states[TASK])
            if bench.success()[TASK]:
                episode, frame = piece.frame
                recorded = episodes()[1][episode, frame : frame + len(path)].astype(float)
                return recorded, np.array(path), bench.target[TASK]
    raise ValueError(f"no single recorded push solves task {TASK}")


def outline(state: np.ndarray) -> np.ndarray:
    """(8, 2) the corners of the block in a (7,) state, on the table."""
    sin, cos = np.sin(state[4]), np.cos(state[4])
    return CORNERS @ [[cos, sin], [-sin, cos]] + state[2:4]


class Frame:
    """One picture, drawn in design pixels. `around` are the (N, 2) places on the table that it has to show."""

    def __init__(self, theme: str, around: np.ndarray):
        self.page, self.ink, self.soft, self.card, self.block, self.agent, self.solved = THEMES[theme]
        self.image = Image.new("RGB", (WIDTH * FINER, HEIGHT * FINER), self.page)
        self.draw = ImageDraw.Draw(self.image)
        low, high = around.min(0) - MARGIN, around.max(0) + MARGIN
        self.unit = (np.array(PANEL) / (high - low)).min()  # Design pixels per pixel of the table.
        self.corner = (low + high) / 2 - np.array(PANEL) / self.unit / 2

    def text(self, x: float, words: str, color: str) -> None:
        font = ImageFont.truetype(str(FONTS / "Arial Bold.ttf"), 30 * FINER)
        self.draw.text((x * FINER, 42 * FINER), words, color, font, anchor="lm")

    def line(self, points: np.ndarray, color: str, dashed: bool = False) -> None:
        points = np.asarray(points) * FINER
        if not dashed:
            self.draw.line([tuple(p) for p in points], color, 4 * FINER, joint="curve")
            return
        along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        for start in np.arange(0, along[-1], 15 * FINER):
            ends = np.minimum([start, start + 9 * FINER], along[-1])
            piece = [np.interp(ends, along, points[:, axis]).tolist() for axis in (0, 1)]
            self.draw.line(list(zip(*piece)), color, 3 * FINER)

    def scene(self, left: float, states: np.ndarray, goal: np.ndarray | None = None) -> None:
        """The table after the last of some (L, 7) states, with the agent's way there."""

        def at(places: np.ndarray) -> np.ndarray:
            return (places - self.corner) * self.unit + (left, TOP)

        box = [v * FINER for v in (left, TOP, left + PANEL[0], TOP + PANEL[1])]
        self.draw.rounded_rectangle(box, 14 * FINER, self.card)
        self.draw.polygon([tuple(p) for p in at(outline(states[-1])) * FINER], self.block)
        if len(states) > 1:
            self.line(at(states[:, :2]), self.agent)
        if goal is not None:
            turn = np.linspace(0, 2 * np.pi, 60)[:, None]
            circle = goal[:2] + AGENT * np.concatenate([np.cos(turn), np.sin(turn)], 1)
            self.line(at(np.concatenate([outline(goal), outline(goal)[:1]])), self.ink, dashed=True)
            self.line(at(circle), self.ink, dashed=True)
        (x, y), radius = at(states[-1, :2]) * FINER, AGENT * self.unit * FINER
        self.draw.ellipse([x - radius, y - radius, x + radius, y + radius], self.agent)

    def done(self) -> Image.Image:
        return self.image.resize((WIDTH, HEIGHT), Image.LANCZOS)


def main() -> None:
    recorded, played, goal = recorded_push()
    far = np.linalg.norm(recorded[0, 2:4] - played[0, 2:4])
    turn = np.degrees((played[0, 4] - recorded[0, 4] + np.pi) % (2 * np.pi) - np.pi)
    print(f"{len(played) - 1} steps, recorded {far:.0f} pixels away, turned by {turn:.0f} degrees")
    scenes = [*recorded, *played, goal]
    around = np.concatenate([place for s in scenes for place in (outline(s), s[None, :2] - AGENT, s[None, :2] + AGENT)])
    for theme in THEMES:
        frames, last = [], len(played) - 1
        for step in range(last + 1):
            frame = Frame(theme, around)
            frame.text(LEFTS[0], "A recorded push", frame.ink)
            frame.text(LEFTS[1], "Copied to another task", frame.ink)
            frame.scene(LEFTS[0], recorded[: step + 1])
            frame.scene(LEFTS[1], played[: step + 1], goal)
            if step == last:
                frame.text(LEFTS[1] + PANEL[0] - 106, "Solved", frame.solved)
            frames.append(frame.done().quantize(64, dither=Image.Dither.NONE))
        times = [1300] + [120] * (last - 1) + [2600]
        path = HERE / f"moved-push-{theme}.gif"
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=times, loop=0, optimize=True)
        print(path, f"{path.stat().st_size / 1000:.0f} kB")


if __name__ == "__main__":
    main()
