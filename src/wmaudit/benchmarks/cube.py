"""Adapter for Cube as LeWM evaluates it (https://github.com/lucas-maes/le-wm).

A robot arm moves a cube around on a table. A task is a piece of a random training episode: start at one of its frames,
and get the cube within 4 cm of where it was 25 steps later. The arm may end up anywhere. The budget is 50 steps.

The tasks follow LeWM's `eval.py`, the world OGBench's `CubeEnv`, rewritten to need nothing but MuJoCo. With MuJoCo 3.5
or 3.6, which move like the published data, every run ends as in the original. Version 3.7 changed how the gripper
moves: from there on, about 1 run in 200 ends differently.
"""

from __future__ import annotations

import os
import sys
from functools import cache
from pathlib import Path

import mujoco
import numpy as np

from wmaudit.benchmark import Benchmark, Recording, View
from wmaudit.benchmarks.lewm import draw

SOURCE = "hf://datasets/galilai-group/ogb_cube_single/ogb_cube_single.lance"
DATA = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "wmaudit" / "cube.npz"
FRAMES = 201  # In every episode.

# Lengths are in metres, angles in radians.
TOLERANCE = 0.04
UNITS = np.array([0.05, 0.05, 0.05, 0.3, 1])  # What an action of 1 does: move along x, y and z, turn, and close.
LOW, HIGH = (0.25, -0.35, 0.02), (0.6, 0.35, 0.35)  # The hand is never sent outside this box.
SUBSTEPS = 25  # Of 2 ms each, per action.
CLOSED = 0.8  # The angle of the fingers when there is nothing between them.
HAND, WRIST = "ur5e/robotiq/pinch", "ur5e/attachment_site"
ABOVE = 0.1558  # From the hand up to the wrist. The hand always points down.

ARM, GRIP, CUBE = slice(0, 6), slice(6, 7), slice(14, 17)  # Where to find these among MuJoCo's 21 positions.


class Cube(Benchmark):
    """Cube with tasks drawn the way LeWM draws them. `Cube(42)` has the 50 tasks of its `eval.py`.

    Views:
        state: The positions of the cube and the hand, and how far the hand is closed. The goal is the cube's position.

    Args:
        seed: Draws the tasks.
        tasks: Number of tasks.
        offset: Steps from the start of a task to its goal, in the episode that it is cut from.
        budget: Steps allowed per task.
        frame: Start every task at this frame of its episode, not at a random one. At frame 10, the hand is still on its
            way to the cube, so the task is to grasp it (as in https://github.com/lucas-maes/le-wm/issues/23).
    """

    start_counts = False

    def __init__(self, seed: int = 0, tasks: int = 50, offset: int = 25, budget: int = 50, frame: int | None = None):
        self.name = "cube" if (offset, budget) == (25, 50) else f"cube-{offset}-{budget}"
        self.budget, self.recording = budget, training_data()
        self.source, self.frame = draw(self.recording.lengths, seed, tasks, offset)
        if frame is not None:
            if not 0 <= frame < FRAMES - offset:
                raise ValueError(f"no goal is {offset} steps after frame {frame}: episodes have {FRAMES} frames")
            self.name += f"-from-{frame}"
            self.frame = np.full(tasks, frame)
        _, positions, velocities = episodes()
        self.start = positions[self.source, self.frame].astype(np.float64)
        self.start_velocity = velocities[self.source, self.frame].astype(np.float64)
        self.target = positions[self.source, self.frame + offset, CUBE].astype(np.float64)
        self.worlds = [mujoco.MjData(model()) for _ in range(tasks)]

    def reset(self) -> None:
        for world, position, velocity in zip(self.worlds, self.start, self.start_velocity):
            mujoco.mj_resetData(model(), world)
            world.qpos, world.qvel = position, velocity
            mujoco.mj_forward(model(), world)

    @property
    def positions(self) -> np.ndarray:
        """(B, 21) where all parts of the arm and the cube are now, in MuJoCo's order."""
        return np.stack([world.qpos for world in self.worlds])

    def state(self, view: str) -> np.ndarray:
        return features(self.positions)

    def goal(self, view: str) -> np.ndarray:
        return self.target / TOLERANCE

    def success(self) -> np.ndarray:
        return np.linalg.norm(self.positions[:, CUBE] - self.target, axis=1) <= TOLERANCE

    def step(self, actions: np.ndarray, active: np.ndarray) -> None:
        for task in np.flatnonzero(active):
            command(self.worlds[task], actions[task])
            mujoco.mj_step(model(), self.worlds[task], nstep=SUBSTEPS)

    def random_actions(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-1, 1, (len(self.source), 5))

    def rest_actions(self) -> np.ndarray:
        """Not quite rest: the motors yield to gravity, so the arm sinks by some centimetres."""
        return np.zeros((len(self.source), 5))

    def straight_actions(self) -> np.ndarray:
        """Close the hand, and move it the way that the cube has to go, as if it held the cube."""
        way = (self.target - self.positions[:, CUBE]) / UNITS[:3]
        way /= np.maximum(np.abs(way).max(1, keepdims=True), 1)
        return np.column_stack([way, np.zeros(len(way)), np.ones(len(way))])

    def best_actions(self, steps_left: int) -> np.ndarray:
        """The recorded actions of the episode that a task was cut from. They lead to its goal."""
        return self.recording.actions[self.source, np.minimum(self.frame + self.budget - steps_left, FRAMES - 1)]


@cache
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "ogbench_cube" / "world.xml"))


def command(world: mujoco.MjData, action: np.ndarray) -> None:
    """Turn an action into targets for the motors, like OGBench's `set_control`.

    It starts from the pose of the hand that MuJoCo reports. After a step, that is the pose of 2 ms ago.
    """
    move, hand = action * UNITS, world.site(HAND)
    target = np.clip(hand.xpos + move[:3], LOW, HIGH)
    yaw = np.arctan2(hand.xmat[3], hand.xmat[0]) + move[3]
    world.ctrl[:6] = reach(world.qpos[ARM], target, yaw)
    world.ctrl[6:] = 255 * np.clip(np.clip(world.qpos[GRIP] / CLOSED, 0, 1) + move[4], 0, 1)


def reach(joints: np.ndarray, target: np.ndarray, yaw: float) -> np.ndarray:
    """(6,) joint angles that bring the hand to a target, pointing down. Like OGBench's `DiffIKController`.

    Starts from the current angles and corrects them until the wrist is right to 0.1 mm and 0.0001 radians.
    """
    world, wrist = scratch(), model().site(WRIST).id
    world.qpos[ARM] = joints
    sin, cos = np.sin(yaw), np.cos(yaw)
    goal, turn, error, jacobian = np.empty(4), np.empty(4), np.empty(6), np.empty((6, model().nv))
    mujoco.mju_mat2Quat(goal, np.array([sin, -cos, 0, -cos, -sin, 0, 0, 0, -1]))
    for _ in range(20):
        mujoco.mj_kinematics(model(), world)
        mujoco.mj_comPos(model(), world)
        error[:3] = target + (0, 0, ABOVE) - world.site_xpos[wrist]
        mujoco.mju_mat2Quat(turn, world.site_xmat[wrist])
        mujoco.mju_negQuat(turn, turn)
        mujoco.mju_mulQuat(turn, goal, turn.copy())
        mujoco.mju_quat2Vel(error[3:], turn, 1)
        if np.linalg.norm(error[:3]) <= 1e-4 and np.linalg.norm(error[3:]) <= 1e-4:
            break
        mujoco.mj_jacSite(model(), world, jacobian[:3], jacobian[3:], wrist)
        arm = jacobian[:, ARM]
        change = arm.T @ np.linalg.solve(arm @ arm.T + 1e-12 * np.eye(6), error)
        world.qpos[ARM] += change * min(1, np.radians(45) / np.abs(change).max())
    return world.qpos[ARM].copy()


@cache
def scratch() -> mujoco.MjData:
    """A world to try out arm positions in. Making one takes as long as a quarter of a step."""
    return mujoco.MjData(model())


@cache
def episodes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The training data: (E, T, 5) actions, and MuJoCo's (E, T, 21) positions and (E, T, 20) velocities."""
    if not DATA.exists():
        download()
    with np.load(DATA) as data:
        return np.nan_to_num(data["action"]), data["qpos"], data["qvel"]  # No action follows an episode's last frame.


def download() -> None:
    """Read three columns of the training data from Hugging Face, and keep them in `DATA`."""
    import lance  # Only needed here.

    print(f"Reading the training data of Cube from Hugging Face: 370 MB, kept in {DATA}", file=sys.stderr, flush=True)
    table = lance.dataset(SOURCE, version=1).to_table(columns=["action", "qpos", "qvel"])
    columns = {name: table[name].combine_chunks() for name in table.column_names}
    arrays = {name: np.asarray(x.flatten()).reshape(-1, FRAMES, x.type.list_size) for name, x in columns.items()}
    DATA.parent.mkdir(parents=True, exist_ok=True)
    unfinished = DATA.with_name("unfinished-" + DATA.name)
    np.savez(unfinished, **arrays)
    unfinished.replace(DATA)


@cache
def training_data() -> Recording:
    actions, positions, _ = episodes()
    states = features(positions)
    return Recording(actions, np.full(len(actions), FRAMES), {"state": View(states, states[..., :3])})


def features(positions: np.ndarray) -> np.ndarray:
    """(..., 21) MuJoCo's positions -> (..., 7) the positions of the cube and the hand in tolerances, and the grip.

    The grip goes from 0 to 2. That puts an open hand more than 1 away from one that holds the cube: they never match.
    """
    arm, grip, cube = (positions[..., part].astype(np.float64) for part in (ARM, GRIP, CUBE))
    hand = hands(arm.reshape(-1, 6)).reshape(cube.shape)
    return np.concatenate([cube / TOLERANCE, hand / TOLERANCE, 2 * grip / CLOSED], -1)


def hands(joints: np.ndarray) -> np.ndarray:
    """(N, 6) joint angles -> (N, 3) position of the hand.

    Begins with an arm whose angles are all 0, and turns the hand around one joint after the other, from the wrist down.
    """
    world = mujoco.MjData(model())
    mujoco.mj_kinematics(model(), world)
    hand = np.tile(world.site(HAND).xpos, (len(joints), 1))
    for joint in reversed(range(6)):
        axis, centre, angle = world.xaxis[joint], world.xanchor[joint], joints[:, joint, None]
        arm = hand - centre
        along = (arm @ axis)[:, None] * axis
        hand = centre + along + np.cos(angle) * (arm - along) + np.sin(angle) * np.cross(axis, arm)
    return hand
