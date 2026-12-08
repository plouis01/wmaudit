"""Make cube.npz for test_cube.py: `python make_cube.py`. Needs ogbench 1.2.2, and for that Python 3.12 or older.

The file has the first five episodes of LeWM's training data for Cube, and how 50 tasks that are cut from them went in
OGBench's own world, with MuJoCo 3.5.0.
"""

from pathlib import Path

import numpy as np

from wmaudit import Benchmark, Best, Random, Rest, Straight, rollout
from wmaudit.benchmarks import cube

FIVE_EPISODES = Path(__file__).parent / "cube.npz"


def play(bench: Benchmark) -> np.ndarray:
    """(4, B) the step at which each policy solves each task, or 0 if it does not."""

    class Counted:
        def __init__(self, policy):
            self.policy = policy

        def start(self, bench):
            self.steps = np.zeros(len(bench.source), int)
            self.policy.start(bench)

        def act(self, bench, active, steps_left):
            self.steps += active
            return self.policy.act(bench, active, steps_left)

    policies = [Counted(policy) for policy in (Rest(), Random(np.random.default_rng(0)), Straight(), Best())]
    return np.stack([np.where(rollout(bench, policy), policy.steps, 0) for policy in policies])


if __name__ == "__main__":
    import lance
    import mujoco
    from ogbench.manipspace.envs.cube_env import CubeEnv

    class Original(cube.Cube):
        """The same tasks in OGBench's own world."""

        def __init__(self, seed):
            super().__init__(seed)
            self.worlds = [CubeEnv("single") for _ in self.source]
            for world in self.worlds:
                world.reset()

        def reset(self):
            for world, position, velocity in zip(self.worlds, self.start, self.start_velocity):
                world.set_state(position, velocity)

        @property
        def positions(self):
            return np.stack([world.data.qpos for world in self.worlds])

        def step(self, actions, active):
            for task in np.flatnonzero(active):
                world = self.worlds[task]
                world.set_control(actions[task])
                mujoco.mj_step(world.model, world.data, nstep=cube.SUBSTEPS)

    table = lance.dataset(cube.SOURCE, version=1).to_table(
        columns=["action", "qpos", "qvel", "control"], limit=5 * cube.FRAMES
    )
    columns = {name: np.stack(table[name].to_numpy()).reshape(5, cube.FRAMES, -1) for name in table.column_names}
    np.savez_compressed(FIVE_EPISODES, **columns)
    cube.DATA = FIVE_EPISODES
    np.savez_compressed(FIVE_EPISODES, solved_at=play(Original(0)).astype(np.uint8), **columns)
