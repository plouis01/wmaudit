"""Make pusht.npz for test_pusht.py: `python make_pusht.py`. Needs stable-worldmodel 0.1.1 and pymunk 7.3 or older.

The file has six episodes of LeWM's training data for Push-T, three replays of each of its first two demonstrations, the
lengths of all its episodes, and how 50 tasks that are cut from the six went in stable-worldmodel's own world.
"""

from pathlib import Path

import numpy as np

from wmaudit import Benchmark, Best, Random, Rest, Straight, rollout
from wmaudit.benchmarks import pusht

SIX_EPISODES = Path(__file__).parent / "pusht.npz"
EPISODES = [0, 1, 2, 101, 102, 103]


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
    from stable_worldmodel.envs.pusht.env import PushT as World

    class Original(pusht.PushT):
        """The same tasks in stable-worldmodel's own world, set up the way LeWM's evaluation does it."""

        def reset(self):
            self.worlds = [World() for _ in self.source]
            for world, state in zip(self.worlds, self.start):
                world.reset(seed=0)
                world._set_state(state)

        @property
        def states(self):
            return np.stack([world._get_obs() for world in self.worlds])

        def success(self):
            return np.array(
                [world.eval_state(goal, world._get_obs())[0] for world, goal in zip(self.worlds, self.target)]
            )

        def step(self, actions, active):
            for task in np.flatnonzero(active):
                self.worlds[task].step(np.asarray(actions[task], np.float64))

    data = lance.dataset(pusht.SOURCE, version=1)
    episode = data.to_table(columns=["episode_idx"])["episode_idx"].to_numpy()
    lengths = np.bincount(episode)
    table = data.take(np.concatenate([np.flatnonzero(episode == e) for e in EPISODES]), columns=["action", "state"])
    columns = {name: np.stack(table[name].to_numpy(zero_copy_only=False)) for name in ("action", "state")}
    sample = {"lengths": lengths[EPISODES], "all_lengths": lengths.astype(np.uint8), **columns}
    np.savez_compressed(SIX_EPISODES, **sample)
    pusht.DATA = SIX_EPISODES
    np.savez_compressed(SIX_EPISODES, solved_at=play(Original(0)).astype(np.uint8), **sample)
