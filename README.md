# wmaudit

**Find out what a world-model benchmark really measures.**

World models such as LeWM and DINO-WM are scored by how often they reach a goal in a small simulated world. That number
means little on its own.

`wmaudit` runs policies that learn nothing on the same tasks, and answers:

| Question | How |
| --- | --- |
| Are tasks solved before they begin? | Tests every start |
| What does chance score? | Does nothing, then acts at random |
| Do the tasks take planning? | Heads straight for the goal as if nothing were in the way, if the benchmark says how |
| What does memory score? | Copies actions from the training data: [the lookup](#the-lookup) |
| Are the answers in the training data? | Searches for a recorded way from start to goal within the budget |
| What is the best possible score? | Runs the benchmark's exact solver, if it has one |
| Which differences between models are real? | Computes what the number of tasks can tell apart |

Give it published scores as well, and it tests every model against these policies.

## Use it

You need Python 3.10 or later. In this folder:

```bash
pip install -e .
```

```bash
wmaudit locks
```

That prints a report on `locks`, a toy benchmark whose right answers are known in advance.

A file of published scores says how many tasks each model solved:

```json
{"tasks": 50, "solved": {"locks": {"my model": 16, "another model": 44}}}
```

## The lookup

For every task, the lookup scans all recorded segments that fit in the steps left. It picks the one that starts closest
to the current state and ends closest to the goal, plays its first action, and looks again. It has no model and knows no
rules. It comes in one version per view of the world: `state` compares true states, which amounts to perfect perception,
and `pixels` compares images, which is what most world models get.

If the lookup scores 80%, a model that scores 70% may still understand its world, but this benchmark cannot show it.

## Audit your own benchmark

Describe the tasks and the training data in one class. This one is complete; save it as `mine.py`:

```python
import numpy as np
from wmaudit import Benchmark, Recording, View

TOLERANCE = 0.05


def record(episodes=200, frames=50):
    """Your training data: here, random walks in the unit square."""
    rng = np.random.default_rng(0)
    actions = rng.uniform(-1, 1, (episodes, frames, 2))
    positions = np.empty_like(actions)
    positions[:, 0] = rng.random((episodes, 2))
    for t in range(1, frames):
        positions[:, t] = np.clip(positions[:, t - 1] + 0.1 * actions[:, t - 1], 0, 1)
    features = positions / TOLERANCE  # A distance below 1 means "close enough to count".
    return Recording(actions, np.full(episodes, frames), {"state": View(features, features)})


class Point(Benchmark):
    """Move a point to within 0.05 of a goal in 10 steps."""

    name, budget, recording = "point", 10, record()

    def __init__(self, seed):
        self.start, self.target = np.random.default_rng(seed).random((2, 50, 2))
        self.source = np.full(50, -1)  # No task was cut from the training data.

    def reset(self):
        self.position = self.start.copy()

    def state(self, view):
        return self.position / TOLERANCE

    def goal(self, view):
        return self.target / TOLERANCE

    def success(self):
        return np.linalg.norm(self.position - self.target, axis=1) < TOLERANCE

    def step(self, actions, active):
        self.position[active] = np.clip(self.position + 0.1 * actions, 0, 1)[active]

    def random_actions(self, rng):
        return rng.uniform(-1, 1, (50, 2))
```

```bash
wmaudit mine:Point
```

The audit even finds a flaw in this example: about 1% of its tasks start at their goal. Three optional methods add to
the report: `rest_actions` for a do-nothing score, `straight_actions` for walking straight at the goal and
`best_actions` for the ceiling. See [benchmark.py](src/wmaudit/benchmark.py) for the interface and
[locks.py](src/wmaudit/benchmarks/locks.py) for a small example.

## Limits

- The lookup is one simple kind of memory. A high score proves that memory is enough; a low score does not prove that it
  is not.
- Intervals cover the luck of drawing tasks, not the luck of training a model. Most published scores come from one
  training run.
- The limits that raise a flag are judgement calls. They are at the top of [audit.py](src/wmaudit/audit.py).

## Related work

- [wm-eval](https://github.com/omelas-tech/wm-eval) pins down evaluation protocols for LeWM on Two-Room, with a random
  floor, an expert ceiling and confidence intervals. It does not test for memory.
- [Singh](https://arxiv.org/abs/2608.10145) reproduces LeWM on Two-Room and shows how much the score depends on the way
  goals are drawn: with goals 100 steps ahead, LeWM's released model solves 14%. The paper has no baseline that walks
  straight or copies.
- [PushT-Pro](https://haddyalchaer.com/pusht-pro) reports that a lookup solves 90% of the 50 Push-T tasks it ran LeWM
  on. That finding is where the idea for this tool comes from.

## Licence

Not chosen yet.
