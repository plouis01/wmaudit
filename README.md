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

This is version 0.1. It comes with one real benchmark, Grid9.

## Grid9

[Grid9](https://github.com/HappyFox001/CleanJepa) is CleanJepa's suite of six 9x9 grid worlds. Seven models have
published scores on it, one of them with two planners, which makes eight scores per level. On five of the six levels,
none of those scores is clearly better than a lookup that copies recorded moves by comparing images:

| Level | Random moves | Lookup, images | Lookup, true state | Best model | Scores clearly below / above the image lookup |
| --- | ---: | ---: | ---: | --- | ---: |
| L0 empty | 12% | 100% | 100% | 88% (DINO-WM) | 8 / 0 |
| L1 maze | 19% | 99.6% | 100% | 72% (INTACT, CEM) | 8 / 0 |
| L2 distractors | 19% | 24% | 100% | 62% (DINO-WM) | 1 / 1 |
| L3 pushing | 5% | 69% | 88% | 56% (INTACT, CEM) | 7 / 0 |
| L4 random slips | 10% | 90% | 91% | 86% (LpWM; INTACT, direct) | 2 / 0 |
| L5 hidden wind | 29% | 99.9% | 99.9% | 100% (INTACT, direct) | 7 / 0 |

Random moves and lookups ran on 1,000 fresh tasks per level, the models on CleanJepa's 50. "Clearly" means p < 0.05 in
an exact test, corrected for all 48 comparisons. The 10% for random moves on L4 is an unlucky draw: the exact chance on
those tasks is 13%.

- **Memory is enough because the worlds are small and the goals are near.** A board has at most 81 cells, goals are 12
  random moves away, and the training data has 60,000 frames. It contains a solution to over 99% of tasks on every level
  except L3 (61%).
- **Less data would not fix that.** With 10 episodes instead of 1,000, the true-state lookup still solves 65% to 88% on
  every level except L3, where it falls from 88% to 16%.
- **More distant goals would, on three levels.** With goals at least 12 cells away (L3: 5), the image lookup falls to
  15% on L1, 23% on L3 and 19% on L4, while a perfect planner still solves at least 97%. L0 (83%) and L5 (99%) stay easy
  to copy. The lookup's numbers here come from the script in [drafts/cleanjepa-issue.md](drafts/cleanjepa-issue.md), not
  from the report.
- **L2 is the exception.** Its flicker and drifting square defeat the image lookup. DINO-WM clearly beats it, and is the
  only model there that is clearly better than random moves.
- **50 tasks are few.** Two models must differ by about 28 points to be told apart reliably. Seeing a 10-point
  difference takes 392 tasks each.

This does not show that the models memorise, or that Grid9 is a bad benchmark. Grid9 is a small diagnostic, it draws
fresh tasks, its notes say how noisy 50 tasks are, and each model was trained once per level, for 10 epochs. It does
show that a score on Grid9 cannot yet tell planning from memory. The full report is in
[reports/grid9.md](reports/grid9.md).

## Use it

You need Python 3.10 or later. In this folder:

```bash
pip install -e ".[grid9]"
```

```bash
wmaudit grid9-l0
```

This command wrote the full report. On an Apple M2, it takes about 10 minutes:

```bash
wmaudit grid9 --sizes 10 20 50 100 200 500 --scores scores/grid9-cleanjepa-2026-12-06.json --out reports/grid9
```

A file of published scores says how many tasks each model solved:

```json
{"tasks": 50, "solved": {"grid9-l0": {"LeWM": 16, "DINO-WM": 44}}}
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
[grid9.py](src/wmaudit/benchmarks/grid9.py) for a real adapter.

## Score your own model

Wrap it in a class with two methods, and it gets the same tasks as the reference policies. This one does nothing yet:

```python
from functools import partial

from wmaudit import audit
from wmaudit.benchmarks.grid9 import Grid9


class MyModel:
    def start(self, bench):
        """Called once per run, after the tasks are reset."""
        self.goals = bench.tasks.goal_frames()  # (50, 3, 72, 72) uint8 images. Encode them here.

    def act(self, bench, active, steps_left):
        """Return one move per task. Tasks that are no longer `active` are ignored."""
        frames = bench.tasks.render()  # (50, 3, 72, 72) uint8 images of the current states.
        return bench.rest_actions()  # (50, 2) moves. Plan from `frames` to `self.goals` here.


result = audit(partial(Grid9, "l0"), seeds=range(1000, 21000, 1000), policies={"my model": MyModel()})
for policy in result.solved:
    print(f"{policy}: {result.rate(policy):.1%}")
```

## Limits

- The lookup is one simple kind of memory. A high score proves that memory is enough; a low score does not prove that it
  is not. The `pixels` version compares small thumbnails (in Grid9, the mean colour of each cell), so noise in the image
  defeats it.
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

Not chosen yet. `src/wmaudit/benchmarks/cleanjepa_grid9` and the Grid9 scores come from CleanJepa (MIT).
