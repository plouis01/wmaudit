"""The Two-Room adapter against LeWM's published data, its own sampler, and what others measured."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from wmaudit import Best, Lookup, Random, Rest, Straight, rollout, stats
from wmaudit.benchmarks import find
from wmaudit.benchmarks.tworoom import PATCH, SIZE, SPEED, TwoRoom, episodes, features, move, render, thumbnails

# What LeWM's eval.py prints as `random_episode_indices`, with its settings for Two-Room (seed 42).
PUBLISHED_ROWS = """
58908 62735 79449 82490 85128 86996 118110 152360 168250 185614 209429 254974 326766 341698 370733 398925 404332 408561
410644 414983 415063 460975 472784 484945 502341 510811 581719 593044 602861 624527 642470 645436 660989 677771 698450
701226 712913 717070 719912 724096 757921 762396 773558 790687 790941 817965 822836 853582 893923 898343
"""


def rows_of_the_dataset(x, lengths, drop_last=0):
    """(E, T, 2) -> the rows as tworoom.h5 has them, episode after episode."""
    return x[np.arange(x.shape[1]) < lengths[:, None] - drop_last]


def sha256(x):
    return hashlib.sha256(x.astype("<f4").tobytes()).hexdigest()


# The protocols of https://github.com/omelas-tech/wm-eval, and their budgets. The goals are 25 steps ahead, 50 steps
# ahead, or wherever the world puts them.
WM_EVAL = {"repo-k25": 50, "k50-b100": 100, "native-b100": 100}


def wm_eval(protocol):
    """Its 200 tasks, none of them from the training data, and how they went when it ran them in the original world."""
    path = Path(__file__).parent / "wm_eval" / "tworoom.csv"
    table = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf8")
    table = table[table["protocol"] == protocol]
    bench = TwoRoom(tasks=len(table), budget=WM_EVAL[protocol])
    bench.start = np.stack([table["start_x"], table["start_y"]], 1).astype(np.float32)
    bench.target = np.stack([table["goal_x"], table["goal_y"]], 1).astype(np.float32)
    bench.source = np.full(len(table), -1)
    return bench, table


def test_the_rules_give_back_the_published_data():
    """The hashes are those of the original columns. 68,054 of the steps run into the wall, 8,475 into the border."""
    positions, actions, lengths = episodes()
    assert sha256(rows_of_the_dataset(positions, lengths)) == (
        "fb40dc28c2ab4c95dbe5176267658d537f4eb5a5ea055ec912c68b9a1880a9a0"  # `proprio`
    )
    assert sha256(rows_of_the_dataset(actions, lengths, drop_last=1)) == (
        "d1f914d24803831d6ccc324c6bb4b478fb5b1aa350b384eb359071dbeb4f2fe7"  # `action`, without the rows of NaN
    )


def test_tasks_are_the_ones_that_lewm_draws():
    _, _, lengths = episodes()
    bench = TwoRoom(42)
    rows = (np.cumsum(lengths) - lengths)[bench.source] + bench.frame
    np.testing.assert_array_equal(rows, np.array(PUBLISHED_ROWS.split(), int))


def recorded_images():
    """60 images copied from tworoom.h5, and where the agent is in each of them."""
    positions, _, lengths = episodes()
    with np.load(Path(__file__).parent / "tworoom_images.npz") as data:
        return data["images"], rows_of_the_dataset(positions, lengths)[data["rows"]]


def red_dot(images):
    """(N, 224, 224, 3) -> (N, 2), the centre of the agent. Nothing else is more red than green."""
    red = images[..., 0].astype(float) - images[..., 1]
    return np.stack([red.sum(1) @ np.arange(SIZE), red.sum(2) @ np.arange(SIZE)], 1) / red.sum((1, 2))[:, None]


def test_images_match_the_recorded_ones():
    images, at = recorded_images()
    assert np.abs(render(at).astype(int) - images).max() <= 1
    side = SIZE // PATCH
    means = images.reshape(len(images), side, PATCH, side, PATCH, 3).mean((2, 4, 5))
    # The images round down to whole numbers, the thumbnails do not.
    np.testing.assert_allclose(thumbnails(at).reshape(means.shape), means + 0.5, atol=0.501)


@pytest.mark.parametrize("protocol", WM_EVAL)
def test_same_outcomes_as_in_the_original_world(protocol):
    class Expert(Rest):
        """stable-worldmodel's expert: at full speed to the goal, by way of the door if that is in the other room."""

        def start(self, bench):
            self.steps = np.zeros(len(bench.start), int)

        def act(self, bench, active, steps_left):
            self.steps += active
            here, goal, door = bench.position, bench.target, np.float32([112, 49])
            other_room = (here[:, 0] > 112) != (goal[:, 0] > 112)
            detour = other_room & (np.linalg.norm(door - here, axis=1) > 10.5)
            way = np.where(detour[:, None], door, goal) - here
            return way / np.linalg.norm(way, axis=1, keepdims=True)

    expert, (bench, published) = Expert(), wm_eval(protocol)
    assert rollout(bench, expert).all()
    np.testing.assert_array_equal(expert.steps, published["expert_steps"])
    distance = np.linalg.norm(bench.position - bench.target, axis=1)
    np.testing.assert_allclose(distance, published["expert_distance"], rtol=0, atol=0.001)


def test_numbers_that_others_measured():
    """From https://github.com/lucas-maes/le-wm/issues/101."""
    many, published = TwoRoom(0, tasks=100_000), TwoRoom(42)
    distance = np.linalg.norm(many.start - many.target, axis=1)
    assert np.median(distance) == pytest.approx(41.3, abs=0.3)
    assert (distance < 16).mean() == pytest.approx(0.09, abs=0.005)
    random = np.mean([rollout(published, Random(np.random.default_rng(i))).mean() for i in range(300)])
    assert random == pytest.approx(0.26, abs=0.01)


def test_what_the_readme_says_about_the_tasks():
    many, published = TwoRoom(0, tasks=100_000), TwoRoom(42)
    other_room = (many.start[:, 0] < 112) != (many.target[:, 0] < 112)
    assert other_room.mean() == pytest.approx(0.25, abs=0.01)
    axis = np.linspace(-1, 1, 41)
    actions = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    after = [move(np.tile(start, (len(actions), 1)), actions) for start in published.start]
    any_step_will_do = [(np.linalg.norm(x - goal, axis=1) < 16).all() for x, goal in zip(after, published.target)]
    assert sum(any_step_will_do) == 3


@pytest.mark.parametrize(
    "protocol, random, lewm, straight",
    [("repo-k25", 47, 165, 190), ("k50-b100", 25, 122, 151), ("native-b100", 16, 68, 127)],
)
def test_lewm_does_worse_than_walking_straight(protocol, random, lewm, straight):
    bench, published = wm_eval(protocol)
    assert (published["random_solved"].sum(), published["lewm_solved"].sum()) == (random, lewm)
    assert rollout(bench, Straight()).sum() == straight
    assert stats.fisher(lewm, 200, straight, 200) < 0.01
    ours = np.mean([rollout(bench, Random(np.random.default_rng(i))).sum() for i in range(20)])
    assert ours == pytest.approx(random, abs=5)


@pytest.mark.slow
@pytest.mark.parametrize(
    "protocol, images, positions", [("repo-k25", 200, 200), ("k50-b100", 199, 200), ("native-b100", 162, 197)]
)
def test_lookups_on_the_same_tasks_as_lewm(protocol, images, positions):
    bench, _ = wm_eval(protocol)
    assert rollout(bench, Lookup("pixels")).sum() == images
    assert rollout(bench, Lookup("state")).sum() == positions


@pytest.mark.parametrize("protocol", WM_EVAL)
def test_walking_straight_takes_only_images(protocol):
    class StraightFromImages(Rest):
        def start(self, bench):
            self.goal = red_dot(render(bench.target))

        def act(self, bench, active, steps_left):
            way = np.zeros_like(self.goal)
            way[active] = (self.goal[active] - red_dot(render(bench.position[active]))) / SPEED
            return way / np.maximum(np.abs(way).max(1, keepdims=True), 1)

    images, at = recorded_images()
    np.testing.assert_allclose(red_dot(images), at, rtol=0, atol=0.5)
    bench, _ = wm_eval(protocol)
    np.testing.assert_array_equal(rollout(bench, StraightFromImages()), rollout(bench, Straight()))


def test_lewm_solves_tasks_that_walking_straight_fails():
    benches, tables = zip(*map(wm_eval, WM_EVAL))
    failed, published = ~np.concatenate([rollout(bench, Straight()) for bench in benches]), np.concatenate(tables)
    solved = [published[name][failed].sum() for name in ("lewm_solved", "random_solved")]
    assert (failed.sum(), *solved) == (132, 36, 0)


def test_what_lewm_finds_hard():
    """Distance, not the wall: how many tasks LeWM solves of all, by distance, in the same room and in the other one."""
    benches, tables = zip(*map(wm_eval, WM_EVAL))
    start, goal = (np.concatenate([getattr(bench, name) for bench in benches]) for name in ("start", "target"))
    same_room = (start[:, 0] < 112) == (goal[:, 0] < 112)
    group = np.digitize(np.linalg.norm(start - goal, axis=1), [40, 80])
    lewm = np.concatenate(tables)["lewm_solved"] == 1
    cells = [[lewm[(group == i) & (same_room == same)] for same in (True, False)] for i in range(3)]
    counts = [[(cell.sum(), len(cell)) for cell in row] for row in cells]
    assert counts == [[(110, 112), (25, 26)], [(120, 175), (68, 92)], [(13, 65), (19, 130)]]
    assert np.concatenate([rollout(bench, Straight()) for bench in benches])[same_room].all()


def test_other_goals_and_budgets():
    ((name, make),) = find("tworoom-50-100").items()
    bench, (positions, _, _) = make(0), episodes()
    assert (bench.name, bench.budget) == (name, 100)
    np.testing.assert_array_equal(bench.target, positions[bench.source, bench.frame + 50])
    with pytest.raises(ValueError, match="longest episode has 101 frames"):
        TwoRoom(offset=101)


def test_success_takes_a_step():
    """A task that starts within the tolerance is solved by staying there, but not by running away from the goal."""

    class Away(Rest):
        def act(self, bench, active, steps_left):
            return -bench.straight_actions() / np.abs(bench.straight_actions()).max(1, keepdims=True).clip(1e-9)

    bench = TwoRoom(0, tasks=10_000)
    bench.reset()
    inside = bench.success()
    np.testing.assert_array_equal(rollout(bench, Rest())[inside], True)
    assert 0 < rollout(bench, Away())[inside].mean() < 1


def test_reference_policies_on_the_published_tasks():
    bench = TwoRoom(42)
    assert rollout(bench, Best()).all()
    assert rollout(bench, Straight()).sum() == 48
    assert rollout(bench, Lookup("state", skip_source=True)).all()


def test_distances_between_images_are_in_tolerances():
    """On open floor, images of agents one tolerance apart differ by about 1, and nearer agents by less."""
    rng = np.random.default_rng(0)
    here, angle = rng.uniform((145, 110), (180, 180), (1000, 2)), rng.uniform(0, 2 * np.pi, 1000)
    there = here + 16 * np.stack([np.cos(angle), np.sin(angle)], 1)
    halfway = (here + there) / 2
    distance = [np.linalg.norm(features(here, "pixels") - features(x, "pixels"), axis=1) for x in (halfway, there)]
    assert distance[1].mean() == pytest.approx(1, abs=0.02) and distance[1].std() < 0.1
    assert (distance[0] < distance[1]).all()
