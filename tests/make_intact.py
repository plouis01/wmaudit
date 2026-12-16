"""Write intact.json: how SADL's INTACT models do on the 600 tasks in wm_eval/tworoom.csv, and on CLEAR-LeWM's.

Run it with a checkout of SADL at dc19e23 (https://github.com/zju3dv/SADL), and a folder with three of its models from
https://huggingface.co/DavidSunok/SADL at d44b6a0: checkpoints/intact/four_task/seed*/tworoom/weights_epoch_1.pt, named
3072.pt, 3073.pt and 3074.pt after their seeds. It needs torch, transformers and einops, and an hour on a laptop:

    python tests/make_intact.py ../SADL ../SADL-models
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from test_tworoom import WM_EVAL, wm_eval
from torch import nn
from transformers import ViTConfig, ViTModel

from wmaudit.audit import rollout
from wmaudit.benchmark import Benchmark
from wmaudit.benchmarks.tworoom import TwoRoom, episodes, render
from wmaudit.policies import batches

SEEDS = (3072, 3073, 3074)  # Of the training.
BLOCK, BLOCKS = 5, 5  # Actions per block, and blocks per plan.
LENGTH = BLOCK * BLOCKS


class Direct:
    """SADL's planner of that name, without a search. From the images of now and of the goal and the last 5 actions, the
    model gives 25 actions at once. All of them are played before it plans again."""

    def __init__(self, model: nn.Module):
        self.model = model
        _, actions, lengths = episodes()
        recorded = actions[np.arange(actions.shape[1]) < lengths[:, None] - 1].astype(np.float64)
        self.mean, self.std = recorded.mean(0), recorded.std(0)

    def start(self, bench: Benchmark) -> None:
        """At first, the last actions are those recorded before the task. As in SADL's `build_initial_history`, they are
        zeros where there are none: at the start of an episode, and for tasks that were not cut from one."""
        self.goal, frames = images(bench.target), bench.frame[:, None] + np.arange(-BLOCK, 0)
        recorded = episodes()[1][bench.source[:, None], np.maximum(frames, 0)]
        known = (bench.source[:, None] >= 0) & (frames >= 0)
        self.last = np.where(known[..., None], recorded, np.float32(0))  # (B, 5, 2), the newest at the end.

    def act(self, bench: Benchmark, active: np.ndarray, steps_left: int) -> np.ndarray:
        step = (bench.budget - steps_left) % LENGTH
        if step == 0:
            self.plans = np.zeros((len(active), LENGTH, 2), np.float32)
            for rows in batches(np.flatnonzero(active), frames=1, pairs=50):
                last = torch.from_numpy(((self.last[rows] - self.mean) / self.std).astype(np.float32))
                now = {
                    "pixels": images(bench.position[rows]),
                    "goal": self.goal[rows],
                    "action": last.flatten(1)[:, None],
                }
                self.plans[rows] = self.plan(now).numpy().reshape(-1, LENGTH, 2) * self.std + self.mean
        self.last = np.concatenate([self.last[:, 1:], self.plans[:, step, None]], 1)
        return self.plans[:, step]

    def plan(self, now: dict[str, torch.Tensor]) -> torch.Tensor:
        """(N, 5, 10) the next actions of N tasks, in blocks."""
        return self.model.get_action(now, horizon=BLOCKS)


class Guarded(Direct):
    """SADL's planner "Guarded A", a search around the plan of `Direct`. In each of three rounds, the model says how
    close to the goal 128 plans should lead: that of `Direct`, the best one so far, and others at random around the mean
    of the best 16. In the end, it plays the best one, or their mean if that should be better."""

    def __init__(self, model: nn.Module):
        super().__init__(model)
        self.rng = torch.Generator().manual_seed(0)

    @torch.inference_mode()
    def plan(self, now: dict[str, torch.Tensor]) -> torch.Tensor:
        direct = super().plan(now)
        best, mean, spread, task = direct, direct, torch.full_like(direct, 0.25), torch.arange(len(direct))
        for _ in range(3):
            noise = torch.randn(len(direct), 128, *direct.shape[1:], generator=self.rng)
            plans = mean[:, None] + spread[:, None] * noise
            plans[:, 0], plans[:, 1] = direct, best
            top = plans[task[:, None], self.cost(now, plans).topk(16, largest=False).indices]  # The best one first.
            best, mean, spread = top[:, 0], top.mean(1), top.std(1, unbiased=False).clamp(min=1e-4)
        last = torch.stack([best, mean], 1)
        return last[task, self.cost(now, last).argmin(1)]

    def cost(self, now: dict[str, torch.Tensor], plans: torch.Tensor) -> torch.Tensor:
        """(N, K, 5, 10) plans -> (N, K) how far from the goal each should end."""
        return self.model.get_cost(
            {k: x[:, None].expand(-1, plans.shape[1], *x.shape[1:]) for k, x in now.items()}, plans
        )


def images(positions: np.ndarray) -> torch.Tensor:
    """(N, 2) -> (N, 1, 3, 224, 224), in the units that SADL's models take."""
    mean, std = (torch.tensor(x).view(3, 1, 1) for x in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    return ((torch.from_numpy(render(positions)).permute(0, 3, 1, 2) / 255 - mean) / std)[:, None]


def load(path: Path) -> nn.Module:
    """A model as its config.yaml describes it. SADL's code has to be on the path."""
    from module import MLP, Embedder, IntentActionActor
    from shared_model import SharedJEPA

    size = {"hidden_size": 192, "num_hidden_layers": 12, "num_attention_heads": 3, "intermediate_size": 768}
    model = SharedJEPA(
        encoder=ViTModel(ViTConfig(**size, image_size=224, patch_size=14), add_pooling_layer=False),
        projector=MLP(192, 2048, 192, norm_fn=nn.BatchNorm1d),
        pred_proj=MLP(192, 2048, 192, norm_fn=nn.BatchNorm1d),
        predictor=nn.Identity(),  # The model builds its own.
        action_encoder=Embedder(input_dim=25, emb_dim=192),
        intent_actor=IntentActionActor(embed_dim=192, action_emb_dim=192, action_dim=25),
        encoder_sdpa_layers="all_flash",
        predictor_sdpa_backend="flash",
        downstream="transformer_mlp",
        task_action_dim=2 * BLOCK,
    )
    weights, names = torch.load(path, map_location="cpu", weights_only=True), model.state_dict()
    model.load_state_dict({name if name in names else old_name(name): x for name, x in weights.items()})
    return model.eval().requires_grad_(False)


def old_name(name: str) -> str:
    """What transformers 4 calls a weight of the image encoder. The models were saved with version 5."""
    for new, old in {
        "encoder.layers.": "encoder.encoder.layer.",
        "attention.q_proj": "attention.attention.query",
        "attention.k_proj": "attention.attention.key",
        "attention.v_proj": "attention.attention.value",
        "attention.o_proj": "attention.output.dense",
        "mlp.fc1": "intermediate.dense",
        "mlp.fc2": "output.dense",
    }.items():
        name = name.replace(new, old)
    return name


def main(code: Path, weights: Path) -> None:
    sys.path.append(str(code / "src" / "model"))
    worlds = {name: [wm_eval(name)[0]] for name in WM_EVAL}
    for protocol in ("moderate", "strict"):
        worlds[f"tworoom-{protocol}"] = [TwoRoom(seed, protocol=protocol) for seed in (0, 1, 42)]
    outcomes: dict[str, dict[str, str]] = {name: {} for name in worlds}
    for seed in SEEDS:
        model = load(weights / f"{seed}.pt")
        for planner, policy in {"Direct": Direct(model), "Guarded A": Guarded(model)}.items():
            for name, benches in worlds.items():
                solved = np.concatenate([rollout(bench, policy) for bench in benches])
                # Named as in scores/clear-lewm-v1.json.
                outcomes[name][f"SADL+INTACT joint, training seed {seed}, {planner}"] = "".join(
                    "01"[int(s)] for s in solved
                )
                print(f"{seed}, {planner}, {name}: {solved.sum()} of {len(solved)}", flush=True)
    data = {
        "source": "Made by tests/make_intact.py with the INTACT models that SADL trained on all four worlds, "
        "https://huggingface.co/DavidSunok/SADL/tree/d44b6a05eeebe8e6c3440f038cb549b058c8c156/checkpoints/intact/"
        "four_task, and with its code, https://github.com/zju3dv/SADL/tree/dc19e23. Both are under the MIT licence.",
        "outcomes": outcomes,  # By tasks and model, 1 or 0 for each task.
    }
    Path(__file__).with_name("intact.json").write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
