"""The main path of the RL core on CPU: reward, GRPO advantage, one update."""

import runpy
import sys

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from espnet2.rl.batch import collate_rollouts
from espnet2.rl.config import ESPnetRLConfig
from espnet2.rl.rewards import get_reward
from espnet2.rl.types import TokenScores

VOCAB = 3


class TinyPolicy(nn.Module):
    """One logit vector, scaled per prompt: enough to take a real gradient."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.1, -0.2, 0.04]))

    def checkpoint_state_dict(self):
        return self.state_dict()

    def forward(self, batch, *, score_raw=False):
        scale = torch.tensor([s["scale"] for s in batch.non_tensor_batch["source"]])
        logp = F.log_softmax(scale[:, None] * self.weight, -1)
        logp = logp[:, None].expand(-1, batch.batch["responses"].shape[1], -1)
        picked = logp.gather(-1, batch.batch["responses"].unsqueeze(-1)).squeeze(-1)
        mask = batch.batch["response_mask"]
        entropy = -(logp.exp() * logp).sum(-1)
        return TokenScores(picked * mask, entropy * mask, mask)


def first_token_is_odd(source, generation):
    """A recipe-supplied reward, named as module:callable."""
    return float(generation["token_ids"][0] % 2)


def config(tmp_path):
    return ESPnetRLConfig(
        device="cpu",
        reference_device="cpu",
        optimizer_device="cpu",
        dtype="float32",
        prompts_per_step=2,
        group_size=2,
        micro_batch_size=2,
        learning_rate=1e-2,
        steps=10,
        output_dir=str(tmp_path),
        reward_function=f"{__name__}:first_token_is_odd",
        adapter_factory="unused:factory",
        exporter="unused:exporter",
        sglang_engine="unused:Engine",
    )


def rollout_batch():
    sources = [{"id": "a", "scale": 1.0}, {"id": "b", "scale": 0.5}]
    generations = [
        dict(source_id=s["id"], prompt_token_ids=[0], token_ids=tokens)
        for s in sources
        for tokens in ([1, 2], [2, 0, 1])
    ]
    for generation in generations:
        generation["log_probs"] = [-1.0] * len(generation["token_ids"])
    batch = collate_rollouts(sources, generations, 2)
    with torch.no_grad():
        batch.batch["rollout_log_probs"] = TinyPolicy()(batch).log_probs
    return batch


def test_wer_is_the_default_reward():
    reward = get_reward()
    source = {"mode": "", "reference": "the cat sat down"}
    assert reward(source, {"text": "The cat sat down."}) == 0
    assert reward(source, {"text": "the dog sat down"}) == pytest.approx(-0.25)


def test_grpo_advantage_is_centered_within_each_group():
    pytest.importorskip("miles")
    from espnet2.rl.trainer.algorithms import compute_grpo_outcome_advantage

    mask = torch.ones(4, 2)
    rewards = torch.zeros(4, 2)
    rewards[:, -1] = torch.tensor([1.0, 0.0, 3.0, 3.0])
    advantages, _ = compute_grpo_outcome_advantage(rewards, mask, ["a", "a", "b", "b"])
    per_answer = advantages[:, 0]
    assert per_answer[0] > 0 > per_answer[1]
    assert per_answer[:2].sum() == pytest.approx(0, abs=1e-6)
    assert per_answer[2:].abs().max() == pytest.approx(0, abs=1e-6)


def test_one_grpo_update_scores_rewards_and_moves_the_policy(tmp_path):
    pytest.importorskip("miles")
    from espnet2.rl.trainer.learner import NativeGRPOTrainer

    trainer = NativeGRPOTrainer(TinyPolicy(), config(tmp_path))
    before = trainer.policy.weight.detach().clone()
    metrics = trainer.train_batch(rollout_batch(), 0)
    assert metrics["reward/mean"] == pytest.approx(0.5)
    assert all(
        torch.isfinite(torch.tensor(float(v)))
        for v in metrics.values()
        if isinstance(v, (int, float))
    )
    assert not torch.equal(trainer.policy.weight, before)
    assert trainer.completed_updates == 1


def test_the_command_line_requires_a_config(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["espnet2.bin.rl_train"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("espnet2.bin.rl_train", run_name="__main__")
    assert exit_info.value.code == 2
