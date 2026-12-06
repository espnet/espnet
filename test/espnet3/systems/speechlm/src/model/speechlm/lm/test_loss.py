"""Unit tests for `espnet3.systems.speechlm.src.model.speechlm.lm.loss`."""

import torch

from espnet3.systems.speechlm.src.model.speechlm.lm.loss import (
    memory_efficient_load_balancing_loss,
)


def test_load_balancing_loss_empty_and_uniform():
    assert memory_efficient_load_balancing_loss(None, num_experts=4).item() == 0.0
    assert memory_efficient_load_balancing_loss((), num_experts=4).item() == 0.0

    # Uniform router probabilities over 4 experts with top_k=2 -> loss = 2.0.
    zeros = (torch.zeros(8, 4, requires_grad=True),)
    loss = memory_efficient_load_balancing_loss(zeros, num_experts=4, top_k=2)
    assert loss.ndim == 0
    assert torch.isclose(loss, torch.tensor(2.0))
    loss.backward()
    assert zeros[0].grad is not None


def test_load_balancing_loss_penalizes_collapsed_routing():
    # All tokens routed to experts 0 and 1 out of 4 -> higher loss than uniform.
    skewed = torch.tensor([[10.0, 10.0, -10.0, -10.0]] * 6)
    uniform = torch.zeros(6, 4)
    loss_skewed = memory_efficient_load_balancing_loss(
        (skewed,), num_experts=4, top_k=2
    )
    loss_uniform = memory_efficient_load_balancing_loss(
        (uniform,), num_experts=4, top_k=2
    )
    assert loss_skewed > loss_uniform
