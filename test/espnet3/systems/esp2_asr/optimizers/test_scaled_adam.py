import copy

import pytest
import torch

from espnet3.systems.esp2_asr.src.optimizers.scaled_adam import ScaledAdam


def _model():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1)
    )


def _train(model, optimizer, steps):
    x = torch.linspace(-1, 1, 32).reshape(8, 4)
    target = x.sum(dim=1, keepdim=True)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = (model(x) - target).pow(2).mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


@pytest.mark.parametrize("named", [False, True])
def test_scaled_adam_reduces_the_loss(named):
    model = _model()
    params = model.named_parameters() if named else model.parameters()
    optimizer = ScaledAdam(list(params), lr=0.05, clipping_scale=2.0)
    losses = _train(model, optimizer, 50)
    assert losses[-1] < losses[0] / 2


def test_scaled_adam_resumes_from_its_state_dict():
    model = _model()
    optimizer = ScaledAdam(model.parameters(), lr=0.05)
    _train(model, optimizer, 3)
    resumed_model = _model()
    resumed_model.load_state_dict(model.state_dict())
    resumed = ScaledAdam(resumed_model.parameters(), lr=0.05)
    resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))

    assert _train(resumed_model, resumed, 3) == pytest.approx(
        _train(model, optimizer, 3)
    )


def test_scaled_adam_accepts_the_template_zero_weight_decay():
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = ScaledAdam([parameter], lr=0.045, weight_decay=0.0)
    assert optimizer.param_groups[0]["lr"] == 0.045


def test_scaled_adam_rejects_weight_decay():
    with pytest.raises(ValueError, match="weight_decay"):
        ScaledAdam([torch.nn.Parameter(torch.zeros(1))], weight_decay=0.1)
