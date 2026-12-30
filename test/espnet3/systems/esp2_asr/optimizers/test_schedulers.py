import pytest
import torch

from espnet3.systems.esp2_asr.src.optimizers.schedulers import EdenLR


def _sgd():
    return torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)


def test_eden_warms_up_and_decays_by_step_and_epoch():
    optimizer = _sgd()
    scheduler = EdenLR(
        optimizer,
        steps_per_epoch=2,
        lr_batches=4,
        lr_epochs=1,
        warmup_steps=2,
        warmup_start=0.5,
    )
    rates = []
    for _ in range(3):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    by_step = (1 + (2 / 4) ** 2) ** -0.25
    assert rates == pytest.approx(
        [0.5, 0.75 * (1 + (1 / 4) ** 2) ** -0.25, by_step * 2**-0.25]
    )


def test_eden_rejects_an_empty_epoch():
    with pytest.raises(ValueError, match="steps_per_epoch"):
        EdenLR(_sgd(), steps_per_epoch=0)
