import torch

from espnet2.schedulers.exponential_decay_warmup import (
    ExponentialDecayWarmup,
)


def test_ExponentialDecayWarmup():
    linear = torch.nn.Linear(2, 2)
    opt = torch.optim.SGD(linear.parameters(), 0.1)
    sch = ExponentialDecayWarmup(
        opt,
        max_lr=0.1,
        min_lr=0.001,
        total_steps=100,
        warmup_steps=10,
        warm_from_zero=True,
    )
    lr = opt.param_groups[0]["lr"]

    opt.step()
    sch.step()
    lr2 = opt.param_groups[0]["lr"]
    assert lr != lr2


def test_exponential_decay_warmup_uses_max_lr_during_constant_warmup():
    optimizer = torch.optim.SGD(
        [
            {"params": [torch.nn.Parameter(torch.zeros(1))]},
            {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": 0.3},
        ],
        lr=0.2,
    )
    scheduler = ExponentialDecayWarmup(
        optimizer, max_lr=0.1, min_lr=0.01, total_steps=10, warmup_steps=3
    )

    optimizer.step()
    scheduler.step()

    assert [group["lr"] for group in optimizer.param_groups] == [0.1, 0.1]
