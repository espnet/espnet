"""Per-step learning-rate schedules of published ASR recipes."""

from __future__ import annotations

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


class EdenLR(LRScheduler):
    """Eden schedule of icefall, used with ScaledAdam.

    The optimizer's learning rate is multiplied by
    ``((step² + lr_batches²) / lr_batches²)^-0.25 *
    ((epoch² + lr_epochs²) / lr_epochs²)^-0.25`` and by a linear warmup from
    ``warmup_start`` to 1, where ``epoch = step // steps_per_epoch``. Formula from
    ``Eden`` in icefall's ``zipformer/optim.py`` (Apache-2.0, commit bd32d39).

    Args:
        optimizer: Optimizer to schedule.
        steps_per_epoch: Optimizer steps of one epoch; it depends on the data,
            the batch settings and the number of GPUs.
        lr_batches: Steps after which the rate starts to drop noticeably.
        lr_epochs: Epochs after which the rate starts to drop noticeably.
        warmup_steps: Warmup length in steps.
        warmup_start: Warmup factor at step 0.

    Examples:
        >>> import torch
        >>> opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
        >>> sched = EdenLR(opt, steps_per_epoch=10, warmup_start=0.1)
        >>> round(opt.param_groups[0]["lr"], 3)
        0.1
    """

    def __init__(
        self,
        optimizer: Optimizer,
        steps_per_epoch: int,
        lr_batches: float = 7500.0,
        lr_epochs: float = 3.5,
        warmup_steps: float = 500.0,
        warmup_start: float = 0.5,
    ):
        """Store the settings; see the class docstring."""
        if steps_per_epoch < 1:
            raise ValueError(f"steps_per_epoch must be positive: {steps_per_epoch}")
        self.steps_per_epoch = steps_per_epoch
        self.lr_batches = lr_batches
        self.lr_epochs = lr_epochs
        self.warmup_steps = warmup_steps
        self.warmup_start = warmup_start
        super().__init__(optimizer)

    def get_lr(self):
        """Return the learning rate of each parameter group at the current step.

        Returns:
            One learning rate per parameter group.

        Examples:
            >>> import torch
            >>> opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
            >>> EdenLR(opt, steps_per_epoch=10).get_lr()
            [0.5]
        """
        step = self.last_epoch
        epoch = step // self.steps_per_epoch
        factor = (1 + (step / self.lr_batches) ** 2) ** -0.25
        factor *= (1 + (epoch / self.lr_epochs) ** 2) ** -0.25
        if step < self.warmup_steps:
            ratio = step / self.warmup_steps
            factor *= self.warmup_start + (1 - self.warmup_start) * ratio
        return [base * factor for base in self.base_lrs]
