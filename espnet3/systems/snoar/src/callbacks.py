"""Lightning callback that advances the SNOAR teacher."""

from __future__ import annotations

import lightning.pytorch as pl


class TeacherEMACallback(pl.Callback):
    """Call ``SNOARModel.update_teacher`` once after every optimizer step.

    The step is detected through ``trainer.global_step``, so gradient
    accumulation and skipped (non-finite) batches do not move the teacher.

    How this differs from
    :class:`espnet3.components.callbacks.ema.EMACallback`: that callback keeps
    an EMA copy of the whole model on the main rank only, outside the model,
    swaps it in for validation and testing (broadcasting it to the other
    ranks), and stores it under ``ema_model_state_dict`` in the checkpoint;
    training forward passes never see it. In SNOAR the EMA network is the
    teacher, which the training loss itself needs: ``SNOARModel`` holds it as
    a submodule (``model.teacher``) and every rank runs it in each training
    step to produce pseudo-labels. This callback therefore keeps no weights
    of its own. It calls ``update_teacher`` on every rank, so each rank's
    teacher follows its DDP-synchronized student identically, and the
    teacher is saved and restored with the model's own ``state_dict``. The
    decay is the model's ``ema_decay``, and the validation diagnostics and
    the export read the teacher through ``SNOARModel.get_inference_net``
    rather than through a weight swap.

    The SNOAR training configs add it under ``trainer.callbacks``:

    .. code-block:: yaml

        trainer:
          callbacks:
            - _target_: espnet3.systems.snoar.src.callbacks.TeacherEMACallback
    """

    def __init__(self) -> None:
        """Initialize the step tracker."""
        super().__init__()
        self._last_step = None

    def on_train_start(self, trainer, pl_module):
        """Remember the step training (re)starts from."""
        self._last_step = trainer.global_step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Update the teacher when an optimizer step has just been taken.

        Args:
            trainer: The Lightning trainer.
            pl_module: The Lightning module; its ``model`` (or the module
                itself) must have ``update_teacher``.
            outputs: Outputs of the training step (unused).
            batch: The batch (unused).
            batch_idx: Index of the batch (unused).

        Raises:
            TypeError: If the model has no ``update_teacher``.
        """
        step = trainer.global_step
        if self._last_step is None:
            self._last_step = step
        if step == self._last_step:
            return
        model = getattr(pl_module, "model", pl_module)
        if not hasattr(model, "update_teacher"):
            raise TypeError(
                "TeacherEMACallback needs a model with update_teacher() "
                "(espnet3.systems.snoar.src.model.SNOARModel)"
            )
        for _ in range(step - self._last_step):
            model.update_teacher()
        self._last_step = step
