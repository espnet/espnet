"""Training callbacks for speaker verification."""

import logging
import math
from pathlib import Path

import torch
import torch.distributed as dist
from lightning.pytorch.callbacks import Callback

from espnet3.systems.esp2_spk.metrics.eer import EER
from espnet3.systems.esp2_spk.metrics.min_dcf import MinDCF

logger = logging.getLogger(__name__)


def _gather_states(state):
    """Return every rank's metric state, or just ``[state]`` without DDP."""
    if not (dist.is_available() and dist.is_initialized()):
        return [state]
    states = [None] * dist.get_world_size()
    dist.all_gather_object(states, state)
    return states


class SpeakerVerificationScoring(Callback):
    """Turn one epoch of validation trial scores into EER and minDCF.

    :class:`espnet3.systems.esp2_spk.src.espnet_model.ESPnetSpeakerVerificationModel`
    adds a similarity score and a target/nontarget label for every trial it
    sees during validation to its ``trial_metric``, a
    :class:`espnet3.systems.esp2_spk.metrics.trials.TrialBase`. This callback
    gathers that state from every rank, scores it with the same
    :class:`~espnet3.systems.esp2_spk.metrics.eer.EER` and
    :class:`~espnet3.systems.esp2_spk.metrics.min_dcf.MinDCF` classes the
    ``measure`` stage uses, and logs ``valid/eer`` and ``valid/mindcf``, so
    that ``best_model_criterion`` can select checkpoints on open-set
    verification performance instead of closed-set classification loss.

    Args:
        p_target: Prior probability of a target trial used by minDCF.
        c_miss: Cost of a missed detection used by minDCF.
        c_fa: Cost of a false alarm used by minDCF.

    Examples:
        Enable it from a training config:

        ```yaml
        trainer:
          callbacks:
            - _target_: >-
                espnet3.systems.esp2_spk.src.callbacks.SpeakerVerificationScoring

        best_model_criterion:
          - - valid/eer
            - 3
            - min
        ```
    """

    def __init__(
        self,
        p_target: float = 0.05,
        c_miss: float = 1.0,
        c_fa: float = 1.0,
    ) -> None:
        """Initialize the callback with the minDCF operating point."""
        self.eer = EER()
        self.min_dcf = MinDCF(p_target=p_target, c_miss=c_miss, c_fa=c_fa)

    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        """Drop trial scores left over from a previous validation run."""
        pl_module.model.trial_metric.reset()

    def on_validation_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Score the collected trials once the last validation batch is done.

        The reduction runs here rather than in ``on_validation_epoch_end``
        because callbacks configured by a recipe are appended after the default
        ESPnet3 callbacks, and ``MetricsLogger`` prints its validation summary
        from that hook. Logging on the final batch keeps ``valid/eer`` in
        ``trainer.callback_metrics`` in time for that summary line.
        """
        num_batches = trainer.num_val_batches
        if isinstance(num_batches, (list, tuple)):
            num_batches = num_batches[dataloader_idx]
        if not math.isfinite(num_batches) or batch_idx + 1 < num_batches:
            return
        self.score_epoch(pl_module)

    def score_epoch(self, pl_module) -> None:
        """Gather the trials of every rank and log the metrics.

        The gather is a collective, so every rank calls it, including a rank
        that saw no trial batch and contributes empty lists. The model's
        metric is reset afterwards so the next epoch starts clean.

        Args:
            pl_module: LightningModule wrapping the speaker model.
        """
        trial_metric = pl_module.model.trial_metric
        merged = self.eer.merge_states(_gather_states(trial_metric.state()))
        trial_metric.reset()

        # The sanity-check run only sees a couple of batches, which may not
        # contain both target and nontarget trials.
        if len(set(merged["labels"])) < 2:
            logger.info(
                "Skipping verification scoring: %d trial(s) of a single class.",
                len(merged["labels"]),
            )
            return

        self.eer.load_state(merged)
        self.min_dcf.load_state(merged)
        metrics = {
            "valid/eer": self.eer.compute()["EER"],
            "valid/mindcf": self.min_dcf.compute()["minDCF"],
        }
        self.eer.reset()
        self.min_dcf.reset()
        pl_module.log_dict(
            {k: torch.tensor(v) for k, v in metrics.items()},
            prog_bar=True,
            logger=True,
            sync_dist=False,
        )


class SaveFinalWeights(Callback):
    """Save the model weights at the end of training as a plain state dict.

    ESPnet2 speaker recipes publish the weights of the last epoch
    (``40epoch.pth`` for VoxCeleb RawNet3) rather than an average of the best
    validation checkpoints: with a cosine schedule that restarts the learning
    rate, the best validation epochs come from different cycles, and averaging
    across cycles hurts. The Lightning ``last.ckpt`` holds the same weights but
    also the optimizer state, and ``pack_model`` does not ship it, so this
    writes a weights-only copy that the inference config and ``pack_model``
    can point at. Keys follow the averaged ``*.ave_*best.pth`` files.

    Args:
        output_dir: Directory to write to, normally ``${exp_dir}``.
        filename: Name of the file written there.

    Examples:
        ```yaml
        trainer:
          callbacks:
            - _target_: espnet3.systems.esp2_spk.src.callbacks.SaveFinalWeights
              output_dir: ${exp_dir}
        ```
    """

    def __init__(self, output_dir, filename: str = "last.pth") -> None:
        """Remember where to write the final weights."""
        self.output_dir = output_dir
        self.filename = filename

    def on_train_end(self, trainer, pl_module) -> None:
        """Write the weights from rank 0 once ``fit`` has finished."""
        if not trainer.is_global_zero:
            return
        path = Path(self.output_dir) / self.filename
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().cpu() for k, v in pl_module.state_dict().items()}
        torch.save(state, path)
        logger.info("Saved final weights (epoch %d) to %s", trainer.current_epoch, path)
