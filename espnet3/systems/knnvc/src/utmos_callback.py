"""Score the validation waveforms of the vocoder with UTMOS during training.

The vocoder's validation loop already synthesizes every validation utterance to
compute the mel loss. :class:`UTMOSValidationCallback` reuses those waveforms:
it records them as they are generated, scores them with VERSA's UTMOS once the
validation epoch ends, and logs the mean as ``valid/utmos``. Nothing is
synthesized twice.

Because ``valid/utmos`` is an ordinary logged value, the stock checkpoint
machinery can select on it. With ``best_model_criterion`` naming
``valid/utmos``, ESPnet3 keeps the top-K checkpoints by UTMOS and writes their
average as ``valid.utmos.ave_<K>best.pth``.

Scoring costs a few tens of seconds per validation epoch on a GPU, so validate
every 50 to 100 epochs (``trainer.check_val_every_n_epoch``) rather than every
epoch. VERSA is not on PyPI; install it with ``tools/installers/install_versa.sh``.
"""

from __future__ import annotations

import importlib.util
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence

import soundfile as sf
import torch
from lightning.pytorch.callbacks import Callback

from espnet3.components.metrics.versa import VersaMetric

logger = logging.getLogger(__name__)

# VERSA's UTMOS predictor, the one used throughout the kNN-VC recipe.
_UTMOS_SCORE_CONFIG = [
    {
        "name": "pseudo_mos",
        "predictor_types": ["utmos"],
        "predictor_args": {"utmos": {"fs": 16000}},
    }
]


def _versa_installed() -> bool:
    """Tell whether the ``versa`` package can be imported."""
    return importlib.util.find_spec("versa") is not None


class UTMOSValidationCallback(Callback):
    """Log ``valid/utmos``, the mean UTMOS of the validation resynthesis.

    Add it to ``trainer.callbacks`` in the training config and point
    ``best_model_criterion`` at the logged name::

        trainer:
          callbacks:
            - _target_: espnet3.systems.knnvc.src.utmos_callback.UTMOSValidationCallback
          check_val_every_n_epoch: 100
        best_model_criterion:
          - [valid/utmos, 3, max]

    The validation set must use ``batch_size: 1`` (whole utterances, as in the
    official kNN-VC validation loop). It is not a limit of the generator, which
    is fully convolutional, but of the surrounding code: ``KNNVCVocoderModel``
    ignores ``feats_lengths`` / ``speech_lengths``, so zero-padding several
    utterances into one batch would put the padding into the mel loss and make
    it incomparable with the official protocol, and this callback writes each
    waveform unpadded. Batching would need length-sorted batches and each
    output (and the mel loss) cut to its own length; at about two minutes per
    validation epoch it has not been worth that.

    Args:
        name: Metric name to log (``valid/utmos`` by default).
        score_config: VERSA score config; defaults to the UTMOS predictor.
        output_key: Key of the VERSA result to log.
        sample_rate: Sample rate the waveforms are written and scored at.
        use_gpu: Run the VERSA scorer on the GPU.
        work_dir: Where to write the waveforms of one validation epoch. A
            temporary directory (removed afterwards) when ``None``.

    Raises:
        ImportError: At the start of training, if ``versa`` is not installed.
            Failing there, rather than at the first validation epoch, saves
            the hours of training before it.
        NotImplementedError: When training runs on more than one process.

    Examples:
        >>> callback = UTMOSValidationCallback()
        >>> callback.name
        'valid/utmos'
    """

    def __init__(
        self,
        name: str = "valid/utmos",
        score_config: Optional[Sequence[Any]] = None,
        output_key: str = "utmos",
        sample_rate: int = 16000,
        use_gpu: bool = True,
        work_dir: Optional[str] = None,
    ) -> None:
        """Store the scoring settings; nothing is loaded until training starts."""
        super().__init__()
        self.name = name
        self.score_config = (
            list(score_config) if score_config is not None else _UTMOS_SCORE_CONFIG
        )
        self.output_key = output_key
        self.sample_rate = int(sample_rate)
        self.use_gpu = bool(use_gpu)
        self.work_dir = work_dir
        self._epoch_dir: Optional[Path] = None
        self._owns_epoch_dir = False
        self._hook = None
        self._generated: Optional[torch.Tensor] = None
        self._pred_paths: list[str] = []
        self._ref_paths: list[str] = []

    def on_fit_start(self, trainer, pl_module) -> None:
        """Fail before training if the scorer cannot run."""
        if not _versa_installed():
            raise ImportError(
                "UTMOSValidationCallback needs VERSA, which is not on PyPI. Install "
                "it into this environment with tools/installers/install_versa.sh."
            )
        if trainer.world_size > 1:
            raise NotImplementedError(
                "UTMOSValidationCallback scores one process's validation set; "
                "gathering the waveforms of several processes is not implemented."
            )

    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        """Start recording the generator's output for this validation epoch."""
        if trainer.sanity_checking:
            return
        if self.work_dir is not None:
            self._epoch_dir = Path(self.work_dir)
            self._epoch_dir.mkdir(parents=True, exist_ok=True)
            self._owns_epoch_dir = False
        else:
            self._epoch_dir = Path(tempfile.mkdtemp(prefix="knnvc_utmos_"))
            self._owns_epoch_dir = True
        self._pred_paths, self._ref_paths = [], []
        self._generated = None
        self._hook = pl_module.model.generator.register_forward_hook(self._record)

    def _record(self, _module, _inputs, output) -> None:
        """Keep the generator's last output until the batch ends."""
        self._generated = output.detach().float().cpu()

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ) -> None:
        """Write the batch's generated waveform and its reference."""
        if self._hook is None:
            return
        generated, self._generated = self._generated, None
        if generated is None:
            raise RuntimeError("the generator was not called during validation")
        target = batch[1]["speech"].detach().float().cpu()
        if generated.size(0) != 1:
            raise ValueError(
                "UTMOSValidationCallback scores whole utterances: set "
                "`dataloader.valid.batch_size: 1`."
            )
        n_samples = min(generated.size(-1), target.size(-1))
        stem = f"{len(self._pred_paths):06d}"
        pred = self._epoch_dir / f"{stem}_pred.wav"
        ref = self._epoch_dir / f"{stem}_ref.wav"
        sf.write(pred, generated[0, 0, :n_samples].numpy(), self.sample_rate)
        sf.write(ref, target[0, :n_samples].numpy(), self.sample_rate)
        self._pred_paths.append(str(pred))
        self._ref_paths.append(str(ref))

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        """Score the recorded waveforms and log the mean UTMOS."""
        if self._hook is None:
            return
        self._hook.remove()
        self._hook = None
        try:
            metric = VersaMetric(
                score_config=self.score_config,
                outputs=[self.output_key],
                use_gpu=self.use_gpu and torch.cuda.is_available(),
            )
            metric.update(wav=self._pred_paths, ref=self._ref_paths)
            score = metric.compute()[self.output_key]
        finally:
            if self._owns_epoch_dir:
                shutil.rmtree(self._epoch_dir, ignore_errors=True)
        logger.info(
            "%s = %.4f over %d utterances (epoch %d)",
            self.name,
            score,
            len(self._pred_paths),
            trainer.current_epoch,
        )
        pl_module.log(self.name, torch.tensor(score), on_epoch=True, logger=True)
