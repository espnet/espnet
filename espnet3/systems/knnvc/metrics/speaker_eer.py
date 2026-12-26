"""Speaker-similarity EER of converted speech, as in the kNN-VC paper.

Baas et al., "Voice Conversion With Just Nearest Neighbors" (Interspeech 2023),
section 4.3: a speaker verification model embeds utterances and the cosine
similarity of two embeddings says whether they come from one speaker. Every
converted utterance is scored against an enrollment utterance of its target
speaker (label 0). An equal number of "ground-truth" scores compares another
utterance of the target speaker with that enrollment utterance (label 1). The
EER over the combined scores is higher the harder it is to tell converted
speech from genuine speech of the target speaker, up to 50%.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import soundfile as sf

from espnet3.components.metrics.base_metric import BaseMetric
from espnet3.contract import Field
from espnet3.systems.esp2_spk.metrics.trials import compute_eer, score_statistics

logger = logging.getLogger(__name__)

_SAMPLE_RATE = 16000


class SpeakerEER(BaseMetric):
    """Equal error rate between converted and genuine speech of a speaker.

    Inputs, bound in ``metrics.yaml``::

        inputs:
          wav: wav                          # the converted audio
          enroll: dataset:target_reference  # target speaker, enrollment
          probe: dataset:target_probe       # target speaker, another utterance

    The enrollment and the probe should not be part of what the conversion
    was built from, which the recipe's ``conversion`` view guarantees.

    Args:
        model_tag: ESPnet-SPK model that embeds the utterances (needs
            ``espnet[spk]``: ``asteroid-filterbanks``).
        use_gpu: Embed on a GPU.

    Examples:
        >>> metric = SpeakerEER()
        >>> metric.update(wav=[converted], enroll=[enrollment], probe=[probe])
        >>> metric.compute()
        {'EER': 35.0}
    """

    inputs = (
        Field("wav", "audio"),
        Field("enroll", "audio"),
        Field("probe", "audio"),
    )
    outputs = (Field("EER", "number"),)

    def __init__(
        self, model_tag: str = "espnet/voxcelebs12_rawnet3", use_gpu: bool = False
    ) -> None:
        """Register the trial states; the model loads on first use."""
        super().__init__()
        self.model_tag = model_tag
        self.use_gpu = use_gpu
        self._model = None
        self.add_state("labels", [], "cat")
        self.add_state("scores", [], "cat")

    def _load_model(self):
        """Load the speaker embedding model."""
        from espnet2.bin.spk_inference import Speech2Embedding

        return Speech2Embedding.from_pretrained(
            model_tag=self.model_tag, device="cuda" if self.use_gpu else "cpu"
        )

    def _embed(self, wav) -> np.ndarray:
        """Return the L2-normalized embedding of a 16 kHz waveform."""
        if self._model is None:
            self._model = self._load_model()
        if isinstance(wav, (str, Path)):
            wav, rate = sf.read(str(wav), dtype="float32")
            if rate != _SAMPLE_RATE:
                raise ValueError(f"expected 16 kHz audio, got {rate} Hz")
        embedding = np.asarray(self._model(wav)).reshape(-1).astype(np.float64)
        return embedding / np.linalg.norm(embedding)

    def update(self, *, wav: Sequence, enroll: Sequence, probe: Sequence) -> None:
        """Add the trials of a batch of conversions.

        Args:
            wav: The converted audio, as 16 kHz waveforms or file paths.
            enroll: An enrollment utterance of each target speaker.
            probe: Another utterance of each target speaker.
        """
        for converted, enrollment, genuine in zip(wav, enroll, probe):
            reference = self._embed(enrollment)
            self.labels.extend((0, 1))
            self.scores.extend(
                (
                    float(self._embed(converted) @ reference),
                    float(self._embed(genuine) @ reference),
                )
            )

    def compute(self) -> Dict[str, float]:
        """Return ``{"EER": <percentage>}``."""
        return {"EER": round(compute_eer(self.scores, self.labels), 3)}

    def write_artifacts(self, test_dir: Path) -> None:
        """Write ``eer_score_distribution``: trial count, mean and std per class."""
        gt_mean, gt_std, conv_mean, conv_std = score_statistics(
            self.scores, self.labels
        )
        lines: List[str] = [
            f"n_trials {len(self.scores)}",
            f"genuine (label 1) {gt_mean:.4f} +- {gt_std:.4f}",
            f"converted (label 0) {conv_mean:.4f} +- {conv_std:.4f}",
        ]
        (test_dir / "eer_score_distribution").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
