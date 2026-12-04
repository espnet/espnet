"""Mini AN4 audio with optional BEATs targets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from egs3.mini_an4.esp2_asr.dataset.dataset import MiniAn4Dataset
from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field
from espnet3.systems.beats.src.target_reader import BeatsTargetReader


class MiniAn4BeatsDataset(BaseDataset):
    """Mini AN4 waveforms for BEATs pre-training, ignoring transcripts.

    Samples contain ``speech`` (``audio``: ``float32`` waveform
    ``(num_samples,)`` at 16 kHz) and, when ``target_path`` is given,
    ``target`` (``text``: space-separated token ids read from an index-keyed
    ``target.scp`` written by the ``infer`` stage). ``fields`` is set per
    instance, because ``target`` is only declared with ``target_path``. This
    recipe has no fbank mode.

    Args:
        split: ``train``, ``valid``, or ``test``.
        recipe_dir: Recipe root where the Mini AN4 archive is extracted and
            manifests are built. Defaults to this recipe directory.
        target_path: Optional index-keyed ``target.scp`` for the same split.

    Examples:
        >>> dataset = MiniAn4BeatsDataset("valid")  # doctest: +SKIP
        >>> [(f.name, f.kind) for f in dataset.fields]  # doctest: +SKIP
        [('speech', 'audio')]
    """

    def __init__(
        self,
        split: str,
        recipe_dir: str | Path | None = None,
        target_path: str | Path | None = None,
    ) -> None:
        """Load Mini AN4 and the optional targets."""
        if recipe_dir is None:
            recipe_dir = Path(__file__).resolve().parents[1]
        self._dataset = MiniAn4Dataset(split=split, recipe_dir=recipe_dir)
        self._targets = (
            BeatsTargetReader(target_path, num_items=len(self._dataset))
            if target_path is not None
            else None
        )
        self.fields = (Field("speech", "audio"),)
        if self._targets is not None:
            self.fields += (Field("target", "text"),)

    def __len__(self) -> int:
        """Return the number of utterances."""
        return len(self._dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return ``{"speech": ...}`` plus ``"target"`` when targets are set."""
        sample = {"speech": self._dataset[int(idx)]["speech"]}
        if self._targets is not None:
            sample["target"] = self._targets[int(idx)]
        return sample
