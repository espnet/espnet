"""Mini AN4 audio with optional BEATs targets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from egs3.mini_an4.esp2_beats.dataset.builder import _CFG, _DATASET_CFG
from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field
from espnet3.systems.esp2_beats.src.target_reader import BeatsTargetReader


class MiniAn4BeatsDataset(BaseDataset):
    """Mini AN4 waveforms for BEATs pre-training, ignoring transcripts.

    Samples contain ``speech`` (``audio``: ``float32`` waveform
    ``(num_samples,)`` at 16 kHz) and, when ``target_path`` is given,
    ``target`` (``text``: space-separated token ids read from an index-keyed
    ``target.scp`` written by the ``infer`` stage). ``fields`` is set per
    instance, because ``target`` is only declared with ``target_path``. This
    recipe has no fbank mode.

    The dataset only reads the manifests that the ``create_dataset`` stage
    writes with this recipe's ``MiniAn4Builder``; it never builds them.

    Args:
        split: ``train``, ``valid``, or ``test``.
        recipe_dir: Recipe root that holds the built ``data`` directory.
            Defaults to this recipe directory.
        target_path: Optional index-keyed ``target.scp`` for the same split.

    Raises:
        ValueError: If ``split`` is unknown.
        FileNotFoundError: If the manifest of ``split`` does not exist; run
            the ``create_dataset`` stage first.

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
        """Read the manifest of one split and the optional targets."""
        recipe_root = (
            Path(recipe_dir).resolve()
            if recipe_dir is not None
            else Path(__file__).resolve().parents[1]
        )
        manifest_paths = _DATASET_CFG["split_manifest_paths"]
        if split not in manifest_paths:
            known = ", ".join(sorted(manifest_paths))
            raise ValueError(f"Unknown split '{split}'. Expected one of: {known}")
        manifest = recipe_root / _CFG["data_path"] / manifest_paths[split]
        if not manifest.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {manifest}. Run the create_dataset stage first."
            )
        # Manifest rows are `utt_id<TAB>wav_path<TAB>text`; only the path is used.
        self._wav_paths = [
            line.split("\t", maxsplit=2)[1]
            for line in manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not self._wav_paths:
            raise RuntimeError(f"Manifest is empty: {manifest}")
        self._targets = (
            BeatsTargetReader(target_path, num_items=len(self._wav_paths))
            if target_path is not None
            else None
        )
        self.fields = (Field("speech", "audio"),)
        if self._targets is not None:
            self.fields += (Field("target", "text"),)

    def __len__(self) -> int:
        """Return the number of utterances."""
        return len(self._wav_paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return ``{"speech": ...}`` plus ``"target"`` when targets are set."""
        array, _sr = sf.read(self._wav_paths[int(idx)])
        sample: dict[str, Any] = {"speech": np.asarray(array, dtype=np.float32)}
        if self._targets is not None:
            sample["target"] = self._targets[int(idx)]
        return sample
