"""AudioSet-2M dataset for BEATs pre-training."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from omniio import kaldi as kaldi_io

# Imported for its side effect: it registers the `fbank` kind declared below.
import espnet3.systems.esp2_beats.src.kinds  # noqa: F401
from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field
from espnet3.systems.esp2_beats.src.target_reader import BeatsTargetReader
from espnet3.utils.config_utils import load_config_with_defaults

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CONFIG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)
_DATASET_CFG = _CONFIG["dataset"]
_BUILDER_CFG = _CONFIG["builder"]

_KNOWN_SPLITS = {str(split) for split in _DATASET_CFG["supported_splits"]}


def _read_manifest(manifest_path: Path) -> tuple[list[str], list[str]]:
    """Read ``utt_id<TAB>audio_path<TAB>num_samples`` rows."""
    utt_ids: list[str] = []
    audio_paths: list[str] = []
    with manifest_path.open("r", encoding="utf-8") as reader:
        for line in reader:
            if not line.strip():
                continue
            utt_id, audio_path, _ = line.rstrip("\n").split("\t", maxsplit=2)
            utt_ids.append(utt_id)
            audio_paths.append(audio_path)
    if not utt_ids:
        raise RuntimeError(f"Manifest is empty: {manifest_path}")
    return utt_ids, audio_paths


class AudioSetDataset(BaseDataset):
    """AudioSet clips (and optional BEATs targets) in manifest order.

    The declared ``fields`` depend on the arguments, so they are set per
    instance:

    | ``feats_path`` | ``target_path`` | ``fields``                        |
    |---             |---              |---                                |
    | not given      | not given       | ``speech`` (``audio``)            |
    | not given      | given           | ``speech`` (``audio``), ``target``|
    | given          | not given       | ``speech`` (``fbank``)            |
    | given          | given           | ``speech`` (``fbank``), ``target``|

    - ``speech`` as ``audio``: ``float32`` waveform ``(num_samples,)`` in
      ``[-1, 1]`` at 16 kHz, read from the clip written by ``create_dataset``.
    - ``speech`` as ``fbank``: 128-bin fbank ``(num_frames, 128)`` read from
      ``feats_path`` (set ``waveform_input: false`` in the training config).
    - ``target`` (``text``): space-separated token ids for this item, only
      when ``target_path`` is given (encoder training). Tokenization and
      tokenizer training use datasets without targets.

    Args:
        split: ``train`` or ``eval``.
        recipe_dir: Recipe root holding ``data/manifest/<split>.tsv``. Defaults
            to this recipe directory.
        target_path: Index-keyed ``target.scp`` written by the ``infer`` stage
            for the same split.
        feats_path: Optional Kaldi ``feats.scp`` keyed by the manifest utterance
            ids, for example an egs2 ``dump/fbank/<split>/feats.scp``.

    Raises:
        ValueError: If ``split`` is unknown.
        FileNotFoundError: If the manifest is missing (run ``create_dataset``).
        KeyError: If ``feats_path`` lacks a manifest utterance id.

    Examples:
        Waveforms for tokenization, then fbank features with targets for
        encoder training:

        >>> dataset = AudioSetDataset("eval")  # doctest: +SKIP
        >>> [(f.name, f.kind) for f in dataset.fields]  # doctest: +SKIP
        [('speech', 'audio')]
        >>> dataset = AudioSetDataset(
        ...     "train",
        ...     target_path="exp/beats_iter0_base_as2m/targets/train/target.scp",
        ...     feats_path="dump/fbank/train/feats.scp",
        ... )  # doctest: +SKIP
        >>> [(f.name, f.kind) for f in dataset.fields]  # doctest: +SKIP
        [('speech', 'fbank'), ('target', 'text')]
        >>> dataset[0]["speech"].shape, dataset[0]["target"][:11]  # doctest: +SKIP
        ((998, 128), '886 468 468')
    """

    def __init__(
        self,
        split: str,
        recipe_dir: str | Path | None = None,
        target_path: str | Path | None = None,
        feats_path: str | Path | None = None,
    ) -> None:
        """Load the manifest, optional features index, and optional targets."""
        if split not in _KNOWN_SPLITS:
            known = ", ".join(sorted(_KNOWN_SPLITS))
            raise ValueError(f"Unknown split '{split}'. Expected one of: {known}")
        recipe_root = (
            Path(recipe_dir).resolve()
            if recipe_dir is not None
            else Path(__file__).resolve().parents[1]
        )
        data_root = recipe_root / _BUILDER_CFG["data_path"]
        manifest_path = data_root / _BUILDER_CFG["manifest_paths"][split]
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {manifest_path}. Run the create_dataset stage."
            )
        self.split = split
        self._utt_ids, self._audio_paths = _read_manifest(manifest_path)
        self._feats = None
        if feats_path is not None:
            self._feats = kaldi_io.load_scp(str(feats_path))
            missing = next((u for u in self._utt_ids if u not in self._feats), None)
            if missing is not None:
                raise KeyError(f"{feats_path} has no features for '{missing}'.")
        self._targets = (
            BeatsTargetReader(target_path, num_items=len(self._utt_ids))
            if target_path is not None
            else None
        )
        # Declared per instance: the kinds follow the arguments above.
        self.fields = (Field("speech", "audio" if self._feats is None else "fbank"),)
        if self._targets is not None:
            # The raw `target.scp` text; the preprocessor turns it into ids.
            self.fields += (Field("target", "text"),)

    def __len__(self) -> int:
        """Return the number of clips."""
        return len(self._utt_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return ``{"speech": ...}`` plus ``"target"`` when targets are set."""
        idx = int(idx)
        if self._feats is not None:
            speech = np.asarray(self._feats[self._utt_ids[idx]], dtype=np.float32)
        else:
            speech, _ = sf.read(self._audio_paths[idx], dtype="float32")
        sample = {"speech": speech}
        if self._targets is not None:
            sample["target"] = self._targets[idx]
        return sample
