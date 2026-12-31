"""Mini AN4 speaker verification dataset backed by Kaldi-style manifests."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field
from espnet3.utils.config_utils import load_config_with_defaults

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _DATASET_CFG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)[
        "dataset"
    ]

# An utterance for speaker classification, or a trial for verification.
_UTTERANCE_FIELDS = (Field("speech", "audio"), Field("spk_labels", "text"))
_TRIAL_FIELDS = (
    Field("speech", "audio"),
    Field("speech2", "audio"),
    Field("spk_labels", "text"),
)


def _read_scp(path: Path) -> dict[str, str]:
    """Read a two-column Kaldi file into a dict."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {path}. Run the create_dataset stage first."
        )
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            key, value = line.split(maxsplit=1)
            entries[key] = value.strip()
    return entries


class MiniAn4SPKDataset(BaseDataset):
    """Mini AN4 utterances, or verification trials over them.

    Without ``trials`` it yields ``{"speech", "spk_labels"}`` with the speaker
    name, which speaker classification training consumes. With ``trials`` it
    yields ``{"speech", "speech2", "spk_labels"}``, the two utterances of a
    trial and ``"1"`` for a target or ``"0"`` for a nontarget pair, which
    validation, ``infer`` and ``measure`` consume.

    Args:
        split: One of ``train``, ``test`` or ``all``.
        trials: Name of a trial list in the split's directory, such as
            ``all``. Leave unset for utterance mode.
        recipe_dir: Optional recipe root. Defaults to this recipe.

    Raises:
        ValueError: If ``split`` is unknown.
        FileNotFoundError: If the manifests have not been built yet.

    Examples:
        >>> sorted(MiniAn4SPKDataset(split="train")[0])
        ['speech', 'spk_labels']
        >>> sorted(MiniAn4SPKDataset(split="all", trials="all")[0])
        ['speech', 'speech2', 'spk_labels']
    """

    def __init__(
        self,
        split: str,
        trials: str | None = None,
        recipe_dir: str | Path | None = None,
    ) -> None:
        """Read the manifests of one split."""
        known = {str(s) for s in _DATASET_CFG["supported_splits"]}
        if split not in known:
            raise ValueError(
                f"Unknown split '{split}'. Expected one of: {', '.join(sorted(known))}"
            )
        recipe_root = (
            Path(recipe_dir).resolve()
            if recipe_dir is not None
            else Path(__file__).resolve().parents[1]
        )
        split_dir = recipe_root / str(_DATASET_CFG["data_path"]) / split
        self.wav_scp = _read_scp(split_dir / "wav.scp")
        self.trials = trials
        self.fields = _UTTERANCE_FIELDS if trials is None else _TRIAL_FIELDS
        if trials is None:
            self.utt2spk = _read_scp(split_dir / "utt2spk")
            self._items = sorted(self.wav_scp)
        else:
            path = split_dir / f"{trials}.trials"
            if not path.is_file():
                raise FileNotFoundError(
                    f"Trial list not found: {path}. Run the create_dataset stage "
                    "first."
                )
            self._items = [
                line.split()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

    def _read(self, utt_id: str) -> np.ndarray:
        """Read one utterance as a float32 waveform."""
        array, _sr = sf.read(self.wav_scp[utt_id], dtype="float32")
        return array

    def __len__(self) -> int:
        """Return the number of utterances, or of trials in trial mode."""
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return one utterance, or one trial pair in trial mode."""
        if self.trials is None:
            utt_id = self._items[int(idx)]
            return {"speech": self._read(utt_id), "spk_labels": self.utt2spk[utt_id]}
        label, utt1, utt2 = self._items[int(idx)]
        return {
            "speech": self._read(utt1),
            "speech2": self._read(utt2),
            "spk_labels": label,
        }
