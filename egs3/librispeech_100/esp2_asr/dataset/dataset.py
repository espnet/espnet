"""LibriSpeech 100h dataset implementation backed by raw corpus directories."""

from __future__ import annotations

import os
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from egs3.librispeech_100.esp2_asr.dataset.builder import (
    missing_required_splits,
    resolve_source_root,
)
from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field
from espnet3.utils.config_utils import load_config_with_defaults

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CONFIG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)
_DATASET_CFG = _CONFIG["dataset"]

_KNOWN_SPLITS = {str(split) for split in _DATASET_CFG["supported_splits"]}


@dataclass(frozen=True)
class LibriSpeechExample:
    """Internal index entry derived from a LibriSpeech transcript line."""

    utt_id: str
    audio_path: Path
    text: str


def _scan_split(split_dir: Path) -> list[LibriSpeechExample]:
    """Build an index for one split by reading transcript files."""
    examples: list[LibriSpeechExample] = []

    for root, _dirs, files in os.walk(split_dir):
        root_path = Path(root)
        for file_name in files:
            if not file_name.endswith(".trans.txt"):
                continue
            transcript_path = root_path / file_name
            with transcript_path.open("r", encoding="utf-8") as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line:
                        continue
                    utt_id, *words = line.split()
                    if not words:
                        continue
                    audio_path = root_path / f"{utt_id}.flac"
                    if not audio_path.is_file():
                        continue
                    examples.append(
                        LibriSpeechExample(
                            utt_id=utt_id,
                            audio_path=audio_path.resolve(),
                            text=" ".join(words),
                        )
                    )

    if not examples:
        raise RuntimeError(
            f"No transcript/audio pairs found under: {split_dir}. "
            "Check that the split is extracted and the path is correct."
        )
    return sorted(examples, key=lambda example: example.utt_id)


class LibriSpeech100Dataset(BaseDataset):
    """Torch dataset that reads LibriSpeech from the original directory layout.

    Args:
        split: LibriSpeech split directory name such as ``train-clean-100``.
        recipe_dir: Optional recipe root. When omitted, defaults to the current
            recipe directory inferred from this module.
        source_dir: Optional LibriSpeech parent/root override.

    Raises:
        ValueError: If ``split`` is unknown.
        FileNotFoundError: If the source root, a required split, or ``split``
            does not exist. Run the ``create_dataset`` stage to download it.
        RuntimeError: If no transcript/audio pairs are found for the split.

    Examples:
        >>> dataset = LibriSpeech100Dataset(split="train-clean-100")
        >>> sample = dataset[0]
        >>> sorted(sample.keys())
        ['speech', 'text']
    """

    fields = (Field("speech", "audio"), Field("text", "text"))

    def __init__(
        self,
        split: str,
        recipe_dir: str | Path | None = None,
        source_dir: str | Path | None = None,
    ) -> None:
        """Load the split's examples from the recipe's data directory."""
        self.split = str(split)
        if self.split not in _KNOWN_SPLITS:
            known = ", ".join(sorted(_KNOWN_SPLITS))
            raise ValueError(f"Unknown split '{self.split}'. Expected one of: {known}")

        recipe_root = (
            Path(recipe_dir).resolve()
            if recipe_dir is not None
            else Path(__file__).resolve().parents[1]
        )

        self.librispeech_root = resolve_source_root(
            recipe_root,
            source_dir=source_dir,
        )
        missing = missing_required_splits(self.librispeech_root)
        if missing:
            raise FileNotFoundError(
                f"LibriSpeech source at {self.librispeech_root} is missing split "
                f"directories: {', '.join(missing)}. Run the create_dataset stage "
                "first."
            )
        split_dir = self.librispeech_root / self.split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        self._examples = _scan_split(split_dir)

    def __len__(self) -> int:
        """Return the number of examples in the split."""
        return len(self._examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return the example at the given index as a training sample."""
        example = self._examples[int(idx)]
        array, _sr = sf.read(str(example.audio_path))
        return {
            "speech": np.asarray(array, dtype=np.float32),
            "text": example.text,
        }
