"""ESC-50 dataset implementation backed by TSV manifests."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from egs3.esc50.esp2_cls.dataset.builder import ESC50Builder, resolve_data_root
from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field
from espnet3.utils.config_utils import load_config_with_defaults

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CONFIG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)
_DATASET_CFG = _CONFIG["dataset"]

_SPLIT_MANIFEST_PATHS: dict[str, str] = {
    str(split): str(relpath)
    for split, relpath in _DATASET_CFG["split_manifest_paths"].items()
}


@dataclass(frozen=True)
class ManifestEntry:
    """One manifest row: utterance id, wav path, and sound class label."""

    utt_id: str
    wav_path: Path
    label: str


def _read_manifest(manifest_path: Path) -> list[ManifestEntry]:
    """Read ``utt_id<TAB>wav_path<TAB>label`` lines as manifest entries."""
    entries: list[ManifestEntry] = []

    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            utt_id, wav_path, label = line.split("\t", maxsplit=2)
            entries.append(
                ManifestEntry(
                    utt_id=utt_id,
                    wav_path=Path(wav_path),
                    label=label,
                )
            )

    if not entries:
        raise RuntimeError(f"Manifest is empty: {manifest_path}")

    return entries


class ESC50Dataset(BaseDataset):
    """ESC-50 dataset that returns ``{"speech", "label"}`` samples.

    The audio read here is what ``build`` wrote under the data root, so it is
    already 16 kHz mono and no resampling happens per sample.

    Args:
        split: One of ``train``, ``valid``, or ``test``.
        recipe_dir: Optional recipe root. When omitted, defaults to the
            current recipe directory inferred from this module.

    Raises:
        RuntimeError: If the dataset has not been built yet.
        ValueError: If ``split`` is unknown.
        FileNotFoundError: If the manifest for ``split`` does not exist.

    Examples:
        >>> dataset = ESC50Dataset(split="test")
        >>> sorted(dataset[0].keys())
        ['label', 'speech']
    """

    fields = (Field("speech", "audio"), Field("label", "text"))

    def __init__(self, split: str, recipe_dir: str | Path | None = None) -> None:
        """Load the split's examples from the recipe's data directory."""
        self.split = str(split)
        recipe_root = (
            Path(recipe_dir).resolve()
            if recipe_dir is not None
            else Path(__file__).resolve().parents[1]
        )
        self.data_dir = resolve_data_root(recipe_root)

        # The create_dataset stage (BaseSystem.create_dataset) prepares the
        # source and builds the manifests; building it here instead would let
        # concurrent DataLoader workers race to build it at once.
        if not ESC50Builder().is_built(recipe_dir=recipe_root):
            raise RuntimeError(
                "ESC-50 dataset is not built yet. Run --stages create_dataset first."
            )

        if self.split not in _SPLIT_MANIFEST_PATHS:
            known = ", ".join(sorted(_SPLIT_MANIFEST_PATHS))
            raise ValueError(f"Unknown split '{self.split}'. Expected one of: {known}")

        manifest_path = self.data_dir / _SPLIT_MANIFEST_PATHS[self.split]
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

        self._entries = _read_manifest(manifest_path)

    def __len__(self) -> int:
        """Return the number of clips in the split."""
        return len(self._entries)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Load the speech and label for one clip."""
        entry = self._entries[int(idx)]
        array, _sr = sf.read(str(entry.wav_path))
        return {
            "speech": np.asarray(array, dtype=np.float32),
            "label": entry.label,
        }
