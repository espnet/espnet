"""Mini AN4 dataset backed by the TSV manifests this recipe's builder writes."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from egs3.mini_an4.transducer.dataset.builder import MiniAn4Builder
from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field
from espnet3.utils.config_utils import load_config_with_defaults

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CONFIG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)["builder"]


@dataclass(frozen=True)
class ManifestEntry:
    """One manifest row: utterance ID, WAV path and transcript."""

    utt_id: str
    wav_path: Path
    text: str


def read_manifest(manifest_path: Path) -> list[ManifestEntry]:
    """Return the ``utt_id<TAB>wav_path<TAB>text`` rows of a manifest."""
    entries = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        utt_id, wav_path, text = line.strip().split("\t", maxsplit=2)
        entries.append(ManifestEntry(utt_id, Path(wav_path), text))
    if not entries:
        raise RuntimeError(f"Manifest is empty: {manifest_path}")
    return entries


class MiniAn4Dataset(BaseDataset):
    """``{"speech", "text"}`` samples of one Mini AN4 split.

    Args:
        split: ``train``, ``valid`` or ``test``.
        recipe_dir: Recipe root; defaults to this recipe.
        data_path: Directory holding the manifests; defaults to the recipe's
            ``builder.data_path``.
    """

    fields = (Field("speech", "audio"), Field("text", "text"))

    def __init__(
        self,
        split: str,
        recipe_dir: str | Path | None = None,
        data_path: str | Path | None = None,
    ) -> None:
        """Read the split's manifest; ``create_dataset`` must have built it."""
        self.split = split
        recipe_root = (
            Path(recipe_dir).resolve()
            if recipe_dir is not None
            else Path(__file__).resolve().parents[1]
        )
        self.dataset_dir = (
            Path(data_path).resolve()
            if data_path is not None
            else recipe_root / _CONFIG["data_path"]
        )
        manifest_paths = _CONFIG["manifest_paths"]
        if split not in manifest_paths:
            known = ", ".join(sorted(manifest_paths))
            raise ValueError(f"Unknown split '{split}'. Expected one of: {known}")
        # Building here would let concurrent DataLoader workers race to build.
        if not MiniAn4Builder().is_built(recipe_dir=recipe_root, data_path=data_path):
            raise RuntimeError(
                "mini_an4 dataset is not built yet. Run --stages create_dataset first."
            )
        manifest_path = self.dataset_dir / manifest_paths[split]
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        self._entries = read_manifest(manifest_path)

    def __len__(self) -> int:
        """Return the number of utterances in the split."""
        return len(self._entries)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return the waveform and transcript of one utterance."""
        entry = self._entries[int(index)]
        array, _sample_rate = sf.read(str(entry.wav_path))
        return {"speech": np.asarray(array, dtype=np.float32), "text": entry.text}
