"""Mini AN4 enhancement dataset backed by the shared AN4 manifests."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from egs3.mini_an4.esp2_enh.dataset.builder import MiniAn4Builder
from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field
from espnet3.utils.config_utils import load_config_with_defaults

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CONFIG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)
_DATASET_CFG = _CONFIG["dataset"]
_BUILDER_CFG = _CONFIG["builder"]

_SPLIT_MANIFEST_PATHS: dict[str, str] = {
    str(split): str(relpath)
    for split, relpath in _DATASET_CFG["split_manifest_paths"].items()
}


@dataclass(frozen=True)
class ManifestEntry:
    """One manifest row: utterance id, wav path, and transcript text."""

    utt_id: str
    wav_path: Path
    text: str


def _read_manifest(manifest_path: Path) -> list[ManifestEntry]:
    """Read ``utt_id<TAB>wav_path<TAB>text`` lines as manifest entries."""
    entries: list[ManifestEntry] = []

    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            utt_id, wav_path, text = line.split("\t", maxsplit=2)
            entries.append(
                ManifestEntry(
                    utt_id=utt_id,
                    wav_path=Path(wav_path),
                    text=text,
                )
            )

    if not entries:
        raise RuntimeError(f"Manifest is empty: {manifest_path}")

    return entries


class MiniAn4EnhDataset(BaseDataset):
    """Mini AN4 enh dataset returning ``speech_mix`` and ``speech_ref1``.

    Like egs2/mini_an4/enh1 without a preprocessor, mix and ref are the same
    clean waveform. That is enough for a CI smoke train/infer/measure loop.
    """

    fields = (Field("speech_mix", "audio"), Field("speech_ref1", "audio"))

    def __init__(
        self,
        split: str,
        recipe_dir: str | Path | None = None,
        inference: bool = False,
        **_kwargs,
    ) -> None:
        """Load the split's noisy/clean pairs from the recipe's data directory."""
        self.split = split
        self.inference = inference
        recipe_root = (
            Path(recipe_dir).resolve()
            if recipe_dir is not None
            else Path(__file__).resolve().parents[1]
        )
        self.dataset_dir = recipe_root / _BUILDER_CFG["data_path"]

        if split not in _SPLIT_MANIFEST_PATHS:
            known = ", ".join(sorted(_SPLIT_MANIFEST_PATHS))
            raise ValueError(f"Unknown split '{split}'. Expected one of: {known}")

        # The create_dataset stage (BaseSystem.create_dataset) prepares the
        # source and builds the manifests; building it here instead would let
        # concurrent DataLoader workers race to build it at once.
        if not MiniAn4Builder().is_built(recipe_dir=recipe_root):
            raise RuntimeError(
                "mini_an4 dataset is not built yet. Run --stages create_dataset "
                "first."
            )

        manifest_path = self.dataset_dir / _SPLIT_MANIFEST_PATHS[split]
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

        self._entries = _read_manifest(manifest_path)

    def __len__(self) -> int:
        """Return the number of examples in the split."""
        return len(self._entries)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return the example at the given index as a training sample."""
        entry = self._entries[int(idx)]
        array, _sr = sf.read(str(entry.wav_path))
        speech = np.asarray(array, dtype=np.float32)
        # Identity mix/ref matches egs2 mini_an4 enh1 without preprocessor.
        # Keep only array fields: CommonCollateFn cannot pad string metadata,
        # and utterance ids come from CombinedDataset when collating.
        return {
            "speech_mix": speech,
            "speech_ref1": speech.copy(),
        }
