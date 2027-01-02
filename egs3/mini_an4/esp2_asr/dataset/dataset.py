"""Mini AN4 dataset implementation backed by TSV manifests."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from egs3.mini_an4.esp2_asr.dataset.builder import MiniAn4Builder
from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field
from espnet3.utils.config_utils import load_config_with_defaults

# ---------------------------------------------------------------------------
# Module-level config loading
# ---------------------------------------------------------------------------

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CONFIG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)
_DATASET_CFG = _CONFIG["dataset"]
_BUILDER_CFG = _CONFIG["builder"]

_SPLIT_MANIFEST_PATHS: dict[str, str] = {
    str(split): str(relpath)
    for split, relpath in _DATASET_CFG["split_manifest_paths"].items()
}


# ---------------------------------------------------------------------------
# Internal data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ManifestEntry:
    """One manifest row: utterance id, wav path, and transcript text."""

    utt_id: str
    wav_path: Path
    text: str


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Public dataset class
# ---------------------------------------------------------------------------


class MiniAn4Dataset(BaseDataset):
    """Mini AN4 dataset that returns ``{"speech", "text"}`` samples.

    Each sibling recipe supplies its builder, data directory, and split
    manifest paths from its own config.

    Examples:
        >>> dataset = MiniAn4Dataset(split="train")
        >>> sample = dataset[0]
        >>> sorted(sample.keys())
        ['speech', 'text']
    """

    fields = (Field("speech", "audio"), Field("text", "text"))

    @classmethod
    def _builder_cls(cls) -> type:
        """Return this recipe's own builder; a sibling recipe overrides this."""
        return MiniAn4Builder

    @classmethod
    def _data_path(cls) -> str:
        """Return this recipe's own ``data_path``; a sibling overrides this."""
        return _BUILDER_CFG["data_path"]

    @classmethod
    def _split_manifest_paths(cls) -> Mapping[str, str]:
        """Return the manifest paths configured for this recipe."""
        return _SPLIT_MANIFEST_PATHS

    def __init__(
        self,
        split: str,
        recipe_dir: str | Path | None = None,
        data_path: str | Path | None = None,
    ) -> None:
        """Load the split's examples from the recipe's data directory."""
        self.split = split
        recipe_root = (
            Path(recipe_dir).resolve()
            if recipe_dir is not None
            else Path(__file__).resolve().parents[1]
        )
        self.dataset_dir = (
            Path(data_path).resolve()
            if data_path is not None
            else recipe_root / type(self)._data_path()
        )

        manifest_paths = self._split_manifest_paths()
        if split not in manifest_paths:
            known = ", ".join(sorted(manifest_paths))
            raise ValueError(f"Unknown split '{split}'. Expected one of: {known}")

        # The create_dataset stage (BaseSystem.create_dataset) prepares the
        # source and builds the manifests; building it here instead would let
        # concurrent DataLoader workers race to build it at once.
        builder = type(self)._builder_cls()()
        if not builder.is_built(recipe_dir=recipe_root, data_path=data_path):
            raise RuntimeError(
                "mini_an4 dataset is not built yet. Run --stages create_dataset first."
            )

        manifest_path = self.dataset_dir / manifest_paths[split]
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
        return {
            "speech": np.asarray(array, dtype=np.float32),
            "text": entry.text,
        }
