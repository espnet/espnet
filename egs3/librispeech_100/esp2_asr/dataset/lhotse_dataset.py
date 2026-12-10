"""LibriSpeech 100h dataset implementation with lhotse."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import Dataset as TorchDataset

try:
    from lhotse import CutSet, MonoCut, RecordingSet, SupervisionSet
except ImportError:
    CutSet = MonoCut = RecordingSet = SupervisionSet = None

from egs3.librispeech_100.esp2_asr.dataset.builder import resolve_source_root
from egs3.librispeech_100.esp2_asr.dataset.data_utils import RECORDINGS, SUPERVISIONS
from egs3.librispeech_100.esp2_asr.dataset.lhotse_builder import (
    LibriSpeech100LhotseBuilder,
)
from espnet3.utils.config_utils import load_config_with_defaults

_CONFIG_RESOURCE = resources.files(__package__).joinpath("lhotse_config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CONFIG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)
_DATASET_CFG = _CONFIG["dataset"]

_KNOWN_SPLITS = {str(split) for split in _DATASET_CFG["supported_splits"]}


class LibriSpeech100LhotseDataset(TorchDataset):
    """Torch dataset reading LibriSpeech from cuts built from Lhotse manifests.

    Each cut is assumed to carry exactly one supervision.

    Args:
        split: LibriSpeech split directory name such as ``train-clean-100``.
        recipe_dir: Optional recipe root. When omitted, defaults to the current
            recipe directory inferred from this module.
        source_dir: Optional LibriSpeech parent/root override, forwarded to
            both source validation and manifest building.
        dataset_dir: Optional override for where Lhotse manifests are written
            to and read from.
        is_stage_collect_stats: Add ``utt_id`` to each sample, for the
            collect_stats stage.

    Raises:
        ValueError: If ``split`` is unknown.
        FileNotFoundError: If the resolved source root or split directory does
            not exist.
        RuntimeError: If ``lhotse`` is not installed.

    Examples:
        >>> dataset = LibriSpeech100LhotseDataset(split="train-clean-100")
        >>> sample = dataset[0]
        >>> sorted(sample.keys())
        ['speech', 'text', 'utt_id']
    """

    def __init__(
        self,
        split: str,
        recipe_dir: str | Path | None = None,
        source_dir: str | Path | None = None,
        dataset_dir: str | Path | None = None,
        is_stage_collect_stats: bool = False,
    ) -> None:
        """Validate the source and build (if needed) the manifests for this split."""
        self.split = str(split)
        self.is_stage_collect_stats = is_stage_collect_stats

        if self.split not in _KNOWN_SPLITS:
            known = ", ".join(sorted(_KNOWN_SPLITS))
            raise ValueError(f"Unknown split '{self.split}'. Expected one of: {known}")

        recipe_dir = (
            Path(recipe_dir).resolve()
            if recipe_dir is not None
            else Path(__file__).resolve().parents[1]
        )

        self.librispeech_root = resolve_source_root(recipe_dir, source_dir=source_dir)
        split_dir = self.librispeech_root / self.split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        builder = LibriSpeech100LhotseBuilder()
        builder.build(
            recipe_dir=recipe_dir,
            source_dir=source_dir,
            dataset_dir=dataset_dir,
        )

        resolved_dir = builder.dataset_dir(dataset_dir)
        self._cuts = self._load_cutsets(self.split, resolved_dir, builder.file_format)
        self._cut_id_dict = {cut.id: cut for cut in self._cuts}

    @staticmethod
    def _load_cutsets(split: str, dataset_dir: Path, file_format: str) -> "CutSet":
        """Load one split's CutSet from its recording and supervision manifests."""
        recordings = RecordingSet.from_file(
            dataset_dir / f"{split}_{RECORDINGS}.{file_format}"
        )
        supervisions = SupervisionSet.from_file(
            dataset_dir / f"{split}_{SUPERVISIONS}.{file_format}"
        )
        return CutSet.from_manifests(recordings=recordings, supervisions=supervisions)

    def _get_cut(self, idx: int | str) -> "MonoCut":
        if isinstance(idx, int):
            return self._cuts[idx]
        elif idx.isdigit():
            return self._cuts[int(idx)]
        elif idx in self._cut_id_dict:
            return self._cut_id_dict[idx]
        else:
            raise ValueError("getitem accepts either an int index or an utterance id")

    def __len__(self) -> int:
        """Return the number of cuts in this split."""
        return len(self._cuts)

    def __getitem__(self, idx: int | str) -> dict[str, Any]:
        """Return the sample at ``idx`` (a position or an utterance id)."""
        cut = self._get_cut(idx)

        sample = {
            "speech": np.asarray(cut.load_audio(), dtype=np.float32).squeeze(),
            "text": cut.supervisions[0].text,
        }

        if self.is_stage_collect_stats:
            sample["utt_id"] = cut.id

        return sample


# Lets `data_src` point straight at this module (as a module-path reference,
# not a recipe tag) from a training config, per
# `espnet3.components.data.dataset_module.load_dataset_module`.
Dataset = LibriSpeech100LhotseDataset
