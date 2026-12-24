"""Mini AN4 dataset reading this recipe's own data directory."""

from __future__ import annotations

from pathlib import Path

from egs3.mini_an4.esp2_asr.dataset.dataset import MiniAn4Dataset


class MiniAn4TransducerDataset(MiniAn4Dataset):
    """The ESP2ASR dataset, rooted at this recipe by default."""

    def __init__(self, split: str, recipe_dir: str | Path | None = None) -> None:
        """Load the split from ``recipe_dir``, or from this recipe."""
        super().__init__(split, recipe_dir or Path(__file__).resolve().parents[1])
