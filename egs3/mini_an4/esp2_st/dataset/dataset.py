"""Mini AN4 ST dataset: AN4 audio with a synthetic target-language side."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from egs3.mini_an4.esp2_st.dataset.builder import MiniAn4STBuilder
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
TRANSLATION: dict[str, str] = {
    str(k): str(v) for k, v in _DATASET_CFG["translation"].items()
}


@dataclass(frozen=True)
class ManifestEntry:
    """One manifest row: utterance id, wav path, and transcript text."""

    utt_id: str
    wav_path: Path
    text: str


def translate(text: str) -> str:
    """Translate word by word through the table, passing unknown words through."""
    return " ".join(TRANSLATION.get(word, word) for word in text.split())


def _read_manifest(manifest_path: Path) -> list[ManifestEntry]:
    """Read ``utt_id<TAB>wav_path<TAB>text`` lines as manifest entries."""
    entries: list[ManifestEntry] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            utt_id, wav_path, text = line.split("\t", maxsplit=2)
            entries.append(ManifestEntry(utt_id, Path(wav_path), text))
    if not entries:
        raise RuntimeError(f"Manifest is empty: {manifest_path}")
    return entries


# Every sample carries these; `utt_id` joins them when the caller asks.
_FIELDS = (Field("speech", "audio"), Field("text", "text"), Field("src_text", "text"))


class MiniAn4STDataset(BaseDataset):
    """AN4 as a speech-translation set, for the integration test only.

    ``src_text`` is AN4's English transcript and ``text`` is its synthetic
    translation, so the two streams differ and a crossed pair fails the test.

    Args:
        split: One of ``train``, ``valid``, ``test``.
        recipe_dir: Recipe root; inferred from this file when omitted.
        return_utt_id: Add ``utt_id`` to each sample. Inference needs it;
            training cannot take it, because ``CommonCollateFn`` stacks every
            value and a str has no dtype.

    Examples:
        >>> sample = MiniAn4STDataset(split="test", return_utt_id=True)[0]
        >>> sorted(sample)
        ['speech', 'src_text', 'text', 'utt_id']
    """

    def __init__(
        self,
        split: str,
        recipe_dir: str | Path | None = None,
        return_utt_id: bool = False,
    ) -> None:
        """Load the split's examples from the recipe's data directory."""
        self.split = split
        self.return_utt_id = bool(return_utt_id)
        # Declared per instance, not on the class: `return_utt_id` changes
        # the item's keys.
        self.fields = _FIELDS + ((Field("utt_id", "text"),) if return_utt_id else ())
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
        if not MiniAn4STBuilder().is_built(recipe_dir=recipe_root):
            raise RuntimeError(
                "mini_an4 dataset is not built yet. Run --stages create_dataset "
                "first."
            )

        manifest_path = self.dataset_dir / _SPLIT_MANIFEST_PATHS[split]
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        self._entries = _read_manifest(manifest_path)

    def __len__(self) -> int:
        """Return the number of utterances in the split."""
        return len(self._entries)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return one sample: speech, target text, source text, optional id."""
        entry = self._entries[int(idx)]
        array, _sr = sf.read(str(entry.wav_path))
        sample = {
            "speech": np.asarray(array, dtype=np.float32),
            "text": translate(entry.text),
            "src_text": entry.text,
        }
        if self.return_utt_id:
            sample["utt_id"] = entry.utt_id
        return sample


def gather_training_text(
    recipe_dir: str | Path | None = None, side: str = "tgt", **_kwargs
) -> list[str]:
    """Collect one side's training text for a SentencePiece model.

    Args:
        recipe_dir: Recipe root; inferred when omitted.
        side: ``tgt`` for the translated stream, ``src`` for the transcript.

    Returns:
        The requested side's lines, in manifest order.

    Raises:
        ValueError: If ``side`` is neither ``tgt`` nor ``src``.
    """
    if side not in {"tgt", "src"}:
        raise ValueError(f"Unknown side {side!r}; expected tgt or src")
    dataset = MiniAn4STDataset(split="train", recipe_dir=recipe_dir)
    return [
        translate(entry.text) if side == "tgt" else entry.text
        for entry in dataset._entries
    ]
