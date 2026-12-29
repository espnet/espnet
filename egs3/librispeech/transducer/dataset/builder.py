"""Builder of the omniio dump of the whole LibriSpeech.

The dump is made as for LibriSpeech 100h, with the two other training sets.
"""

from __future__ import annotations

from pathlib import Path

from egs3.librispeech_100.esp2_asr.dataset.builder import (
    download_and_extract_if_needed,
    resolve_source_root,
)
from egs3.librispeech_100.esp2_asr.dataset.omniio.builder import (
    LibriSpeech100OmniIOBuilder,
)

SPLITS = (
    "train-clean-100",
    "train-clean-360",
    "train-other-500",
    "dev-clean",
    "dev-other",
    "test-clean",
    "test-other",
)


class LibriSpeechOmniIOBuilder(LibriSpeech100OmniIOBuilder):
    """Locate or download the whole LibriSpeech, then dump it to omniio blobs.

    The corpus is looked up in ``<recipe_dir>/download``, ``source_dir`` and
    ``$LIBRISPEECH``. Missing splits are downloaded only into the first.

    Examples:
        >>> builder = LibriSpeechOmniIOBuilder()
        >>> builder.is_built(recipe_dir=".", dump_root="/nonexistent")
        False
    """

    splits = SPLITS

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        dump_root: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Return whether every split is available, or already dumped."""
        if self.is_built(recipe_dir=recipe_dir, dump_root=dump_root):
            return True
        try:
            root = resolve_source_root(Path(recipe_dir).resolve(), source_dir)
        except FileNotFoundError:
            return False
        return all((root / split).is_dir() for split in self.splits)

    def prepare_source(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> None:
        """Download the missing splits into ``<recipe_dir>/download``.

        Raises:
            FileNotFoundError: If a corpus found elsewhere lacks splits.
            RuntimeError: If a download or extraction fails.
        """
        download = Path(recipe_dir).resolve() / "download"
        try:
            root = resolve_source_root(Path(recipe_dir).resolve(), source_dir)
        except FileNotFoundError:
            root = download / "LibriSpeech"
        missing = [split for split in self.splits if not (root / split).is_dir()]
        if missing and root != download / "LibriSpeech":
            raise FileNotFoundError(
                f"LibriSpeech at {root} lacks: {', '.join(missing)}"
            )
        for split in missing:
            download_and_extract_if_needed(split, download)
