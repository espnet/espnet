"""LibriSpeech 960h builder: reuse or create an omniio dump.

A finished dump, for example one shared by another user, is used as it is and
the raw corpus is not needed. Otherwise each missing split is read from the raw
corpus (``source_dir``, else ``$LIBRISPEECH``, else downloaded to
``${recipe_dir}/download``) and written with omniio's ``Blob.append``.
"""

from __future__ import annotations

import logging
import os
from importlib import resources
from pathlib import Path

import pyarrow.parquet as parquet

from egs3.librispeech_100.esp2_asr.dataset.builder import (
    download_and_extract_if_needed,
)
from egs3.librispeech_100.esp2_asr.dataset.dataset import _scan_split
from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.components.data.omniio_dataset import (
    dump_blob,
    get_blob_dir,
    resolve_dump_root,
)
from espnet3.utils.config_utils import load_config_with_defaults

logger = logging.getLogger(__name__)

with resources.as_file(resources.files(__package__) / "config.yaml") as _path:
    _CFG = load_config_with_defaults(str(_path), resolve=False)["builder"]


def _is_complete(blob_dir: Path, split: str) -> bool:
    """Return whether ``blob_dir`` lists every utterance of ``split``."""
    metadata = blob_dir / "metadata.parquet"
    if not metadata.is_file():
        return False
    return parquet.read_metadata(metadata).num_rows == _CFG["splits"][split]


class LibriSpeechOmniIOBuilder(DatasetBuilder):
    """Reuse a finished omniio dump of LibriSpeech, or create the missing splits.

    Every method accepts the ``create_dataset`` options of the training config:
    ``recipe_dir``, ``source_dir``, ``dump_root`` (else ``$OMNIIO_DUMP_ROOT``)
    and ``num_workers``.

    Examples:
        >>> builder = LibriSpeechOmniIOBuilder()
        >>> builder.is_built(dump_root="/nonexistent")
        False
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path | None = None,
        dump_root: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Return True; ``build`` fetches raw audio only for missing splits."""
        return True

    def prepare_source(self, **_kwargs) -> None:
        """Do nothing; see :meth:`is_source_prepared`."""

    def is_built(
        self,
        recipe_dir: str | Path | None = None,
        dump_root: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Return whether every split has finished audio and text blobs."""
        root = resolve_dump_root(dump_root)
        return all(
            _is_complete(get_blob_dir(root, modality, _CFG["corpus"], split), split)
            for split in _CFG["splits"]
            for modality in ("audio", "text")
        )

    def build(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        dump_root: str | Path | None = None,
        num_workers: int | None = None,
        **_kwargs,
    ) -> None:
        """Dump the audio and transcripts of every unfinished split."""
        root = resolve_dump_root(dump_root)
        download_dir = Path(recipe_dir).resolve() / "download"
        source = source_dir or os.environ.get("LIBRISPEECH")
        workers = _CFG["dump"]["num_workers"] if num_workers is None else num_workers
        for split in _CFG["splits"]:
            blob_dirs = {
                modality: get_blob_dir(root, modality, _CFG["corpus"], split)
                for modality in ("audio", "text")
            }
            if all(_is_complete(path, split) for path in blob_dirs.values()):
                logger.info("omniio dump of %s already exists; skipping", split)
                continue
            split_dir = Path(source) / split if source else None
            if split_dir is None or not split_dir.is_dir():
                download_and_extract_if_needed(split, download_dir)
                split_dir = download_dir / "LibriSpeech" / split
            examples = _scan_split(split_dir)
            items = {
                "audio": [str(example.audio_path) for example in examples],
                "text": [example.text for example in examples],
            }
            for modality, path in blob_dirs.items():
                dump_blob(
                    path,
                    modality,
                    items[modality],
                    [example.utt_id for example in examples],
                    num_workers=int(workers),
                    **dict(_CFG["dump"][modality] or {}),
                )
