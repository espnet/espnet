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


def _read_ids(blob_dir: Path) -> set[str] | None:
    """Return the utterance IDs of a blob, or None if it has no metadata."""
    metadata = blob_dir / "metadata.parquet"
    if not metadata.is_file():
        return None
    return set(parquet.read_table(metadata, columns=["id"]).column("id").to_pylist())


def _is_split_complete(root: Path, split: str) -> bool:
    """Return whether audio and text list every utterance of ``split``.

    The dataset joins the two on the utterance ID, so a row count alone would
    let utterances drop out silently. Dumps without the ``.dump_complete``
    marker are accepted when their IDs agree.
    """
    audio, text = (
        _read_ids(get_blob_dir(root, modality, _CFG["corpus"], split))
        for modality in ("audio", "text")
    )
    return audio is not None and audio == text and len(audio) == _CFG["splits"][split]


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
        """Return whether every split has matching audio and text blobs."""
        root = resolve_dump_root(dump_root)
        return all(_is_split_complete(root, split) for split in _CFG["splits"])

    def build(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        dump_root: str | Path | None = None,
        num_workers: int | None = None,
        **_kwargs,
    ) -> None:
        """Dump the audio and transcripts of every unfinished split.

        Raises:
            RuntimeError: If a full-sized dump holds different utterances in
                audio and text. It is left untouched.
        """
        root = resolve_dump_root(dump_root)
        download_dir = Path(recipe_dir).resolve() / "download"
        source = source_dir or os.environ.get("LIBRISPEECH")
        workers = _CFG["dump"]["num_workers"] if num_workers is None else num_workers
        for split in _CFG["splits"]:
            blob_dirs = {
                modality: get_blob_dir(root, modality, _CFG["corpus"], split)
                for modality in ("audio", "text")
            }
            if _is_split_complete(root, split):
                logger.info("omniio dump of %s already exists; skipping", split)
                continue
            ids = [_read_ids(path) for path in blob_dirs.values()]
            if all(x is not None and len(x) >= _CFG["splits"][split] for x in ids):
                raise RuntimeError(
                    f"Audio and text of {split} under {root} hold different "
                    "utterances. Point OMNIIO_DUMP_ROOT at another directory."
                )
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
