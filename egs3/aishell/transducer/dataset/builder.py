"""Builder of the omniio dump of AISHELL-1."""

from __future__ import annotations

import os
import shutil
from importlib import resources
from pathlib import Path

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.components.data.omniio_dataset import (
    dump_blob,
    get_blob_dir,
    resolve_dump_root,
)
from espnet3.utils.config_utils import load_config_with_defaults

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CFG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)["builder"]


class AishellBuilder(DatasetBuilder):
    """Dump the AISHELL-1 audio to omniio blobs, next to its transcript.

    The corpus is ``<dir>/data_aishell``, ``<dir>`` being ``source_dir`` or
    ``$AISHELL``, with the per-speaker archives of ``wav/`` extracted into
    ``wav/{train,dev,test}/<speaker>/*.wav``. The ID of an utterance is its
    path under ``<dir>``, which names its split. The transcript is copied last,
    so its presence marks a finished dump.

    Examples:
        >>> AishellBuilder().is_built(dump_root="/nonexistent")
        False
    """

    def is_source_prepared(
        self,
        source_dir: str | Path | None = None,
        dump_root: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Return whether the waveforms are available, or already dumped."""
        if self.is_built(dump_root=dump_root):
            return True
        source = source_dir or os.environ.get(_CFG["source_env_var"])
        if not source:
            return False
        corpus = Path(source) / "data_aishell"
        return (corpus / "transcript" / _CFG["transcript"]).is_file() and any(
            corpus.glob("wav/*/*/*.wav")
        )

    def prepare_source(self, source_dir: str | Path | None = None, **_kwargs) -> None:
        """Explain how to obtain the corpus; it is not downloaded here.

        Raises:
            FileNotFoundError: Always.
        """
        raise FileNotFoundError(
            "AISHELL-1 not found. Download data_aishell.tgz from "
            f"{_CFG['url']}, extract it and the archives in its wav/, and set "
            f"source_dir or {_CFG['source_env_var']} to the directory holding "
            f"data_aishell (given: {source_dir})."
        )

    def is_built(self, dump_root: str | Path | None = None, **_kwargs) -> bool:
        """Return whether the blobs and the transcript are in the dump."""
        output = get_blob_dir(resolve_dump_root(dump_root), "audio", _CFG["corpus"])
        return (output / "metadata.parquet").is_file() and (
            output / _CFG["transcript"]
        ).is_file()

    def build(
        self,
        source_dir: str | Path | None = None,
        dump_root: str | Path | None = None,
        num_workers: int | None = None,
        **_kwargs,
    ) -> None:
        """Dump every waveform, then copy the transcript.

        Raises:
            FileNotFoundError: If there is no waveform or no transcript.
        """
        source = Path(source_dir or os.environ.get(_CFG["source_env_var"], ""))
        corpus = source / "data_aishell"
        waves = sorted(corpus.glob("wav/*/*/*.wav"))
        transcript = corpus / "transcript" / _CFG["transcript"]
        if not waves or not transcript.is_file():
            raise FileNotFoundError(f"No waveforms or transcript under {corpus}")
        output = get_blob_dir(resolve_dump_root(dump_root), "audio", _CFG["corpus"])
        dump_blob(
            output,
            "audio",
            [str(path) for path in waves],
            [path.relative_to(source).as_posix() for path in waves],
            num_workers=int(
                _CFG["num_workers"] if num_workers is None else num_workers
            ),
        )
        shutil.copyfile(transcript, output / _CFG["transcript"])
