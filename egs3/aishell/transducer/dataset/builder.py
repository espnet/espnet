"""Builder of the omniio dump of AISHELL-1."""

from __future__ import annotations

import logging
import os
import shutil
import tarfile
from importlib import resources
from pathlib import Path

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.components.data.omniio_dataset import (
    dump_blob,
    get_blob_dir,
    resolve_dump_root,
)
from espnet3.utils.config_utils import load_config_with_defaults
from espnet3.utils.download_utils import download_url, extract_targz

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CFG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)["builder"]

logger = logging.getLogger(__name__)


def _source_dir(
    source_dir: str | Path | None, recipe_dir: str | Path | None = None
) -> Path:
    """Return the directory holding ``data_aishell``, or where to put it."""
    source = source_dir or os.environ.get(_CFG["source_env_var"])
    return Path(source) if source else Path(recipe_dir or ".") / "download"


def _is_extracted(source: Path) -> bool:
    """Return whether the transcript and the waveforms are under ``source``."""
    corpus = source / "data_aishell"
    return (corpus / "transcript" / _CFG["transcript"]).is_file() and any(
        corpus.glob("wav/*/*/*.wav")
    )


class AishellBuilder(DatasetBuilder):
    """Dump the AISHELL-1 audio to omniio blobs, next to its transcript.

    The corpus is ``<dir>/data_aishell``, ``<dir>`` being ``source_dir``,
    ``$AISHELL`` or else ``<recipe_dir>/download``, with the per-speaker
    archives of ``wav/`` extracted into
    ``wav/{train,dev,test}/<speaker>/*.wav``. A missing corpus is downloaded
    from OpenSLR (15.6 GB). The ID of an utterance is its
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
        recipe_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Return whether the waveforms are available, or already dumped."""
        if self.is_built(dump_root=dump_root):
            return True
        return _is_extracted(_source_dir(source_dir, recipe_dir))

    def prepare_source(
        self,
        source_dir: str | Path | None = None,
        recipe_dir: str | Path | None = None,
        **_kwargs,
    ) -> None:
        """Download and extract ``data_aishell.tgz``.

        A downloaded archive is reused. Everything is extracted into a staging
        directory first, so ``data_aishell`` never appears half extracted.

        Raises:
            RuntimeError: If ``data_aishell`` exists but is incomplete, or the
                download or the extraction fails.
        """
        source = _source_dir(source_dir, recipe_dir)
        if _is_extracted(source):
            return
        corpus = source / "data_aishell"
        if corpus.exists():
            raise RuntimeError(
                f"{corpus} has no transcript or no waveform. Extract the archives "
                "in its wav/, or remove it to download the corpus again."
            )
        source.mkdir(parents=True, exist_ok=True)
        archive = source / _CFG["archive"]
        if not archive.is_file():
            url = f"{_CFG['download_url']}/{_CFG['archive']}"
            partial = source / f"{_CFG['archive']}.part"
            try:
                download_url(url=url, dst_path=partial, logger=logger)
            except (OSError, ValueError) as e:
                partial.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Failed to download {url}: {e}\nDownload it by hand from "
                    f"{_CFG['url']} and put it in {source}."
                ) from e
            partial.replace(archive)

        staging = source / ".data_aishell.extracting"
        shutil.rmtree(staging, ignore_errors=True)
        try:
            extract_targz(archive, staging, logger)
            wave_dir = staging / "data_aishell" / "wav"
            for speaker in sorted(wave_dir.glob("*.tar.gz")):
                with tarfile.open(speaker) as tar:
                    tar.extractall(path=wave_dir, filter="data")
                speaker.unlink()
            if not _is_extracted(staging):
                raise tarfile.TarError("no transcript or waveform inside")
            (staging / "data_aishell").rename(corpus)
        except (OSError, EOFError, tarfile.TarError) as e:
            raise RuntimeError(
                f"Failed to extract {archive}: {e}\nDelete it and rerun "
                "create_dataset to download it again."
            ) from e
        finally:
            shutil.rmtree(staging, ignore_errors=True)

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
        recipe_dir: str | Path | None = None,
        **_kwargs,
    ) -> None:
        """Dump every waveform, then copy the transcript.

        Raises:
            FileNotFoundError: If there is no waveform or no transcript.
        """
        source = _source_dir(source_dir, recipe_dir)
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
