"""LibriSpeech 960h builder: locate or download the corpus, dump it to omniio blobs.

``create_dataset`` runs the two halves of :class:`LibriSpeechOmniIOBuilder`:

1. ``prepare_source`` reuses a corpus under ``<recipe_dir>/download``,
   ``source_dir`` or ``$LIBRISPEECH``, or downloads the missing splits into
   the first of them.
2. ``build`` dumps every split with omniio's ``Blob.append``: the FLAC files
   to ``<dump_root>/audio/librispeech/<split>`` and the transcripts to
   ``<dump_root>/text/librispeech/<split>``, both keyed by utterance ID.

Training and inference then read only the dump (see ``dataset.py``).
"""

from __future__ import annotations

import logging
import os
import shutil
import tarfile
from dataclasses import dataclass
from importlib import resources
from operator import attrgetter
from pathlib import Path

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.components.data.omniio_dataset import (
    dump_blob,
    get_blob_dir,
    is_blob_dumped,
    resolve_dump_root,
)
from espnet3.utils.config_utils import load_config_with_defaults
from espnet3.utils.download_utils import download_url, extract_targz

logger = logging.getLogger(__name__)


def _load_builder_config() -> dict:
    """Return the ``builder`` section of this package's ``config.yaml``."""
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CONFIG = _load_builder_config()


@dataclass(frozen=True)
class LibriSpeechExample:
    """One transcript line: utterance ID, its FLAC file and its text."""

    utt_id: str
    audio_path: Path
    text: str


def _librispeech_root(candidate: Path) -> Path:
    """Return the corpus root at ``candidate`` or ``candidate/LibriSpeech``."""
    if (candidate / "LibriSpeech").is_dir():
        return candidate / "LibriSpeech"
    if candidate.name == "LibriSpeech" and candidate.is_dir():
        return candidate
    raise FileNotFoundError(f"No LibriSpeech directory at {candidate}")


def resolve_source_root(recipe_root: Path, source_dir: str | Path | None) -> Path:
    """Return the corpus root: the download dir, ``source_dir`` or ``$LIBRISPEECH``."""
    candidates = [recipe_root / _CONFIG["dataset_path"]]
    if source_dir is not None:
        candidates.append(Path(source_dir))
    environment_path = os.environ.get(str(_CONFIG["source_env_var"]))
    if environment_path:
        candidates.append(Path(environment_path))
    for candidate in candidates:
        try:
            return _librispeech_root(candidate)
        except FileNotFoundError:
            continue
    raise FileNotFoundError(
        "LibriSpeech source not found. Checked these locations:\n"
        + "\n".join(f"  - {candidate}" for candidate in candidates)
        + "\nRun the create_dataset stage to download it into "
        + f"<recipe_dir>/{_CONFIG['dataset_path']}, or set "
        + f"{_CONFIG['source_env_var']} to an existing LibriSpeech root."
    )


def download_and_extract_if_needed(split: str, dataset_dir: Path) -> None:
    """Download and extract one OpenSLR split into ``dataset_dir/LibriSpeech``."""
    librispeech_root = dataset_dir / "LibriSpeech"
    if (librispeech_root / split).is_dir():
        logger.info("Skip split '%s' (already exists)", split)
        return
    dataset_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"{split}.tar.gz"
    archive_path = dataset_dir / archive_name
    if archive_path.is_file():
        logger.info("Archive exists, skip download: %s", archive_path)
    else:
        url = f"{str(_CONFIG['download_url']).rstrip('/')}/{archive_name}"
        # Downloaded to a .part file, so an interrupted run never looks complete.
        partial_path = dataset_dir / f"{archive_name}.part"
        try:
            download_url(url=url, dst_path=partial_path, logger=logger)
        except (OSError, ValueError) as error:
            partial_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Failed to download {url}: {error}\nCheck network access and "
                "builder.download_url in dataset/config.yaml, or place an existing "
                f"corpus at {librispeech_root} or set {_CONFIG['source_env_var']}."
            ) from error
        partial_path.replace(archive_path)

    staging_dir = dataset_dir / f".{split}.extracting"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    try:
        extract_targz(archive_path, staging_dir, logger)
        staged_root = staging_dir / "LibriSpeech"
        if not (staged_root / split).is_dir():
            raise tarfile.TarError(f"no LibriSpeech/{split}/ directory inside")
        librispeech_root.mkdir(parents=True, exist_ok=True)
        # Every archive also carries the shared metadata files; keep the first.
        for item in staged_root.iterdir():
            if not (librispeech_root / item.name).exists():
                item.rename(librispeech_root / item.name)
    except (OSError, EOFError, tarfile.TarError) as error:
        raise RuntimeError(
            f"Failed to extract {archive_path}: {error}\nThe archive may be "
            "incomplete or corrupt. Delete it and rerun create_dataset."
        ) from error
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
    logger.info("Finished split: %s", split)


def scan_split(split_dir: Path) -> list[LibriSpeechExample]:
    """Return the utterances of one split from its ``*.trans.txt`` files, by ID."""
    examples = []
    for root, _directories, files in os.walk(split_dir):
        root_path = Path(root)
        for file_name in files:
            if not file_name.endswith(".trans.txt"):
                continue
            transcript = (root_path / file_name).read_text(encoding="utf-8")
            for line in transcript.splitlines():
                utt_id, *words = line.split()
                audio_path = root_path / f"{utt_id}.flac"
                if words and audio_path.is_file():
                    examples.append(
                        LibriSpeechExample(
                            utt_id, audio_path.resolve(), " ".join(words)
                        )
                    )
    if not examples:
        raise RuntimeError(
            f"No transcript/audio pairs found under: {split_dir}. "
            "Check that the split is extracted and the path is correct."
        )
    return sorted(examples, key=attrgetter("utt_id"))


class LibriSpeechOmniIOBuilder(DatasetBuilder):
    """Locate or download the whole LibriSpeech, then dump it to omniio blobs.

    Every method accepts the ``create_dataset`` options of the training
    config: ``recipe_dir``, ``source_dir``, ``dump_root`` (else
    ``$OMNIIO_DUMP_ROOT``) and ``num_workers``.

    Examples:
        >>> builder = LibriSpeechOmniIOBuilder()
        >>> builder.is_built(recipe_dir=".", dump_root="/nonexistent")
        False
    """

    splits = tuple(str(split) for split in _CONFIG["splits"])
    corpus = str(_CONFIG["corpus"])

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
        """Download the missing splits into ``<recipe_dir>/download``."""
        recipe_root = Path(recipe_dir).resolve()
        download = recipe_root / _CONFIG["dataset_path"]
        try:
            root = resolve_source_root(recipe_root, source_dir)
        except FileNotFoundError:
            root = download / "LibriSpeech"
        missing = [split for split in self.splits if not (root / split).is_dir()]
        if missing and root != download / "LibriSpeech":
            raise FileNotFoundError(
                f"LibriSpeech at {root} lacks: {', '.join(missing)}"
            )
        for split in missing:
            download_and_extract_if_needed(split, download)

    def is_built(
        self,
        recipe_dir: str | Path,
        dump_root: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Return whether every split has finished audio and text blobs."""
        root = resolve_dump_root(dump_root)
        return all(
            is_blob_dumped(get_blob_dir(root, modality, self.corpus, split))
            for split in self.splits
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
        """Dump each split's audio and transcripts; dumped splits are skipped."""
        root = resolve_dump_root(dump_root)
        dump_config = _CONFIG["dump"]
        workers = int(
            dump_config["num_workers"] if num_workers is None else num_workers
        )
        for split in self.splits:
            audio_dir = get_blob_dir(root, "audio", self.corpus, split)
            text_dir = get_blob_dir(root, "text", self.corpus, split)
            if is_blob_dumped(audio_dir) and is_blob_dumped(text_dir):
                logger.info("omniio dump of %s already exists; skipping", split)
                continue
            source = resolve_source_root(Path(recipe_dir).resolve(), source_dir)
            examples = scan_split(source / split)
            ids = [example.utt_id for example in examples]
            dump_blob(
                audio_dir,
                "audio",
                [str(example.audio_path) for example in examples],
                ids,
                num_workers=workers,
                **dict(dump_config["audio"] or {}),
            )
            dump_blob(
                text_dir,
                "text",
                [example.text for example in examples],
                ids,
                num_workers=workers,
                **dict(dump_config["text"] or {}),
            )
