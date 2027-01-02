"""Mini AN4 builder: extract the fixture archive and write TSV manifests."""

from __future__ import annotations

import re
import shutil
import subprocess
from importlib import resources
from pathlib import Path

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.config_utils import load_config_with_defaults


def _load_builder_config() -> dict:
    """Return the ``builder`` section of this package's ``config.yaml``."""
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CONFIG = _load_builder_config()


def _normalize_downloads_layout(dataset_root: Path) -> None:
    """Move entries of a nested ``downloads/downloads`` one level up."""
    nested_root = dataset_root / "downloads"
    if not nested_root.is_dir():
        return
    for child in nested_root.iterdir():
        target = dataset_root / child.name
        if not target.exists():
            child.rename(target)
    if not any(nested_root.iterdir()):
        nested_root.rmdir()


def parse_transcript_line(line: str) -> tuple[str, str, str]:
    """Return ``(utt_id, source_id, text)`` of one AN4 transcription line."""
    match = re.match(r"^(?P<words>.+?)\s+\((?P<source>[^)]+)\)\s*$", line)
    if match is None:
        raise ValueError(f"Malformed transcript line: {line!r}")
    words = match.group("words").removeprefix("<s> ").removesuffix(" </s>")
    source_id = match.group("source")
    speaker, utterance, number = source_id.split("-")
    return f"{utterance}-{speaker}-{number}", source_id, words


class MiniAn4Builder(DatasetBuilder):
    """Prepare the AN4 fixture and build its manifests for this recipe."""

    def is_source_prepared(self, recipe_dir: str | Path, **_kwargs) -> bool:
        """Return whether ``<recipe_dir>/downloads/an4`` holds ``etc`` and ``wav``."""
        an4 = Path(recipe_dir).resolve() / _CONFIG["dataset_path"] / "an4"
        return (an4 / "etc").is_dir() and (an4 / "wav").is_dir()

    def prepare_source(self, recipe_dir: str | Path, **_kwargs) -> None:
        """Extract the fixture archive unless the source is already prepared."""
        recipe_root = Path(recipe_dir).resolve()
        dataset_root = recipe_root / _CONFIG["dataset_path"]
        archive = (recipe_root / _CONFIG["archive_path"]).resolve()
        if not archive.is_file():
            raise FileNotFoundError(
                f"Archive not found: {archive}. Copy egs3/mini_an4/esp2_asr/"
                "downloads.tar.gz into the recipe directory first."
            )
        dataset_root.mkdir(parents=True, exist_ok=True)
        _normalize_downloads_layout(dataset_root)
        if self.is_source_prepared(recipe_dir=recipe_dir):
            return
        subprocess.run(
            ["tar", "-xzf", str(archive), "-C", str(dataset_root)], check=True
        )
        _normalize_downloads_layout(dataset_root)

    def is_built(
        self, recipe_dir: str | Path, data_path: str | Path | None = None, **_kwargs
    ) -> bool:
        """Return whether every manifest of ``builder.manifest_paths`` exists."""
        data = self._data_dir(recipe_dir, data_path)
        return all(
            (data / path).is_file() for path in _CONFIG["manifest_paths"].values()
        )

    def build(
        self, recipe_dir: str | Path, data_path: str | Path | None = None, **_kwargs
    ) -> None:
        """Convert the SPH files to WAV and write the train/valid/test manifests."""
        recipe_root = Path(recipe_dir).resolve()
        data = self._data_dir(recipe_dir, data_path)
        an4 = recipe_root / _CONFIG["dataset_path"] / "an4"
        if not ((an4 / "etc").is_dir() and (an4 / "wav").is_dir()):
            raise RuntimeError(f"Source not prepared: {an4}")
        sph2pipe = shutil.which("sph2pipe")
        if not sph2pipe:
            raise RuntimeError("sph2pipe not found in PATH")

        entries_by_split = {}
        for split, spec in _CONFIG["splits"].items():
            entries = []
            transcript = an4 / "etc" / spec["transcript_name"]
            for line in transcript.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                utt_id, source_id, text = parse_transcript_line(line.strip())
                speaker = source_id.split("-")[1]
                sph = an4 / "wav" / spec["sph_subdir"] / speaker / f"{source_id}.sph"
                wav = (data / "wav" / split / f"{utt_id}.wav").resolve()
                wav.parent.mkdir(parents=True, exist_ok=True)
                if not wav.exists():
                    with wav.open("wb") as handle:
                        subprocess.run(
                            [sph2pipe, "-f", "wav", "-p", "-c", "1", str(sph)],
                            stdout=handle,
                            check=True,
                        )
                entries.append((utt_id, wav, text))
            entries_by_split[split] = sorted(entries)

        dev_size = int(_CONFIG["dev_size"])
        train = entries_by_split["train"]
        if len(train) < dev_size + 1:
            raise RuntimeError(f"Training data too small (got {len(train)})")
        manifests = {
            "valid": train[:dev_size],
            "train": train[dev_size:],
            "test": entries_by_split["test"],
        }
        for split, entries in manifests.items():
            path = data / _CONFIG["manifest_paths"][split]
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as handle:
                for utt_id, wav, text in entries:
                    handle.write(f"{utt_id}\t{wav}\t{text}\n")

    @staticmethod
    def _data_dir(recipe_dir: str | Path, data_path: str | Path | None) -> Path:
        """Return ``data_path`` or the recipe's ``builder.data_path``."""
        if data_path is not None:
            return Path(data_path)
        return Path(recipe_dir).resolve() / _CONFIG["data_path"]
