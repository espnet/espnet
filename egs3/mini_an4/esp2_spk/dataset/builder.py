"""Mini AN4 dataset builder for speaker verification."""

from __future__ import annotations

import itertools
import re
import shutil
import subprocess
from importlib import resources
from pathlib import Path

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.config_utils import load_config_with_defaults
from espnet3.utils.download_utils import extract_targz

TRANSCRIPT_RE = re.compile(r"^(?P<words>.+?)\s+\((?P<src>[^)]+)\)\s*$")
MANIFESTS = ("wav.scp", "utt2spk", "spk2utt")


def _load_builder_config() -> dict:
    """Read the builder section of ``dataset/config.yaml``."""
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()


def _parse_transcript_line(line: str) -> tuple[str, str, str]:
    """Parse one AN4 transcription line into ``(utt_id, source_id, speaker)``.

    The utterance ID starts with the speaker, as Kaldi expects, so sorting by
    utterance also groups each speaker's utterances.

    Examples:
        >>> _parse_transcript_line("<s> YES </s> (an251-fash-b)")
        ('fash-an251-b', 'an251-fash-b', 'fash')
    """
    m = TRANSCRIPT_RE.match(line)
    if m is None:
        raise ValueError(f"Malformed transcript line: {line!r}")
    src = m.group("src")
    utterance, speaker, take = src.split("-")
    return f"{speaker}-{utterance}-{take}", src, speaker


def _write_lines(path: Path, lines: list[str]) -> None:
    """Write ``lines`` through a part file, so a crash leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    part.replace(path)


def write_manifests(split_dir: Path, entries: list[tuple[str, str, Path]]) -> None:
    """Write the Kaldi-style ``wav.scp``, ``utt2spk`` and ``spk2utt`` of a split.

    Args:
        split_dir: Directory of the split.
        entries: ``(utt_id, speaker, wav_path)`` of every utterance.
    """
    entries = sorted(entries)
    spk2utt: dict[str, list[str]] = {}
    for utt_id, speaker, _path in entries:
        spk2utt.setdefault(speaker, []).append(utt_id)
    _write_lines(split_dir / "wav.scp", [f"{u} {p}" for u, _s, p in entries])
    _write_lines(split_dir / "utt2spk", [f"{u} {s}" for u, s, _p in entries])
    _write_lines(
        split_dir / "spk2utt",
        [f"{spk} {' '.join(utts)}" for spk, utts in sorted(spk2utt.items())],
    )


def write_trials(path: Path, entries: list[tuple[str, str, Path]]) -> None:
    """Write every pair of ``entries`` as ``<label> <utt1> <utt2>`` lines.

    The label is ``1`` for a target trial (same speaker) and ``0`` otherwise,
    the format of the VoxCeleb trial lists.

    Args:
        path: Trial list to write.
        entries: ``(utt_id, speaker, wav_path)`` of every utterance.
    """
    lines = [
        f"{int(spk1 == spk2)} {utt1} {utt2}"
        for (utt1, spk1, _), (utt2, spk2, _) in itertools.combinations(
            sorted(entries), 2
        )
    ]
    _write_lines(path, lines)


class MiniAn4SPKBuilder(DatasetBuilder):
    """Prepare Mini AN4 as a speaker verification corpus.

    Transcripts are ignored: the speaker label is read off the AN4 file id.
    """

    def is_source_prepared(self, recipe_dir: str | Path, **_kwargs) -> bool:
        """Check whether the raw AN4 source files are already available."""
        an4_dir = Path(recipe_dir).resolve() / _CFG["dataset_path"] / "an4"
        return (an4_dir / "etc").is_dir() and (an4_dir / "wav").is_dir()

    def prepare_source(self, recipe_dir: str | Path, **_kwargs) -> None:
        """Unpack the AN4 archive under ``dataset_path``.

        Args:
            recipe_dir: Recipe root directory.
            **_kwargs: Unused extra options for API compatibility.

        Raises:
            FileNotFoundError: If the configured archive does not exist.

        Examples:
            >>> MiniAn4SPKBuilder().prepare_source("egs3/mini_an4/esp2_spk")
        """
        recipe_root = Path(recipe_dir).resolve()
        if self.is_source_prepared(recipe_dir=recipe_root):
            return
        archive = (recipe_root / _CFG["archive_path"]).resolve()
        if not archive.exists():
            raise FileNotFoundError(f"Archive not found: {archive}")
        # The archive's own top-level directory is `downloads/`, so it is
        # unpacked into the recipe root rather than into `dataset_path`.
        extract_targz(archive, recipe_root)

    def is_built(self, recipe_dir: str | Path, **_kwargs) -> bool:
        """Check whether every manifest and trial list already exists."""
        data_dir = Path(recipe_dir).resolve() / _CFG["data_path"]
        splits = [*_CFG["splits"], *_CFG["trials"]]
        manifests = all(
            (data_dir / split / name).is_file()
            for split in splits
            for name in MANIFESTS
        )
        trials = all(
            (data_dir / name / f"{name}.trials").is_file() for name in _CFG["trials"]
        )
        return manifests and trials

    def build(self, recipe_dir: str | Path, **_kwargs) -> None:
        """Convert the SPH files to WAV and write the manifests and trials.

        Args:
            recipe_dir: Recipe root directory.
            **_kwargs: Unused extra options for API compatibility.

        Raises:
            RuntimeError: If the source tree is incomplete or ``sph2pipe`` is
                not on ``PATH``.
            ValueError: If a transcript line has an unexpected format.
            subprocess.CalledProcessError: If audio conversion fails.

        Note:
            Everything is written under ``<recipe_dir>/data``::

                data/
                  wav/<split>/<utt_id>.wav  # converted from the AN4 SPH files
                  train/                    # 5 utterances of 3 speakers
                    wav.scp                 # <utt_id> <absolute wav path>
                    utt2spk                 # <utt_id> <speaker>
                    spk2utt                 # <speaker> <utt_id> <utt_id> ...
                  test/                     # 2 utterances of 2 other speakers
                  all/                      # train and test together
                    all.trials              # <label> <utt_id> <utt_id>

            The manifests are Kaldi style and sorted by key. ``spk2utt`` of
            ``train`` is what ``SpkPreprocessor`` maps speaker names to class
            indices with, so its line count is ``model.spk_num``. The trial
            list labels a pair ``1`` when both utterances share a speaker.

        Examples:
            >>> MiniAn4SPKBuilder().build("egs3/mini_an4/esp2_spk")
        """
        recipe_root = Path(recipe_dir).resolve()
        data_dir = recipe_root / _CFG["data_path"]
        an4_dir = recipe_root / _CFG["dataset_path"] / "an4"
        if not ((an4_dir / "etc").is_dir() and (an4_dir / "wav").is_dir()):
            raise RuntimeError(f"Source not prepared: {an4_dir}")

        sph2pipe = shutil.which("sph2pipe")
        if not sph2pipe:
            raise RuntimeError("sph2pipe not found in PATH")

        entries_by_split: dict[str, list[tuple[str, str, Path]]] = {}
        for split, spec in _CFG["splits"].items():
            entries = []
            transcript = an4_dir / "etc" / spec["transcript_name"]
            for raw_line in transcript.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                utt_id, src, speaker = _parse_transcript_line(raw_line.strip())
                sph = an4_dir / "wav" / spec["sph_subdir"] / speaker / f"{src}.sph"
                wav = (data_dir / "wav" / split / f"{utt_id}.wav").resolve()
                if not wav.exists():
                    wav.parent.mkdir(parents=True, exist_ok=True)
                    part = wav.with_name(wav.name + ".part")
                    with part.open("wb") as fh:
                        subprocess.run(
                            [sph2pipe, "-f", "wav", "-p", "-c", "1", str(sph)],
                            stdout=fh,
                            check=True,
                        )
                    part.replace(wav)
                entries.append((utt_id, speaker, wav))
            entries_by_split[split] = entries
            write_manifests(data_dir / split, entries)

        for name, spec in _CFG["trials"].items():
            entries = [e for split in spec["splits"] for e in entries_by_split[split]]
            write_manifests(data_dir / name, entries)
            write_trials(data_dir / name / f"{name}.trials", entries)
