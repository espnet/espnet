"""Mini AN4 dataset returning singing voice synthesis items for the SVS system."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

import espnet3.systems.esp2_svs.src.contracts  # noqa: F401  (registers svs_* kinds)
from egs3.mini_an4.esp2_asr.dataset.dataset import ManifestEntry, MiniAn4Dataset
from espnet2.fileio.npy_scp import NpyScpReader
from espnet3.contract import Field

# Tempo written into every score; SVSPreprocessor reads it but does not use it.
TEMPO = 120


def letter_score(text: str, duration: float) -> tuple[tuple, tuple]:
    """Turn a transcript into a phoneme label and a music score.

    AN4 is speech, so it has neither: every letter of the transcript becomes
    a phoneme and a one-phoneme note, the letters share the recording's
    duration equally, and the notes rise through one octave from middle C.

    Args:
        text: The transcript, such as ``"GO"``.
        duration: Duration of the recording in seconds.

    Returns:
        ``(label, score)`` as ``espnet2.train.dataset.label_loader`` and
        ``score_loader`` give them: ``label`` is ``(times, phones)`` with an
        ``(N, 2)`` array of start and end times, and ``score`` is ``(tempo,
        notes)`` with notes ``[start, end, lyric, midi, phones]``.

    Example:
        >>> label, score = letter_score("GO", 1.0)
        >>> label[1], score[1][1]
        (['G', 'O'], [0.5, 1.0, 'O', 61, 'O'])
    """
    phones = []
    for letter in text:
        if letter != " ":
            phones.append(letter)
    step = duration / len(phones)
    times = np.zeros((len(phones), 2))
    notes = []
    for i, phone in enumerate(phones):
        start = float(np.float32(i * step))
        end = float(np.float32((i + 1) * step))
        times[i] = [start, end]
        notes.append([start, end, phone, 60 + i % 12, phone])
    return (times, phones), (TEMPO, notes)


class MiniAn4SVSDataset(MiniAn4Dataset):
    """Mini AN4 items for SVS training and inference.

    The manifests are the ASR recipe's, built by ``MiniAn4Builder`` under this
    recipe's directory. Each recording is taken as singing of its transcript's
    letters (see :func:`letter_score`) by singer 0: ``text`` is the letters
    separated by spaces, ``label`` and ``score`` the phoneme label and music
    score, ``sids`` the singer id and ``singing`` the waveform. Once
    ``collect_stats`` has dumped them to ``collect_feats_dir``, ``feats`` and
    ``pitch`` are added too. In ``inference`` mode an item also carries
    ``utt_id`` and ``wav_path``, the recording the ``measure`` stage reads as
    ``dataset:wav_path``.

    Example:
        .. code-block:: python

            >>> dataset = MiniAn4SVSDataset(split="train")
            >>> sorted(dataset[0])
            ['label', 'score', 'sids', 'singing', 'text']
    """

    fields = (
        Field("text", "text"),
        Field("label", "svs_label"),
        Field("score", "svs_score"),
        Field("sids", "number"),
        Field("singing", "audio"),
        Field("utt_id", "text", optional=True),
        Field("wav_path", "text", optional=True),
    )

    def __init__(
        self,
        split: str,
        recipe_dir: str | Path | None = None,
        manifest_path: str | Path | None = None,
        collect_feats_dir: str | Path | None = None,
        inference: bool = False,
    ) -> None:
        """Build the AN4 manifests under this recipe and load one split.

        Args:
            split: ``train``, ``valid`` or ``test``.
            recipe_dir: Recipe root; defaults to this recipe's directory.
            manifest_path: Manifest to read instead of the split's own, such
                as the one the ``remove_long_short`` stage wrote. Relative
                paths resolve against ``recipe_dir``.
            collect_feats_dir: Directory of the features dumped by
                ``collect_stats``. Not used until they exist.
            inference: Add ``utt_id`` and ``wav_path`` to each item.

        Raises:
            ValueError: If ``split`` is not one of the manifest splits.
            FileNotFoundError: If the AN4 archive or a manifest is missing.
        """
        if recipe_dir is None:
            recipe_dir = Path(__file__).resolve().parents[1]
        super().__init__(split, recipe_dir)
        if manifest_path is not None:
            resolved_manifest = Path(manifest_path)
            if not resolved_manifest.is_absolute():
                resolved_manifest = Path(recipe_dir).resolve() / resolved_manifest
            self._entries = self._read_entries(resolved_manifest)
        self.inference = inference

        self.feats_reader = None
        self.pitch_reader = None
        if collect_feats_dir is not None:
            feats_scp = Path(collect_feats_dir) / "feats.scp"
            pitch_scp = Path(collect_feats_dir) / "pitch.scp"
            if feats_scp.is_file() and pitch_scp.is_file():
                self.feats_reader = NpyScpReader(feats_scp)
                self.pitch_reader = NpyScpReader(pitch_scp)
                self.fields = self.fields + (
                    Field("feats", "svs_feats"),
                    Field("pitch", "svs_feats"),
                )

    @staticmethod
    def _read_entries(manifest_path: Path) -> list[ManifestEntry]:
        """Read ``utt_id<TAB>wav_path<TAB>text`` rows."""
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        entries = []
        with manifest_path.open("r", encoding="utf-8") as manifest_file:
            for line in manifest_file:
                if not line.strip():
                    continue
                utt_id, wav_path, text = line.rstrip("\n").split("\t")[:3]
                entries.append(ManifestEntry(utt_id, Path(wav_path), text))
        return entries

    def __getitem__(self, idx: int | str) -> dict[str, Any]:
        """Return the item of the ``idx``-th utterance.

        Args:
            idx: Positional index of the utterance.

        Returns:
            A dict with ``text``, ``label``, ``score``, ``sids`` and
            ``singing``, plus ``feats`` and ``pitch`` once collected, or
            ``utt_id`` and ``wav_path`` in ``inference`` mode.
        """
        idx = int(idx)
        entry = self._entries[idx]
        singing, rate = sf.read(str(entry.wav_path), dtype="float32")
        label, score = letter_score(entry.text, len(singing) / rate)
        item = {
            "text": " ".join(label[1]),
            "label": label,
            "score": score,
            "sids": 0,
            "singing": singing,
        }
        if self.inference:
            item["utt_id"] = str(entry.utt_id)
            item["wav_path"] = str(entry.wav_path)
        elif self.feats_reader is not None:
            # collect_stats keys its dumps by the dataset index.
            item["feats"] = np.asarray(self.feats_reader[str(idx)], dtype=np.float32)
            item["pitch"] = np.asarray(self.pitch_reader[str(idx)], dtype=np.float32)
        return item
