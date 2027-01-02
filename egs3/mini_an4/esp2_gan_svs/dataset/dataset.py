"""Mini AN4 dataset returning singing voice synthesis items for the SVS system."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

import espnet3.systems.esp2_gan_svs.src.contracts  # noqa: F401  (registers svs_* kinds)
from egs3.mini_an4.esp2_asr.dataset.dataset import MiniAn4Dataset
from egs3.mini_an4.esp2_gan_svs.dataset.builder import (
    _CFG,
    _DATASET_CFG,
    MiniAn4Builder,
)
from espnet2.fileio.npy_scp import NpyScpReader
from espnet3.contract import Field

# Tempo written into every score; SVSPreprocessor reads it but does not use it.
TEMPO = 120


def split_letters(text: str) -> list[str]:
    """Return the letters of a transcript, the phonemes it is sung as.

    Example:
        >>> split_letters("GO ON")
        ['G', 'O', 'O', 'N']
    """
    phones = []
    for letter in text:
        if letter != " ":
            phones.append(letter)
    return phones


def make_letter_score(text: str, duration: float) -> tuple[tuple, tuple]:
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
        >>> label, score = make_letter_score("GO", 1.0)
        >>> label[1], score[1][1]
        (['G', 'O'], [0.5, 1.0, 'O', 61, 'O'])
    """
    phones = split_letters(text)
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

    The manifests are this recipe's own, built by this package's
    ``MiniAn4Builder`` under this recipe's own ``data_path`` (see
    ``_builder_cls``/``_data_path`` on the parent class), not the ASR
    recipe's. Each recording is taken as singing of its transcript's
    letters (see :func:`make_letter_score`) by singer 0: ``text`` is the letters
    separated by spaces, ``label`` and ``score`` the phoneme label and music
    score, ``sids`` the singer id and ``singing`` the waveform. Once
    ``collect_stats`` has dumped them to ``collect_feats_dir``, ``feats`` and
    ``pitch`` are added too. In ``inference`` mode an item also carries
    ``utt_id``.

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
    )

    @classmethod
    def _builder_cls(cls) -> type:
        return MiniAn4Builder

    @classmethod
    def _data_path(cls) -> str:
        return _CFG["data_path"]

    @classmethod
    def _split_manifest_paths(cls) -> Mapping[str, str]:
        return _DATASET_CFG["split_manifest_paths"]

    def __init__(
        self,
        split: str,
        recipe_dir: str | Path | None = None,
        collect_feats_dir: str | Path | None = None,
        inference: bool = False,
    ) -> None:
        """Load one split of the manifests built under this recipe.

        Args:
            split: ``train``, ``valid`` or ``test``.
            recipe_dir: Recipe root; defaults to this recipe's directory.
            collect_feats_dir: Directory of the features dumped by
                ``collect_stats``. Not used until they exist.
            inference: Add ``utt_id`` to each item.

        Raises:
            ValueError: If ``split`` is not one of the manifest splits.
            RuntimeError: If ``create_dataset`` has not built the manifests.
            FileNotFoundError: If the manifest of ``split`` is missing.
        """
        if recipe_dir is None:
            recipe_dir = Path(__file__).resolve().parents[1]
        super().__init__(split, recipe_dir)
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
                    Field("feats", "feature"),
                    Field("pitch", "feature"),
                )

    def __getitem__(self, idx: int | str) -> dict[str, Any]:
        """Return the item of the ``idx``-th utterance.

        Args:
            idx: Positional index of the utterance.

        Returns:
            A dict with ``text``, ``label``, ``score``, ``sids`` and
            ``singing``, plus ``feats`` and ``pitch`` once collected, or
            ``utt_id`` in ``inference`` mode.
        """
        idx = int(idx)
        entry = self._entries[idx]
        singing, rate = sf.read(str(entry.wav_path), dtype="float32")
        label, score = make_letter_score(entry.text, len(singing) / rate)
        item = {
            "text": " ".join(label[1]),
            "label": label,
            "score": score,
            "sids": 0,
            "singing": singing,
        }
        if self.inference:
            item["utt_id"] = str(entry.utt_id)
        elif self.feats_reader is not None:
            # collect_stats keys its dumps by the dataset index.
            item["feats"] = np.asarray(self.feats_reader[str(idx)], dtype=np.float32)
            item["pitch"] = np.asarray(self.pitch_reader[str(idx)], dtype=np.float32)
        return item


def gather_training_text(**_kwargs) -> list[str]:
    """Collect the training text for the token list.

    The ``text_builder`` of the ``create_token_list`` stage.

    Returns:
        The ``text`` of every training item, its letters separated by
        spaces, in manifest order.
    """
    dataset = MiniAn4SVSDataset(split="train")
    texts = []
    for entry in dataset._entries:
        texts.append(" ".join(split_letters(entry.text)))
    return texts
