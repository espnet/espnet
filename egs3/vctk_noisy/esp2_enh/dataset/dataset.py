"""VCTK-Noisy (VCTK-DEMAND) enhancement dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from egs3.vctk_noisy.esp2_enh.dataset.builder import resolve_dataset_dir
from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field

# Same speaker hold-out as egs2/vctk_noisy/enh1/local/vctk_data_prep.sh
_VALID_SPEAKERS = frozenset({"p226", "p287"})


def _speaker_id(utt_id: str) -> str:
    return utt_id.split("_", 1)[0]


def _load_wav(path: Path, sample_rate: int) -> np.ndarray:
    """Read the first channel of ``path`` and resample it to ``sample_rate``."""
    waveform, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if waveform.ndim > 1:
        waveform = waveform[:, 0]
    if rate != sample_rate:
        # The corpus is 48 kHz; egs2/vctk_noisy/enh1 downsamples to 16 kHz too.
        waveform = librosa.resample(waveform, orig_sr=rate, target_sr=sample_rate)
    return np.asarray(waveform, dtype=np.float32)


def _list_pairs(noisy_dir: Path, clean_dir: Path) -> list[tuple[str, Path, Path]]:
    """Return ``(utt_id, noisy_path, clean_path)`` sorted by utt id."""
    pairs: list[tuple[str, Path, Path]] = []
    for noisy_path in sorted(noisy_dir.rglob("*.wav")):
        utt_id = noisy_path.stem
        clean_path = clean_dir / noisy_path.name
        if not clean_path.is_file():
            # Some dumps nest speaker dirs under clean/; try relative path.
            clean_path = clean_dir / noisy_path.relative_to(noisy_dir)
        if not clean_path.is_file():
            raise FileNotFoundError(
                f"Missing clean reference for {noisy_path}: " f"expected {clean_path}"
            )
        pairs.append((utt_id, noisy_path, clean_path))
    if not pairs:
        raise RuntimeError(f"No wav files found under {noisy_dir}")
    return pairs


class VCTKNoisyDataset(BaseDataset):
    """Load noisy/clean pairs from a VCTK-DEMAND root.

    Args:
        split: ``train``, ``valid``, or ``test``.
        data_path: Root directory containing the four official wav folders.
            Defaults to the ``$VCTK_DEMAND`` environment variable named by
            ``dataset/config.yaml``.
        chunk_length: If set, randomly crop that many samples on train/valid.
            Ignored when ``inference`` is True or the utterance is shorter.
        inference: When True, always return the full utterance (no chunking).
        sample_rate: Rate the waveforms are resampled to. The official wavs are
            48 kHz, while the model and the wav writers expect 16 kHz.
    """

    fields = (Field("speech_mix", "audio"), Field("speech_ref1", "audio"))

    def __init__(
        self,
        split: str,
        data_path: str | Path | None = None,
        chunk_length: int | None = None,
        inference: bool = False,
        sample_rate: int = 16000,
        **_kwargs,
    ) -> None:
        """Load the split's noisy/clean pairs from the recipe's data directory."""
        self.split = split
        self.data_path = resolve_dataset_dir(data_path)
        self.chunk_length = None if inference else chunk_length
        self.inference = inference
        self.sample_rate = sample_rate

        if split == "test":
            noisy_dir = self.data_path / "noisy_testset_wav"
            clean_dir = self.data_path / "clean_testset_wav"
            pairs = _list_pairs(noisy_dir, clean_dir)
        elif split in ("train", "valid"):
            noisy_dir = self.data_path / "noisy_trainset_28spk_wav"
            clean_dir = self.data_path / "clean_trainset_28spk_wav"
            pairs = _list_pairs(noisy_dir, clean_dir)
            if split == "train":
                pairs = [p for p in pairs if _speaker_id(p[0]) not in _VALID_SPEAKERS]
            else:
                pairs = [p for p in pairs if _speaker_id(p[0]) in _VALID_SPEAKERS]
        else:
            raise ValueError(
                f"Unknown split '{split}'. " "Expected one of: train, valid, test"
            )

        if not pairs:
            raise RuntimeError(
                f"No utterances left for split '{split}' under " f"{self.data_path}"
            )
        self._pairs = pairs

    def __len__(self) -> int:
        """Return the number of examples in the split."""
        return len(self._pairs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return the example at the given index as a training sample."""
        utt_id, noisy_path, clean_path = self._pairs[int(idx)]
        speech_mix = _load_wav(noisy_path, self.sample_rate)
        speech_ref = _load_wav(clean_path, self.sample_rate)

        length = min(speech_mix.shape[0], speech_ref.shape[0])
        speech_mix = speech_mix[:length]
        speech_ref = speech_ref[:length]

        if self.chunk_length is not None and length > self.chunk_length:
            start = int(np.random.randint(0, length - self.chunk_length + 1))
            end = start + self.chunk_length
            speech_mix = speech_mix[start:end]
            speech_ref = speech_ref[start:end]

        return {
            "speech_mix": speech_mix,
            "speech_ref1": speech_ref,
        }
