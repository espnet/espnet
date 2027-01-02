"""ACE-Opencpop dataset read from the Hugging Face datasets ``build`` saves."""

from __future__ import annotations

import io
import logging
from importlib import resources
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

import espnet3.systems.esp2_gan_svs.src.contracts  # noqa: F401  (registers svs_* kinds)
from egs3.acesinger.esp2_gan_svs.dataset.builder import get_hf_dataset_path
from espnet2.fileio.npy_scp import NpyScpReader
from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field
from espnet3.utils.config_utils import load_config_with_defaults

logger = logging.getLogger(__name__)

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CONFIG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)
_DATASET_CFG = _CONFIG["dataset"]

# ``build`` saves the splits under the recipe directory.
RECIPE_DIR = Path(__file__).resolve().parents[1]


def _load_split(split: str, recipe_dir: str | Path | None):
    """Open the split ``build`` saved, leaving its audio undecoded."""
    from datasets import Audio, load_from_disk

    if recipe_dir is None:
        recipe_dir = RECIPE_DIR
    path = get_hf_dataset_path(recipe_dir, split)
    if not path.is_dir():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Run the create_dataset stage first."
        )
    return load_from_disk(str(path)).cast_column("audio", Audio(decode=False))


def gather_training_text(recipe_dir: str | Path | None = None, **_kwargs) -> list[str]:
    """Collect the training text for the phoneme token list.

    The ``text_builder`` of the ``create_token_list`` stage.

    Args:
        recipe_dir: Recipe root; defaults to this recipe's directory.

    Returns:
        The phoneme transcriptions of the training split, in dataset order.
    """
    return list(_load_split("train", recipe_dir)["transcription"])


def parse_label(label: str) -> tuple[np.ndarray, list[str]]:
    """Turn ``st et phn st et phn ...`` into ``(times, phones)``.

    Same as ``espnet2.train.dataset.label_loader``: an ``(N, 2)`` array of
    phoneme start and end times, rounded to float32 as there, and the list of
    phonemes.
    """
    fields = label.split()
    num_phones = len(fields) // 3
    times = np.zeros((num_phones, 2))
    phones = []
    for i in range(num_phones):
        times[i, 0] = np.float32(fields[3 * i])
        times[i, 1] = np.float32(fields[3 * i + 1])
        phones.append(fields[3 * i + 2])
    return times, phones


def make_score(row: dict[str, Any]) -> tuple[int, list[list[Any]]]:
    """Return ``(tempo, notes)``, as ``score_loader`` reads a ``score.json``.

    Each note is ``[start, end, lyric, midi, phonemes]``, the layout
    ``egs2/acesinger/svs1/local/data_prep.py`` writes.
    """
    notes = []
    for st, et, lyric, midi, phns in zip(
        row["note_start_times"],
        row["note_end_times"],
        row["note_lyrics"],
        row["note_midi"],
        row["note_phns"],
    ):
        notes.append([st, et, lyric, int(midi), phns])
    return int(row["tempo"]), notes


def load_singing(audio_bytes: bytes, fs: int) -> np.ndarray:
    """Decode one Hub audio file to mono float32 at ``fs`` Hz."""
    singing, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if singing.ndim > 1:
        singing = singing.mean(axis=1)
    if sr != fs:
        singing = librosa.resample(
            singing, orig_sr=sr, target_sr=fs, res_type="soxr_hq"
        )
    return np.clip(singing, -1.0, 1.0)


class ACEOpencpopDataset(BaseDataset):
    """ACE-Opencpop dataset returning the inputs of ``GANSVSTask``.

    Reads the split that ``build`` saved as a Hugging Face dataset. Each
    sample carries the fields that ``SVSPreprocessor`` turns into model
    inputs: ``text`` (phonemes), ``singing`` (waveform, decoded and resampled
    to ``fs`` of ``dataset/config.yaml`` here), ``label`` (phoneme timing,
    ``svs_label``), ``score`` (music score, ``svs_score``) and ``sids``
    (singer id). Once ``collect_stats`` has dumped them to
    ``collect_feats_dir``, ``feats`` and ``pitch`` are added too, as
    ``--write_collected_feats true`` does in egs2. In ``inference`` mode the
    sample also carries ``utt_id``, which heads every inference output.

    Example:
        Declared in the training config through ``DataOrganizer``:

        .. code-block:: yaml

            dataset:
              train:
                - data_src_args:
                    split: train
                    collect_feats_dir: ${stats_dir}/train/collect_feats
    """

    fields = (
        Field("text", "text"),
        Field("label", "svs_label"),
        Field("score", "svs_score"),
        Field("sids", "number"),
        Field("singing", "audio"),
        Field("utt_id", "text", optional=True),
    )

    def __init__(
        self,
        split: str,
        recipe_dir: str | Path | None = None,
        collect_feats_dir: str | Path | None = None,
        inference: bool = False,
    ) -> None:
        """Open one split.

        Args:
            split: ``train``, ``valid`` or ``test``.
            recipe_dir: Recipe root; defaults to this recipe's directory.
            collect_feats_dir: Directory of the features dumped by
                ``collect_stats``. Not used until they exist.
            inference: Add ``utt_id`` to each sample, for the infer and
                measure stages.

        Raises:
            ValueError: If *split* is unknown.
            FileNotFoundError: If the split has not been built.
        """
        self.data = _load_split(split, recipe_dir)
        self.fs = int(_DATASET_CFG["fs"])
        self.inference = inference

        # The same dataset config serves collect_stats, which writes the
        # features, and train, which reads them back.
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
            else:
                logger.warning(
                    "%s has no collected features; fbank and pitch will be "
                    "computed on the fly.",
                    collect_feats_dir,
                )

    def __len__(self) -> int:
        """Return the number of utterances."""
        return len(self.data)

    def __getitem__(self, idx: int | str) -> dict[str, Any]:
        """Return the sample of the ``idx``-th utterance."""
        idx = int(idx)
        row = self.data[idx]
        sample = {
            "text": row["transcription"],
            "label": parse_label(row["label"]),
            "score": make_score(row),
            "sids": int(row["singer"]),
            "singing": load_singing(row["audio"]["bytes"], self.fs),
        }
        if self.inference:
            sample["utt_id"] = row["segment_id"]
            return sample

        if self.feats_reader is not None:
            # collect_stats keys its dumps by the dataset index (see
            # espnet3.components.data.collect_stats.collect_stats_batch), so
            # the split must be the one the features were collected on.
            feats = self.feats_reader[str(idx)]
            pitch = self.pitch_reader[str(idx)]
            sample["feats"] = np.asarray(feats, dtype=np.float32)
            sample["pitch"] = np.asarray(pitch, dtype=np.float32)
        return sample
