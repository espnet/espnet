"""LibriTTS dataset backed by recipe TSV manifests."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio

from egs3.libritts.esp2_gan_tts.dataset.builder import LibriTTSBuilder
from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field
from espnet3.utils.config_utils import load_config_with_defaults

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level config loading
# ---------------------------------------------------------------------------

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CONFIG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)
_DATASET_CFG = _CONFIG["dataset"]
_BUILDER_CFG = _CONFIG["builder"]

_SPLIT_MANIFEST_PATHS: dict[str, str] = {
    str(split): str(relpath)
    for split, relpath in _DATASET_CFG["split_manifest_paths"].items()
}


# ---------------------------------------------------------------------------
# Internal data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ManifestEntry:
    """One manifest row: utterance id, wav path, transcript, and speaker id."""

    utt_id: str
    wav_path: Path
    text: str
    sid: int


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _read_manifest(path: Path) -> list[ManifestEntry]:
    """Read ``utt_id<TAB>wav_path<TAB>text<TAB>sid`` lines as manifest entries."""
    entries: list[ManifestEntry] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            utt_id, wav_path, text, sid = line.split("\t", maxsplit=3)
            entries.append(
                ManifestEntry(
                    utt_id=utt_id,
                    wav_path=Path(wav_path),
                    text=text,
                    sid=int(sid),
                )
            )
    if not entries:
        raise RuntimeError(f"Manifest is empty: {path}")
    return entries


# ---------------------------------------------------------------------------
# Public dataset class
# ---------------------------------------------------------------------------


class LibriTTSDataset(BaseDataset):
    """LibriTTS dataset returning text/speech/spembs samples.

    The item fields are declared on each instance (``BaseDataset.fields``),
    since they depend on the constructor flags, and checked on the first
    item:
      - ``text``  : raw transcript string (tokenized by ``CommonPreprocessor``
        during training, by ``Text2Speech`` itself at inference)
      - ``speech``: float32 waveform, when ``load_speech``
      - ``spembs``: float32 speaker embedding (x-vector) loaded from a ``.pt``
        file, when ``load_xvector``
      - ``utt_id``, ``wav_path``, ``raw_text``: the utterance id that heads
        every inference output and the references the ``measure`` stage
        scores against, when ``inference``; all plain ``str``

    Examples:
        Declared from ``conf/training_vits_speechbrain.yaml`` through ``DataOrganizer``:
        ```yaml
        dataset:
          train:
            - data_src_args:
                split: train
                manifest_path: ${data_dir}/manifests_filtered/train.tsv
                xvector_dir: ${xvector.save_path}/${xvector.spk_embed_tag}_train
        ```

        Or directly, e.g. to inspect a split without loading audio:
        ```python
        ds = LibriTTSDataset(
            split="valid",
            recipe_dir="egs3/libritts/esp2_gan_tts",
            load_speech=False,
            load_xvector=False,
        )
        len(ds)         # -> number of manifest rows
        ds[0]["text"]   # -> 'It is a ...'
        [f.name for f in ds.fields]  # -> ['text']
        ```
    """

    def __init__(
        self,
        split: str,
        recipe_dir: str | Path | None = None,
        manifest_path: str | Path | None = None,
        load_speech: bool = True,
        load_xvector: bool = True,
        xvector_dir: str | Path | None = None,
        inference: bool = False,
        fs: int | None = int(_BUILDER_CFG["fs"]),
    ) -> None:
        """Load one split's manifest and declare what each sample carries.

        Args:
            split: Split name (``train`` / ``valid`` / ``test``). Selects the
                default manifest from ``dataset/config.yaml`` when
                *manifest_path* is not given.
            recipe_dir: Recipe root. Defaults to this file's recipe directory.
            manifest_path: Explicit manifest to read, absolute or relative to
                *recipe_dir*. Takes precedence over *split*; the recipe uses
                it to point at the ``remove_long_short`` filtered manifests.
            load_speech: Read the waveform into ``speech``. Turn off for
                text-only passes such as token-list creation, and at
                inference, where Text2Speech never reads it.
            load_xvector: Load the per-utterance x-vector into ``spembs``.
            xvector_dir: Directory of ``<utt_id>.pt`` embeddings written by
                the ``compute_xvectors`` stage. Required when *load_xvector*.
            inference: Also return ``utt_id``, ``wav_path`` and ``raw_text``,
                which the infer and measure stages need.
            fs: Target sampling rate of ``speech``. Defaults to ``builder.fs``
                in ``dataset/config.yaml``, the rate ``build`` already resampled
                the audio to, so normally no work happens here. A wav at any
                other rate (e.g. a stale manifest pointing at the 24 kHz
                originals) is resampled on the fly, as the F5-TTS LibriTTS
                dataset does, and a warning is logged once so the slow path
                does not go unnoticed. Pass ``None`` to keep each file's own
                rate.

        Raises:
            ValueError: If *load_xvector* is set without *xvector_dir*, or
                *split* is unknown and no *manifest_path* was given.
            FileNotFoundError: If *xvector_dir* or the manifest is missing.
            RuntimeError: If the dataset has not been built yet.

        Examples:
            ```python
            LibriTTSDataset(
                split="test",
                recipe_dir="egs3/libritts/esp2_gan_tts",
                load_speech=False,
                load_xvector=False,
            )
            ```
        """
        self.split = split
        self.load_speech = load_speech
        self.load_xvector = load_xvector
        self.inference = inference
        self.fs = None if fs is None else int(fs)
        self._warned_resample = False

        fields = [Field("text", "text")]
        if self.load_speech:
            fields.append(Field("speech", "audio"))
        if self.load_xvector:
            fields.append(Field("spembs", "vector"))
        if self.inference:
            fields.extend(
                (
                    Field("utt_id", "text"),
                    Field("wav_path", "text"),
                    Field("raw_text", "text"),
                )
            )
        self.fields = tuple(fields)

        recipe_root = (
            Path(recipe_dir).resolve()
            if recipe_dir is not None
            else Path(__file__).resolve().parents[1]
        )
        self.data_dir = recipe_root / _BUILDER_CFG["data_path"]

        if self.load_xvector:
            if xvector_dir is None:
                raise ValueError(
                    "xvector_dir must be supplied when load_xvector is True. "
                    "Pass it via data_src_args in the training config, e.g. "
                    "xvector_dir: ${xvector.save_path}/${xvector.spk_embed_tag}_train"
                )
            self.xvector_dir = Path(xvector_dir)
            if not self.xvector_dir.is_dir():
                raise FileNotFoundError(
                    f"xvector_dir does not exist: {self.xvector_dir}. "
                    "Run compute_xvectors stage first."
                )
        else:
            self.xvector_dir = None

        builder = LibriTTSBuilder()
        if not builder.is_built(recipe_dir=recipe_root):
            raise RuntimeError(
                "Dataset is not built yet. Run create_dataset stage first."
            )

        # Caller-supplied manifest_path wins. Otherwise fall back to the
        # split-keyed default from dataset/config.yaml (unfiltered manifest).
        if manifest_path is not None:
            resolved_manifest = Path(manifest_path)
            if not resolved_manifest.is_absolute():
                resolved_manifest = (recipe_root / resolved_manifest).resolve()
        else:
            if split not in _SPLIT_MANIFEST_PATHS:
                raise ValueError(
                    f"Unknown split '{split}'. Expected one of "
                    f"{sorted(_SPLIT_MANIFEST_PATHS)}"
                )
            resolved_manifest = self.data_dir / _SPLIT_MANIFEST_PATHS[split]
        if not resolved_manifest.is_file():
            raise FileNotFoundError(f"Manifest not found: {resolved_manifest}")
        self.manifest_path = resolved_manifest
        self._entries = _read_manifest(resolved_manifest)

    def __len__(self) -> int:
        """Return the number of manifest rows."""
        return len(self._entries)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return row ``idx`` with the fields declared in ``self.fields``."""
        entry = self._entries[int(idx)]
        sample: dict[str, Any] = {
            "text": entry.text,
        }
        if self.load_speech:
            speech, speech_fs = sf.read(str(entry.wav_path))
            sample["speech"] = np.asarray(speech, dtype=np.float32)
            if self.fs is not None and speech_fs != self.fs:
                # Resample if a target sampling rate is specified and
                # different from the original. The create_dataset stage
                # already wrote the audio at `fs`, so this only runs for a
                # manifest that still points at the originals.
                if not self._warned_resample:
                    logger.warning(
                        "%s is sampled at %d Hz, resampling to %d Hz on the "
                        "fly. Re-run create_dataset so the manifests point at "
                        "the resampled audio and avoid this cost every epoch.",
                        entry.wav_path,
                        speech_fs,
                        self.fs,
                    )
                    self._warned_resample = True
                sample["speech"] = (
                    torchaudio.functional.resample(
                        torch.from_numpy(sample["speech"]),
                        orig_freq=speech_fs,
                        new_freq=self.fs,
                    )
                    .numpy()
                    .astype(np.float32)
                )
        if self.load_xvector:
            pt_path = self.xvector_dir / f"{entry.utt_id}.pt"
            if not pt_path.is_file():
                raise FileNotFoundError(f"X-vector missing: {pt_path}")
            spembs = torch.load(str(pt_path), map_location="cpu")
            if isinstance(spembs, torch.Tensor):
                spembs = spembs.numpy()
            sample["spembs"] = np.asarray(spembs, dtype=np.float32).squeeze()
        if self.inference:
            # The utterance id heads every inference output; wav_path and
            # raw_text are the references the measure stage scores against.
            sample.update(
                {
                    "utt_id": str(entry.utt_id),
                    "wav_path": str(entry.wav_path),
                    "raw_text": entry.text,
                }
            )
        return sample
