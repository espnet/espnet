"""ESC-50 dataset: clips and labels selected by SQL from the omniio dump."""

from __future__ import annotations

import json
import math
from importlib import resources
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.signal import resample_poly

from egs3.esc50.esp2_cls.dataset.builder import _resolve_fold
from espnet3.components.data.omniio_dataset import OmniIODataset
from espnet3.utils.config_utils import load_config_with_defaults

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CONFIG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)
DEFAULT_QUERY = str(_CONFIG["dataset"]["default_query"])
LABEL_QUERY = str(_CONFIG["dataset"]["label_query"])
SAMPLING_RATE = int(_CONFIG["dataset"]["sampling_rate"])


def resample(speech: np.ndarray, orig_rate: int, new_rate: int) -> np.ndarray:
    """Resample a waveform with a polyphase filter.

    Args:
        speech: Waveform, time on the last axis.
        orig_rate: Sampling rate of ``speech``.
        new_rate: Sampling rate to return.

    Returns:
        ``speech`` as float32 at ``new_rate``; the input when the rates match.

    Examples:
        >>> resample(np.zeros(441, dtype=np.float32), 44100, 16000).shape
        (160,)
    """
    if orig_rate == new_rate:
        return speech
    gcd = math.gcd(int(orig_rate), int(new_rate))
    out = resample_poly(speech, int(new_rate) // gcd, int(orig_rate) // gcd, axis=-1)
    return out.astype(np.float32)


def read_label(record: str) -> str:
    """Return the category name of a clip's JSON record, as one token.

    Examples:
        >>> read_label('{"label": "chirping birds", "target": 14, "fold": 1}')
        'chirping_birds'
    """
    return str(json.loads(record)["label"]).strip().replace(" ", "_")


def iter_training_labels(dump_root: str | Path | None = None):
    """Yield raw training labels in dump ID order without reading audio.

    Args:
        dump_root: Root containing the omniio text dump.

    Yields:
        Normalized classification labels for the selected held-out fold.
    """
    rows = OmniIODataset(
        query=LABEL_QUERY,
        fields={"label": "text"},
        params={"split": "train", "fold": int(_resolve_fold())},
        dump_root=dump_root,
    )
    for record in rows.iter_field("label"):
        yield read_label(record)


class ESC50OmniIODataset(OmniIODataset):
    """ESC-50 items (``speech``, ``label``) selected by a DuckDB query.

    ``speech`` is the clip resampled to ``sampling_rate`` (the dump keeps the
    corpus's 44.1 kHz), ``label`` the category name (``dog``,
    ``washing_machine``): the same items as the raw-ESC-50 dataset.

    Args:
        split: ``train`` (every fold but the held-out one) or ``valid`` /
            ``test`` (the held-out fold, which is both, as in ESPnet2).
        fold: Held-out fold; defaults to ``$ESC50_FOLD``, else the recipe's
            default fold.
        query: DuckDB query over the omniio dump; see
            :class:`~espnet3.components.data.omniio_dataset.OmniIODataset`
            for the columns it must return. Defaults to ``default_query`` in
            ``dataset/omniio/config.yaml``. It binds ``$split`` and ``$fold``.
        params: Extra values for the query's ``$name`` parameters.
        dump_root: omniio dump root the query's paths are relative to;
            defaults to ``$OMNIIO_DUMP_ROOT``.
        sampling_rate: Rate ``speech`` is returned at.
        total_shards: Shards the rows are split into (normally the world
            size); each GPU then loads only its shard's index.
        dist_world_size: Distributed world size; defaults to ``total_shards``.
        shard_by: Column whose hash picks each row's shard.

    Examples:
        >>> ds = ESC50OmniIODataset(split="valid", fold=1)  # doctest: +SKIP
        >>> sorted(ds[0])  # doctest: +SKIP
        ['label', 'speech']
    """

    def __init__(
        self,
        split: str,
        fold: int | str | None = None,
        query: str | None = None,
        params: Mapping[str, Any] | None = None,
        dump_root: str | Path | None = None,
        sampling_rate: int = SAMPLING_RATE,
        total_shards: int | None = None,
        dist_world_size: int | None = None,
        shard_by: str = "id",
    ) -> None:
        """Check ``query`` (or the default one) against the dump."""
        if split not in ("train", "valid", "test"):
            raise ValueError(f"split must be train, valid or test, got {split!r}")
        params = dict(params or {})
        params.setdefault("split", split)
        params.setdefault("fold", int(fold if fold is not None else _resolve_fold()))
        self.sampling_rate = int(sampling_rate)
        super().__init__(
            query=query or DEFAULT_QUERY,
            fields={"speech": "audio", "label": "text"},
            params=params,
            dump_root=dump_root,
            total_shards=total_shards,
            dist_world_size=dist_world_size,
            shard_by=shard_by,
        )

    def _read_blob(self, modality: str, path: str, start: int, size: int) -> Any:
        """Read a blob item: audio resampled, text decoded to the label."""
        if modality == "text":
            return read_label(super()._read_blob(modality, path, start, size))
        from omniio import interface

        entry = interface.audio_read(path, start, size)
        array = entry.array
        if array.ndim == 2 and array.shape[1] == 1:
            array = array[:, 0]
        return resample(array, entry.sample_rate, self.sampling_rate)
