"""WAXAL Lusoga dataset: manifest rows read from the pinned parquet files.

Each item has two fields: ``speech`` (16 kHz mono float32 samples decoded
from the clip's MP3) and ``text`` (the normalized transcript, ``norm_text``
in the manifest). The raw transcript stays in the manifest and is not used.
"""

from __future__ import annotations

import bisect
import csv
import io
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from egs3.waxal_lusoga.esp2_asr.dataset.builder import _CFG as _BUILDER_CFG
from egs3.waxal_lusoga.esp2_asr.dataset.builder import resolve_source_root
from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field
from espnet3.utils.config_utils import load_config_with_defaults

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CONFIG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)
_KNOWN_SPLITS = tuple(str(s) for s in _CONFIG["dataset"]["supported_splits"])


def read_manifest(path: Path) -> list[dict[str, str]]:
    """Read one manifest written by the builder (plain TSV, no quoting)."""
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


class WaxalLusogaDataset(BaseDataset):
    """ASR items (``speech``, ``text``) of one WAXAL Lusoga split.

    Args:
        split: One of ``train_clean``, ``valid_clean``, ``test_clean`` or
            ``test_official`` (see ``dataset/config.yaml``).
        recipe_dir: Recipe root; defaults to this recipe's directory.
        manifest_dir: Directory of the built manifests; defaults to
            ``<recipe_dir>/data/manifests``.
        source_dir: Directory holding the pinned parquet files; defaults to
            ``$WAXAL_LUSOGA``, else ``<recipe_dir>/download`` (as in the
            builder).

    Raises:
        ValueError: If ``split`` is unknown.
        FileNotFoundError: If the manifest or the source is missing. Run the
            ``create_dataset`` stage first.

    Examples:
        >>> dataset = WaxalLusogaDataset(split="valid_clean")  # doctest: +SKIP
        >>> sorted(dataset[0])  # doctest: +SKIP
        ['speech', 'text']
    """

    fields = (Field("speech", "audio"), Field("text", "text"))

    def __init__(
        self,
        split: str,
        recipe_dir: str | Path | None = None,
        manifest_dir: str | Path | None = None,
        source_dir: str | Path | None = None,
    ) -> None:
        """Load the split's manifest and locate its rows in the parquet files."""
        self.split = str(split)
        if self.split not in _KNOWN_SPLITS:
            known = ", ".join(_KNOWN_SPLITS)
            raise ValueError(f"Unknown split '{self.split}'. Expected one of: {known}")
        recipe_root = (
            Path(recipe_dir).resolve()
            if recipe_dir is not None
            else Path(__file__).resolve().parents[1]
        )
        manifests = (
            Path(manifest_dir)
            if manifest_dir is not None
            else recipe_root / str(_BUILDER_CFG["manifest_dir"])
        )
        manifest = manifests / f"{self.split}.tsv"
        if not manifest.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {manifest}. Run the create_dataset stage first."
            )
        self._rows = read_manifest(manifest)

        # Source: explicit argument, then $WAXAL_LUSOGA, then <recipe>/download,
        # as in the builder (build_info.json records no local path).
        self.source_root = resolve_source_root(recipe_root, source_dir)

        # Row groups are small (a few clips), so each item reads one group.
        # Keep, per file, the first row index of every row group.
        self._group_starts: dict[str, list[int]] = {}
        for rel in sorted({r["parquet_file"] for r in self._rows}):
            path = self.source_root / rel
            if not path.is_file():
                raise FileNotFoundError(f"Pinned source file not found: {path}")
            meta = pq.ParquetFile(path).metadata
            starts, total = [], 0
            for g in range(meta.num_row_groups):
                starts.append(total)
                total += meta.row_group(g).num_rows
            self._group_starts[rel] = starts
        self._files: dict[str, pq.ParquetFile] = {}

    def __getstate__(self) -> dict[str, Any]:
        """Drop open parquet handles so the dataset pickles into workers."""
        state = self.__dict__.copy()
        state["_files"] = {}
        return state

    def __len__(self) -> int:
        """Return the number of clips in the split."""
        return len(self._rows)

    def keys(self) -> list[str]:
        """Return the clip ids, in manifest order."""
        return [r["id"] for r in self._rows]

    def _read_audio_bytes(self, row: dict[str, str]) -> bytes:
        """Return the encoded MP3 bytes of one manifest row."""
        rel, index = row["parquet_file"], int(row["row_index"])
        parquet = self._files.get(rel)
        if parquet is None:
            parquet = self._files[rel] = pq.ParquetFile(self.source_root / rel)
        starts = self._group_starts[rel]
        group = bisect.bisect_right(starts, index) - 1
        table = parquet.read_row_group(group, columns=["id", "audio"])
        offset = index - starts[group]
        clip_id = table.column("id")[offset].as_py()
        if clip_id != row["id"]:
            raise RuntimeError(
                f"{rel} row {index} holds {clip_id}, manifest expects {row['id']}"
            )
        return table.column("audio")[offset].as_py()["bytes"]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return ``{"speech": float32 samples, "text": normalized transcript}``."""
        row = self._rows[int(idx)]
        speech, rate = sf.read(io.BytesIO(self._read_audio_bytes(row)), dtype="float32")
        if rate != int(_BUILDER_CFG["sample_rate"]) or speech.ndim != 1:
            raise RuntimeError(f"{row['id']}: {rate} Hz, shape {speech.shape}")
        return {
            "speech": np.asarray(speech, dtype=np.float32),
            "text": row["norm_text"],
        }
