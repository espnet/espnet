"""ESC-50 builder: dump the raw corpus to omniio blobs.

``create_dataset`` runs the two halves of :class:`DatasetBuilder`:

1. ``prepare_source`` is inherited from the raw-ESC-50 builder in
   ``dataset/builder.py``: it only checks that the corpus is reachable
   (``source_dir`` or ``$ESC50``), and is skipped when a finished dump exists.
2. ``build`` dumps the 2000 clips with omniio's ``Blob.append``: the audio to
   ``<dump_root>/audio/esc50/all`` and one JSON record per clip
   (``label``, ``target``, ``fold``, ``esc10``) to
   ``<dump_root>/text/esc50/all``, both keyed by the clip's file stem. It then
   writes the label manifests ``prepare_labels`` reads.

Training and inference read only the dump (see ``dataset.py``). A dump made
elsewhere, for example one shared by another user, needs no raw corpus.
"""

from __future__ import annotations

import json
import logging
from importlib import resources
from pathlib import Path

from egs3.esc50.esp2_cls.dataset.builder import _CFG as _SOURCE_CFG
from egs3.esc50.esp2_cls.dataset.builder import (
    ESC50Builder,
    _read_metadata,
    _resolve_fold,
    _resolve_source_root,
    resolve_data_root,
)
from egs3.esc50.esp2_cls.dataset.omniio.dataset import LABEL_QUERY, read_label
from espnet3.components.data.omniio_dataset import (
    OmniIODataset,
    dump_blob,
    get_blob_dir,
    is_blob_dumped,
    resolve_dump_root,
)
from espnet3.utils.config_utils import load_config_with_defaults

logger = logging.getLogger(__name__)


def _load_builder_config() -> dict:
    """Return the ``builder`` section of this package's ``config.yaml``."""
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
CORPUS = str(_CFG["corpus"])
SUBSET = str(_CFG["subset"])


class ESC50OmniIOBuilder(ESC50Builder):
    """Locate raw ESC-50 if needed, then dump it to omniio blobs.

    Every method accepts the ``create_dataset`` options of the training
    config: ``recipe_dir``, ``source_dir``, ``dump_root`` (else
    ``$OMNIIO_DUMP_ROOT``) and ``num_workers``.

    Examples:
        >>> builder = ESC50OmniIOBuilder()
        >>> builder.is_built(recipe_dir=".", dump_root="/nonexistent")
        False
    """

    @staticmethod
    def _is_dumped(dump_root: str | Path | None) -> bool:
        """Return whether both blobs of the corpus are finished."""
        root = resolve_dump_root(dump_root)
        return all(
            is_blob_dumped(get_blob_dir(root, modality, CORPUS, SUBSET))
            for modality in ("audio", "text")
        )

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        dump_root: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Return whether the raw corpus is available or no longer needed."""
        if self._is_dumped(dump_root):
            return True
        return super().is_source_prepared(recipe_dir, source_dir=source_dir)

    def is_built(
        self,
        recipe_dir: str | Path,
        dump_root: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Return whether the dump is finished and the label manifests exist."""
        data_root = resolve_data_root(Path(recipe_dir).resolve())
        return self._is_dumped(dump_root) and all(
            (data_root / relpath).is_file()
            for relpath in _CFG["manifest_paths"].values()
        )

    def build(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        dump_root: str | Path | None = None,
        num_workers: int | None = None,
        **_kwargs,
    ) -> None:
        """Dump the clips if the dump is missing, then write the manifests.

        Raises:
            FileNotFoundError: If the raw corpus is needed but not found.
        """
        recipe_root = Path(recipe_dir).resolve()
        root = resolve_dump_root(dump_root)
        if not self._is_dumped(root):
            self._dump(recipe_root, source_dir, root, num_workers)
        else:
            logger.info("omniio dump of ESC-50 already exists; skipping")
        self._write_manifests(recipe_root, root)

    @staticmethod
    def _dump(
        recipe_root: Path,
        source_dir: str | Path | None,
        root: Path,
        num_workers: int | None,
    ) -> None:
        """Dump every clip and its record with ``Blob.append``."""
        source = _resolve_source_root(recipe_root, source_dir=source_dir)
        # The raw builder's metadata read: rows sorted by file name.
        rows = _read_metadata(source / _SOURCE_CFG["metadata_path"])
        audio_dir = source / _SOURCE_CFG["audio_subdir"]
        ids = [Path(row["filename"]).stem for row in rows]
        workers = int(
            _CFG["dump"]["num_workers"] if num_workers is None else num_workers
        )
        dump_blob(
            get_blob_dir(root, "audio", CORPUS, SUBSET),
            "audio",
            [str(audio_dir / row["filename"]) for row in rows],
            ids,
            num_workers=workers,
        )
        records = [
            json.dumps(
                {
                    # The dump spells the category with spaces.
                    "label": row["category"].strip().replace("_", " "),
                    "target": int(row["target"]),
                    "fold": int(row["fold"]),
                    "esc10": row["esc10"].strip() == "True",
                }
            )
            for row in rows
        ]
        dump_blob(
            get_blob_dir(root, "text", CORPUS, SUBSET),
            "text",
            records,
            ids,
            num_workers=workers,
            is_path=False,
            compression_level=3,
        )

    @staticmethod
    def _write_manifests(recipe_root: Path, root: Path) -> None:
        """Write ``<id> TAB - TAB <label>`` per clip of each split.

        Only ``prepare_labels`` reads these, and only their label column; the
        audio comes from the dump, so the path column is ``-``. The held-out
        fold is both valid and test, as in the raw recipe.
        """
        data_root = resolve_data_root(recipe_root)
        for split, relpath in _CFG["manifest_paths"].items():
            rows = OmniIODataset(
                query=LABEL_QUERY,
                fields={"label": "text"},
                params={"split": split, "fold": int(_resolve_fold())},
                dump_root=root,
            )
            ids = rows.keys()
            labels = [read_label(record) for record in rows.iter_field("label")]
            if not ids:
                raise RuntimeError(f"No clip found in the omniio dump for {split}")
            manifest = data_root / relpath
            manifest.parent.mkdir(parents=True, exist_ok=True)
            part = manifest.with_suffix(manifest.suffix + ".part")
            with part.open("w", encoding="utf-8") as fh:
                for utt_id, label in zip(ids, labels):
                    fh.write(f"{utt_id}\t-\t{label}\n")
            part.replace(manifest)
            logger.info("%s: wrote %d entries to %s", split, len(ids), manifest)
