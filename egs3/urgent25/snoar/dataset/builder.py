"""Task-ready files of the URGENT 2025 SNOAR recipe.

``prepare_source`` converts the URGENT 2025 training data and the URGENT 2026
track-1 dev set, as the challenge scripts prepare them
(https://github.com/urgent-challenge), into OMNIIO stores
(``<root>/<subset>/metadata.parquet`` plus FLAC blobs), which the on-the-fly
mixer :class:`~espnet3.systems.snoar.src.data.urgent.UrgentMixDataset` reads.
It takes one file list per subset: ``<id> <path>`` lines (``<id> <fs>
<path>``, the challenge's resampled lists, work too). Stores that already
exist are used as they are.

``build`` then writes into ``out_dir``:

- the URGENT 2026 track-1 dev set resampled to 16 kHz (``dev16k/``) and its
  manifest ``manifest/dev.jsonl``, which ``infer`` and ``measure`` read;
- with ``commercial_only``, the per-file noise license record and the
  commercial-use lists (:mod:`egs3.urgent25.snoar.dataset.licenses`), which
  ``conf/training_supervised_commercial_bsrnn.yaml`` reads. The default pool
  (``conf/training_supervised_bsrnn.yaml``) uses every file and needs no
  license metadata.
"""

from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from egs3.urgent25.snoar.dataset.licenses import (
    audit_noise_licenses,
    write_license_record,
)
from espnet3.components.data.dataset_builder import DatasetBuilder

logger = logging.getLogger(__name__)

LICENSE_FILES = (
    "noise_licenses.tsv",
    "noise_attribution.tsv",
    "commercial_allow.txt",
    "musan_noise_commercial.txt",
)
DEV_MANIFEST = "manifest/dev.jsonl"
# Inputs of the license audit, so a cached audit is redone when they change.
AUDIT_STAMP = "license_audit.json"
DEV_SUBSETS = ("dev_noisy", "dev_clean")


def read_source_list(path: str | Path) -> List[Tuple[str, str]]:
    """Read a prepared file list as ``(id, path)`` pairs.

    Args:
        path: Text file of ``<id> <path>`` or ``<id> <fs> <path>`` lines (the
            URGENT challenge's resampled lists); blank lines are skipped.

    Returns:
        One ``(id, audio_path)`` pair per line, in file order.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If a line has fewer than two fields, an id repeats, or
            the list is empty.

    Examples:
        >>> read_source_list("data/tmp/fsd50k_noise_resampled_train.scp")
        ... # doctest: +SKIP
        [('fsd50k_64760', '/data/fsd50k/resampled/64760.wav'), ...]
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"file list not found: {path}")
    pairs, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) < 2:
                raise ValueError(f"{path}:{lineno}: expected `<id> [<fs>] <path>`")
            if fields[0] in seen:
                raise ValueError(f"{path}:{lineno}: id {fields[0]!r} repeats")
            seen.add(fields[0])
            pairs.append((fields[0], fields[-1]))
    if not pairs:
        raise ValueError(f"file list is empty: {path}")
    return pairs


def write_omniio_store(
    root: str | Path,
    source_lists: Mapping[str, str],
    num_workers: int = 0,
) -> Dict[str, int]:
    """Convert prepared file lists into OMNIIO subsets under ``root``.

    Each subset is written with
    :func:`~espnet3.components.data.omniio_dataset.dump_blob` (FLAC, ids from
    the list), which skips ids already in the blob and marks the subset
    complete only when every id is in it, so an interrupted conversion is
    resumed by running it again.

    Args:
        root: Store root; subset ``<name>`` goes to ``<root>/<name>/``.
        source_lists: ``{subset: file list}``, e.g. ``{"noise_fsd50k":
            "data/tmp/fsd50k_noise_resampled_train.scp"}``.
        num_workers: Encoding worker processes (0 runs in-process).

    Returns:
        ``{subset: number of files}``.

    Raises:
        FileNotFoundError: If a list or one of its audio files is missing.
        ValueError: If a list is malformed (see :func:`read_source_list`).

    Examples:
        >>> write_omniio_store("/data/urgent2025",
        ...                    {"rir_dns5": "data/tmp/dns5_rirs.scp"})
        ... # doctest: +SKIP
        {'rir_dns5': 60000}
    """
    from espnet3.components.data.omniio_dataset import dump_blob, is_blob_dumped

    counts = {}
    for subset, list_path in source_lists.items():
        pairs = read_source_list(list_path)
        missing = [p for _, p in pairs if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(
                f"{subset}: {len(missing)} of {len(pairs)} files in {list_path} "
                f"are missing, e.g. {missing[0]}"
            )
        target = Path(root) / subset
        if not is_blob_dumped(target):
            dump_blob(
                target,
                "audio",
                [p for _, p in pairs],
                [i for i, _ in pairs],
                num_workers=num_workers,
                target_format="flac",
            )
        counts[subset] = len(pairs)
        logger.info("OMNIIO store %s: %d files", target, len(pairs))
    return counts


def _is_subset_ready(root: Path, subset: str, source_lists: Mapping) -> bool:
    """Return whether a subset can be read: complete, or prebuilt elsewhere.

    A subset converted here has the ``.dump_complete`` marker; a subset with
    no list is a store made outside this recipe and only needs its metadata.
    """
    from espnet3.components.data.omniio_dataset import is_blob_dumped

    if subset in source_lists:
        return is_blob_dumped(root / subset)
    return (root / subset / "metadata.parquet").is_file()


def _read_store_audio(row: dict, fs: int) -> np.ndarray:
    """Read channel 0 of one OMNIIO store row, resampled to ``fs``.

    Args:
        row: Row of ``metadata.parquet`` (``path``, ``start_byte``,
            ``end_byte``).
        fs: Output sampling rate.

    Returns:
        Float32 samples.
    """
    with open(row["path"], "rb") as f:
        f.seek(int(row["start_byte"]))
        data = f.read(int(row["end_byte"]) - int(row["start_byte"]))
    x, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    x = x[:, 0]
    if rate != fs:
        g = np.gcd(int(fs), int(rate))
        x = resample_poly(x, fs // g, rate // g).astype(np.float32)
    return x


def write_dev_set(dev_root: Path, out_dir: Path, fs: int = 16000) -> int:
    """Write the URGENT 2026 dev set at ``fs`` and its manifest.

    Args:
        dev_root: OMNIIO store of URGENT 2026 with ``dev_noisy`` and
            ``dev_clean`` subsets.
        out_dir: Output directory; FLAC files go to ``dev16k/{noisy,clean}``.
        fs: Output sampling rate.

    Returns:
        The number of recordings written.

    Raises:
        ValueError: If a noisy recording has no clean reference.
    """
    import pyarrow.parquet as pq

    clean = {
        r["id"]: r
        for r in pq.read_table(dev_root / "dev_clean" / "metadata.parquet").to_pylist()
    }
    noisy = pq.read_table(dev_root / "dev_noisy" / "metadata.parquet").to_pylist()
    missing = [r["id"] for r in noisy if r["id"] not in clean]
    if missing:
        raise ValueError(
            f"{len(missing)} dev recordings lack a reference: {missing[:3]}"
        )
    for kind in ("noisy", "clean"):
        (out_dir / "dev16k" / kind).mkdir(parents=True, exist_ok=True)
    manifest = out_dir / DEV_MANIFEST
    manifest.parent.mkdir(parents=True, exist_ok=True)
    # Written beside the manifest and renamed once every file is converted,
    # so a failed run never leaves a partial manifest that is_built accepts.
    tmp = manifest.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in noisy:
            paths = {}
            for kind, src in (("noisy", row), ("clean", clean[row["id"]])):
                paths[kind] = out_dir / "dev16k" / kind / f"{row['id']}.flac"
                sf.write(paths[kind], _read_store_audio(src, fs), fs)
            f.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "audio": str(paths["noisy"]),
                        "speech_ref": str(paths["clean"]),
                    }
                )
                + "\n"
            )
    os.replace(tmp, manifest)
    return len(noisy)


def _make_audit_stamp(
    urgent_root, fsd50k_meta, fma_meta, fsdkaggle_meta, musan_noise
) -> Dict[str, object]:
    """Describe the inputs of the license audit (paths and metadata versions)."""
    stamp: Dict[str, object] = {
        "urgent_root": str(Path(urgent_root).resolve()) if urgent_root else None,
        "fsd50k_meta": str(fsd50k_meta) if fsd50k_meta else None,
        "fma_meta": str(fma_meta) if fma_meta else None,
        "fsdkaggle_meta": str(fsdkaggle_meta) if fsdkaggle_meta else None,
        "musan_noise": str(musan_noise) if musan_noise else None,
    }
    if urgent_root:
        for subset in ("noise_fsd50k", "noise_fma_novocal", "noise_dns5"):
            meta = Path(urgent_root) / subset / "metadata.parquet"
            if meta.is_file():
                st = meta.stat()
                stamp[subset] = [st.st_size, int(st.st_mtime)]
    return stamp


def _read_audit_stamp(out_dir: Path) -> Optional[Dict[str, object]]:
    path = out_dir / AUDIT_STAMP
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Urgent25Builder(DatasetBuilder):
    """Convert the URGENT data to OMNIIO stores, then write the dev set and lists.

    Every method takes the ``create_dataset`` section of the training config
    as keyword arguments:

    .. code-block:: yaml

        create_dataset:
          urgent_root: ${oc.env:URGENT25_ROOT}   # OMNIIO store (written if missing)
          dev_root: ${oc.env:URGENT26_ROOT}      # OMNIIO store of the dev set
          out_dir: ${data_dir}
          # Prepared file lists (`<id> [<fs>] <path>`), one per subset; only
          # needed to create the stores. Omit them to use existing stores.
          source_lists:
            speech_dns5: /path/to/dns5_clean_read_speech_resampled_train.scp
            noise_fsd50k: /path/to/fsd50k_noise_resampled_train.scp
            rir_dns5: /path/to/dns5_rirs.scp
          dev_source_lists:
            dev_noisy: /path/to/urgent26_dev_noisy.scp
            dev_clean: /path/to/urgent26_dev_clean.scp
          num_workers: 32
          commercial_only: false

    With ``commercial_only`` the license audit also needs ``fsd50k_meta``,
    ``fma_meta`` and optionally ``fsdkaggle_meta`` and ``musan_noise``.
    """

    def is_source_prepared(
        self,
        urgent_root: Optional[str] = None,
        dev_root: Optional[str] = None,
        source_lists: Optional[Mapping[str, str]] = None,
        dev_source_lists: Optional[Mapping[str, str]] = None,
        **_,
    ) -> bool:
        """Return whether every store subset the recipe reads can be read.

        Args:
            urgent_root: OMNIIO store of URGENT 2025.
            dev_root: OMNIIO store of the URGENT 2026 dev set.
            source_lists: Prepared lists of the URGENT 2025 subsets.
            dev_source_lists: Prepared lists of ``dev_noisy``/``dev_clean``.

        Returns:
            ``True`` when each subset with a list has been converted
            completely and the other needed subsets (``noise_fsd50k``,
            ``dev_noisy``, ``dev_clean``) exist.
        """
        if not (urgent_root and dev_root):
            return False
        source_lists = dict(source_lists or {})
        dev_source_lists = dict(dev_source_lists or {})
        urgent = set(source_lists) | {"noise_fsd50k"}
        return all(
            _is_subset_ready(Path(urgent_root), sub, source_lists) for sub in urgent
        ) and all(
            _is_subset_ready(Path(dev_root), sub, dev_source_lists)
            for sub in DEV_SUBSETS
        )

    def prepare_source(
        self,
        urgent_root: Optional[str] = None,
        dev_root: Optional[str] = None,
        source_lists: Optional[Mapping[str, str]] = None,
        dev_source_lists: Optional[Mapping[str, str]] = None,
        num_workers: Optional[int] = None,
        **_,
    ) -> None:
        """Convert the prepared file lists into the OMNIIO stores.

        Args:
            urgent_root: Where the URGENT 2025 store is written.
            dev_root: Where the URGENT 2026 dev store is written.
            source_lists: ``{subset: file list}`` of the URGENT 2025 data.
            dev_source_lists: ``{"dev_noisy": list, "dev_clean": list}``.
            num_workers: Encoding workers; defaults to ``$NWORK`` or 0.

        Raises:
            FileNotFoundError: If a needed store is missing and no file list
                is given for it, or a listed file is missing.
            ValueError: If ``urgent_root`` or ``dev_root`` is unset.
        """
        if not (urgent_root and dev_root):
            raise ValueError(
                "create_dataset.urgent_root and dev_root must be set (URGENT25_ROOT, "
                "URGENT26_ROOT): where the OMNIIO stores are or are written"
            )
        source_lists = dict(source_lists or {})
        dev_source_lists = dict(dev_source_lists or {})
        missing = [
            str(Path(root) / sub)
            for root, subs, lists in (
                (urgent_root, ("noise_fsd50k",), source_lists),
                (dev_root, DEV_SUBSETS, dev_source_lists),
            )
            for sub in subs
            if sub not in lists
            and not (Path(root) / sub / "metadata.parquet").is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"OMNIIO store subsets not found: {missing}. Prepare the URGENT "
                "2025 training data and the URGENT 2026 track-1 dev set with the "
                "challenge scripts (https://github.com/urgent-challenge) and list "
                "their files under create_dataset.source_lists / dev_source_lists "
                "(`<id> [<fs>] <path>` per line); create_dataset then writes the "
                "stores."
            )
        workers = (
            int(os.environ.get("NWORK", "0")) if num_workers is None else num_workers
        )
        write_omniio_store(urgent_root, source_lists, num_workers=workers)
        write_omniio_store(dev_root, dev_source_lists, num_workers=workers)

    def is_built(
        self,
        urgent_root: Optional[str] = None,
        out_dir: Optional[str] = None,
        commercial_only: bool = False,
        fsd50k_meta: Optional[str] = None,
        fma_meta: Optional[str] = None,
        fsdkaggle_meta: Optional[str] = None,
        musan_noise: Optional[str] = None,
        **_,
    ) -> bool:
        """Return whether the dev manifest (and an up-to-date audit) exist.

        Args:
            urgent_root: OMNIIO store of URGENT 2025.
            out_dir: Output directory of :meth:`build`.
            commercial_only: Whether the license lists are needed.
            fsd50k_meta / fma_meta / fsdkaggle_meta / musan_noise: Audit
                inputs; with ``commercial_only`` the lists count as built
                only when they were written from these inputs and the
                current store.

        Returns:
            Whether :meth:`build` has nothing left to do.
        """
        if not out_dir:
            return False
        out = Path(out_dir)
        if not (out / DEV_MANIFEST).is_file():
            return False
        if not commercial_only:
            return True
        stamp = _make_audit_stamp(
            urgent_root, fsd50k_meta, fma_meta, fsdkaggle_meta, musan_noise
        )
        return all((out / f).is_file() for f in LICENSE_FILES) and (
            _read_audit_stamp(out) == stamp
        )

    def build(
        self,
        urgent_root: Optional[str] = None,
        dev_root: Optional[str] = None,
        out_dir: Optional[str] = None,
        fsd50k_meta: Optional[str] = None,
        fma_meta: Optional[str] = None,
        fsdkaggle_meta: Optional[str] = None,
        musan_noise: Optional[str] = None,
        commercial_only: bool = False,
        **_,
    ) -> None:
        """Write the dev set and, with ``commercial_only``, run the audit.

        Args:
            urgent_root: OMNIIO store of URGENT 2025.
            dev_root: OMNIIO store of the URGENT 2026 dev set.
            out_dir: Output directory.
            fsd50k_meta: Extracted ``FSD50K.metadata``.
            fma_meta: Extracted ``fma_metadata``.
            fsdkaggle_meta: FSDKaggle2018 ``meta`` directory (optional).
            musan_noise: MUSAN ``noise`` directory (optional).
            commercial_only: Run the license audit.

        Raises:
            ValueError: If ``out_dir`` is unset, or ``commercial_only`` is set
                without ``fsd50k_meta`` and ``fma_meta``.
        """
        if not out_dir:
            raise ValueError("create_dataset.out_dir must be set")
        out = Path(out_dir)
        stamp = _make_audit_stamp(
            urgent_root, fsd50k_meta, fma_meta, fsdkaggle_meta, musan_noise
        )
        audit_done = all((out / f).is_file() for f in LICENSE_FILES) and (
            _read_audit_stamp(out) == stamp
        )
        if commercial_only and not audit_done:
            if not (fsd50k_meta and fma_meta):
                raise ValueError(
                    "commercial_only needs create_dataset.fsd50k_meta and "
                    "fma_meta: extract "
                    "FSD50K.metadata.zip (https://zenodo.org/records/4060432) and "
                    "fma_metadata.zip (https://github.com/mdeff/fma)"
                )
            rows = audit_noise_licenses(
                Path(urgent_root),
                Path(fsd50k_meta),
                Path(fma_meta),
                Path(fsdkaggle_meta) if fsdkaggle_meta else None,
                Path(musan_noise) if musan_noise else None,
            )
            logger.info("license audit: %s", write_license_record(rows, out))
            with open(out / AUDIT_STAMP, "w", encoding="utf-8") as f:
                json.dump(stamp, f, indent=1)
        if not (out / DEV_MANIFEST).is_file():
            n = write_dev_set(Path(dev_root), out)
            logger.info("dev set: %d recordings -> %s", n, out / DEV_MANIFEST)
