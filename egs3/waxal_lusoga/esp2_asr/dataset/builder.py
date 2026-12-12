"""WAXAL Lusoga (sog_asr) dataset builder for the create_dataset stage.

``create_dataset`` runs the two halves of :class:`WaxalLusogaBuilder`:

1. ``prepare_source`` makes the 8 pinned files of ``google/WaxalNLP`` at
   commit 5f4d8ca available: the 7 sog_asr parquet shards (audio and
   transcripts) and the v2 split map. A file already present with the pinned
   sha256 is reused. A missing one is downloaded and verified against its
   pinned sha256. Where a data-provenance tool is configured (see
   :func:`check_provenance`), it must first confirm that signed provenance
   sheets cover every URL. A present file with a wrong hash stops the stage;
   it is never overwritten.
2. ``build`` applies the recipe's filters (``filters.py``) and writes one
   manifest per split, plus every removed clip with its reasons:

   * ``test_official``: the whole published v2 test split, text normalized
     only (test score 1);
   * ``train_clean``, ``valid_clean``: v2 train and validation after filter
     steps 2-4, the only data for training, the tokenizer and tuning;
   * ``test_clean``: v2 test after steps 2-4, minus the test clips whose
     normalized transcript also appears in the v2 validation split
     (test score 2).

   Before writing, the build re-runs the contamination checks on the clean
   splits (no speaker, audio or transcript shared between any two of them)
   and stops if any fails.

The manifests point into the parquet files by file and row; no audio is
copied. ``dataset.py`` reads them.
"""

from __future__ import annotations

import collections
import csv
import hashlib
import io
import json
import logging
import multiprocessing as mp
import os
import platform
import shutil
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from egs3.waxal_lusoga.esp2_asr.dataset.filters import (
    calculate_speaking_rate,
    get_char_reasons,
    get_rate_reason,
    get_tag_reasons,
    normalize,
    parse_id_number,
)
from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.config_utils import load_config_with_defaults
from espnet3.utils.download_utils import download_url

logger = logging.getLogger(__name__)


def _load_builder_config() -> dict:
    """Return the ``builder`` section of this package's ``config.yaml``."""
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
REVISION = str(_CFG["revision"])
PINNED_SHA256 = {str(k): str(v) for k, v in _CFG["pinned_sha256"].items()}
PINNED_SIZE = {str(k): int(v) for k, v in _CFG["pinned_size"].items()}
if set(PINNED_SIZE) != set(PINNED_SHA256):
    raise RuntimeError("config.yaml: pinned_size and pinned_sha256 list other files")
SPLIT_MAP = str(_CFG["split_map"])
PINNED_FILES = list(PINNED_SHA256)
PARQUET_FILES = [rel for rel in PINNED_FILES if rel != SPLIT_MAP]

# v2 split names in the split map, and the names used in our outputs.
V2_SPLITS = ("train", "validation", "test")
SHORT = {"train": "train", "validation": "valid", "test": "test"}
OUTPUT_SPLITS = ("train_clean", "valid_clean", "test_clean", "test_official")

#: Manifest columns. ``parquet_file`` is relative to the source root and
#: ``row_index`` counts rows from the start of that file. ``raw_text`` is the
#: published transcript escaped by :func:`escape` (read it with
#: :func:`unescape`); ``norm_text`` is ``normalize(raw transcript)``, the text
#: the model is trained and scored on.
MANIFEST_COLUMNS = (
    "id",
    "speaker_id",
    "duration_s",
    "parquet_file",
    "row_index",
    "audio_sha256",
    "raw_text",
    "norm_text",
)
BUILD_INFO = "build_info.json"
#: Version of the build procedure (the filter rules in this module and
#: ``filters.py``). Increase it with any change to them that can change the
#: manifests, so that earlier builds are not reused.
BUILD_VERSION = 1
#: ``config.yaml`` settings that change which clips are kept or how they are
#: read; with ``BUILD_VERSION`` they make up the preprocessing fingerprint of
#: a build.
PREPROCESSING_SETTINGS = (
    "split_map",
    "rate_band_factors",
    "expected_rate_band",
    "sample_rate",
    "channels",
)


# ---------------------------------------------------------------- source files


def resolve_source_root(
    recipe_root: Path,
    source_dir: str | Path | None = None,
) -> Path:
    """Return the directory that holds (or will hold) the pinned files.

    The order is: ``source_dir``, then the ``WAXAL_LUSOGA`` environment
    variable, then ``<recipe_dir>/download``. The directory need not exist.
    """
    if source_dir:
        return Path(source_dir).resolve()
    env_path = os.environ.get(str(_CFG["source_env_var"]))
    if env_path:
        return Path(env_path).resolve()
    return (recipe_root / str(_CFG["dataset_path"])).resolve()


def build_file_url(rel_path: str) -> str:
    """Return the download URL of one pinned file at the pinned revision."""
    prefix = str(_CFG["url_prefix"]).rstrip("/")
    return f"{prefix}/{_CFG['repo']}/resolve/{REVISION}/{rel_path}"


def _compute_file_sha256(path: Path) -> str:
    """Return the sha256 hex digest of a file, read in 4 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_preprocessing_fingerprint() -> str:
    """Return the sha256 of the preprocessing settings and the build version.

    It covers the ``PREPROCESSING_SETTINGS`` of ``config.yaml`` (read at call
    time) and ``BUILD_VERSION``. A build made with a different fingerprint is
    not reused.
    """
    settings = {key: _CFG[key] for key in PREPROCESSING_SETTINGS}
    settings["build_version"] = BUILD_VERSION
    return hashlib.sha256(
        json.dumps(settings, sort_keys=True, default=list).encode("utf-8")
    ).hexdigest()


def get_file_problem(root: Path, rel_path: str) -> str | None:
    """Return why one pinned file is unusable, or ``None`` when it is correct.

    Every pinned file is checked by its sha256 in ``config.yaml``.
    """
    path = root / rel_path
    if not path.is_file():
        return "missing"
    got, want = _compute_file_sha256(path), PINNED_SHA256[rel_path]
    if got != want:
        return f"sha256 {got} != pinned {want}"
    return None


def check_provenance(urls: list[str]) -> bool:
    """Run the site's data-provenance check on ``urls``, when one is configured.

    The check is optional, so that anyone can run the recipe. A site that uses
    the data-provenance tool (github.com/wavlab-speech/data-provenance-check)
    sets two environment variables, named in ``config.yaml``:

    * ``PROVENANCE_CHECK``: path of the tool's ``provenance_check.py``;
    * ``PROVENANCE_DIR``: directory of the signed provenance sheets.

    When ``PROVENANCE_CHECK`` is set, the tool must confirm that the sheets in
    ``PROVENANCE_DIR`` cover every URL
    (``provenance_check.py covers <url>... --dir <PROVENANCE_DIR>``). When it
    is not set, nothing is checked here; the caller still verifies every
    downloaded file against its pinned sha256.

    Args:
        urls: The URLs about to be downloaded.

    Returns:
        ``True`` if the tool ran and covered every URL, ``False`` if no tool
        is configured.

    Raises:
        RuntimeError: If the tool is configured but its script or the sheet
            directory is missing, or if a URL is not covered.
    """
    tool_var = str(_CFG["provenance_check_env_var"])
    dir_var = str(_CFG["provenance_dir_env_var"])
    script = os.environ.get(tool_var)
    if not script:
        logger.info(
            "%s is not set: no data-provenance check; each downloaded file is "
            "verified against its pinned sha256",
            tool_var,
        )
        return False
    if not Path(script).is_file():
        raise RuntimeError(
            f"Download refused: {tool_var} is set but {script} is not a file. "
            f"Point it to provenance_check.py, or unset it."
        )
    sheet_dir = os.environ.get(dir_var)
    if not sheet_dir or not Path(sheet_dir).is_dir():
        raise RuntimeError(
            f"Download refused: {tool_var} is set, so {dir_var} must name the "
            f"directory of signed provenance sheets (got {sheet_dir!r})."
        )
    cmd = [sys.executable, "-I", script, "covers", *urls, "--dir", sheet_dir]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    for line in (result.stdout + result.stderr).splitlines():
        logger.info("provenance_check: %s", line)
    if result.returncode != 0:
        raise RuntimeError(
            f"Download refused: the provenance sheets in {dir_var} do not "
            "cover every file (see the log above)."
        )
    return True


def download_pinned(root: Path, rel_paths: list[str]) -> None:
    """Download missing pinned files into ``root`` and verify each one.

    Only files listed in ``pinned_sha256`` can be requested. Each file goes to
    a ``.part`` file first and is renamed only once its sha256 matches the
    pin, so an interrupted or wrong download never looks complete.

    Raises:
        ValueError: If a path is not one of the pinned files.
        RuntimeError: If the provenance check, a download or a hash fails.
    """
    unknown = [rel for rel in rel_paths if rel not in PINNED_SHA256]
    if unknown:
        raise ValueError(f"Not pinned files: {unknown}")
    urls = [build_file_url(rel) for rel in rel_paths]
    check_provenance(urls)
    for rel, url in zip(rel_paths, urls):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        try:
            download_url(url=url, dst_path=partial, logger=logger)
        except (OSError, ValueError) as e:
            partial.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to download {url}: {e}") from e
        got, want = _compute_file_sha256(partial), PINNED_SHA256[rel]
        if got != want:
            raise RuntimeError(
                f"Downloaded {rel} but its sha256 {got} does not match the pin "
                f"{want}. It was left at {partial} for inspection."
            )
        partial.replace(target)
        logger.info("Downloaded and verified %s (sha256 %s)", rel, got)


# ---------------------------------------------------------------- reading


def _probe_row_group(task: tuple[str, str, int]) -> list[tuple]:
    """Decode every clip of one parquet row group (runs in a worker process).

    Args:
        task: ``(source_root, parquet_file, row_group)``.

    Returns:
        One ``(id, duration_s, audio_sha256, pcm_sha256, sample_rate,
        channels)`` tuple per clip. ``audio_sha256`` hashes the encoded MP3
        bytes; ``pcm_sha256`` hashes the decoded 16-bit samples.
    """
    root, rel, row_group = task
    table = pq.ParquetFile(Path(root) / rel).read_row_group(
        row_group, columns=["id", "audio"]
    )
    out = []
    for clip_id, audio in zip(
        table.column("id").to_pylist(), table.column("audio").to_pylist()
    ):
        data = audio["bytes"]
        pcm, sample_rate = sf.read(io.BytesIO(data), dtype="int16", always_2d=True)
        out.append(
            (
                clip_id,
                pcm.shape[0] / sample_rate,
                hashlib.sha256(data).hexdigest(),
                hashlib.sha256(np.ascontiguousarray(pcm).tobytes()).hexdigest(),
                sample_rate,
                pcm.shape[1],
            )
        )
    return out


def read_clips(root: Path, num_workers: int) -> dict[str, dict[str, Any]]:
    """Read every clip's metadata and decode its audio once.

    Returns:
        ``{id: record}``; each record has ``id``, ``speaker_id``,
        ``raw_text``, ``parquet_file``, ``row_index``, ``duration_s``,
        ``audio_sha256`` and ``pcm_sha256``.

    Raises:
        RuntimeError: If a clip is not mono 16 kHz, or ids repeat.
    """
    rows: dict[str, dict[str, Any]] = {}
    tasks = []
    for rel in PARQUET_FILES:
        parquet = pq.ParquetFile(root / rel)
        table = parquet.read(columns=["id", "speaker_id", "transcription"])
        for row_index, row in enumerate(table.to_pylist()):
            if row["id"] in rows:
                raise RuntimeError(f"Clip id {row['id']} appears twice")
            rows[row["id"]] = dict(
                id=row["id"],
                speaker_id=row["speaker_id"],
                raw_text=row["transcription"] or "",
                parquet_file=rel,
                row_index=row_index,
            )
        tasks += [(str(root), rel, g) for g in range(parquet.num_row_groups)]

    want_rate, want_channels = int(_CFG["sample_rate"]), int(_CFG["channels"])
    with mp.get_context("fork").Pool(max(1, num_workers)) as pool:
        for group in pool.imap_unordered(_probe_row_group, tasks, chunksize=8):
            for clip_id, dur, sha, pcm_sha, rate, channels in group:
                if rate != want_rate or channels != want_channels:
                    raise RuntimeError(
                        f"{clip_id}: {rate} Hz, {channels} channel(s); "
                        f"expected {want_rate} Hz, {want_channels} channel(s)"
                    )
                rows[clip_id].update(
                    duration_s=dur, audio_sha256=sha, pcm_sha256=pcm_sha
                )
    missing = [cid for cid, r in rows.items() if "duration_s" not in r]
    if missing:
        raise RuntimeError(f"{len(missing)} clips were not decoded: {missing[:5]}")
    return rows


# ---------------------------------------------------------------- filtering


def _apply_filters(rows: dict[str, dict[str, Any]], split_map: Path) -> dict[str, Any]:
    """Apply filter steps 1-4 and build the four output splits.

    Args:
        rows: Output of :func:`read_clips`.
        split_map: Path of the v2 split map CSV (columns ``id``, ``v2_split``).

    Returns:
        A dict with ``splits`` (output split name -> list of records),
        ``official`` (v2 split -> records), ``removed`` (id -> (steps,
        reasons)), ``split_of`` (id -> v2 split), ``rate_median``,
        ``rate_band``, ``step1_dropped`` and ``double_groups``.

    Raises:
        RuntimeError: If the recomputed speaking-rate band differs from the
            band recorded in ``config.yaml``.
    """
    # Step 1: split from the v2 map; anything else (unlabeled, missing) is out.
    with split_map.open(newline="", encoding="utf-8") as fh:
        v2 = {m["id"]: m["v2_split"] for m in csv.DictReader(fh)}
    for r in rows.values():
        r["split"] = v2.get(r["id"])
    clips = [r for r in rows.values() if r["split"] in V2_SPLITS]
    step1_dropped = len(rows) - len(clips)

    # Step 3 for every clip: official-v2 is "text normalized only".
    for r in clips:
        r["norm_text"] = normalize(r["raw_text"])
        r["rate"] = calculate_speaking_rate(r["norm_text"], r["duration_s"])
    official = {s: [r for r in clips if r["split"] == s] for s in V2_SPLITS}

    removed: dict[str, tuple[list[str], list[str]]] = {}

    def drop(record: dict[str, Any], step: str, reason: str) -> None:
        """Record that ``record`` fails ``step`` for ``reason`` (all are kept)."""
        steps, reasons = removed.setdefault(record["id"], ([], []))
        steps.append(step)
        reasons.append(reason)

    # Step 2: one recording (byte-identical audio) with several transcripts
    # keeps the clip with the lowest numeric id.
    groups = collections.defaultdict(list)
    for r in clips:
        groups[r["audio_sha256"]].append(r)
    double_groups = [
        sorted(g, key=lambda r: parse_id_number(r["id"]))
        for g in groups.values()
        if len(g) > 1
    ]
    for group in double_groups:
        for r in group[1:]:
            drop(
                r,
                "2",
                f"double transcript: same audio as {group[0]['id']} (kept, lower id)",
            )
    after2 = [r for r in clips if r["id"] not in removed]

    # Step 4c band: from the train split after step 2, before step 4.
    median = statistics.median(r["rate"] for r in after2 if r["split"] == "train")
    low_factor, high_factor = (float(f) for f in _CFG["rate_band_factors"])
    low, high = low_factor * median, high_factor * median
    expected = tuple(float(x) for x in _CFG["expected_rate_band"])
    if (round(low, 2), round(high, 2)) != expected:
        raise RuntimeError(
            f"Speaking-rate band {low:.4f}-{high:.4f} differs from the recorded "
            f"band {expected}: the data or the rules changed; stop and review."
        )

    # Step 4 on the clips that survived step 2. Every reason is recorded, not
    # only the first, so removed.tsv shows all rules a clip fails.
    for r in after2:
        for reason in get_tag_reasons(r["raw_text"]):
            drop(r, "4a", reason)
        for reason in get_char_reasons(r["norm_text"]):
            drop(r, "4b", reason)
        reason = get_rate_reason(r["rate"], low, high)
        if reason is not None:
            drop(r, "4c", reason)
    kept = {s: [r for r in official[s] if r["id"] not in removed] for s in V2_SPLITS}

    # test_clean only: drop test clips whose transcript is in validation.
    val_texts = {r["norm_text"] for r in official["validation"]}
    for r in kept["test"]:
        if r["norm_text"] in val_texts:
            drop(
                r,
                "test-in-valid",
                "normalized transcript also appears in the validation split",
            )
    kept["test"] = [r for r in kept["test"] if r["id"] not in removed]

    return dict(
        splits={
            "train_clean": kept["train"],
            "valid_clean": kept["validation"],
            "test_clean": kept["test"],
            "test_official": official["test"],
        },
        official=official,
        removed=removed,
        split_of={r["id"]: r["split"] for r in clips},
        rate_median=median,
        rate_band=(low, high),
        step1_dropped=step1_dropped,
        double_groups=len(double_groups),
    )


def _run_checks(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Re-run the contamination and consistency checks on the clean splits.

    Checks, for every pair of clean splits: no shared speaker, no shared
    audio (encoded bytes and decoded samples), no shared normalized
    transcript. Also: no test_clean transcript in the official train or
    validation split, no duplicate audio, no clip that still fails a filter,
    and no empty transcript.

    Returns:
        One ``{"check", "found", "examples"}`` dict per check; ``found`` is 0
        when the check passes.
    """
    splits, official = result["splits"], result["official"]
    low, high = result["rate_band"]
    clean = ("train_clean", "valid_clean", "test_clean")
    checks = []

    def check(name: str, bad) -> None:
        """Record one check: its name, how many items fail it and up to 5 examples."""
        bad = sorted(bad)
        checks.append(dict(check=name, found=len(bad), examples=bad[:5]))

    for i, a in enumerate(clean):
        for b in clean[i + 1 :]:
            for key, label in (
                ("speaker_id", "speakers"),
                ("audio_sha256", "audio (encoded sha256)"),
                ("pcm_sha256", "audio (decoded PCM sha256)"),
                ("norm_text", "normalized transcripts"),
            ):
                check(
                    f"{label} shared {a} / {b}",
                    {r[key] for r in splits[a]} & {r[key] for r in splits[b]},
                )
    seen_text = {r["norm_text"] for s in ("train", "validation") for r in official[s]}
    check(
        "test_clean transcripts in official train or validation",
        {r["norm_text"] for r in splits["test_clean"]} & seen_text,
    )
    all_clean = [r for s in clean for r in splits[s]]
    counts = collections.Counter(r["audio_sha256"] for r in all_clean)
    check(
        "duplicate audio within the clean splits",
        [h for h, n in counts.items() if n > 1],
    )
    check(
        "clean clips that still fail a filter",
        [
            r["id"]
            for r in all_clean
            if get_tag_reasons(r["raw_text"])
            or get_char_reasons(r["norm_text"])
            or get_rate_reason(r["rate"], low, high)
        ],
    )
    check(
        "empty normalized transcripts",
        [r["id"] for r in all_clean if not r["norm_text"]],
    )
    return checks


# ---------------------------------------------------------------- writing


def escape(text: str) -> str:
    r"""Escape backslash, tab, CR and LF as ``\\ \t \r \n`` (one clip per line).

    Some published transcripts contain line breaks. A manifest keeps one clip
    per line, so ``raw_text`` is stored escaped; :func:`unescape` restores the
    published transcript exactly.

    Examples:
        >>> escape("ab\ncd")
        'ab\\ncd'
    """
    return (
        text.replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )


#: The escapes :func:`escape` writes, mapped back to their characters.
_UNESCAPE = {"\\": "\\", "t": "\t", "r": "\r", "n": "\n"}


def unescape(text: str) -> str:
    r"""Invert :func:`escape`: return a manifest's ``raw_text`` as published.

    Read ``raw_text`` through this function before comparing it with the
    corpus or normalizing it again: ``normalize(unescape(raw_text))`` equals
    the manifest's ``norm_text`` on every row.

    Args:
        text: A ``raw_text`` value read from a manifest.

    Returns:
        The published transcript, with its tabs and line breaks.

    Raises:
        ValueError: If ``text`` has a backslash sequence that :func:`escape`
            never writes.

    Examples:
        >>> unescape(escape("a\tb\\c\nd")) == "a\tb\\c\nd"
        True
    """
    out = []
    i = 0
    while i < len(text):
        if text[i] != "\\":
            out.append(text[i])
            i += 1
            continue
        code = text[i + 1 : i + 2]
        if code not in _UNESCAPE:
            raise ValueError(f"Invalid escape at position {i} in {text!r}")
        out.append(_UNESCAPE[code])
        i += 2
    return "".join(out)


def write_manifest(path: Path, records: list[dict[str, Any]]) -> None:
    """Write one split as a TSV with :data:`MANIFEST_COLUMNS`, sorted by id number.

    ``raw_text`` is escaped with :func:`escape`; ``norm_text`` never contains
    a tab or newline (normalization collapses whitespace).
    """
    lines = ["\t".join(MANIFEST_COLUMNS)]
    for r in sorted(records, key=lambda r: parse_id_number(r["id"])):
        lines.append(
            "\t".join(
                [
                    r["id"],
                    r["speaker_id"],
                    f"{r['duration_s']:.3f}",
                    r["parquet_file"],
                    str(r["row_index"]),
                    r["audio_sha256"],
                    escape(r["raw_text"]),
                    r["norm_text"],
                ]
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_removed(path: Path, result: dict[str, Any]) -> None:
    """Write every removed clip with its v2 split, failed steps and reasons."""
    lines = ["id\tsplit\tstep\treason"]
    for clip_id in sorted(result["removed"], key=parse_id_number):
        steps, reasons = result["removed"][clip_id]
        lines.append(
            "\t".join(
                [
                    clip_id,
                    SHORT[result["split_of"][clip_id]],
                    "+".join(dict.fromkeys(steps)),
                    escape("; ".join(reasons)),
                ]
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_summary(
    result: dict[str, Any], checks: list[dict[str, Any]]
) -> dict[str, Any]:
    """Return clip, hour and speaker counts, removals per step, and checks."""

    def calculate_split_stats(records):
        """Return clips, hours and speakers of one split."""
        return dict(
            clips=len(records),
            hours=round(sum(r["duration_s"] for r in records) / 3600, 4),
            speakers=len({r["speaker_id"] for r in records}),
        )

    first_step = collections.Counter()
    for clip_id, (steps, _) in result["removed"].items():
        first_step[f"{steps[0]} {SHORT[result['split_of'][clip_id]]}"] += 1
    return dict(
        splits={
            name: calculate_split_stats(records)
            for name, records in result["splits"].items()
        },
        official={
            SHORT[s]: calculate_split_stats(r) for s, r in result["official"].items()
        },
        removed=len(result["removed"]),
        removed_by_first_step=dict(sorted(first_step.items())),
        step1_dropped=result["step1_dropped"],
        double_transcript_recordings=result["double_groups"],
        rate_median=result["rate_median"],
        rate_band=list(result["rate_band"]),
        checks=checks,
        all_checks_pass=all(c["found"] == 0 for c in checks),
    )


# ---------------------------------------------------------------- builder


class WaxalLusogaBuilder(DatasetBuilder):
    """Fetch or reuse the pinned WAXAL Lusoga files, then build the manifests.

    Every method accepts the ``create_dataset`` options of the training
    config: ``recipe_dir``, ``source_dir`` (else ``$WAXAL_LUSOGA``, else
    ``<recipe_dir>/download``), ``manifest_dir`` (else
    ``<recipe_dir>/data/manifests``) and ``num_workers``.

    The source directory is only read, except that missing pinned files are
    downloaded into it.

    Examples:
        >>> builder = WaxalLusogaBuilder()
        >>> builder.is_built(recipe_dir=".", manifest_dir="/nonexistent")
        False
    """

    def __init__(self) -> None:
        """Start with an empty cache of verified files."""
        # (path, size, mtime) of files whose hash was checked in this run, so
        # prepare_source and build do not hash 2.4 GB twice.
        self._verified: set[tuple[str, int, int]] = set()

    def _get_file_problems(self, root: Path) -> dict[str, str]:
        """Return ``{rel_path: problem}`` for every pinned file that is unusable."""
        problems = {}
        for rel in PINNED_FILES:
            path = root / rel
            stamp = None
            if path.is_file():
                st = path.stat()
                stamp = (str(path), st.st_size, st.st_mtime_ns)
                if stamp in self._verified:
                    continue
            problem = get_file_problem(root, rel)
            if problem is None and stamp is not None:
                self._verified.add(stamp)
            elif problem is not None:
                problems[rel] = problem
        return problems

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Return whether all 8 pinned files exist with their pinned sizes.

        A cheap check that reads no file content; the sha256 of every file is
        checked by ``prepare_source`` and ``build`` before the file is used.
        """
        root = resolve_source_root(Path(recipe_dir).resolve(), source_dir)
        for rel in PINNED_FILES:
            path = root / rel
            if not path.is_file() or path.stat().st_size != PINNED_SIZE[rel]:
                return False
        logger.info(
            "Source %s: all %d pinned files present with the pinned sizes",
            root,
            len(PINNED_FILES),
        )
        return True

    def prepare_source(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> None:
        """Download the pinned files that are missing; reuse the correct ones.

        Every present file is checked against its pinned sha256.

        Raises:
            RuntimeError: If a present file has the wrong hash (it is never
                overwritten), or if the provenance check or a download fails.
        """
        root = resolve_source_root(Path(recipe_dir).resolve(), source_dir)
        problems = self._get_file_problems(root)
        wrong = {rel: p for rel, p in problems.items() if p != "missing"}
        if wrong:
            raise RuntimeError(
                f"Pinned files in {root} do not match the pin; they are not "
                "overwritten. Check or remove them:\n"
                + "\n".join(f"  {rel}: {p}" for rel, p in wrong.items())
            )
        missing = [rel for rel in PINNED_FILES if rel in problems]
        logger.info(
            "Source %s: %d pinned files present and verified, %d to download",
            root,
            len(PINNED_FILES) - len(missing),
            len(missing),
        )
        if missing:
            download_pinned(root, missing)

    @staticmethod
    def _resolve_manifest_dir(
        recipe_dir: str | Path, manifest_dir: str | Path | None
    ) -> Path:
        """Return the manifest directory: ``manifest_dir`` or the config default."""
        if manifest_dir:
            return Path(manifest_dir).resolve()
        return (Path(recipe_dir).resolve() / str(_CFG["manifest_dir"])).resolve()

    def is_built(
        self,
        recipe_dir: str | Path,
        manifest_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Return whether every manifest exists and was built from the pinned files.

        A build counts only if its ``build_info.json`` names the pinned
        revision, the same sha256 for every pinned file and the current
        :func:`compute_preprocessing_fingerprint` (filter settings and build version).
        """
        out = self._resolve_manifest_dir(recipe_dir, manifest_dir)
        info_path = out / BUILD_INFO
        if not info_path.is_file():
            return False
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info.get("revision") != REVISION:
            return False
        if info.get("pinned_sha256") != PINNED_SHA256:
            return False
        if info.get("preprocessing_sha256") != compute_preprocessing_fingerprint():
            return False
        return (
            all((out / f"{s}.tsv").is_file() for s in OUTPUT_SPLITS)
            and (out / "removed.tsv").is_file()
        )

    def build(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        manifest_dir: str | Path | None = None,
        num_workers: int | None = None,
        **_kwargs,
    ) -> None:
        """Filter the pinned data and write the manifests.

        Every pinned file is checked against its sha256 first. Outputs go to
        a temporary directory next to ``manifest_dir`` and are moved into
        place only when every check passes. ``build_info.json`` is written
        last and marks the build complete.

        Raises:
            FileNotFoundError: If a pinned file is missing or does not match
                its sha256.
            FileExistsError: If ``manifest_dir`` exists but is incomplete or
                was built from other pins or preprocessing (built data is
                never edited in place; remove it to rebuild).
            RuntimeError: If a check fails or the rate band differs.
        """
        recipe_root = Path(recipe_dir).resolve()
        root = resolve_source_root(recipe_root, source_dir)
        problems = self._get_file_problems(root)
        if problems:
            raise FileNotFoundError(
                f"Source {root} is not prepared ({problems}); run prepare_source first."
            )
        out = self._resolve_manifest_dir(recipe_root, manifest_dir)
        if out.exists():
            raise FileExistsError(
                f"{out} exists but is not a complete build from the pinned files "
                "with the current preprocessing (settings in dataset/config.yaml, "
                "BUILD_VERSION in builder.py); remove it to rebuild."
            )
        workers = int(_CFG["num_workers"] if num_workers is None else num_workers)

        logger.info("Reading and decoding %s with %d workers", root, workers)
        rows = read_clips(root, workers)
        result = _apply_filters(rows, root / SPLIT_MAP)
        checks = _run_checks(result)
        summary = _build_summary(result, checks)
        for c in checks:
            logger.info("check %-60s found %d", c["check"], c["found"])
        if not summary["all_checks_pass"]:
            failed = [c for c in checks if c["found"]]
            raise RuntimeError(f"Data checks failed; nothing written: {failed}")

        staging = out.with_name(f".{out.name}.building")
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        for name, records in result["splits"].items():
            write_manifest(staging / f"{name}.tsv", records)
        _write_removed(staging / "removed.tsv", result)
        (staging / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        info = dict(
            revision=REVISION,
            # The verified inputs, not their location: no local path is kept.
            pinned_sha256=PINNED_SHA256,
            built_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            builder_sha256=_compute_file_sha256(Path(__file__)),
            filters_sha256=_compute_file_sha256(Path(__file__).with_name("filters.py")),
            preprocessing_sha256=compute_preprocessing_fingerprint(),
            python=platform.python_version(),
            soundfile=sf.__version__,
            libsndfile=sf.__libsndfile_version__,
        )
        (staging / BUILD_INFO).write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(out)
        for name, stats in summary["splits"].items():
            logger.info(
                "%-14s %5d clips %6.2f h %4d speakers",
                name,
                stats["clips"],
                stats["hours"],
                stats["speakers"],
            )
        logger.info(
            "Manifests written to %s (%d clips removed)", out, summary["removed"]
        )
