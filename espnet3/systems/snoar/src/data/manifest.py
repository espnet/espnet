"""JSONL manifests and audio crops used by the SNOAR datasets.

One manifest per split, one JSON object per line, so a corpus of any size is
a single file (no per-utterance files on shared storage):

* recordings: ``{"id", "audio", "num_samples", "speech_ref"?, "noise_ref"?}``
  where the references are optional and used only for evaluation;
* noise pool: ``{"audio", "start", "end", "group"?}`` in samples, one row
  per noise-only region (a whole file, or a VAD gap of a recording).

``audio`` is a file path, or ``<blob>@<start_byte>:<end_byte>`` for one encoded
file stored at that byte range of a larger blob (OMNIIO-style audio stores),
so a corpus can be read without extracting it to per-utterance files.
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import soundfile as sf

AUDIO_SUFFIXES = (".wav", ".flac", ".ogg", ".mp3", ".opus")
_BLOB_RANGE = re.compile(r"^(?P<blob>.+)@(?P<start>\d+):(?P<end>\d+)$")


def format_blob_path(blob: str | Path, start_byte: int, end_byte: int) -> str:
    """Return the ``audio`` value of a file stored at a byte range of a blob.

    Args:
        blob: Path of the blob file.
        start_byte: First byte of the encoded file.
        end_byte: Byte after the last byte of the encoded file.

    Returns:
        ``<blob>@<start_byte>:<end_byte>``, readable by :func:`read_audio`.

    Examples:
        >>> format_blob_path("store/blob.bin", 0, 1024)
        'store/blob.bin@0:1024'
    """
    return f"{blob}@{int(start_byte)}:{int(end_byte)}"


def _resolve_audio_source(path: str):
    """Return what ``soundfile`` should open for an ``audio`` value."""
    m = _BLOB_RANGE.match(str(path))
    if m is None or Path(path).exists():
        return path
    start, end = int(m["start"]), int(m["end"])
    with open(m["blob"], "rb") as f:
        f.seek(start)
        return io.BytesIO(f.read(end - start))


def read_manifest(path: str | Path) -> List[Dict[str, Any]]:
    """Read a JSONL manifest.

    Args:
        path: Manifest file, one JSON object per line.

    Returns:
        The rows, in file order (blank lines are skipped).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the manifest is empty or a row lacks ``audio``.

    Examples:
        >>> rows = read_manifest("data/manifest/train.jsonl")  # doctest: +SKIP
        >>> rows[0]["audio"]  # doctest: +SKIP
        '/path/to/utt.wav'
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "audio" not in row:
                raise ValueError(f"{path}:{lineno}: row has no `audio` field")
            rows.append(row)
    if not rows:
        raise ValueError(f"manifest is empty: {path}")
    return rows


def write_manifest(rows: Iterable[Dict[str, Any]], path: str | Path) -> int:
    """Write ``rows`` as JSONL atomically and return how many were written.

    The rows go to ``<path>.tmp`` first, which then replaces ``path``.

    Args:
        rows: JSON-serializable mappings.
        path: Output file; its parent directory is created if missing.

    Returns:
        The number of rows written.

    Examples:
        >>> write_manifest([{"audio": "a.wav"}], "out/m.jsonl")  # doctest: +SKIP
        1
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
            n += 1
    tmp.replace(path)
    return n


def list_audio(source: str | Path) -> List[Path]:
    """List the audio files of a directory (recursively), a list file or a file.

    A list file is a text file with one path per line (``wav.scp`` style
    ``<id> <path>`` lines are accepted too).

    Args:
        source: Directory, list file or single audio file.

    Returns:
        The audio paths (sorted for a directory, in file order for a list).

    Raises:
        FileNotFoundError: If ``source`` does not exist or holds no audio.

    Examples:
        >>> list_audio("noisy_recordings/")  # doctest: +SKIP
        [PosixPath('noisy_recordings/a.wav'), PosixPath('noisy_recordings/b.wav')]
    """
    source = Path(source)
    if source.is_dir():
        files = sorted(
            p for p in source.rglob("*") if p.suffix.lower() in AUDIO_SUFFIXES
        )
    elif source.is_file() and source.suffix.lower() in AUDIO_SUFFIXES:
        files = [source]
    elif source.is_file():
        files = []
        with open(source, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if parts:
                    files.append(Path(parts[-1]))
    else:
        raise FileNotFoundError(f"no such file or directory: {source}")
    if not files:
        raise FileNotFoundError(
            f"no audio files ({', '.join(AUDIO_SUFFIXES)}) in {source}"
        )
    return files


def describe_recordings(
    files: Iterable[Path], ids: Optional[Iterable[str]] = None
) -> List[Dict[str, Any]]:
    """Return recording manifest rows (id, path, length, rate) for ``files``.

    Default ids are the file stems. :func:`list_audio` searches directories
    recursively, so two files can share a stem (``a/utt.wav``, ``b/utt.wav``);
    the later ones get ``_1``, ``_2`` ... appended, so every id names one
    recording and one output file.

    Args:
        files: Audio files.
        ids: Ids to use instead of the file stems, one per file.

    Returns:
        One row per file: ``id``, ``audio`` (absolute path), ``num_samples``
        and ``sample_rate``.

    Raises:
        ValueError: If ``ids`` has another length than ``files`` or repeats
            an id.

    Examples:
        >>> rows = describe_recordings([Path("a/utt.wav"), Path("b/utt.wav")])
        ... # doctest: +SKIP
        >>> [r["id"] for r in rows]  # doctest: +SKIP
        ['utt', 'utt_1']
    """
    files = list(files)
    if ids is not None:
        ids = [str(i) for i in ids]
        if len(ids) != len(files):
            raise ValueError(f"got {len(ids)} ids for {len(files)} files")
        if len(set(ids)) != len(ids):
            raise ValueError("recording ids must be unique")
    else:
        ids = _make_unique_ids([Path(p).stem for p in files])
    rows = []
    for rec_id, p in zip(ids, files):
        info = sf.info(str(p))
        rows.append(
            {
                "id": rec_id,
                "audio": str(Path(p).resolve()),
                "num_samples": int(info.frames),
                "sample_rate": int(info.samplerate),
            }
        )
    return rows


def _make_unique_ids(names: List[str]) -> List[str]:
    """Append ``_<n>`` to repeated names, keeping the first one as is."""
    taken = set(names)
    counts: Dict[str, int] = {}
    unique = []
    for name in names:
        n = counts.get(name, 0)
        counts[name] = n + 1
        candidate = name
        while n and candidate in taken:
            candidate = f"{name}_{n}"
            n += 1
        if candidate != name:
            counts[name] = n
            taken.add(candidate)
        unique.append(candidate)
    return unique


def read_audio(
    path: str, start: int = 0, stop: Optional[int] = None, fs: Optional[int] = None
) -> np.ndarray:
    """Read samples ``[start, stop)`` of channel 0 as float32.

    Args:
        path: Audio file, or ``<blob>@<start_byte>:<end_byte>`` (see
            :func:`format_blob_path`).
        start: First sample.
        stop: Sample after the last one; ``None`` reads to the end.
        fs: Expected sampling rate; ``None`` accepts any.

    Returns:
        Samples of channel 0, shape ``(stop - start,)``.

    Raises:
        ValueError: If the file's rate differs from ``fs``.

    Examples:
        >>> read_audio("utt.wav", 0, 16000, fs=16000).shape  # doctest: +SKIP
        (16000,)
    """
    x, rate = sf.read(
        _resolve_audio_source(path),
        start=start,
        stop=stop,
        dtype="float32",
        always_2d=True,
    )
    if fs is not None and rate != fs:
        raise ValueError(
            f"{path} is {rate} Hz, the recipe expects {fs} Hz; resample the "
            "corpus first (SNOAR does not resample on the fly)"
        )
    return x[:, 0]


def pad_or_trim(x: np.ndarray, length: int) -> np.ndarray:
    """Zero-pad or truncate ``x`` to ``length`` samples.

    Args:
        x: Samples, shape ``(T,)``.
        length: Output length.

    Returns:
        Samples, shape ``(length,)``.

    Examples:
        >>> pad_or_trim(np.ones(2), 4)
        array([1., 1., 0., 0.])
        >>> pad_or_trim(np.arange(5), 3)
        array([0, 1, 2])
    """
    if len(x) >= length:
        return x[:length]
    return np.pad(x, (0, length - len(x)))


def concatenate_with_crossfade(
    pieces: List[np.ndarray], length: int, fade: int
) -> np.ndarray:
    """Concatenate ``pieces`` with raised-cosine crossfades up to ``length``.

    Each piece overlaps the previous one by up to ``fade`` samples (at most
    half of either piece). The output is zero-padded when the pieces are too
    short and truncated when they are too long.

    Args:
        pieces: Signals to join, each shape ``(T_i,)``.
        length: Output length in samples.
        fade: Longest crossfade in samples.

    Returns:
        float32 samples, shape ``(length,)``.

    Examples:
        >>> out = concatenate_with_crossfade([np.ones(300)] * 3, 800, fade=40)
        >>> out.shape, bool(np.allclose(out, 1.0))
        ((800,), True)
    """
    out = np.zeros(length, dtype=np.float32)
    pos = 0
    for p in pieces:
        if pos >= length:
            break
        p = np.asarray(p, dtype=np.float32).copy()
        f = min(fade, len(p) // 2, pos // 2)
        if f > 0:
            ramp = (0.5 - 0.5 * np.cos(np.pi * (np.arange(f) + 0.5) / f)).astype(
                np.float32
            )
            p[:f] *= ramp
            out[pos - f : pos] *= ramp[::-1]
            pos -= f
        end = min(length, pos + len(p))
        out[pos:end] += p[: end - pos]
        pos = end
    return out
