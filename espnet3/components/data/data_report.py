"""Summarize raw recipe data and check for overlap between splits.

Rows are for local comparisons only. Publish the aggregate results, which
contain no transcripts, speaker IDs or audio fingerprints.
"""

from __future__ import annotations

import hashlib
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np
import torch

from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract.kinds.audio import Audio


def build_row(
    dataset: BaseDataset,
    index: int,
    *,
    sample_rate: int | None = None,
    audio_key: str = "speech",
) -> dict:
    """Read an utterance before preprocessing, retaining no waveform.

    Args:
        dataset: The recipe dataset.
        index: The item's index.
        sample_rate: Source rate in Hz for bare arrays and tensors. Audio
            carrying its own rate is always decoded at that rate.
        audio_key: The waveform to compare, e.g. ``speech_mix`` for enhancement.

    Returns:
        Duration in seconds, a fingerprint of the decoded audio, the original
        text and optional speaker and gender metadata. Absent fields are omitted.

    Raises:
        ValueError: If a bare waveform lacks a sample rate or the audio is empty.

    Examples:
        >>> from espnet3.contract import Field
        >>> class Recipe(BaseDataset):
        ...     fields = (Field("speech", "audio"),)
        ...     def __getitem__(self, index):
        ...         return {"speech": np.zeros(8000, dtype=np.float32)}
        >>> build_row(Recipe(), 0, sample_rate=16000)["duration_s"]
        0.5
    """
    item = dataset[index]
    metadata = dataset.get_metadata(index)
    row = {
        key: str(metadata[key])
        for key in ("speaker", "gender")
        if metadata.get(key) is not None
    }
    if "text" in item:
        row["text"] = item["text"]
    if audio_key in item:
        value = item[audio_key]
        # Passing a rate to Audio.coerce would resample files and (rate, samples).
        bare = isinstance(value, (np.ndarray, torch.Tensor))
        if bare and sample_rate is None:
            raise ValueError(f"Specify sample_rate for the bare waveform {audio_key!r}")
        audio = Audio.coerce(value, sample_rate if bare else None)
        if not audio.array.size:
            raise ValueError(f"Empty audio in {audio_key!r} at index {index}")
        digest = hashlib.sha256(f"{audio.rate}:{audio.channels}:".encode())
        digest.update(audio.array.astype("<f4", copy=False))
        row["duration_s"] = audio.duration
        row["audio_sha256"] = digest.hexdigest()
    return row


def _duration_stats(seconds):
    """Count lower-inclusive five-second bins, with an open last bin."""
    bins = Counter(min(int(s // 5), 10) for s in seconds)
    labels = [f"{s}-{s + 5}" for s in range(0, 50, 5)] + ["50+"]
    return {
        "mean_s": round(statistics.fmean(seconds), 2),
        "median_s": round(statistics.median(seconds), 2),
        "min_s": round(min(seconds), 2),
        "max_s": round(max(seconds), 2),
        "bins": {label: bins[i] for i, label in enumerate(labels)},
    }


def _speakers(rows):
    """Return distinct IDs only when all speakers are known."""
    ids = {row.get("speaker") for row in rows}
    if not ids or any(s is None or not str(s).strip() for s in ids):
        return None
    return ids


def _hours(rows):
    """Return total hours only when every duration is known."""
    if rows and all(row.get("duration_s") is not None for row in rows):
        return round(sum(row["duration_s"] for row in rows) / 3600, 2)
    return None


def describe_split(rows: Sequence[dict]) -> dict:
    """Summarize one split using raw, whitespace-separated words.

    Args:
        rows: Utterance dicts as returned by ``build_row``.

    Returns:
        Counts, hours, duration statistics and a breakdown by recorded gender.
        An unavailable or incomplete statistic is ``None``.

    Raises:
        ValueError: If a duration is negative or non-finite.

    Examples:
        >>> describe_split([{"text": "one two one"}])["unique_words"]
        2
    """
    seconds = [row.get("duration_s") for row in rows]
    if any(s is not None and (not math.isfinite(s) or s < 0) for s in seconds):
        raise ValueError("duration_s must be finite and non-negative")
    hours = _hours(rows)
    speakers = _speakers(rows)
    gender = None
    if any(row.get("gender") is not None for row in rows):
        groups = defaultdict(list)
        for row in rows:
            label = row.get("gender")
            label = "" if label is None else str(label).strip()
            groups[label or "(empty)"].append(row)
        gender = {}
        for label, group in sorted(groups.items()):
            ids = _speakers(group)
            gender[label] = {
                "speakers": len(ids) if ids is not None else None,
                "hours": _hours(group),
            }

    words = unique_words = None
    if rows and all(row.get("text") is not None for row in rows):
        counts = Counter(word for row in rows for word in row["text"].split())
        words, unique_words = sum(counts.values()), len(counts)
    return {
        "clips": len(rows),
        "hours": hours,
        "speakers": len(speakers) if speakers is not None else None,
        "gender": gender,
        "durations": _duration_stats(seconds) if hours is not None else None,
        "words": words,
        "unique_words": unique_words,
    }


def calculate_overlap(
    evaluation_rows: Sequence[dict], training_rows: Sequence[dict]
) -> dict:
    """Count evaluation utterances matching at least one training utterance.

    Args:
        evaluation_rows: Rows of the split being evaluated.
        training_rows: Rows to compare against.

    Returns:
        Hits, denominator and percentage for each comparison, plus distinct
        speaker counts. A missing field on either side gives ``None`` for that
        comparison. Text is compared verbatim. Blank transcripts never match,
        but count towards the split size when there is text to compare.

    Examples:
        >>> rows = [{"text": "hello"}, {"text": "Hello"}]
        >>> calculate_overlap(rows, rows[:1])["transcript"]
        {'clips': 1, 'of': 2, 'pct': 50.0}
    """
    n = len(evaluation_rows)

    def share(key, train_values):
        """Count hits per clip, including repeated evaluation items."""
        if not train_values or not n:
            return None
        hits = sum(row[key] in train_values for row in evaluation_rows)
        return {"clips": hits, "of": n, "pct": round(100 * hits / n, 2)}

    def compare(key):
        """Skip unavailable checks instead of reporting a false zero."""
        for rows in (evaluation_rows, training_rows):
            if any(row.get(key) is None for row in rows):
                return None
            if not any(row[key].strip() for row in rows):
                return None
        values = {row[key] for row in training_rows if row[key].strip()}
        return share(key, values)

    speakers = _speakers(evaluation_rows)
    train_speakers = _speakers(training_rows)
    shared = speakers & train_speakers if speakers and train_speakers else None
    return {
        "speaker": share("speaker", train_speakers) if speakers else None,
        "transcript": compare("text"),
        "audio": compare("audio_sha256"),
        "distinct_speakers_in_train": len(shared) if shared is not None else None,
        "distinct_speakers": len(speakers) if speakers is not None else None,
    }
