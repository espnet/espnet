"""Summarize raw recipe data and check for overlap between splits.

Rows are for local comparisons only. Publish the aggregate results, which
contain no transcripts, speaker IDs or audio fingerprints.
"""

from __future__ import annotations

import hashlib
import heapq
import logging
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from operator import gt, itemgetter, lt

import numpy as np
import soundfile as sf
import torch

from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract.kinds.audio import Audio, NonFiniteAudioError

logger = logging.getLogger(__name__)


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
        Local index, original text, optional metadata and measurements of
        the decoded audio. A failed read, empty audio or non-finite samples
        set ``audio_error``. Bare arrays and tensors have no known source rate.

    Raises:
        ValueError: If a bare waveform lacks a sample rate.

    Examples:
        >>> from espnet3.contract import Field
        >>> class Recipe(BaseDataset):
        ...     fields = (Field("speech", "audio"),)
        ...     def __getitem__(self, index):
        ...         return {"speech": np.zeros(8000, dtype=np.float32)}
        >>> build_row(Recipe(), 0, sample_rate=16000)["duration_s"]
        0.5
    """
    row = {"index": index}
    try:
        item = dataset[index]
        if "text" in item:
            row["text"] = item["text"]
        if audio_key in item:
            row.update(_audio_fields(item[audio_key], sample_rate))
    except NonFiniteAudioError:
        row["audio_error"] = "non_finite"
    except OSError:
        row["audio_error"] = "unreadable"
    except RuntimeError as error:
        # Older soundfile versions raised a plain RuntimeError on open.
        soundfile_error = isinstance(error, getattr(sf, "SoundFileError", ()))
        if not soundfile_error and not str(error).startswith("Error opening "):
            raise
        row["audio_error"] = "unreadable"
    metadata = dataset.get_metadata(index)
    for key in ("speaker", "gender"):
        if metadata.get(key) is not None:
            row[key] = str(metadata[key])
    return row


def _audio_fields(value, sample_rate):
    """Measure every channel at the original rate before dropping the waveform."""
    # Passing a rate to Audio.coerce would resample files and (rate, samples).
    bare = isinstance(value, (np.ndarray, torch.Tensor))
    if bare and sample_rate is None:
        raise ValueError("Specify sample_rate for a bare waveform")
    audio = Audio.coerce(value, sample_rate if bare else None)
    if not audio.array.size:
        return {"audio_error": "empty_audio"}
    digest = hashlib.sha256(f"{audio.rate}:{audio.channels}:".encode())
    digest.update(audio.array.astype("<f4", copy=False))
    low, high = float(audio.array.min()), float(audio.array.max())
    return {
        "duration_s": audio.duration,
        "audio_sha256": digest.hexdigest(),
        "channels": audio.channels,
        "source_rate": None if bare else audio.rate,
        "silent": low == high == 0,
        # A peak at either PCM16 limit flags possible clipping for inspection.
        "clipped": low <= -1 or high >= 32767 / 32768,
    }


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


def _points(values):
    """Report observed values, including the tails of the distribution."""
    if not values:
        return None
    points = np.percentile(values, [0, 0.1, 1, 50, 99, 99.9, 100], method="nearest")
    labels = ("min", "p0.1", "p1", "p50", "p99", "p99.9", "max")
    return {key: round(value, 2) for key, value in zip(labels, points.tolist())}


def _script_shares(characters):
    """Group code points by Unicode Script, including Common and Inherited."""
    if not characters:
        return None
    try:
        from fontTools.unicodedata import script, script_name
    except ImportError:
        return None
    counts = Counter()
    for char, count in characters.items():
        counts[script_name(script(char))] += count
    total = sum(counts.values())
    return {name: round(100 * n / total, 2) for name, n in sorted(counts.items())}


def _speaker_balance(rows):
    """Aggregate unrounded seconds without publishing speaker IDs."""
    seconds = Counter()
    for row in rows:
        seconds[row["speaker"]] += row["duration_s"]
    hours = [s / 3600 for s in seconds.values()]
    total = sum(hours)
    return {
        "min_hours": round(min(hours), 6),
        "median_hours": round(statistics.median(hours), 6),
        "max_hours": round(max(hours), 6),
        "largest_pct": round(100 * max(hours) / total, 2) if total else None,
    }


def _repeats(items):
    """Flag occurrences after the first, ignoring blank transcripts."""
    seen = set()
    for index, value in items:
        if value.strip():
            yield index, value in seen
            seen.add(value)


def _usable(rows):
    """Skip only known audio failures. Missing metadata stays visible."""
    return [row for row in rows if row.get("audio_error") is None]


def _length_checks(items, kind, limits, local_issues):
    """Count strict tails and keep the ten extreme (index, value) pairs local."""
    lower, upper = limits
    field = "duration_s" if kind == "audio" else "text_characters"
    result = {field: _points([value for _, value in items])}
    for side, outside, limit, select in (
        ("short", lt, lower, heapq.nsmallest),
        ("long", gt, upper, heapq.nlargest),
    ):
        name = f"{side}_{kind}"
        count = 0
        total = 0.0
        indices = []
        for index, value in items:
            if outside(value, limit):
                count += 1
                total += value
                if local_issues is not None:
                    indices.append(index)
        result[name] = count if items else None
        if kind == "audio":
            result[f"{name}_hours"] = total / 3600 if items else None
        if local_issues is not None:
            local_issues[name] = indices if items else None
            local_issues[f"{side}est_{kind}"] = (
                select(10, items, key=itemgetter(1)) if items else None
            )
    return result


def _quality(rows, local_issues, duration_limits, text_limits):
    """Measure each property on the rows where it can be checked."""
    result = {}

    def count(name, checks):
        """Keep indices local and distinguish no matches from no observations."""
        hits = checked = 0
        if local_issues is not None:
            local_issues[name] = []
        for index, flagged in checks:
            checked += 1
            if flagged:
                hits += 1
                if local_issues is not None:
                    local_issues[name].append(index)
        result[name] = hits if checked else None
        if not checked and local_issues is not None:
            local_issues[name] = None

    def items(key):
        """Pair available values with dataset indices, falling back to row order."""
        for i, row in enumerate(rows):
            if row.get("audio_error") is None and row.get(key) is not None:
                yield row.get("index", i), row[key]

    result.update(
        _length_checks(
            list(items("duration_s")), "audio", duration_limits, local_issues
        )
    )
    texts = list(items("text"))
    result.update(
        _length_checks(
            [(i, len(t)) for i, t in texts], "text", text_limits, local_issues
        )
    )
    result["text_words"] = _points([len(text.split()) for _, text in texts])
    rates = [
        (row.get("index", i), len(row["text"]) / row["duration_s"])
        for i, row in enumerate(rows)
        if row.get("audio_error") is None
        and row.get("text") is not None
        and (row.get("duration_s") or 0) > 0
    ]
    values = [rate for _, rate in rates]
    result["characters_per_second"] = _points(values)
    median = statistics.median(values) if values else None
    count(
        "rate_outliers",
        ((i, not median / 2 <= rate <= 2 * median) for i, rate in rates),
    )
    count("empty_text", ((i, not text.strip()) for i, text in texts))
    count("silent", items("silent"))
    count("clipped", items("clipped"))
    # An unreadable file tells us nothing about its samples.
    attempts = [
        (row.get("index", i), row.get("audio_error"))
        for i, row in enumerate(rows)
        if "audio_error" in row or "silent" in row
    ]
    count("unreadable", ((i, error == "unreadable") for i, error in attempts))
    for name in ("non_finite", "empty_audio"):
        count(
            name, ((i, error == name) for i, error in attempts if error in (None, name))
        )
    count("duplicate_text", _repeats(texts))
    count("duplicate_audio", _repeats(items("audio_sha256")))
    for key in ("source_rate", "channels"):
        result[key] = dict(Counter(value for _, value in items(key))) or None
    characters = Counter(c for _, text in texts for c in text)
    result["character_counts"] = dict(sorted(characters.items())) if texts else None
    result["script_pct"] = _script_shares(characters)
    return result


def _warn(warnings, message):
    """Keep logged and returned warnings identical."""
    logger.warning(message)
    warnings.append(message)


def describe_split(
    rows: Sequence[dict],
    *,
    local_issues: dict | None = None,
    min_duration_s: float = 0.1,
    max_duration_s: float = 30.0,
    min_text_chars: int = 2,
    max_text_chars: int = 1000,
) -> dict:
    """Summarize one split using raw, whitespace-separated words.

    Args:
        rows: Utterance dicts as returned by ``build_row``.
        local_issues: Optional dict to fill with flagged dataset indices by
            check. Keep this separate from the published report. For rows
            without an index, positions in ``rows`` are used. The shortest and
            longest audio and text lists hold up to ten (index, value) pairs
            each, in seconds or characters, with ties in input order.
        min_duration_s: Flag audio strictly shorter than this many seconds.
        max_duration_s: Flag audio strictly longer than this many seconds.
        min_text_chars: Flag transcripts with fewer raw Unicode code points.
        max_text_chars: Flag transcripts with more raw Unicode code points.

    Returns:
        Counts, hours, duration statistics and a breakdown by recorded gender.
        ``clips`` counts all rows. Rows with an audio error contribute only to
        ``skipped`` and error counts. Totals require complete data among the
        remaining rows. The ``quality`` checks use available
        observations and return ``None`` when there are none. Percentiles use
        the nearest observation. Rates count raw Unicode code points, including
        spaces. Outliers fall outside half to twice the unrounded median
        (the mean of the middle pair for even sample counts).
        Clipping flags peaks at either PCM16 limit. Duplicate counts exclude
        the first occurrence. Script shares require fontTools.
        Short and long audio totals use unrounded hours. Limits only flag
        items. Counts outside the limits, broken audio and empty transcripts
        are logged and returned in ``warnings``, without identifiers.

    Raises:
        ValueError: If durations or limits are negative, non-finite or unordered.

    Examples:
        >>> describe_split([{"text": "one two one"}])["unique_words"]
        2
    """
    if not 0 <= min_duration_s <= max_duration_s < math.inf:
        raise ValueError("Expected finite 0 <= min_duration_s <= max_duration_s")
    if not 0 <= min_text_chars <= max_text_chars < math.inf:
        raise ValueError("Expected finite 0 <= min_text_chars <= max_text_chars")
    all_rows = rows
    rows = _usable(all_rows)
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
    quality = _quality(
        all_rows,
        local_issues,
        (min_duration_s, max_duration_s),
        (min_text_chars, max_text_chars),
    )
    quality["speaker_balance"] = (
        _speaker_balance(rows) if speakers and hours is not None else None
    )
    skipped = len(all_rows) - len(rows)
    warnings = []
    for count, reason in (
        (skipped, "audio errors"),
        (quality["empty_text"], "empty transcripts"),
        (quality["short_audio"], "audio below the minimum duration"),
        (quality["long_audio"], "audio above the maximum duration"),
        (quality["short_text"], "text below the minimum length"),
        (quality["long_text"], "text above the maximum length"),
    ):
        if count:
            noun = "clip" if count == 1 else "clips"
            _warn(warnings, f"Found {count} {noun} with {reason}.")
    return {
        "clips": len(all_rows),
        "skipped": skipped,
        "warnings": warnings,
        "hours": hours,
        "speakers": len(speakers) if speakers is not None else None,
        "gender": gender,
        "durations": _duration_stats(seconds) if hours is not None else None,
        "words": words,
        "unique_words": unique_words,
        "quality": quality,
    }


def _vocabulary_overlap(evaluation, training):
    """Count unseen characters and words without publishing words."""
    result = {
        "unseen_characters": None,
        "unknown_words": None,
        "unknown_word_types": None,
    }
    for rows in (evaluation, training):
        if any(row.get("text") is None for row in rows) or not any(
            row["text"].strip() for row in rows
        ):
            return result
    characters = {c for row in training for c in row["text"]}
    unseen = Counter(
        c for row in evaluation for c in row["text"] if c not in characters
    )
    result["unseen_characters"] = dict(sorted(unseen.items()))
    known = {w for row in training for w in row["text"].split()}
    words = Counter(w for row in evaluation for w in row["text"].split())
    unknown = words.keys() - known
    for key, hits, total in (
        ("unknown_words", sum(words[w] for w in unknown), sum(words.values())),
        ("unknown_word_types", len(unknown), len(words)),
    ):
        result[key] = {"count": hits, "of": total, "pct": round(100 * hits / total, 2)}
    return result


def calculate_overlap(
    evaluation_rows: Sequence[dict],
    training_rows: Sequence[dict],
    *,
    transcript_warning_pct: float = 5.0,
) -> dict:
    """Count evaluation utterances matching at least one training utterance.

    Args:
        evaluation_rows: Rows of the split being evaluated.
        training_rows: Rows to compare against.
        transcript_warning_pct: Warn for a nonzero transcript match share
            at or above this percentage, before rounding.

    Returns:
        Hits, denominator and percentage for each comparison, plus distinct
        speaker counts. Rows with audio errors are excluded and counted in
        ``skipped`` by split. A missing field on either side gives ``None`` for that
        comparison. Text is compared verbatim. Blank transcripts never match,
        but count towards the split size when there is text to compare.
        Unseen characters are counted by code point. Unknown word shares
        use all whitespace-separated evaluation words and distinct words.
        Any audio match and high transcript overlap are logged and returned
        in ``warnings`` as counts only. Shared speakers do not trigger warnings.

    Raises:
        ValueError: If the warning percentage is outside [0, 100].

    Examples:
        >>> rows = [{"text": "hello"}, {"text": "Hello"}]
        >>> calculate_overlap(rows, rows[:1])["transcript"]
        {'clips': 1, 'of': 2, 'pct': 50.0}
    """
    if not 0 <= transcript_warning_pct <= 100:
        raise ValueError("transcript_warning_pct must be between 0 and 100")
    evaluation_size, training_size = len(evaluation_rows), len(training_rows)
    evaluation_rows = _usable(evaluation_rows)
    training_rows = _usable(training_rows)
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
    audio = compare("audio_sha256")
    transcript = compare("text")
    warnings = []
    if audio and audio["clips"]:
        _warn(
            warnings,
            f"Training audio matches {audio['clips']} of {n} evaluation clips.",
        )
    hits = transcript["clips"] if transcript else 0
    if hits and 100 * hits / n >= transcript_warning_pct:
        _warn(
            warnings,
            f"Training transcripts match {hits} of {n} evaluation clips.",
        )
    return {
        "warnings": warnings,
        "skipped": {
            "evaluation": evaluation_size - n,
            "training": training_size - len(training_rows),
        },
        "speaker": share("speaker", train_speakers) if speakers else None,
        "transcript": transcript,
        "audio": audio,
        "distinct_speakers_in_train": len(shared) if shared is not None else None,
        "distinct_speakers": len(speakers) if speakers is not None else None,
        **_vocabulary_overlap(evaluation_rows, training_rows),
    }
