"""OWSM utterance packing, ported from ``egs2/owsm_v1/s2t1/local/utils.py``.

The packing functions are copied rather than rewritten so that their output
stays byte-comparable with the espnet2 dumps; keep their logic as it is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from egs3.owsm_v4_clean.esp2_s2t.dataset.utils import (
    SPEECH_MAX_LEN,
    SPEECH_RESOLUTION,
    SYMBOL_NA,
)


@dataclass
class Utterance:
    """One segment as the egs2 prep scripts represent it, before packing."""

    utt_id: str
    wav_id: str
    wav_path: str
    start_time: float  # in seconds
    end_time: float  # in seconds
    lang: str  # language token of speech
    task: str  # task token
    text: str  # target text without timestamps
    asr_text: str  # source text for CTC ASR without timestamps


@dataclass
class LongUtterance(Utterance):
    """A packed span of up to 30 s, conditioned on the span before it."""

    prev_text: str  # previous (target) text as condition
    text_with_time: str  # target text with timestamps


def format_time_token(x: float) -> str:
    """Return the timestamp token for ``x`` seconds, on the 20 ms grid.

    Args:
        x: A time in seconds.

    Returns:
        The token, such as ``"<1.50>"``.

    Examples:
        >>> format_time_token(1.497)
        '<1.50>'
    """
    x = round(x / SPEECH_RESOLUTION) * SPEECH_RESOLUTION
    return f"<{x:.2f}>"


def merge_short_utterances(
    utts: List[Utterance], prev: Optional[LongUtterance] = None
) -> LongUtterance:
    """Merge consecutive utterances of one recording into one long utterance.

    Args:
        utts: The utterances, in time order, all from one recording.
        prev: The span before this one, whose text becomes ``prev_text``.

    Returns:
        The merged span, with timestamps relative to its first utterance.
    """
    wav_id = utts[0].wav_id
    wav_path = utts[0].wav_path
    start_time = utts[0].start_time
    end_time = utts[-1].end_time
    lang = utts[0].lang
    task = utts[0].task
    utt_id = (
        f"{wav_id}_{round(1000 * start_time):09d}_"
        f"{round(1000 * end_time):09d}_{lang[1:-1]}_{task[1:-1]}"
    )
    text = " ".join([u.text for u in utts])
    asr_text = " ".join([u.asr_text for u in utts])
    prev_text = prev.text if prev is not None else SYMBOL_NA

    text_with_time = ""
    for u in utts:
        text_with_time += (
            f"{format_time_token(u.start_time - start_time)} "
            f"{u.text.strip()}{format_time_token(u.end_time - start_time)}"
        )

    return LongUtterance(
        utt_id=utt_id,
        wav_id=wav_id,
        wav_path=wav_path,
        start_time=start_time,
        end_time=end_time,
        lang=lang,
        task=task,
        text=text,
        asr_text=asr_text,
        prev_text=prev_text,
        text_with_time=text_with_time,
    )


def generate_long_utterances(
    utts: List[Utterance],
) -> List[LongUtterance]:
    """Pack one recording's utterances into spans of at most 30 s.

    An utterance longer than 30 s is dropped, and the span after it is not
    conditioned on the span before it.

    Args:
        utts: The recording's utterances. Sorted in place by start time.

    Returns:
        The spans, each conditioned on the one before it.
    """
    utts.sort(key=lambda x: x.start_time)

    long_utts = [None]
    left, right = 0, 0
    while left < len(utts):
        if right < len(utts) and (
            utts[right].end_time - utts[left].start_time <= SPEECH_MAX_LEN
        ):
            right += 1
        elif right > left:
            long_utts.append(merge_short_utterances(utts[left:right], long_utts[-1]))
            left = right
        else:
            # An utterance longer than the limit is dropped, and the None keeps
            # the next span's prev_text at <na> instead of reaching past it.
            long_utts.append(None)
            left = right + 1
            right = left

    long_utts = [u for u in long_utts if u is not None]
    return long_utts
