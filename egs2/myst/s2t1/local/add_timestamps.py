#!/usr/bin/env python3
"""Write the text of OWSM with timestamps, and cut long utterances into windows.

OWSM learns timestamps in half of its examples and uses them to decode audio longer
than 30 s. The corpus has none, so the CTC head of an OWSM model aligns the words.
A segment ends before a pause. Consecutive segments are merged into windows of at
most ``--max_window`` seconds::

    <utt_id> <eng><asr><0.06> THE FIRST SEGMENT<6.40><7.90> THE SECOND ONE<9.00>

``segments`` has the window of each output utterance in its audio file.
"""

import argparse
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import soundfile

FILES = ("segments", "utt2spk", "text", "text.ctc", "text.prev")
TIME_STEP = 0.02  # seconds between two timestamp symbols of OWSM


@dataclass
class Word:
    """A word, and its time in the audio in seconds."""

    text: str
    start: float = 0.0
    end: float = 0.0


def align(aligner, audio, rate: int, text: str, pad: float) -> List[Word]:
    """Get the time of each word of ``text``."""
    words = [Word(w) for w in text.split()]
    # The model knows neither markup such as <BREATH> nor text in capitals.
    spoken = [re.sub(r"<[^>]*>?|[^\w'-]", "", w.text).lower() for w in words]
    spoken = [s if re.search(r"\w", s) else "" for s in spoken]
    times = iter(aligner(audio, [s for s in spoken if s], fs=rate))
    for word, s in zip(words, spoken):
        if s:
            time = next(times)
            word.start, word.end = time.start, time.end

    # CTC marks only a few frames inside a word. Extend it by up to ``pad``
    # seconds on each side, and not over the middle of the gap to the next word.
    timed = [w for w, s in zip(words, spoken) if s]
    duration = len(audio) / rate
    timed[0].start = max(timed[0].start - pad, 0.0)
    timed[-1].end = min(timed[-1].end + pad, duration)
    for a, b in zip(timed, timed[1:]):
        extra = min(pad, max(b.start - a.end, 0.0) / 2)
        a.end += extra
        b.start -= extra

    # Markup gets the end of the word before it, or the start of the first word.
    last = timed[0].start
    for word, s in zip(words, spoken):
        if not s:
            word.start = word.end = last
        last = word.end
    return words


def split_at_pauses(
    words: List[Word], min_pause: float, min_segment: float, max_segment: float
) -> List[List[Word]]:
    """Split at pauses, but only after ``min_segment`` seconds.

    A segment longer than ``max_segment`` is split at the longest pause in its
    middle half.
    """
    todo = [[words[0]]]
    for prev, word in zip(words, words[1:]):
        long_enough = prev.end - todo[-1][0].start >= min_segment
        if long_enough and word.start - prev.end >= min_pause:
            todo.append([])
        todo[-1].append(word)

    segments = []
    while todo:
        seg = todo.pop(0)
        start, length = seg[0].start, seg[-1].end - seg[0].start
        if len(seg) == 1 or length <= max_segment:
            segments.append(seg)
            continue
        indices = range(1, len(seg))
        middle = [i for i in indices if 0.25 <= (seg[i].start - start) / length <= 0.75]
        i = max(middle or indices, key=lambda i: seg[i].start - seg[i - 1].end)
        todo[:0] = [seg[:i], seg[i:]]
    return segments


def merge_into_windows(
    segments: List[List[Word]], duration: float, max_window: float
) -> List[dict]:
    """Merge segments into windows. Two windows meet in the middle of a pause."""
    if duration <= max_window:
        return [{"start": 0.0, "end": duration, "segments": segments}]
    cuts = [(a[-1].end + b[0].start) / 2 for a, b in zip(segments, segments[1:])]
    windows = []
    for start, end, segment in zip([0.0] + cuts, cuts + [duration], segments):
        if windows and end - windows[-1]["start"] <= max_window:
            windows[-1]["segments"].append(segment)
            windows[-1]["end"] = end
        else:
            windows.append({"start": start, "end": end, "segments": [segment]})
    return windows


def text_with_time(window: dict) -> str:
    """Write the segments with their times in the window."""
    text = ""
    for seg in window["segments"]:
        start, end = (
            f"<{round(max(t - window['start'], 0.0) / TIME_STEP) * TIME_STEP:.2f}>"
            for t in (seg[0].start, seg[-1].end)
        )
        text += f"{start} {' '.join(w.text for w in seg)}{end}"
    return text


def read_table(path: Path) -> Dict[str, str]:
    """Read a Kaldi table."""
    with open(path, encoding="utf-8") as f:
        return dict(line.rstrip("\n").split(maxsplit=1) for line in f)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--key_file", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--prompt", default="<eng><asr>", help="Language and task")
    parser.add_argument("--model_tag", required=True, help="<model>@<revision>")
    parser.add_argument("--min_pause", type=float, default=0.8)
    parser.add_argument("--min_segment", type=float, default=5.0)
    parser.add_argument("--word_pad", type=float, default=0.2)
    parser.add_argument("--max_window", type=float, default=29.9)
    args = parser.parse_args()

    from espnet2.bin.align import ForcedAligner

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    aligner = ForcedAligner.from_pretrained(args.model_tag)
    wavs, utt2spk, texts = (
        read_table(args.data_dir / f) for f in ("wav.scp", "utt2spk", "text.ctc")
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = {f: open(args.out_dir / f, "w", encoding="utf-8") for f in FILES}
    for utt in read_table(args.key_file):
        audio, rate = soundfile.read(wavs[utt], dtype="float32")
        duration = len(audio) / rate
        try:
            words = align(aligner, audio, rate, texts[utt], args.word_pad)
        except ValueError as e:
            logging.warning(f"{utt}: not aligned, {duration:.2f} s, {e}")
            if duration > args.max_window:
                continue
            windows = [{"start": 0.0, "end": duration, "plain": texts[utt]}]
        else:
            segments = split_at_pauses(
                words, args.min_pause, args.min_segment, args.max_window
            )
            windows = merge_into_windows(segments, duration, args.max_window)

        for i, window in enumerate(windows):
            start, end = window["start"], window["end"]
            if end - start > args.max_window:
                logging.warning(f"{utt}: window {i} is too long, {end - start:.2f} s")
                continue
            if "plain" in window:
                plain, text = window["plain"], f"<notimestamps> {window['plain']}"
            else:
                plain = " ".join(w.text for seg in window["segments"] for w in seg)
                text = text_with_time(window)
            key = utt if len(windows) == 1 else f"{utt}-{i:02d}"
            for name, value in {
                "segments": f"{utt} {start:.3f} {end:.3f}",
                "utt2spk": utt2spk[utt],
                "text": args.prompt + text,
                "text.ctc": plain,
                "text.prev": "<na>",
            }.items():
                files[name].write(f"{key} {value}\n")
    for f in files.values():
        f.close()


if __name__ == "__main__":
    main()
