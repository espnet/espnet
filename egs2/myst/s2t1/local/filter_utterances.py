#!/usr/bin/env python3
"""Select the utterances of MyST for training and evaluation.

Follows the filtering of Kid-Whisper (https://arxiv.org/abs/2309.07927), which
the SSVD paper (https://arxiv.org/abs/2509.02830) uses with Whisper large-v2.
An utterance is removed if its transcript has a discard label, if it has fewer
than ``--min_words`` words, or if the word error rate of Whisper against the
transcript is higher than ``--max_wer``.
"""

import argparse
from collections import Counter
from typing import Dict, Optional

import editdistance

from espnet2.text.cleaner import TextCleaner

DISCARD_LABELS = ("<DISCARD>", "<NO_SIGNAL>", "<SILENCE>")


def read_text(path: str) -> Dict[str, str]:
    """Read a Kaldi-style text file. An utterance may have an empty text."""
    texts = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            utt, *text = line.rstrip("\n").split(maxsplit=1)
            texts[utt] = text[0] if text else ""
    return texts


def removal_reason(
    ref: str, hyp: str, cleaner: TextCleaner, max_wer: float, min_words: int
) -> Optional[str]:
    """Return why the utterance is removed, or None if it is kept."""
    if any(label in ref.upper() for label in DISCARD_LABELS):
        return "discard label"
    # Whisper's normalizer joins "one two three" into "123", so the words are
    # counted before it.
    if len(ref.split()) < min_words:
        return "too few words"
    ref_words = cleaner(ref).split()
    if not ref_words:
        return "empty after normalization"
    errors = editdistance.eval(ref_words, cleaner(hyp).split())
    if errors / len(ref_words) > max_wer:
        return "high WER"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True, help="Transcripts")
    parser.add_argument("--hyp", required=True, help="Output of Whisper")
    parser.add_argument("--max_wer", type=float, default=0.5)
    parser.add_argument("--min_words", type=int, default=3)
    parser.add_argument("--out", required=True, help="List of the utterances to keep")
    args = parser.parse_args()

    refs, hyps = read_text(args.ref), read_text(args.hyp)
    missing = refs.keys() - hyps.keys()
    if missing:
        raise RuntimeError(
            f"{len(missing)} utterance(s) of {args.ref} are not in {args.hyp}, "
            f"e.g. {min(missing)}"
        )

    cleaner = TextCleaner("whisper_en")
    counts = Counter()
    with open(args.out, "w", encoding="utf-8") as f:
        for utt, ref in refs.items():
            reason = removal_reason(
                ref, hyps[utt], cleaner, args.max_wer, args.min_words
            )
            counts[reason or "kept"] += 1
            if reason is None:
                f.write(f"{utt}\n")
    print(f"{args.ref}: {len(refs)} utterances, {dict(counts)}")


if __name__ == "__main__":
    main()
