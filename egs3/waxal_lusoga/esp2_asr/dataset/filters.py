"""Text normalization and clip filters for WAXAL Lusoga.

These are the fixed, hand-written rules of the recipe's data versions, applied
to every split alike. ``builder.py`` applies them in this order:

1. Assign the split from the v2 split map; drop anything else (unlabeled).
2. Double transcripts: of clips with byte-identical audio (one recording
   transcribed twice), keep the one with the lowest numeric id
   (:func:`parse_id_number`).
3. Normalize the text (:func:`normalize`).
4. Drop the clip if any is true:

   a. a tag or annotator note in the raw transcript (:func:`get_tag_reasons`);
   b. a character outside ``a-z``, the apostrophe, the space and ``0-9``, or a
      word that mixes digits and letters (:func:`get_char_reasons`);
   c. a speaking rate outside a band around the train median
      (:func:`get_rate_reason`).

Nothing here is learned from data: the only data-dependent value, the median
speaking rate of step 4c, is computed by the builder from the train split.

Known limits: notes written in Lusoga and near-duplicate spellings are not
detected, and the English-note word list can also match an English loanword
spoken in a description.
"""

from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------- step 3

#: Apostrophe variants mapped to the straight apostrophe ``'``:
#: ’ ‘ ` ´ ʼ ʻ ′ ＇
APOSTROPHES = "’‘`´ʼʻ′＇"
_APOS_MAP = str.maketrans({c: "'" for c in APOSTROPHES})
# An apostrophe between two letters or digits is part of Lusoga spelling
# (for example n'esaati) and is kept; every other one is punctuation.
_INNER_APOS = re.compile(r"(?<=[^\W_])'(?=[^\W_])")
# Private-use placeholder that protects kept apostrophes while punctuation is
# removed; it cannot occur in the transcripts after NFC + lowercasing.
_KEEP = ""


def normalize(text: str | None) -> str:
    """Normalize one transcript (filter step 3).

    Unicode NFC; lowercase; every apostrophe variant becomes ``'``; an
    apostrophe inside a word is kept; every other punctuation character
    (Unicode category ``P*``, hyphens included) becomes a space; runs of
    whitespace collapse to one space. Numbers stay as digits.

    Args:
        text: Raw transcript; ``None`` is treated as empty.

    Returns:
        The normalized transcript.

    Examples:
        >>> normalize("Omwana  ali N’esaati — ye-ye!")
        "omwana ali n'esaati ye ye"
        >>> normalize("'kale' 1925")
        'kale 1925'
    """
    t = unicodedata.normalize("NFC", text or "").lower().translate(_APOS_MAP)
    t = _INNER_APOS.sub(_KEEP, t)
    t = "".join(" " if unicodedata.category(c).startswith("P") else c for c in t)
    return " ".join(t.replace(_KEEP, "'").split())


# ---------------------------------------------------------------- step 4a

_ANGLE = re.compile(r"[<>]")
# A bracketed span, or a lone bracket left by an unclosed one.
_BRACKET_GLOSS = re.compile(r"[\(\[\{][^\)\]\}]*[\)\]\}]|[\(\)\[\]\{\}]")
# A multiplier such as x4 or ×4 standing on its own.
_MULTIPLIER = re.compile(r"(?i)(?<![a-z0-9])[x×]\s?\d+(?![a-z0-9])")
#: English annotator notes, matched as whole words in the raw transcript.
NOTE_WORDS = re.compile(
    r"(?i)\b(volume|too low|inaudible|unclear|unintelligible|noise|noisy|cough\w*|"
    r"laugh\w*|music|silence|background|crosstalk|skip|audio file|recording|n/a)\b"
)


def get_tag_reasons(raw: str) -> list[str]:
    """Return why a raw transcript carries a tag or annotator note (step 4a).

    Args:
        raw: The transcript as published.

    Returns:
        One reason per pattern found (angle bracket, bracketed gloss,
        multiplier, English note); empty when the clip passes.

    Examples:
        >>> get_tag_reasons("omwana <laugh> ali")
        ['angle bracket: <laugh>', 'English note: laugh']
        >>> get_tag_reasons("omwana ali")
        []
    """
    out = []
    if _ANGLE.search(raw):
        found = sorted(set(re.findall(r"<+[^<>]*>+|[<>]", raw)))
        out.append("angle bracket: " + " ".join(found)[:80])
    if _BRACKET_GLOSS.search(raw):
        found = [m.group(0) for m in _BRACKET_GLOSS.finditer(raw)]
        out.append("bracketed gloss: " + " | ".join(found)[:80])
    if _MULTIPLIER.search(raw):
        found = [m.group(0) for m in _MULTIPLIER.finditer(raw)]
        out.append("multiplier: " + " ".join(found))
    if NOTE_WORDS.search(raw):
        found = sorted({m.group(0).lower() for m in NOTE_WORDS.finditer(raw)})
        out.append("English note: " + " ".join(found))
    return out


# ---------------------------------------------------------------- step 4b

#: Characters a normalized transcript may contain.
ALLOWED_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz' 0123456789")
# A word that contains at least one digit and at least one letter.
_MIXED_WORD = re.compile(r"\b(?=[\w']*\d)(?=[\w']*[^\W\d_])[\w']+\b")


def get_char_reasons(norm: str) -> list[str]:
    """Return why a normalized transcript has invalid characters (step 4b).

    Real numbers (``1925``, ``covidi 19``) pass; a word mixing digits and
    letters (``0mwala``) and any character outside :data:`ALLOWED_CHARS`
    (for example ``è``) fail.

    Args:
        norm: The transcript after :func:`normalize`.

    Returns:
        Up to two reasons; empty when the clip passes.

    Examples:
        >>> get_char_reasons("covidi 19")
        []
        >>> for reason in get_char_reasons("0mwala è"):
        ...     print(reason)
        character outside a-z ' space 0-9: è(U+00E8)
        word mixes digits and letters: 0mwala
    """
    out = []
    bad = sorted({c for c in norm if c not in ALLOWED_CHARS})
    if bad:
        out.append(
            "character outside a-z ' space 0-9: "
            + " ".join(f"{c}(U+{ord(c):04X})" for c in bad)
        )
    mixed = _MIXED_WORD.findall(norm)
    if mixed:
        out.append("word mixes digits and letters: " + " ".join(mixed))
    return out


# ---------------------------------------------------------------- step 4c


def calculate_speaking_rate(norm: str, duration_s: float) -> float:
    """Return normalized characters per second, spaces counted."""
    return len(norm) / duration_s


def get_rate_reason(rate: float, low: float, high: float) -> str | None:
    """Return why a speaking rate is outside ``[low, high]`` (step 4c).

    Examples:
        >>> get_rate_reason(8.0, 3.8, 15.3) is None
        True
        >>> get_rate_reason(2.0, 3.8, 15.3)
        'speaking rate below band: 2.000 chars/s, band 3.8000-15.3000'
    """
    if low <= rate <= high:
        return None
    side = "below" if rate < low else "above"
    return f"speaking rate {side} band: {rate:.3f} chars/s, band {low:.4f}-{high:.4f}"


# ---------------------------------------------------------------- ids


def parse_id_number(clip_id: str) -> int:
    """Return the number in a clip id, so ``sog_9998`` sorts before ``sog_10000``."""
    return int(clip_id.rsplit("_", 1)[1])
