"""Text utility helpers for ESPnet2."""

from typing import List, Optional, Sequence


def is_no_space_script(ch: str) -> bool:
    """Return True for scripts that do not insert spaces between words."""
    code = ord(ch)
    return (
        0x3000 <= code <= 0x30FF  # CJK punctuation, Hiragana, Katakana
        or 0x3400 <= code <= 0x4DBF  # CJK Unified Ideographs Extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0xF900 <= code <= 0xFAFF  # CJK Compatibility Ideographs
        or 0xFF00 <= code <= 0xFFEF  # Halfwidth and Fullwidth Forms
        or 0x0E00 <= code <= 0x0E7F  # Thai
        or 0x0E80 <= code <= 0x0EFF  # Lao
        or 0x1000 <= code <= 0x109F  # Myanmar
        or 0x1780 <= code <= 0x17FF  # Khmer
    )


# Punctuation that attaches to the preceding segment, and opening
# brackets that attach to the following one.  A long-form decoding
# chunk can start with e.g. ", ..." or end with "(", and inserting a
# space there produces "hello , world" / "( really)".
_NO_SPACE_BEFORE = frozenset(".,!?;:%)]}")
_NO_SPACE_AFTER = frozenset("([{")
# Punctuation whose spacing depends on the language: English attaches it
# to the preceding word, French puts a space before it ("Remarque : ...").
_LANG_DEPENDENT_BEFORE = frozenset("!?;:")
# Languages that space the punctuation above away from the preceding word.
_SPACE_BEFORE_PUNCT_LANGS = frozenset({"fr", "fra", "fre", "fr-ca", "fr-be", "fr-ch"})


def _normalize_lang(lang: Optional[str]) -> str:
    """Return a bare lowercase language code, e.g. "<fra>" -> "fra"."""
    if not lang:
        return ""
    return lang.strip().strip("<>").replace("_", "-").lower()


def _attaches_to_previous(curr: str, space_before_punct: bool) -> bool:
    """True if `curr` starts with punctuation that hugs the previous segment."""
    ch = curr[0]
    if ch not in _NO_SPACE_BEFORE:
        return False
    if space_before_punct and ch in _LANG_DEPENDENT_BEFORE:
        return False
    # A dot that opens a word or a number (".NET", ".5") is part of that
    # token rather than sentence punctuation, so it keeps the space.
    if ch == "." and len(curr) > 1 and curr[1].isalnum():
        return False
    return True


def join_segment_texts(texts: Sequence[str], lang_sym: Optional[str] = None) -> str:
    """Join segment texts, avoiding spaces inside CJK/no-space scripts.

    `lang_sym` selects the punctuation spacing of the output language, in the
    "<fra>" form used by OWSM models or as a plain code. Only languages whose
    typography differs from English are listed; anything else, including None,
    behaves as English.
    """
    space_before_punct = _normalize_lang(lang_sym) in _SPACE_BEFORE_PUNCT_LANGS
    out: List[str] = []
    for seg in texts:
        if not seg:
            continue
        if out:
            prev = out[-1][-1]
            curr = seg[0]
            if not (
                prev.isspace()
                or curr.isspace()
                or _attaches_to_previous(seg, space_before_punct)
                or prev in _NO_SPACE_AFTER
                or is_no_space_script(prev)
                or is_no_space_script(curr)
            ):
                out.append(" ")
        out.append(seg)
    return "".join(out)
