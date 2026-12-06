"""Text utility helpers for ESPnet2."""

from typing import List, Sequence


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


def join_segment_texts(texts: Sequence[str]) -> str:
    """Join segment texts, avoiding spaces inside CJK/no-space scripts."""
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
                or is_no_space_script(prev)
                or is_no_space_script(curr)
            ):
                out.append(" ")
        out.append(seg)
    return "".join(out)
