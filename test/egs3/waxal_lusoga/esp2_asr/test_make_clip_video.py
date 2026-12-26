"""Unit tests for the word alignment of src/make_clip_video.py.

The video highlights the words of a row that differ from the first row, so
the alignment must mark substitutions, insertions and deletions exactly.
"""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[4]
    / "egs3/waxal_lusoga/esp2_asr/src/make_clip_video.py"
)
spec = importlib.util.spec_from_file_location("make_clip_video", SCRIPT)
video = importlib.util.module_from_spec(spec)
spec.loader.exec_module(video)


@pytest.mark.parametrize(
    "first, other, expected",
    [
        ("a b c", "a b c", [("same", "a"), ("same", "b"), ("same", "c")]),
        ("a b c", "a x c", [("same", "a"), ("sub", "x"), ("same", "c")]),
        ("a b", "a b d", [("same", "a"), ("same", "b"), ("ins", "d")]),
        ("a b c", "a c", [("same", "a"), ("del", None), ("same", "c")]),
        ("mu ibbanga", "mwibbanga", [("del", None), ("sub", "mwibbanga")]),
        ("a", "", [("del", None)]),
        ("", "a", [("ins", "a")]),
    ],
)
def test_align_words(first, other, expected):
    assert video.align_words(first.split(), other.split()) == expected


def test_row_needs_a_label():
    assert video.parse_row("Model=a  b ") == ("Model", "a b")
    with pytest.raises(Exception, match="LABEL=TEXT"):
        video.parse_row("no label")
