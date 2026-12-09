import pytest

from espnet2.text.utils import join_segment_texts


@pytest.mark.parametrize(
    "segments, expected",
    [
        (["hello world", "how are you"], "hello world how are you"),
        (["私は大学に", "行きました"], "私は大学に行きました"),
        (["你好", "世界"], "你好世界"),
        (["", "hello", "", "world"], "hello world"),
        (["hello ", "world"], "hello world"),
        (["single"], "single"),
        ([], ""),
    ],
)
def test_join_segment_texts(segments, expected):
    assert join_segment_texts(segments) == expected


@pytest.mark.parametrize(
    "segments, expected",
    [
        (["hello", ", world"], "hello, world"),
        (["hello world", "."], "hello world."),
        (["what", "? really", "!"], "what? really!"),
        (["100", "% sure"], "100% sure"),
        (["it is (", "really) true"], "it is (really) true"),
        (["hello", "world"], "hello world"),
    ],
)
def test_join_segment_texts_punctuation(segments, expected):
    assert join_segment_texts(segments) == expected
