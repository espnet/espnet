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


@pytest.mark.parametrize(
    "segments, expected",
    [
        # A dot that opens a word or a number is part of that token.
        (["This is a", ".NET application."], "This is a .NET application."),
        (["about", ".5 seconds"], "about .5 seconds"),
        (["wait", "...", "what"], "wait... what"),
        # A dot on its own is still sentence punctuation.
        (["hello world", "."], "hello world."),
    ],
)
def test_join_segment_texts_leading_dot(segments, expected):
    assert join_segment_texts(segments) == expected


@pytest.mark.parametrize(
    "segments, expected",
    [
        (["Remarque", ": ceci est important."], "Remarque : ceci est important."),
        (["Vraiment", "? oui", "!"], "Vraiment ? oui !"),
        (["un point", ";", "puis"], "un point ; puis"),
        # French attaches the comma, and a leading dot is still a word dot.
        (["virgule", ",", "puis"], "virgule, puis"),
        (["This is a", ".NET application."], "This is a .NET application."),
    ],
)
def test_join_segment_texts_french_punctuation(segments, expected):
    assert join_segment_texts(segments, lang_sym="<fra>") == expected


def test_join_segment_texts_english_punctuation_stays_attached():
    # No language, or an English one, keeps ":" and "?" on the word.
    assert join_segment_texts(["Remarque", ": ceci"]) == "Remarque: ceci"
    assert join_segment_texts(["what", "? really"], lang_sym="<eng>") == "what? really"
