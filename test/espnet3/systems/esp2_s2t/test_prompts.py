"""Tests for the per-utterance prompt transform."""

from __future__ import annotations

import pytest

from espnet3.systems.esp2_s2t.src.prompts import PromptFromTags


@pytest.mark.parametrize(
    "text, language, task",
    [
        ("<eng><asr> hello world", "eng", "asr"),
        ("<deu><st_eng> hallo welt", "deu", "st_eng"),
        # timestamps follow the prefix in a v4 reference
        ("<eng><asr><0.00> hello<1.50>", "eng", "asr"),
        (" <eng> <asr> spaced out", "eng", "asr"),
    ],
)
def test_the_tags_become_columns_without_their_brackets(text, language, task):
    assert PromptFromTags()({"text": text}) == {
        "text": text,
        "language": language,
        "task": task,
    }


@pytest.mark.parametrize("text", ["plain text", "", None, "<eng> only one tag"])
def test_an_untagged_reference_prompts_nothing(text):
    """The model then works the language out itself, as it does for a bare wav."""
    assert PromptFromTags()({"text": text}) == {"text": text}


def test_the_other_columns_are_left_alone():
    sample = {"speech": [0.0], "text": "<eng><asr> hi", "text_prev": "<na>"}
    out = PromptFromTags()(sample)
    assert out["speech"] is sample["speech"]
    assert out["text_prev"] == "<na>"
    assert sample == {"speech": [0.0], "text": "<eng><asr> hi", "text_prev": "<na>"}


def test_an_untagged_reference_takes_the_defaults():
    prompt = PromptFromTags(language="eng", task="asr")
    assert prompt({"text": "HELLO WORLD"}) == {
        "text": "HELLO WORLD",
        "language": "eng",
        "task": "asr",
    }


def test_the_tags_win_over_the_defaults():
    out = PromptFromTags(language="eng", task="asr")({"text": "<deu><st_eng> hallo"})
    assert (out["language"], out["task"]) == ("deu", "st_eng")
