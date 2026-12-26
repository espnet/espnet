"""Per-utterance prompts for tag-prompted S2T inference."""

from __future__ import annotations

import re
from typing import Any

#: The leading tags of a reference: ``<lang><task>``, e.g. ``<eng><asr>`` or
#: ``<eng><st_deu>``.
_PREFIX = re.compile(r"^\s*<(?P<lang>[^<>]+)>\s*<(?P<task>[^<>]+)>")


class PromptFromTags:
    """Read each utterance's ``<lang><task>`` tags into its own columns.

    An OWSM-style model is told which language and task to produce. egs2 does
    this per test set with ``--lang_sym``/``--task_sym``; a test set that mixes
    directions needs it per utterance instead. The s2t ``Inference`` takes them
    as the ``language`` and ``task`` inputs, named without their brackets,
    which is what this adds. Use it as a dataset ``transform`` in an inference
    config.

    The model is given the reference's *tags*, never its words, so the
    transcript or translation is still produced from audio alone. It does mean
    language and task identification are not being evaluated -- the same
    limitation egs2 has, where both are fixed for the whole set.

    ``text`` is left as it is: the metrics strip its tags before scoring.

    Args:
        language: Used for a reference without tags, such as a standard test
            set's plain transcript. ISO 639-3, e.g. ``eng``.
        task: Used with ``language`` for a reference without tags, e.g.
            ``asr``.

    Examples:
        >>> PromptFromTags()({"text": "<eng><st_deu> hallo"})["task"]
        'st_deu'
        >>> PromptFromTags(language="eng", task="asr")({"text": "HELLO"})["language"]
        'eng'
    """

    def __init__(self, language: str | None = None, task: str | None = None):
        """Hold the prompt for references without tags."""
        self.language = language
        self.task = task

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Return ``sample`` with ``language`` and ``task`` added.

        Args:
            sample: One dataset item. Only its ``text`` is read.

        Returns:
            A new dict with ``language`` and ``task`` taken from ``text``'s
            two leading tags, or from the defaults when it has none and
            defaults were given; otherwise ``sample`` itself.
        """
        match = _PREFIX.match(sample.get("text") or "")
        if match is not None:
            language, task = match.group("lang"), match.group("task")
        elif self.language is not None or self.task is not None:
            language, task = self.language, self.task
        else:
            return sample
        prompted = dict(sample)
        if language is not None:
            prompted["language"] = language
        if task is not None:
            prompted["task"] = task
        return prompted
