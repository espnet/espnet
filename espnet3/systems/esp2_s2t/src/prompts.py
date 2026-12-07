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

    Examples:
        >>> PromptFromTags()({"text": "<eng><st_deu> hallo"})["task"]
        'st_deu'
    """

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Return ``sample`` with ``language`` and ``task`` added, if tagged.

        Args:
            sample: One dataset item. Only its ``text`` is read.

        Returns:
            A new dict with ``language`` and ``task`` added when ``text``
            starts with two tags, or ``sample`` itself when it does not.
        """
        match = _PREFIX.match(sample.get("text") or "")
        if match is None:
            return sample
        return {
            **sample,
            "language": match.group("lang"),
            "task": match.group("task"),
        }
