"""The ``reference_audio`` kind: a non-empty list of reference utterances.

kNN-VC trims and encodes each reference utterance of the target speaker on its
own, so they are a list of ``audio`` values rather than one concatenated signal.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from espnet3.contract.kinds.audio import AudioKind
from espnet3.contract.kinds.base import Kind


def _is_rate_pair(value) -> bool:
    """Tell a ``(rate, samples)`` pair, which is one utterance, from a list."""
    return (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and isinstance(value[0], (int, np.integer))
    )


class ReferenceAudioKind(Kind):
    """``reference_audio``: a non-empty list of reference utterances.

    Every element goes through the ``audio`` checks of its field (finite
    samples, resampling to the field's ``sample_rate`` or the model's, the
    field's ``channels``), so a hook receives a list with one
    :class:`~espnet3.contract.kinds.audio.Audio` per utterance. A
    ``(rate, samples)`` pair is one utterance, not a list of two, and a list
    of such lists is a batch.

    Examples:
        >>> from espnet3.contract import Field
        >>> field = Field("reference_speech", "reference_audio", channels=1)
        >>> refs = ReferenceAudioKind().check_configured(
        ...     [np.zeros(16000, dtype=np.float32)], field, None,
        ...     {"sample_rate": 16000}, output=False,
        ... )
        >>> [ref.rate for ref in refs]
        [16000]
    """

    option_names = AudioKind.option_names
    # The audio normalizers, applied to each utterance of the list.
    normalizers = {
        name: (lambda one: (lambda refs: [one(ref) for ref in refs]))(fn)
        for name, fn in AudioKind.normalizers.items()
    }
    _audio = AudioKind()

    def validate_options(self, options) -> None:
        """Accept exactly the options an ``audio`` field takes."""
        self._audio.validate_options(options)

    @staticmethod
    def _require_list(value, field, output) -> None:
        if not isinstance(value, (list, tuple)) or _is_rate_pair(value):
            where = "returned" if output else "given"
            raise TypeError(
                f"{field.name!r} {where} as {type(value).__name__}, must be a "
                "list of reference utterances"
            )
        if not value:
            raise TypeError(f"{field.name!r} needs at least one reference utterance")

    def check_configured(self, value, field, model, options, *, output):
        """Check each utterance as the ``audio`` field would, with its rate policy."""
        self._require_list(value, field, output)
        element = replace(field, kind="audio")
        return [
            self._audio.check_configured(item, element, model, options, output=output)
            for item in value
        ]

    def check(self, value, field, model, *, output):
        """Check each utterance as the ``audio`` field would, at the model's rate."""
        self._require_list(value, field, output)
        element = replace(field, kind="audio")
        return [
            self._audio.check(item, element, model, output=output) for item in value
        ]

    def is_batch(self, value, field, model) -> bool:
        """Return whether ``value`` is a list of reference lists, that is, a batch."""
        return (
            isinstance(value, list)
            and bool(value)
            and all(
                isinstance(item, (list, tuple)) and not _is_rate_pair(item)
                for item in value
            )
        )

    def accepts(self, value, field) -> bool:
        """Accept a non-empty list whose every element could be audio."""
        if not isinstance(value, (list, tuple)) or not value or _is_rate_pair(value):
            return False
        element = replace(field, kind="audio")
        return all(self._audio.accepts(item, element) for item in value)
