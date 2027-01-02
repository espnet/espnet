"""knnvc contract kinds: ``reference_audio`` and ``feature``.

Two kinds that the built-in ``audio`` / ``text`` / ``segments`` / ``number``
do not cover:

- ``reference_audio``: the target speaker's reference utterances, a non-empty
  list of audio values. kNN-VC trims and encodes each one on its own, so they
  are not concatenated into one ``audio`` signal.
- ``feature``: a finite real-valued ``(frames, dim)`` matrix, what the vocoder
  training view reads back from the ``prepare_features`` output.

Importing this module registers both kinds. The knnvc inference runner and
the recipe datasets import it, so a published bundle needs no
``contract.imports`` and no ``trust_user_code``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from espnet3.contract import KINDS, register_kind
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


class FeatureKind(Kind):
    """``feature``: a finite real-valued ``(frames, dim)`` matrix; does not join.

    Examples:
        >>> from espnet3.contract import Field
        >>> field = Field("feats", "feature")
        >>> FeatureKind().check(
        ...     np.zeros((10, 1024), dtype=np.float32), field, None, output=False
        ... ).shape
        (10, 1024)
    """

    def check(self, value, field, model, *, output):
        """Require a 2-D floating array (or tensor) without NaN or Inf."""
        if hasattr(value, "detach"):  # a torch tensor, without importing torch
            value = value.detach().cpu().numpy()
        array = np.asarray(value)
        where = "returned" if output else "given"
        if not np.issubdtype(array.dtype, np.floating):
            raise TypeError(
                f"{field.name!r} {where} as {array.dtype}, must be a real-valued array"
            )
        if array.ndim != 2:
            raise TypeError(
                f"{field.name!r} {where} with shape {array.shape}, "
                "must be (frames, dim)"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"{field.name!r} {where} with NaN or Inf values")
        return array

    def accepts(self, value, field) -> bool:
        """Accept what :meth:`check` would; a non-finite matrix is refused too."""
        try:
            self.check(value, field, None, output=False)
        except (TypeError, ValueError):
            return False
        return True


def _register() -> None:
    """Register the knnvc kinds once, however often this module is imported."""
    for name, kind in (
        ("reference_audio", ReferenceAudioKind()),
        ("feature", FeatureKind()),
    ):
        if name not in KINDS:
            register_kind(name, kind)


_register()
