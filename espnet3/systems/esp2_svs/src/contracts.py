"""Contract kinds of the SVS system: phoneme label, music score and features.

An SVS dataset item carries the phoneme label and the music score in the form
ESPnet2's ``SVSPreprocessor`` and ``SingingGenerate`` read them, the outputs of
``espnet2.train.dataset.label_loader`` and ``score_loader``. No built-in kind
holds these, so importing this module registers three:

- ``svs_label``: the ``(times, phones)`` pair of a phoneme label.
- ``svs_score``: the ``(tempo, notes)`` pair of a music score.
- ``svs_feats``: a frame-level feature matrix written by ``collect_stats``
  (the fbank ``feats`` or the ``pitch``).

A recipe's dataset imports this module before declaring its fields, and
``conf/inference.yaml`` loads it through ``contract.imports``. The kinds only
check values; they hand them on unchanged.

Example:
    .. code-block:: python

        import espnet3.systems.esp2_svs.src.contracts  # noqa: F401
        from espnet3.contract import Field

        fields = (Field("label", "svs_label"), Field("score", "svs_score"))
"""

from __future__ import annotations

import numbers

import numpy as np

from espnet3.contract import Kind, register_kind


def _is_real(value) -> bool:
    """Return whether ``value`` is a real number and not a bool."""
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


class SVSLabelKind(Kind):
    """``svs_label``: a phoneme label as ``(times, phones)``.

    ``times`` is an ``(N, 2)`` float array of phoneme start and end times in
    seconds, and ``phones`` the list of the ``N`` phonemes, as
    ``espnet2.train.dataset.label_loader`` returns them.

    Examples:
        >>> label = (np.array([[0.0, 0.1], [0.1, 0.3]]), ["y", "v"])
        >>> SVSLabelKind().check(label, Field("label", "svs_label"), None,
        ...                      output=False) is label
        True
    """

    def check(self, value, field, model, *, output):
        """Return ``value`` if it is a ``(times, phones)`` label.

        Args:
            value: The label to check.
            field: The declaration, for the name in the error.
            model: Unused; a label needs nothing from the model.
            output: Whether ``value`` is a hook's result.

        Returns:
            ``value`` itself.

        Raises:
            TypeError: If ``value`` is not a pair of an ``(N, 2)`` finite float
                array and a list of ``N`` strings.
        """
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise TypeError(f"{field.name!r} must be a (times, phones) pair")
        times, phones = value
        if (
            not isinstance(times, np.ndarray)
            or not np.issubdtype(times.dtype, np.floating)
            or times.ndim != 2
            or times.shape[1] != 2
        ):
            raise TypeError(f"{field.name!r}: times must be an (N, 2) float array")
        if not np.isfinite(times).all():
            raise TypeError(f"{field.name!r}: times must be finite")
        if not isinstance(phones, list):
            raise TypeError(f"{field.name!r}: phones must be a list of strings")
        for phone in phones:
            if not isinstance(phone, str):
                raise TypeError(f"{field.name!r}: phones must be a list of strings")
        if len(phones) != times.shape[0]:
            raise TypeError(
                f"{field.name!r}: {times.shape[0]} time pairs but "
                f"{len(phones)} phones"
            )
        return value


class SVSScoreKind(Kind):
    """``svs_score``: a music score as ``(tempo, notes)``.

    ``tempo`` is a number, and every note is ``[start, end, lyric, midi,
    phones]``: start and end times in seconds, the lyric, the MIDI pitch (0
    for a rest) and the note's phonemes, as
    ``espnet2.train.dataset.score_loader`` returns them.

    Examples:
        >>> score = (59, [[0.0, 0.23, "y_v", 60, "y_v"]])
        >>> SVSScoreKind().check(score, Field("score", "svs_score"), None,
        ...                      output=False) is score
        True
    """

    def check(self, value, field, model, *, output):
        """Return ``value`` if it is a ``(tempo, notes)`` score.

        Args:
            value: The score to check.
            field: The declaration, for the name in the error.
            model: Unused; a score needs nothing from the model.
            output: Whether ``value`` is a hook's result.

        Returns:
            ``value`` itself.

        Raises:
            TypeError: If ``value`` is not a pair of a number and a list of
                ``[start, end, lyric, midi, phones]`` notes.
        """
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise TypeError(f"{field.name!r} must be a (tempo, notes) pair")
        tempo, notes = value
        if not _is_real(tempo):
            raise TypeError(f"{field.name!r}: tempo must be a number")
        if not isinstance(notes, list):
            raise TypeError(f"{field.name!r}: notes must be a list")
        for note in notes:
            self._check_note(note, field)
        return value

    @staticmethod
    def _check_note(note, field) -> None:
        """Raise ``TypeError`` unless ``note`` is a five-item note."""
        if not isinstance(note, (list, tuple)) or len(note) != 5:
            raise TypeError(
                f"{field.name!r}: a note must be [start, end, lyric, midi, phones]"
            )
        start, end, lyric, midi, phones = note
        if not _is_real(start) or not _is_real(end):
            raise TypeError(f"{field.name!r}: note times must be numbers")
        if not isinstance(lyric, str) or not isinstance(phones, str):
            raise TypeError(f"{field.name!r}: note lyric and phones must be strings")
        if not isinstance(midi, numbers.Integral) or isinstance(midi, bool):
            raise TypeError(f"{field.name!r}: note midi must be an integer")


class SVSFeatsKind(Kind):
    """``svs_feats``: a ``(frames, dims)`` float feature matrix.

    What ``collect_stats`` writes for an SVS model when
    ``write_collected_feats`` is set: the ``feats`` the model would extract
    (fbank) and its ``pitch``, one row per frame.

    Examples:
        >>> pitch = np.zeros((90, 1), dtype=np.float32)
        >>> SVSFeatsKind().check(pitch, Field("pitch", "svs_feats"), None,
        ...                      output=False).shape
        (90, 1)
    """

    def check(self, value, field, model, *, output):
        """Return ``value`` if it is a 2-D finite float array.

        Args:
            value: The features to check.
            field: The declaration, for the name in the error.
            model: Unused; features need nothing from the model.
            output: Whether ``value`` is a hook's result.

        Returns:
            ``value`` itself.

        Raises:
            TypeError: If ``value`` is not a 2-D finite float array.
        """
        if (
            not isinstance(value, np.ndarray)
            or not np.issubdtype(value.dtype, np.floating)
            or value.ndim != 2
        ):
            raise TypeError(f"{field.name!r} must be a (frames, dims) float array")
        if not np.isfinite(value).all():
            raise TypeError(f"{field.name!r} must be finite")
        return value


register_kind("svs_label", SVSLabelKind())
register_kind("svs_score", SVSScoreKind())
register_kind("svs_feats", SVSFeatsKind())
