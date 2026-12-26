"""The ``feature`` kind: a ``(frames, dims)`` float feature matrix."""

import numpy as np

from espnet3.contract.kinds.base import Kind


class FeatureKind(Kind):
    """``feature``: a finite ``(frames, dims)`` float array; does not join.

    What a dataset holds for features computed ahead of training, one row per
    frame, such as the fbank and pitch that ``collect_stats`` writes with
    ``write_collected_feats``.

    Examples:
        >>> pitch = np.zeros((90, 1), dtype=np.float32)
        >>> FeatureKind().check(pitch, Field("pitch", "feature"), None,
        ...                     output=False).shape
        (90, 1)
    """

    def check(self, value, field, model, *, output):
        """Require a 2-D float array with finite values.

        Args:
            value: What the caller gave, or what the hook returned.
            field: The declaration, for the name in the error.
            model: Unused; features need nothing from the model.
            output: Whether ``value`` is a hook's result.

        Returns:
            ``value`` itself.

        Raises:
            TypeError: If ``value`` is not a 2-D float ``np.ndarray``, or holds
                a NaN or infinity.

        Examples:
            >>> FeatureKind().check(
            ...     np.zeros(90), Field("pitch", "feature"), None, output=False
            ... )
            Traceback (most recent call last):
            TypeError: 'pitch' given as an array of shape (90,), must be a
            (frames, dims) float array
        """
        if (
            not isinstance(value, np.ndarray)
            or not np.issubdtype(value.dtype, np.floating)
            or value.ndim != 2
        ):
            where = "returned" if output else "given"
            shape = getattr(value, "shape", None)
            what = (
                f"an array of shape {shape}"
                if shape is not None
                else type(value).__name__
            )
            raise TypeError(
                f"{field.name!r} {where} as {what}, must be a (frames, dims) "
                "float array"
            )
        if not np.isfinite(value).all():
            raise TypeError(f"{field.name!r} must hold finite values")
        return value
