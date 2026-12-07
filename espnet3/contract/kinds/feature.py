"""The ``feature`` kind: a finite real-valued ``(frames, dim)`` matrix.

What the kNN-VC vocoder training view reads back from the ``prepare_features``
output.
"""

from __future__ import annotations

import numpy as np

from espnet3.contract.kinds.base import Kind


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
