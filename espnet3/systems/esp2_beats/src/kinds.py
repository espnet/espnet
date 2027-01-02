"""The ``fbank`` kind: the precomputed log-mel features BEATs can read."""

from __future__ import annotations

import numpy as np

from espnet3.contract import KINDS, Kind, register_kind

#: Mel bins of the Kaldi-style fbank BEATs is trained on.
NUM_MEL_BINS = 128


class FbankKind(Kind):
    """``fbank``: a finite real array of shape ``(num_frames, num_mel_bins)``.

    What a BEATs dataset yields with ``waveform_input: false``: a Kaldi-style
    log-mel fbank that is not normalized yet, for example one row of an egs2
    ``dump/fbank/<split>/feats.scp``. It is not audio: it has no sample rate
    and cannot be resampled, so it is declared with its own kind.

    Importing this module registers the kind. A dataset imports it before it
    declares ``Field("speech", "fbank")``, and an inference config lists it
    under ``contract.imports`` so that every worker registers it too.

    Options:
        num_mel_bins: Required size of the second axis. Defaults to
            :data:`NUM_MEL_BINS`.

    Examples:
        In ``conf/inference.yaml`` (``ESP2BeatsSystem`` writes this for
        ``waveform_input: false``):

        .. code-block:: yaml

            contract:
              imports:
                - espnet3.systems.esp2_beats.src.kinds
              inputs:
                speech:
                  kind: fbank

        >>> from espnet3.contract import Field
        >>> field = Field("speech", "fbank")
        >>> feats = np.zeros((998, 128), dtype=np.float32)
        >>> FbankKind().check(feats, field, None, output=False).shape
        (998, 128)
        >>> FbankKind().accepts(np.zeros(16000, dtype=np.float32), field)
        False
    """

    option_names = Kind.option_names | {"num_mel_bins"}

    def validate_options(self, options) -> None:
        """Validate ``num_mel_bins`` on top of the shared options.

        Args:
            options: The field's options: ``num_mel_bins`` and ``normalize``.

        Raises:
            ValueError: If ``num_mel_bins`` is not a positive integer.

        Examples:
            >>> FbankKind().validate_options({"num_mel_bins": 80})
            >>> FbankKind().validate_options({"num_mel_bins": 0})
            Traceback (most recent call last):
            ValueError: num_mel_bins must be a positive integer
        """
        super().validate_options(options)
        bins = options.get("num_mel_bins", NUM_MEL_BINS)
        if isinstance(bins, bool) or not isinstance(bins, int) or bins <= 0:
            raise ValueError("num_mel_bins must be a positive integer")

    def check(self, value, field, model, *, output):
        """Return ``value`` as a 2-D array, or raise ``TypeError``.

        Args:
            value: A NumPy array or a torch tensor of shape
                ``(num_frames, num_mel_bins)``.
            field: The declaration; its ``num_mel_bins`` option sets the
                expected second axis.
            model: Unused; an fbank needs nothing from the model.
            output: Whether ``value`` is a hook's result.

        Returns:
            The features as a NumPy array, with their dtype unchanged.

        Raises:
            TypeError: If ``value`` is not an array, is not real-valued, has
                the wrong shape, or contains NaN or Inf.

        Examples:
            >>> from espnet3.contract import Field
            >>> field = Field("speech", "fbank")
            >>> FbankKind().check(np.zeros((3, 80)), field, None, output=False)
            Traceback (most recent call last):
            TypeError: 'speech' given with shape (3, 80), needs (num_frames, 128)
        """
        where = "returned" if output else "given"
        if hasattr(value, "detach"):  # a torch tensor, without importing torch
            value = value.detach().cpu().numpy()
        if not isinstance(value, np.ndarray):
            raise TypeError(
                f"{field.name!r} {where} as {type(value).__name__}, "
                "must be an array of fbank features"
            )
        if not (
            np.issubdtype(value.dtype, np.floating)
            or np.issubdtype(value.dtype, np.integer)
        ):
            raise TypeError(
                f"{field.name!r} {where} with dtype {value.dtype}, "
                "fbank features must be real numbers"
            )
        bins = int(field.options.get("num_mel_bins", NUM_MEL_BINS))
        if value.ndim != 2 or value.shape[1] != bins:
            raise TypeError(
                f"{field.name!r} {where} with shape {value.shape}, "
                f"needs (num_frames, {bins})"
            )
        if not np.isfinite(value).all():
            raise TypeError(f"{field.name!r} {where} with NaN or Inf fbank features")
        return value


# Re-importing the module (a reload, or a second sys.path entry for the same
# file) must not fail on the name it registered itself.
if not isinstance(KINDS.get("fbank"), FbankKind):
    register_kind("fbank", FbankKind())
