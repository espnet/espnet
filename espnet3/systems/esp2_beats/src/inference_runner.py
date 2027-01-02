"""Tokenization input/output adaptation for the shared inference runner."""

from __future__ import annotations

import numpy as np

from espnet3.contract.kinds.audio import Audio
from espnet3.systems.base.inference_runner import InferenceRunner


class BeatsInferenceRunner(InferenceRunner):
    """Run ``BeatsTokenizationModel`` and name its token ids ``target``.

    Used by the BEATs ``infer`` stage. The shared ``forward`` checks the
    inputs against the inference contract (``speech`` is ``audio`` for
    ``waveform_input: true`` and ``fbank`` otherwise), calls the model,
    checks the named output, and attaches the dataset index under
    ``idx_key``. This class only adapts the two ends:

    - ``speech`` reaches the model as plain arrays;
    - the model's 1-D token ids become the ``target.scp`` text, token ids
      separated by spaces.

    Examples:
        Configure it in ``inference.yaml``:

        .. code-block:: yaml

            runner:
              _target_: >-
                espnet3.systems.esp2_beats.src.inference_runner.BeatsInferenceRunner
    """

    @staticmethod
    def prepare_model_inputs(inputs):
        """Pass ``speech`` to the model as plain arrays.

        Args:
            inputs: The model's keyword arguments. ``speech`` holds one
                checked value, or a list of them for a batch: an ``Audio``
                for the ``audio`` kind, an array for the ``fbank`` kind.

        Returns:
            A copy of ``inputs`` in which every ``Audio`` is replaced by its
            samples. Fbank arrays are passed through unchanged.

        Examples:
            >>> audio = Audio(np.zeros(4, dtype=np.float32), 16000)
            >>> out = BeatsInferenceRunner.prepare_model_inputs({"speech": [audio]})
            >>> out["speech"][0].shape
            (4,)
        """

        def raw(value):
            return value.array if isinstance(value, Audio) else value

        speech = inputs["speech"]
        if isinstance(speech, (list, tuple)):
            return {**inputs, "speech": [raw(item) for item in speech]}
        return {**inputs, "speech": raw(speech)}

    @staticmethod
    def format_output(result, *, batched):
        """Format token ids as the ``target`` text of ``target.scp``.

        Args:
            result: The token ids of one item, or one array per item for a
                batch.
            batched: Whether the call was a batch.

        Returns:
            ``{"target": "<id> <id> ..."}`` for one item, or a list of such
            dicts for a batch. An item without token ids gives an empty
            string.

        Examples:
            >>> BeatsInferenceRunner.format_output(np.array([3, 1, 2]), batched=False)
            {'target': '3 1 2'}
            >>> BeatsInferenceRunner.format_output([np.array([7])], batched=True)
            [{'target': '7'}]
        """

        def one(codes):
            ids = np.asarray(codes).reshape(-1)
            return {"target": " ".join(str(int(token)) for token in ids)}

        return [one(codes) for codes in result] if batched else one(result)
