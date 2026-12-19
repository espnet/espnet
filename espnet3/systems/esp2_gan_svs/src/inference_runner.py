"""SVS-specific adaptation of the shared inference runner."""

from __future__ import annotations

import numpy as np

from espnet3.systems.base.inference_runner import InferenceRunner


class SVSInferenceRunner(InferenceRunner):
    """Run ``espnet2.bin.svs_inference.SingingGenerate`` under the contract.

    The contract checks the flat inputs ``label``, ``score`` and ``sids``.
    ``SingingGenerate`` takes the label and the score together as one ``text``
    mapping, which its preprocessor turns into phoneme ids, durations and
    notes, and the singer id as a one-element integer array, as ESPnet2 read
    it from ``utt2sid``. It returns a dict whose ``wav`` is the synthesized
    waveform; only that is kept, as a 1-D float32 array that the declared
    ``sample_rate`` of ``contract.outputs.wav`` turns into an ``Audio``.

    ``SingingGenerate`` synthesizes one score per call, so the recipe runs
    with ``batch_size: null``; a batched call is refused.

    Examples:
        >>> import torch
        >>> SVSInferenceRunner.format_output(
        ...     {"wav": torch.zeros(4)}, batched=False
        ... )["wav"].shape
        (4,)
    """

    @staticmethod
    def prepare_model_inputs(inputs):
        """Build the ``text`` and ``sids`` arguments of ``SingingGenerate``.

        Args:
            inputs: The checked inputs: ``label`` (``svs_label``), ``score``
                (``svs_score``) and ``sids`` (an integer singer id).

        Returns:
            ``{"text": {"label": ..., "score": ...}, "sids": <int64 array>}``.

        Raises:
            ValueError: If the call is batched.

        Examples:
            >>> label = (np.array([[0.0, 0.1]]), ["a"])
            >>> score = (60, [[0.0, 0.1, "a", 60, "a"]])
            >>> out = SVSInferenceRunner.prepare_model_inputs(
            ...     {"label": label, "score": score, "sids": 3}
            ... )
            >>> sorted(out["text"]), out["sids"]
            (['label', 'score'], array([3]))
        """
        if isinstance(inputs["sids"], list):
            raise ValueError(
                "SingingGenerate synthesizes one score per call; set "
                "`batch_size: null` in the inference config"
            )
        return {
            "text": {"label": inputs["label"], "score": inputs["score"]},
            "sids": np.asarray([int(inputs["sids"])], dtype=np.int64),
        }

    @staticmethod
    def format_output(result, *, batched):
        """Keep the synthesized waveform as the declared ``wav`` output.

        Args:
            result: What ``SingingGenerate`` returned: a dict holding ``wav``.
            batched: Whether the call was a batch.

        Returns:
            ``{"wav": <1-D float32 array>}``.

        Raises:
            ValueError: If the call was batched.
        """
        if batched:
            raise ValueError(
                "SingingGenerate synthesizes one score per call; set "
                "`batch_size: null` in the inference config"
            )
        return {"wav": result["wav"].detach().cpu().numpy()}
