"""Phone recognition inference runner for the shared contract."""

from __future__ import annotations

from typing import Any, Dict

from espnet3.systems.base.inference_runner import InferenceRunner


class PRInferenceRunner(InferenceRunner):
    """Adapt the PhoneticXeus model to the shared inference contract.

    The model (:class:`~espnet3.systems.pr.src.phonetic_xeus.PhoneticXeus`)
    already returns named ``hyp``/``tokens`` fields, so this runner
    only unwraps the checked ``Audio`` input and rejects a batched call: the
    model's CNN frontend normalizes over the whole input tensor, so a batch's
    result would depend on what it was batched with (``batch_size: null`` in
    ``conf/inference.yaml`` keeps every call single-item).
    """

    @staticmethod
    def prepare_model_inputs(inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Pass the checked audio's raw array to the model.

        Args:
            inputs: The backend's keyword arguments; ``speech`` holds an
                ``Audio``.

        Returns:
            A copy of ``inputs`` whose ``speech`` is the waveform array.
        """
        return {**inputs, "speech": inputs["speech"].array}

    @staticmethod
    def format_output(result: Dict[str, str], *, batched: bool) -> Dict[str, str]:
        """Return the model's named ``hyp``/``tokens`` output.

        Args:
            result: The model's return value: ``{"hyp": ..., "tokens": ...}``.
            batched: Whether the call was a batch.

        Returns:
            ``{"hyp": ..., "tokens": ...}``, unchanged.

        Raises:
            ValueError: If ``batched`` is true. PhoneticXeus requires
                ``batch_size: null``.
        """
        if batched:
            raise ValueError("PhoneticXeus requires batch_size: null")
        return {"hyp": result["hyp"], "tokens": result["tokens"]}
