"""The runner turning an SLU hypothesis into the contracted fields."""

from __future__ import annotations

from espnet3.contract.kinds.audio import Audio
from espnet3.systems.base.inference_runner import InferenceRunner


def _waveform(value):
    """Return the samples of an ``Audio``, or the value unchanged."""
    if not isinstance(value, Audio):
        return value
    return value.array.T if value.array.ndim == 2 else value.array


class SLUInferenceRunner(InferenceRunner):
    """Split a hypothesis into its intent and its transcript.

    Every model of this system is trained on ``"<intent> <transcript>"`` as
    one sequence -- the first pass as much as the two-pass models -- so the
    two scored quantities are both read off the single hypothesis: the intent
    for classification accuracy, the rest for WER and CER. Scoring the raw
    hypothesis against a reference transcript would charge the intent label as
    a word error, and a first-pass transcript handed to the second pass would
    carry a label the second pass never saw in training.

    The backend decodes one utterance at a time, so a batched call is refused
    rather than silently scored on the wrong shape.
    """

    @staticmethod
    def prepare_model_inputs(inputs):
        """Hand ``Speech2Understand`` the waveform it expects.

        Args:
            inputs: The backend's keyword arguments; ``speech`` holds an
                ``Audio`` and ``transcript`` the text the post-decoder reads.

        Returns:
            A copy of ``inputs`` whose ``speech`` is a plain array.
        """
        inputs = dict(inputs)
        inputs["speech"] = _waveform(inputs["speech"])
        return inputs

    @staticmethod
    def format_output(result, *, batched):
        """Format one hypothesis as intent, transcript and the raw sequence.

        Args:
            result: The n-best results of ``Speech2Understand``.
            batched: Whether the call was a batch.

        Returns:
            ``{"hyp": ..., "hyp_intent": ..., "hyp_transcript": ...}``.

        Raises:
            ValueError: If called on a batch.

        Examples:
            >>> nbest = [("news_query read the news", [], [], None)]
            >>> out = SLUInferenceRunner.format_output(nbest, batched=False)
            >>> out["hyp_intent"], out["hyp_transcript"]
            ('news_query', 'read the news')

            A label with no words after it, and an empty hypothesis: neither
            may fail the stage.

            >>> label = SLUInferenceRunner.format_output(
            ...     [("news_query", [], [], None)], batched=False)
            >>> label["hyp_intent"], label["hyp_transcript"]
            ('news_query', '')
            >>> empty = SLUInferenceRunner.format_output(
            ...     [(None, [], [], None)], batched=False)
            >>> empty["hyp"], empty["hyp_intent"], empty["hyp_transcript"]
            ('', '', '')
        """
        if batched:
            raise ValueError(
                "The SLU backend decodes one utterance at a time. "
                "Set `batch_size: null` in the inference config."
            )
        hyp = result[0][0] or ""
        # The first token is the intent label, the rest the words. A hypothesis
        # can be empty or hold only a label, and neither may fail the stage.
        parts = hyp.strip().split(maxsplit=1)
        intent = parts[0] if parts else ""
        transcript = parts[1] if len(parts) > 1 else ""
        return {"hyp": hyp, "hyp_intent": intent, "hyp_transcript": transcript}
