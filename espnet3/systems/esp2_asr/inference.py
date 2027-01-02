"""ASR-specific output formatting for the shared inference runner."""

from __future__ import annotations

import logging

from espnet2.asr_transducer.utils import TooShortUttError as TransducerTooShortUttError
from espnet2.bin.asr_inference import Speech2Text as _ESPnet2Speech2Text
from espnet2.legacy.nets.pytorch_backend.transformer.subsampling import TooShortUttError
from espnet3.contract.kinds.audio import Audio
from espnet3.systems.base.inference_runner import InferenceRunner
from espnet3.systems.esp2_asr.task import ASRTask


class Speech2Text(_ESPnet2Speech2Text):
    """ESPnet2 ``Speech2Text`` that rebuilds the model with the ESPnet3 ASR task.

    Use it for models that only the ESPnet3 task registers, such as the
    ``zipformer`` encoder. Arguments, call signature and results are those of
    ``espnet2.bin.asr_inference.Speech2Text``.

    Examples:
        >>> speech2text = Speech2Text("config.yaml", "model.pth")  # doctest: +SKIP
        >>> text, tokens, ids, hyp = speech2text(waveform)[0]  # doctest: +SKIP
    """

    task_class = ASRTask


logger = logging.getLogger(__name__)


class ASRInferenceRunner(InferenceRunner):
    """Convert ESPnet2 ASR n-best results to the contracted ``text`` field."""

    @staticmethod
    def call_model(model, inputs, model_kwargs, *, batched, utt_ids):
        """Return a blank hypothesis for an utterance too short to subsample.

        ESPnet2 scoring does the same, so the reference words count as
        deletions. A batch that raises the error is decoded one utterance at a
        time, and only the short ones become blank. The standalone transducer
        (``espnet2.bin.asr_transducer_inference``) raises its own
        ``TooShortUttError`` class, so both classes are caught.

        Args:
            model: The ESPnet2 ``Speech2Text``.
            inputs: Its keyword arguments (a list per key for a batch).
            model_kwargs: Extra keyword arguments for the model.
            batched: Whether the call is a batch.
            utt_ids: One utterance ID per item, named in the warnings.

        Returns:
            The n-best list of one utterance, or a list of them for a batch.

        Examples:
            >>> ASRInferenceRunner.call_model(
            ...     lambda speech: [(speech, [], [], None)],
            ...     {"speech": "hello"},
            ...     {},
            ...     batched=False,
            ...     utt_ids=["utt1"],
            ... )
            [('hello', [], [], None)]
        """
        try:
            return model(**inputs, **model_kwargs)
        except (TooShortUttError, TransducerTooShortUttError) as exc:
            if batched:
                logger.warning(
                    "Utterances %s %s; retrying them one at a time", utt_ids, exc
                )
                return [
                    ASRInferenceRunner.call_model(
                        model,
                        {key: values[i] for key, values in inputs.items()},
                        model_kwargs,
                        batched=False,
                        utt_ids=[utt_id],
                    )
                    for i, utt_id in enumerate(utt_ids)
                ]
            logger.warning(
                "Utterance %s %s; scoring an empty hypothesis", utt_ids[0], exc
            )
            from espnet2.bin.asr_inference import _too_short_result

            return [
                tuple(hyp)
                for hyp in _too_short_result(getattr(model, "nbest", 1), False, model)
            ]

    @staticmethod
    def prepare_model_inputs(inputs):
        """Pass all channels to ESPnet2 in its samples-first array layout.

        Args:
            inputs: The backend's keyword arguments; ``speech`` holds an
                ``Audio`` (a list of them for a batch).

        Returns:
            A copy of ``inputs`` whose ``speech`` is a ``(samples, channels)``
            array for stereo audio, or a 1-D array for mono.

        Examples:
            >>> import numpy as np
            >>> audio = Audio(np.zeros((2, 8000), dtype=np.float32), 16000)
            >>> out = ASRInferenceRunner.prepare_model_inputs({"speech": audio})
            >>> out["speech"].shape
            (8000, 2)
        """

        def waveform(value):
            """Return the samples of an ``Audio``, samples first."""
            if not isinstance(value, Audio):
                return value
            return value.array.T if value.array.ndim == 2 else value.array

        inputs = dict(inputs)
        speech = inputs["speech"]
        inputs["speech"] = (
            [waveform(value) for value in speech]
            if isinstance(speech, list)
            else waveform(speech)
        )
        return inputs

    @staticmethod
    def _format_one(hypotheses):
        """Return the best hypothesis as a named text field."""
        if not isinstance(hypotheses, (list, tuple)):
            raise TypeError("ASR hypotheses must be a list or tuple")
        if not hypotheses:
            # Streaming frontends may need more samples before producing
            # their first hypothesis. An empty text is still valid text.
            return {"text": ""}
        best = hypotheses[0]
        if isinstance(best, list):
            if not best:
                raise ValueError("ASR best hypothesis must not be empty")
            best = best[0]
        if not isinstance(best, (list, tuple)) or len(best) != 4:
            raise TypeError("ASR hypothesis must contain text, tokens, ids and score")
        return {"text": "" if best[0] is None else best[0]}

    @staticmethod
    def format_output(result, *, batched):
        """Format best text hypotheses before the shared contract checks.

        Args:
            result: The n-best results of ``Speech2Text`` (a list of them for a
                batch).
            batched: Whether the call was a batch.

        Returns:
            ``{"text": ...}`` for one call, or a list of them for a batch.

        Examples:
            >>> result = [("hello", ["h"], [1], None)]
            >>> ASRInferenceRunner.format_output(result, batched=False)
            {'text': 'hello'}
        """
        if batched:
            return [ASRInferenceRunner._format_one(item) for item in result]
        return ASRInferenceRunner._format_one(result)
