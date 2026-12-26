from typing import Tuple

import numpy as np
from pyscripts.utils.dialog_eval.model_cache import (
    espnet_wer_args,
    owsm_wer_args,
    whisper_wer_args,
)

from espnet2.sds.utils.utils import int2float


def _format_error_rate(counts: dict, prefix: str) -> str:
    judge_tokens = (
        counts[f"{prefix}_insert"]
        + counts[f"{prefix}_replace"]
        + counts[f"{prefix}_equal"]
    )
    if not judge_tokens:
        return "N/A"
    errors = (
        counts[f"{prefix}_delete"]
        + counts[f"{prefix}_insert"]
        + counts[f"{prefix}_replace"]
    )
    return f"{errors / judge_tokens * 100:.2f}"


def handle_espnet_ASR_WER(
    ASR_audio_output: Tuple[int, np.ndarray], ASR_transcript: str
) -> str:
    """
    Compute and return Word Error Rate (WER) and Character Error Rate (CER) metrics
    for multiple judge ASR systems (ESPnet, OWSM, Whisper) using the Versa library.

    This function performs the following:
        1. Imports necessary metrics and setup functions from Versa.
        2. Prepares configuration arguments for each ASR system (ESPnet, OWSM, Whisper).
        3. Runs the Levenshtein-based WER/CER calculations.
        4. Returns a formatted string summarizing WER and CER
        results for reference produced by each ASR system.

    Args:
        ASR_audio_output (tuple):
            A tuple where:
                - The first element is the frame rate.
                - The second element is the audio signal (NumPy array).
        ASR_transcript (str):
            The transcript produced by the ASR model in the cascaded
            conversational AI pipeline.

    Returns:
        str:
            WER and CER percentages for ESPnet, OWSM, and Whisper. A rate is
            displayed as "N/A" when its judge produced no reference tokens.
            Example output:

            "ESPnet WER: 10.50
             ESPnet CER: 7.20
             OWSM WER: 11.30
             OWSM CER: 8.00
             Whisper WER: 9.25
             Whisper CER: 6.50"

    Raises:
        ImportError:
            If Versa is not installed or cannot be imported.

    Example:
        >>> asr_audio_output = (16000, audio_array)
        >>> asr_transcript = "This is the ASR transcript."
        >>> result = handle_espnet_ASR_WER(asr_audio_output, asr_transcript)
        >>> print(result)
        "ESPnet WER: 10.50
         ESPnet CER: 7.20
         OWSM WER: 11.30
         OWSM CER: 8.00
         Whisper WER: 9.25
         Whisper CER: 6.50"
    """
    try:
        from versa.corpus_metrics.espnet_wer import espnet_levenshtein_metric
        from versa.corpus_metrics.owsm_wer import owsm_levenshtein_metric
        from versa.corpus_metrics.whisper_wer import whisper_levenshtein_metric
    except Exception as e:
        print("Error: Versa is not properly installed.")
        raise e
    score_modules_espnet = {
        "module": espnet_levenshtein_metric,
        "args": espnet_wer_args(),
    }
    dict1 = score_modules_espnet["module"](
        score_modules_espnet["args"],
        int2float(ASR_audio_output[1]),
        ASR_transcript,
        ASR_audio_output[0],
    )
    espnet_wer = _format_error_rate(dict1, "espnet_wer")
    espnet_cer = _format_error_rate(dict1, "espnet_cer")
    score_modules_owsm = {
        "module": owsm_levenshtein_metric,
        "args": owsm_wer_args(),
    }
    dict1 = score_modules_owsm["module"](
        score_modules_owsm["args"],
        int2float(ASR_audio_output[1]),
        ASR_transcript,
        ASR_audio_output[0],
    )
    owsm_wer = _format_error_rate(dict1, "owsm_wer")
    owsm_cer = _format_error_rate(dict1, "owsm_cer")
    score_modules_whisper = {
        "module": whisper_levenshtein_metric,
        "args": whisper_wer_args(),
    }
    dict1 = score_modules_whisper["module"](
        score_modules_whisper["args"],
        int2float(ASR_audio_output[1]),
        ASR_transcript,
        ASR_audio_output[0],
    )
    whisper_wer = _format_error_rate(dict1, "whisper_wer")
    whisper_cer = _format_error_rate(dict1, "whisper_cer")
    return (
        f"ESPnet WER: {espnet_wer}\n"
        f"ESPnet CER: {espnet_cer}\n"
        f"OWSM WER: {owsm_wer}\n"
        f"OWSM CER: {owsm_cer}\n"
        f"Whisper WER: {whisper_wer}\n"
        f"Whisper CER: {whisper_cer}"
    )
