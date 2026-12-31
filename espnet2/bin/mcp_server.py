#!/usr/bin/env python3

"""Model Context Protocol tools using native ESPnet2 inference backends.

Audio is passed as local file paths; checkpoints are loaded lazily and
cached for the session. Install espnet[mcp] to run espnet-mcp.
"""

import contextlib
import functools
import os
import re
import sys
import warnings
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations
except ImportError:  # pragma: no cover - the test extra installs mcp
    MCPServer = None

    class ToolError(Exception):  # noqa: N818 - stands in for mcp's when absent
        """Raised for input the tool cannot act on; mcp relays its message."""


PHONE = re.compile(r"/([^/]+)/")

ASR_MODEL = os.environ.get("ESPNET_MCP_ASR_MODEL", "espnet/owsm_ctc_v4_1B")
TTS_MODEL = os.environ.get("ESPNET_MCP_TTS_MODEL", "espnet/kan-bayashi_ljspeech_vits")
# The model `espnet enhance` and the universal-se Space load, so that the
# three front ends enhance a recording the same way. It is the CHiME-4
# Conv-TasNet's replacement here: that one was trained on one corpus at one
# rate, and an agent hands this tool whatever file it was given.
ENH_MODEL = os.environ.get(
    "ESPNET_MCP_ENH_MODEL",
    "espnet/Wangyou_Zhang_universal_train_enh_uses_refch0_2mem_raw",
)
# POWSM, the phonetic model built on OWSM. The CTC one: it reads a recording
# of any length, where the encoder-decoder one repeats itself on the padding.
PR_MODEL = os.environ.get("ESPNET_MCP_PR_MODEL", "espnet/powsm_ctc")
# The VAD models `espnet detect` loads (diar_inference.VAD_MODELS): the offline one
# and, for mode="online", the online one. A packed .zip from stage 8 works as
# well as a tag; unset, each is the published model of its mode.
VAD_MODEL = os.environ.get("ESPNET_MCP_VAD_MODEL")
VAD_ONLINE_MODEL = os.environ.get("ESPNET_MCP_VAD_ONLINE_MODEL")
ENH_FS = int(os.environ.get("ESPNET_MCP_ENH_FS", "16000"))
if ENH_FS <= 0:
    raise ValueError(f"ESPNET_MCP_ENH_FS must be a positive integer, not {ENH_FS}")
DEVICE = os.environ.get("ESPNET_MCP_DEVICE", "auto")
# Bagpiper is served rather than loaded; see _bagpiper below.
BAGPIPER_URL = os.environ.get("ESPNET_MCP_BAGPIPER_URL", "http://127.0.0.1:9811/v1")

# Over stdio the protocol owns stdout, so anything a model prints while
# loading (attention.py reports a missing flash_attn that way) would be read
# as a broken message. Every model call runs with stdout pointed at stderr.
_quiet_stdout = functools.partial(contextlib.redirect_stdout, sys.stderr)


def _device() -> str:
    """The device, with ``auto`` settled against this machine."""
    from espnet2.torch_utils.resolve_device import resolve_device

    return resolve_device(DEVICE)


def _s2t(tag: str):
    """Build the native speech-to-text backend."""
    from espnet2.bin.s2t_inference import Speech2Text
    from espnet2.utils.pretrained import build_pretrained

    with _quiet_stdout():
        return build_pretrained(
            Speech2Text,
            tag,
            _device(),
            "ESPnet speech-to-text tools",
            "Select an OWSM or POWSM checkpoint.",
        )


@functools.lru_cache(maxsize=None)
def _asr():  # pragma: no cover - downloads the checkpoint
    return _s2t(ASR_MODEL)


@functools.lru_cache(maxsize=None)
def _pr():  # pragma: no cover - downloads the checkpoint
    return _s2t(PR_MODEL)


@functools.lru_cache(maxsize=None)
def _aligner():  # pragma: no cover - downloads the checkpoint
    with _quiet_stdout():
        from espnet2.bin.align import ForcedAligner

        # the recognition model again: alignment is a Viterbi path through
        # the CTC head this tool's transcribe already reads
        return ForcedAligner.from_pretrained(ASR_MODEL, device=_device())


@functools.lru_cache(maxsize=None)
def _tts():  # pragma: no cover - downloads the checkpoint
    with _quiet_stdout():
        from espnet2.bin.tts_inference import Text2Speech

        return Text2Speech.from_pretrained(TTS_MODEL, device=_device())


@functools.lru_cache(maxsize=None)
def _enh():  # pragma: no cover - downloads the checkpoint
    with _quiet_stdout():
        from espnet2.bin.enh_inference import SeparateSpeech

        return SeparateSpeech.from_pretrained(ENH_MODEL, device=_device())


@functools.lru_cache(maxsize=None)
def _vad(mode: str):  # pragma: no cover - downloads the checkpoint
    with _quiet_stdout():
        from espnet2.bin.diar_inference import VoiceActivityDetector

        tag = VAD_ONLINE_MODEL if mode == "online" else VAD_MODEL
        return VoiceActivityDetector.for_mode(mode, tag, device=_device())


@functools.lru_cache(maxsize=None)
def _bagpiper():
    """Bagpiper, which is served rather than downloaded.

    The other loaders fetch a checkpoint the first time a tool is called.
    This one cannot: Bagpiper is 8B with an audio encoder and a codec
    attached, so a tool call that quietly pulled 18 GB and filled a GPU
    would be a worse surprise than an error saying where to point it. It
    addresses a server instead, and `ESPNET_MCP_BAGPIPER_URL` says which.
    """
    from espnet2.bin.speechlm_inference import from_server

    return from_server(BAGPIPER_URL)


# mcp relays a ToolError's message to the agent word for word and reduces
# any other exception to "Error executing tool <name>", so every check an
# agent could act on raises ToolError.
def _existing_file(path: str) -> Path:
    p = Path(path).expanduser()
    if not p.is_file():
        raise ToolError(f"No such audio file: {path}")
    return p


@contextlib.contextmanager
def _bagpiper_errors():
    """Relay why a Bagpiper request failed.

    The client raises RuntimeError when no server is listening or when the
    server returns an HTTP error, and a request that times out or loses its
    connection raises OSError.
    """
    try:
        yield
    except (OSError, RuntimeError) as e:
        raise ToolError(str(e)) from e


# What soundfile raises for a file it cannot read; TypeError is for .raw, which
# has no header to give a rate.
_UNREADABLE = (OSError, RuntimeError, TypeError)


def _readable_audio(path: str) -> Path:
    """The file, once soundfile has read its header.

    Called before a model is loaded, so that a wrong path or a format
    soundfile does not read (.m4a, say) costs no download.
    """
    p = _existing_file(path)
    try:
        soundfile.info(str(p))
    except _UNREADABLE as e:
        raise ToolError(f"Cannot read {path}: {e}") from e
    return p


def _say(load, audio_path: str, task: str, language: str) -> str:
    """Decode a recording directly with the native speech-to-text backend.

    `load` returns the model, and is called once the recording is checked.
    """
    path = _readable_audio(audio_path)
    model = load()
    try:
        lang_sym = model.no_language() if language == "auto" else f"<{language}>"
        task_sym = f"<{task}>"
        tokens = getattr(getattr(model, "s2t_model", None), "token_list", None)
        if tokens:
            for symbol in (lang_sym, task_sym):
                if symbol not in tokens:
                    raise ValueError(f"this model has no {symbol}")
        with _quiet_stdout():
            return " ".join(
                text
                for _, _, text in model.decode_long(
                    str(path), lang_sym=lang_sym, task_sym=task_sym
                )
            )
    except ValueError as e:
        raise ToolError(str(e)) from e
    except soundfile.LibsndfileError as e:
        # The header was read, but the samples are damaged.
        raise ToolError(f"Cannot read {audio_path}: {e}") from e


def transcribe(audio_path: str, language: str = "auto") -> str:
    """Transcribe a speech recording.

    Args:
        audio_path: Local audio file, in a format soundfile reads (WAV, FLAC,
            OGG, MP3; not M4A). Any sample rate or length; a long recording
            is decoded in windows of the model's own length.
        language: ISO 639-3 code of the spoken language (eng, jpn, deu, zho,
            fra, spa, ...) or "auto" to let the model detect it.

    Returns:
        The transcript as plain text. The first call downloads the model -
        the default is about 4 GB - and takes minutes; later calls take
        10-30 s per 30 s of audio on a laptop CPU, about a second on a GPU.
    """
    return _say(_asr, audio_path, "asr", language)


def _warn_if_untrained_direction(language: str, to: str) -> None:
    """Say so when neither side of the translation is English.

    OWSM's speech translation is trained on data that pairs English with the
    other language, so a direction with English on neither side is zero-shot
    - raised in review on #6780. The model has one target symbol per
    language and none for the pair, so this is the only place the direction
    is known. With `language="auto"` the source is decided inside the model,
    which is why that case is documented rather than warned about.
    """
    if to != "eng" and language not in ("auto", "eng"):
        warnings.warn(
            f"{language} to {to} translation has English on neither side, "
            "which is outside what the model was trained on; the output may "
            "be unreliable",
            UserWarning,
            stacklevel=3,
        )


def translate(audio_path: str, to: str, language: str = "auto") -> str:
    """Translate a speech recording into another language, as text.

    The training data pairs English with the other language, so translation
    into or out of English is what the model was taught. A direction with
    English on neither side - Japanese into German, say - is outside that:
    it decodes, and may be right, but nothing about it was trained.

    Args:
        audio_path: Local audio file, as for `transcribe`.
        to: ISO 639-3 code to translate into (eng, deu, jpn, zho, fra, spa,
            ...). A code the model was not trained for is reported with the
            ones it has.
        language: ISO 639-3 code of the spoken language, or "auto".

    Returns:
        The translation as plain text.
    """
    _warn_if_untrained_direction(language, to)
    return _say(_asr, audio_path, f"st_{to}", language)


def phonemize(audio_path: str, language: str = "auto") -> str:
    """Recognise the phones in a recording, as IPA.

    What was said, in sounds rather than words: useful for pronunciation
    work, for a language with no written form to hand, and for lining speech
    up with a lexicon.

    Args:
        audio_path: Local audio file, as for `transcribe`.
        language: ISO 639-3 code of the spoken language, or "auto".

    Returns:
        The phones, space-separated, one token per phone: "ð ə s eɪ l".
    """
    decoded = _say(_pr, audio_path, "pr", language)
    # POWSM writes each phone between slashes, so that a phone spelled like a
    # BPE token is still one token
    phones = PHONE.findall(decoded)
    return " ".join(phones) if phones else decoded


def align(audio_path: str, utterances: List[str]) -> str:
    """Find when each utterance was said in a recording.

    Args:
        audio_path: Local audio file, as for `transcribe`.
        utterances: The lines that were said, in the order they were said.
            Each is aligned to a stretch of the recording.

    Returns:
        One line an utterance: start seconds, end seconds, how sure the
        alignment is, and the text, separated by tabs. The score is the mean
        probability of the utterance's tokens, so 1.0 is a perfect match and
        a caption that does not belong to the audio scores near zero.
    """
    path = _existing_file(audio_path)
    lines = [str(u).strip() for u in utterances if str(u).strip()]
    if not lines:
        raise ToolError("Give the utterances to align, as a list of strings.")
    try:
        with _quiet_stdout():
            segments = _aligner()(str(path), lines)
    except (ValueError, *_UNREADABLE) as e:
        # "this text cannot fit in this recording", a file that cannot be
        # read, and the like. The header is not checked beforehand: with an
        # ASR model the aligner reads the file with librosa, which may open
        # formats soundfile does not.
        raise ToolError(str(e)) from e
    return "\n".join(
        f"{s.start:.2f}\t{s.end:.2f}\t{s.score:.4f}\t{s.text}" for s in segments
    )


def synthesize(text: str, output_path: str) -> str:
    """Synthesize speech from text and save it as a WAV file.

    Args:
        text: The sentence(s) to speak. The default model speaks English.
        output_path: Where to write the WAV file; parent directories are
            created, and a file already there is replaced.

    Returns:
        The absolute path of the WAV file written. The first call downloads
        the model (about 400 MB).
    """
    model = _tts()
    if model.fs is None:
        # Text2Speech.fs is None when neither the model nor its vocoder
        # states a rate, and soundfile needs one to write the file.
        raise ToolError(
            f"{TTS_MODEL} does not state a sampling rate, so its output cannot "
            "be written; choose another model with ESPNET_MCP_TTS_MODEL."
        )
    with _quiet_stdout():
        wav = model(text)["wav"]
    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(out), wav.cpu().numpy(), model.fs)
    return str(out.resolve())


def enhance(audio_path: str, output_path: str) -> str:
    """Remove background noise from a speech recording and save the result.

    Args:
        audio_path: Local audio file with one speaker in noise. Stereo input is
            reduced to its first channel; any sample rate is accepted.
        output_path: Where to write the enhanced WAV file (16 kHz by default);
            parent directories are created, and a file already there is
            replaced.

    Returns:
        The absolute path of the WAV file written. The first call downloads
        the model (about 15 MB).
    """
    path = _existing_file(audio_path)
    try:
        speech, fs = soundfile.read(str(path), dtype="float32", always_2d=True)
    except _UNREADABLE as e:
        raise ToolError(f"Cannot read {audio_path}: {e}") from e
    speech = speech[:, 0]
    if fs != ENH_FS:
        import librosa

        speech = librosa.resample(speech, orig_sr=fs, target_sr=ENH_FS)
    model = _enh()
    with _quiet_stdout():
        enhanced = model(speech[None, :], fs=ENH_FS)[0]
    enhanced = np.asarray(enhanced.cpu() if hasattr(enhanced, "cpu") else enhanced)
    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(out), enhanced.reshape(-1), ENH_FS)
    return str(out.resolve())


def detect(
    audio_path: str,
    mode: str = "offline",
    threshold: Optional[float] = None,
    median: Optional[int] = None,
) -> str:
    """Find where someone is speaking in a recording (voice activity detection).

    Use it to cut a long recording into the parts that hold speech before
    transcribing them, or to measure how much of a file is speech.

    Args:
        audio_path: Local audio file, as for `transcribe`; the first channel
            of a multi-channel file is used.
        mode: "offline" runs the model with about a second of look-ahead,
            which places the boundaries best; "online" runs it with none, as
            a live stream does.
        threshold: Speech probability above which a frame is speech. Default:
            the mode's model's value, tuned on AMI MH dev.
        median: Centred median filter over this many frames (odd; 1 for
            none), which removes short blips. Default: the mode's rule in
            espnet2.diar.vad_models. It delays every decision by
            (median - 1) / 2 frames of 8 ms, 96 ms at 25, so online detection
            with a median above 1 is not strictly causal; 1 makes it so.

    Returns:
        One line a speech segment: start and end in seconds, tab-separated.
        An empty string means no speech was found.
    """
    from espnet2.bin.diar_inference import (
        format_segments,
        frames_to_segments,
        read_audio,
    )

    if mode not in ("offline", "online"):
        raise ToolError(f'mode is "offline" or "online", not {mode!r}')
    if median is not None and (median < 1 or median % 2 == 0):
        raise ToolError(f"median must be a positive odd number, not {median}")
    path = _readable_audio(audio_path)
    vad = _vad(mode)
    threshold = vad.threshold if threshold is None else float(threshold)
    median = vad.median if median is None else int(median)
    try:
        speech = read_audio(path, vad.fs)
    except (OSError, RuntimeError) as e:
        raise ToolError(f"Cannot read {audio_path}: {e}") from e
    look_ahead = vad.offline_look_ahead if mode == "offline" else 0
    with _quiet_stdout():
        probs = vad.probabilities(speech, vad.fs, look_ahead)
    # the rule is applied here rather than set on the cached detector, so a
    # call's threshold does not carry over to the next call
    return format_segments(
        frames_to_segments(probs, vad.frame_shift, threshold, median)
    )


def describe(audio_path: str, prompt: str = "What sound is in this audio?") -> str:
    """Answer a question about what a recording contains, in words.

    This understands audio as a whole - speech, music, environmental sound
    and mixtures - and answers open-ended questions about it. Use
    `transcribe` when what is wanted is the words that were said: it is
    smaller, it is always available, and it does not reason.

    Args:
        audio_path: An audio file on this machine. Anything soundfile reads.
            The model was trained on clips of up to 30 seconds.
        prompt: What to ask about it. Free text, as specific as you like:
            "how many speakers?", "what instrument is this?", "is the
            speaker angry?".

    Returns:
        The answer, which begins with the model's own reasoning about the
        audio before it concludes. Needs a Bagpiper server: no model is
        downloaded, and an unreachable server is reported as such.
    """
    path = _existing_file(audio_path)
    with _quiet_stdout(), _bagpiper_errors():
        return _bagpiper().describe(str(path), prompt=prompt)


def render(scene: str, output_path: str) -> str:
    """Render a described scene as audio, and save it as a WAV file.

    This is not text-to-speech. It generates the sound of a scene you
    describe - speech, music, effects or a mixture - so the prompt is a
    description, with any words to be spoken quoted inside it: "A clear
    female voice in a quiet room says: 'your package arrives Tuesday'. No
    background noise." Asking it to "read this aloud: ..." returns audio
    that is not a faithful reading. Use `synthesize` to have a sentence
    read out as written.

    Args:
        scene: The description of the audio to render.
        output_path: Where to write the WAV file; parent directories are
            created, and a file already there is replaced.

    Returns:
        The absolute path of the WAV file written. Needs a Bagpiper server.
        The model chooses its own output mode and may answer with text
        alone, which is reported rather than written.
    """
    with _bagpiper_errors():
        audio, text = _bagpiper().render(scene)
    if audio is None:
        raise ToolError(
            "The model answered with text and no audio: "
            f"{text[:500]!r}. It renders a described scene rather than "
            "reading a line out - describe the sound, and quote any speech "
            "inside the description."
        )
    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(audio)
    return str(out.resolve())


TOOLS = (
    transcribe,
    translate,
    phonemize,
    align,
    synthesize,
    enhance,
    detect,
    describe,
    render,
)

# The tools that change nothing on this machine, for the MCP read-only hint.
# describe only sends the recording to the Bagpiper server. render uses that
# server too but writes output_path, as synthesize and enhance do, and loading
# any other model may download a checkpoint or move the Hugging Face cache to
# a newer one. Those keep the MCP default for a tool that is not read-only:
# it may be destructive.
READ_ONLY_TOOLS = (describe,)


def build_server():
    """Return an MCPServer with the ESPnet tools registered."""
    if MCPServer is None:
        raise ImportError(
            "`mcp` is not available. Please install it via `pip install mcp` "
            'or `pip install "espnet[mcp]"`.'
        )
    server = MCPServer(
        "espnet",
        instructions=(
            "Speech tools from ESPnet, named after the `espnet` subcommands. "
            "transcribe: speech recognition in 150 languages (OWSM-CTC). "
            "translate: speech into text in another language, 25 of them. "
            "phonemize: the phones that were said, as IPA (POWSM). "
            "align: when each utterance was said. "
            "synthesize: text-to-speech to a WAV file. "
            "enhance: denoise a recording. "
            "detect: where speech is in a recording (VAD). "
            "describe: answer a question about a recording - speech, music "
            "or other sound. "
            "render: the sound of a described scene to a WAV file. "
            "describe and render need a running Bagpiper server "
            "(ESPNET_MCP_BAGPIPER_URL). "
            "synthesize, enhance and render can replace a file already at "
            "output_path. "
            "Audio is passed as file paths on "
            "this machine."
        ),
    )
    for fn in TOOLS:
        server.add_tool(
            fn, annotations=ToolAnnotations(read_only_hint=fn in READ_ONLY_TOOLS)
        )
    return server


def main():  # pragma: no cover - blocks on stdio; exercised by hand
    """Serve the tools over stdio; this is the `espnet-mcp` command."""
    build_server().run(transport="stdio")


if __name__ == "__main__":
    main()
